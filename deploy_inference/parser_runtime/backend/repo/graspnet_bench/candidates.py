"""Stage 2: GPD-style candidate parallel-jaw grasp proposal.

Recipe (matches the task spec):
  1. sample surface points from the scene cloud
  2. estimate a normal at each sampled point (local PCA)
  3. for each sampled point p, search the cloud for a genuine ANTIPODAL
     partner point q: within the gripper's max width along p's normal,
     close to the line through p along that normal (small lateral
     deviation), with q's own normal roughly anti-parallel to p's -- i.e.
     an actual second surface contact, not a heuristic distance estimate.
     closing axis = unit(q - p) (recomputed from the matched pair, not the
     raw single-point normal); width = |q - p| (+ a small clearance
     margin), clipped to the gripper's max width; TCP = midpoint(p, q).
  4. for each matched pair, generate several approach directions (our z)
     by rotating an in-plane basis vector around the closing axis, and
     several depths (our-frame TCP-to-translation offset) -- both
     configurable.

Why real antipodal search, not a "local neighborhood span" heuristic: an
earlier version estimated width from the extent of points within a fixed
radius of p projected onto the closing axis. On a real 3D object (not a
thin sheet) that heuristic frequently invents contact points that are not
actually ON the surface -- verified empirically via graspnet_bench.
oracle_check: median distance-to-surface of the two nominal contacts was
7-8mm (with the width heuristic) on a real GraspNet object mesh, and 100%
of surviving candidates had at least one contact >5mm off-surface, which
starves the official dex-net force-closure scorer of valid contact
geometry (AP=0 even though the frame-conversion round-trip is exact). The
antipodal search here guarantees both contacts are real cloud points.

Total candidate count = n_points * n_angles * n_depths (recorded on the
returned CandidateBatch for the timing/report stage); a query point with
no antipodal partner within tolerance contributes 0 (not n_angles*n_depths)
-- see CandidateBatch.n_points_matched for how many of the n_points sampled
surface points found one.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .frames import Grasp
from .gripper import GripperParams


@dataclass
class CandidateBatch:
    grasps: List[Grasp]
    n_surface_points_sampled: int
    n_angles: int
    n_depths: int
    n_widths: int
    n_candidates_requested: int
    n_candidates_kept: int  # after dropping degenerate frames
    n_points_matched: int = 0  # of n_surface_points_sampled, how many found an antipodal partner


def estimate_normals(points: np.ndarray, k: int = 30, viewpoint: Optional[np.ndarray] = None,
                     query_idx: Optional[np.ndarray] = None) -> np.ndarray:
    """PCA normal estimation: for each point, take its k nearest neighbors,
    normal = eigenvector of the smallest eigenvalue of the neighbor
    covariance, oriented to point back toward `viewpoint` (default: camera
    origin (0,0,0), i.e. normals point toward the camera, standard
    convention for a single-view depth-camera point cloud).

    Fully vectorized (batched `np.linalg.eigh` over an (N,3,3) stack, no
    per-point Python loop): the original per-point-loop version took ~68s
    on a real GraspNet depth cloud (~720k points after the workspace crop)
    -- at 7680 frames (30 scenes x 256 anns) that alone is ~145 GPU-less
    hours, before any scoring even runs, so this had to be fixed before a
    meaningful per-frame timing number (or a fittable test_novel run)
    was possible at all. Numerically identical to the loop version (same
    formula, same tie-breaking via eigh's own ordering).

    `query_idx`: return normals only for points[query_idx] (neighbours are
    still searched in all of `points`)."""
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if viewpoint is None:
        viewpoint = np.zeros(3)
    if n == 0:
        return np.zeros_like(points)
    tree = cKDTree(points)
    k = min(k, n)
    if query_idx is not None:
        points = points[np.asarray(query_idx)]
    _, idx = tree.query(points, k=k)
    if k == 1:
        idx = idx.reshape(-1, 1)

    neigh = tree.data[idx]                                   # (n, k, 3)
    centered = neigh - neigh.mean(axis=1, keepdims=True)      # (n, k, 3)
    cov = np.einsum("nki,nkj->nij", centered, centered)       # (n, 3, 3)
    _, eigvecs = np.linalg.eigh(cov)                          # eigvecs: (n, 3, 3), ascending eigenvalues
    normals = eigvecs[:, :, 0]                                # smallest-eigenvalue eigenvector, (n, 3)

    to_viewpoint = viewpoint[None, :] - points                # (n, 3)
    flip = np.einsum("ni,ni->n", normals, to_viewpoint) < 0
    normals = np.where(flip[:, None], -normals, normals)

    norms = np.linalg.norm(normals, axis=1)
    degenerate = norms <= 1e-12
    normals = np.where(degenerate[:, None], np.array([0.0, 0.0, 1.0]),
                        normals / np.where(degenerate, 1.0, norms)[:, None])
    return normals


def _orthonormal_basis_perp(normal: np.ndarray) -> np.ndarray:
    """One unit vector perpendicular to `normal` (arbitrary in-plane
    reference direction to rotate around the normal for approach-angle
    sampling)."""
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(normal, ref)) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    return u


def _rotate_around_axis(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula."""
    axis = axis / np.linalg.norm(axis)
    return (v * np.cos(angle) + np.cross(axis, v) * np.sin(angle)
            + axis * np.dot(axis, v) * (1 - np.cos(angle)))


def find_antipodal_partner(
    points: np.ndarray,
    normals: np.ndarray,
    tree: cKDTree,
    idx: int,
    max_width: float,
    min_width: float = 0.004,
    lateral_tol_m: float = 0.004,
    normal_angle_thresh_deg: float = 40.0,
    clearance_margin_m: float = 0.004,
):
    """Search `points` for a genuine antipodal partner of `points[idx]`
    along its own normal direction. Returns
    (partner_index, width_m, closing_axis_unit, tcp) or None if no
    candidate within tolerance exists.

    A neighbor j (within max_width of p) qualifies iff:
      - t = (q-p).n is within [min_width, max_width]  (meaningfully on the
        +n side, i.e. roughly opposite p along the closing axis)
      - lateral deviation from the line {p + t'n} is <= lateral_tol_m
      - normals[j] is within normal_angle_thresh_deg of being anti-parallel
        to n (cos(angle) <= -cos(thresh) i.e. -(nq.n) >= cos(thresh))
    Among qualifying neighbors, the one with the smallest lateral deviation
    wins (ties broken by best normal alignment)."""
    p = points[idx]
    n = normals[idx]
    neighbor_idx = tree.query_ball_point(p, r=max_width)
    neighbor_idx = np.asarray([j for j in neighbor_idx if j != idx], dtype=np.int64)
    if neighbor_idx.size == 0:
        return None

    Q = points[neighbor_idx]
    NQ = normals[neighbor_idx]
    d = Q - p
    t = d @ n
    lateral = np.linalg.norm(d - t[:, None] * n, axis=1)
    cos_antiparallel = -(NQ @ n)
    cos_thresh = np.cos(np.radians(normal_angle_thresh_deg))

    valid = (t >= min_width) & (t <= max_width) & (lateral <= lateral_tol_m) & (cos_antiparallel >= cos_thresh)
    if not np.any(valid):
        return None

    valid_idx = np.nonzero(valid)[0]
    # Rank by lateral deviation primarily, normal alignment as tie-break.
    order = np.lexsort((-cos_antiparallel[valid_idx], lateral[valid_idx]))
    best = valid_idx[order[0]]

    q = Q[best]
    raw_width = float(t[best])
    width = float(np.clip(raw_width + clearance_margin_m, min_width, max_width))
    closing_axis = q - p
    norm = np.linalg.norm(closing_axis)
    if norm < 1e-9:
        return None
    closing_axis = closing_axis / norm
    tcp = 0.5 * (p + q)
    return int(neighbor_idx[best]), width, closing_axis, tcp


def propose_candidates(
    points: np.ndarray,
    n_points: int = 50,
    n_angles: int = 6,
    depths: Sequence[float] = (0.01, 0.02, 0.03, 0.04),
    gripper: Optional[GripperParams] = None,
    normal_k: int = 30,
    lateral_tol_m: float = 0.004,
    normal_angle_thresh_deg: float = 40.0,
    min_width: float = 0.004,
    rng: Optional[np.random.Generator] = None,
    viewpoint: Optional[np.ndarray] = None,
    max_scene_points: Optional[int] = None,
) -> CandidateBatch:
    """Sample candidate parallel-jaw grasps on `points` (N,3), the scene
    cloud in camera frame. Returns a CandidateBatch with .grasps in OUR
    canonical frame (frames.Grasp).

    For each of `n_points` sampled surface points, `find_antipodal_partner`
    searches for a genuine second contact (see module docstring); TCP is
    the pair's midpoint, width is their separation (+small clearance),
    closing axis is the unit vector between them. `translation` (the
    GraspNet gripper-frame origin, recovered by frames.py's exact inverse
    conversion) then sits `depth` behind that midpoint along -approach,
    i.e. the wrist stands off from the object by the sampled depth --
    the GPD/dex-net convention this task asks us to emulate.

    `max_scene_points`: if given and `points` has more, a uniform random
    subsample of this size is used for normal estimation AND the antipodal
    search -- both scale with SCENE size (estimate_normals computes a
    normal for every point in `points`, not just the `n_points` sampled
    query points; find_antipodal_partner's ball queries run against the
    whole KD-tree), not with `n_points`, so on a real single-view depth
    cloud (~7x10^5 points after a workspace crop, measured on GraspNet
    scene_0017) this is what actually dominates wall time -- reducing
    `n_points` alone does NOT help. Default None preserves the exact prior
    behavior (every existing caller/test is unaffected). This subsample is
    LOCAL to candidate generation only: collision filtering, window
    cropping and scoring all still run against the full, un-subsampled
    scene cloud the caller passed to those stages separately (frames.
    check_collision / crop_local_window take the original array, not this
    function's output) -- "collision is always on the observation" is
    unaffected by this parameter."""
    if gripper is None:
        gripper = GripperParams()
    if rng is None:
        rng = np.random.default_rng()
    points = np.asarray(points, dtype=np.float64)
    if max_scene_points is not None and points.shape[0] > max_scene_points:
        sub_idx = rng.choice(points.shape[0], size=max_scene_points, replace=False)
        points = points[sub_idx]
    n_total = points.shape[0]
    n_points_eff = min(n_points, n_total)
    n_requested = n_points * n_angles * len(depths)

    if n_total == 0 or n_points_eff == 0:
        return CandidateBatch([], 0, n_angles, len(depths), 1, n_requested, 0, 0)

    sel = rng.choice(n_total, size=n_points_eff, replace=False)
    normals = estimate_normals(points, k=normal_k, viewpoint=viewpoint)
    tree = cKDTree(points)

    angles = np.linspace(0.0, np.pi, n_angles, endpoint=False)

    grasps: List[Grasp] = []
    n_matched = 0
    for idx in sel:
        match = find_antipodal_partner(
            points, normals, tree, int(idx), max_width=gripper.max_width,
            min_width=min_width, lateral_tol_m=lateral_tol_m,
            normal_angle_thresh_deg=normal_angle_thresh_deg,
        )
        if match is None:
            continue
        n_matched += 1
        _, width, closing_axis, tcp = match

        u = _orthonormal_basis_perp(closing_axis)
        for angle in angles:
            approach = _rotate_around_axis(u, closing_axis, angle)
            approach -= closing_axis * np.dot(approach, closing_axis)  # re-orthogonalize
            approach_norm = np.linalg.norm(approach)
            if approach_norm < 1e-8:
                continue
            approach /= approach_norm
            pad_axis = np.cross(approach, closing_axis)  # y = z x x, right-handed (see frames.py)
            pad_norm = np.linalg.norm(pad_axis)
            if pad_norm < 1e-8:
                continue
            pad_axis /= pad_norm
            R = np.stack([closing_axis, pad_axis, approach], axis=1)  # columns x,y,z
            for depth in depths:
                grasps.append(Grasp(R=R.copy(), tcp=tcp.copy(), width=width, depth=float(depth),
                                     height=gripper.finger_height, score=0.0, obj_id=-1))

    return CandidateBatch(
        grasps=grasps,
        n_surface_points_sampled=n_points_eff,
        n_angles=n_angles,
        n_depths=len(depths),
        n_widths=1,
        n_candidates_requested=n_requested,
        n_candidates_kept=len(grasps),
        n_points_matched=n_matched,
    )


# ---------------------------------------------------------------------------
# Single-view sampler (real depth images)
# ---------------------------------------------------------------------------
#
# `propose_candidates` needs a second surface point whose normal faces the
# first one. In a single depth image every normal faces the camera, so such
# pairs almost never exist (GraspNet scene 160: 48 candidates from 7200
# requested, none collision-free). The sampler below follows GPD / the
# GraspNet label generator instead: the gripper origin sits on a visible
# surface point, approaches from the camera side, and the opening width is
# fitted to the material that actually lies between the fingers. Collision
# and empty checks use the official box geometry (frames.check_collision)
# against the voxelized FULL observation, table included.

def voxel_downsample_indices(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """Index of one point per occupied voxel (sorted)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if voxel_m <= 0 or len(points) == 0:
        return np.arange(len(points))
    keys = np.floor(points / voxel_m).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    lin = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, idx = np.unique(lin, return_index=True)
    return np.sort(idx)


def voxel_downsample(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """One point per occupied voxel."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points[voxel_downsample_indices(points, voxel_m)]


def _run_around_zero(b_sorted: np.ndarray, gap: float):
    """Contiguous run (consecutive gaps < `gap`) of sorted closing-axis
    coordinates that contains the value nearest 0; None if nothing is near 0."""
    i0 = int(np.argmin(np.abs(b_sorted)))
    if abs(b_sorted[i0]) > gap:
        return None
    steps = np.diff(b_sorted) >= gap
    lo = i0
    while lo > 0 and not steps[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(b_sorted) - 1 and not steps[hi]:
        hi += 1
    return b_sorted[lo], b_sorted[hi]


def propose_candidates_single_view(
    points: np.ndarray,
    collision_points: Optional[np.ndarray] = None,
    n_points: int = 300,
    n_angles: int = 6,
    depths: Sequence[float] = (0.01, 0.02, 0.03, 0.04),
    gripper: Optional[GripperParams] = None,
    tilt_deg: float = 30.0,
    n_tilt_azimuths: int = 4,
    normal_k: int = 30,
    voxel_m: float = 0.004,
    width_margin_m: float = 0.008,
    min_width: float = 0.01,
    empty_thresh: int = 10,
    max_candidates: Optional[int] = 256,
    rng: Optional[np.random.Generator] = None,
    viewpoint: Optional[np.ndarray] = None,
    max_scene_points: Optional[int] = None,
    stop_after: Optional[int] = None,
    seed_voxel_m: float = 0.01,
    pairs_per_point: Optional[int] = 8,
    up: Optional[np.ndarray] = None,
    max_closing_tilt_deg: Optional[float] = None,
    top_down: bool = False,
) -> CandidateBatch:
    """Collision-free candidates for a single-view scene.

    `points`: object points to sample grasp origins on (camera frame).
    `collision_points`: everything observed, table included (default
    `points`); voxelized to `voxel_m` for the collision / empty checks.
    Each sampled point p (normal n, oriented to the camera) yields origins
    on p with approach -n plus `n_tilt_azimuths` directions tilted by
    `tilt_deg`, kept only if they come from the camera side; `n_angles`
    closing directions about each approach; every depth in `depths`. The
    width spans the contiguous material between the fingers (+ margin per
    side) and the origin is re-centred on it. Survivors are subsampled
    round-robin over sampled points to at most `max_candidates`.

    Coverage: grasp origins are drawn from one point per `seed_voxel_m`
    voxel (even spread over the visible surface instead of following the
    sensor's point density), and each origin tries `pairs_per_point` random
    (approach, closing-angle) pairs (all depths each; None = every pair),
    so the per-frame budget spreads over many origins and objects -- the
    evaluator keeps at most 10 grasps per object. `stop_after` optionally
    ends the visit once that many survivors exist.

    Table priors (need `up`, the table normal in the camera frame):
    `max_closing_tilt_deg` keeps closing axes within that angle of the
    table plane (a jaw closing vertically puts one finger under the
    object); `top_down` adds a straight-down approach (-up) at every origin.

    CandidateBatch counts: n_candidates_requested = poses tried,
    n_candidates_kept = collision-free and non-empty (before the cap),
    n_points_matched = sampled points with at least one survivor."""
    from .frames import graspnet_params_to_grasp

    gripper = gripper or GripperParams()
    rng = rng or np.random.default_rng()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if max_scene_points is not None and len(pts) > max_scene_points:
        pts = pts[rng.choice(len(pts), size=max_scene_points, replace=False)]
    n_eff = min(n_points, len(pts))
    if n_eff == 0:
        return CandidateBatch([], 0, n_angles, len(depths), 1, 0, 0, 0)
    coll = voxel_downsample(pts if collision_points is None else collision_points, voxel_m)
    tree = cKDTree(coll)
    seeds = voxel_downsample_indices(pts, seed_voxel_m)
    sel = rng.choice(seeds, size=min(n_eff, len(seeds)), replace=False)
    n_eff = len(sel)
    normals = estimate_normals(pts, k=normal_k, viewpoint=viewpoint, query_idx=sel)
    cam = np.zeros(3) if viewpoint is None else np.asarray(viewpoint, dtype=np.float64)

    ft, db, hh = gripper.finger_thickness, gripper.depth_base, gripper.finger_height / 2.0
    max_w = gripper.max_width
    depths = [float(d) for d in depths]
    # outer finger edge after re-centring: |c| + w/2 + ft <= max_w/2 + 2 ft + margin
    b_reach = max_w / 2 + 2 * ft + width_margin_m
    radius = float(np.sqrt(b_reach ** 2 + (db + ft + max(depths)) ** 2 + hh ** 2))
    gap = max(ft, 2.5 * voxel_m)
    thetas = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    tilt = np.radians(tilt_deg)
    azimuths = np.linspace(0.0, 2 * np.pi, n_tilt_azimuths, endpoint=False)

    up_v = None if up is None else np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    max_up = None if (up_v is None or max_closing_tilt_deg is None) else np.sin(np.radians(max_closing_tilt_deg))
    per_point: List[List[Grasp]] = []
    n_tried = n_found = 0
    for p, n in zip(pts[sel], normals):
        if stop_after is not None and n_found >= stop_after:
            break
        view = p - cam
        view /= max(np.linalg.norm(view), 1e-12)
        a0 = -n
        u0 = _orthonormal_basis_perp(a0)
        v0 = np.cross(a0, u0)
        approaches = [a0] + [np.cos(tilt) * a0 + np.sin(tilt) * (np.cos(f) * u0 + np.sin(f) * v0)
                             for f in azimuths]
        if top_down and up_v is not None:
            approaches.append(-up_v)
        approaches = [a for a in approaches if a @ view > 0.0]   # from the camera side
        bases = [(_orthonormal_basis_perp(a), None) for a in approaches]
        bases = [(u, np.cross(a, u)) for a, (u, _) in zip(approaches, bases)]
        pairs = [(i, j) for i in range(len(approaches)) for j in range(len(thetas))
                 if max_up is None
                 or abs((np.cos(thetas[j]) * bases[i][0] + np.sin(thetas[j]) * bases[i][1]) @ up_v) <= max_up + 1e-9]
        if pairs_per_point is not None and len(pairs) > pairs_per_point:
            pairs = [pairs[k] for k in rng.choice(len(pairs), pairs_per_point, replace=False)]
        Q = coll[tree.query_ball_point(p, r=radius)] - p
        found: List[Grasp] = []
        for i_a in sorted({i for i, _ in pairs}):
            a = approaches[i_a]
            u, v = bases[i_a]
            A_all = Q @ a
            for th in [thetas[j] for i, j in pairs if i == i_a]:
                b = np.cos(th) * u + np.sin(th) * v
                h = np.cross(a, b)
                H = Q @ h
                s = np.abs(H) < hh
                A, B = A_all[s], Q[s] @ b
                for d in depths:
                    n_tried += 1
                    # Dedicated RGI proxy: pad-centred TCP; real 18 mm finger.
                    from rgi_geometry import PHYSICAL_FINGER_LENGTH, Z_HI
                    finger_lo = d - PHYSICAL_FINGER_LENGTH
                    in_z = (A > finger_lo) & (A < d)
                    Bs = np.sort(B[in_z & (np.abs(B) < max_w / 2 + ft)])
                    if len(Bs) < empty_thresh:
                        continue
                    run = _run_around_zero(Bs, gap)
                    if run is None:
                        continue
                    w = (run[1] - run[0]) + 2 * width_margin_m
                    if w > max_w:
                        continue
                    w = max(w, min_width)
                    c = 0.5 * (run[0] + run[1])
                    B2 = B - c
                    half = w / 2
                    # 1e-6 slack: reject anything on a box face, whichever way rounding goes
                    near_z = (A > finger_lo - 1e-6) & (A < d + 1e-6)
                    fingers = near_z & (np.abs(B2) > half - 1e-6) & (np.abs(B2) < half + ft + 1e-6)
                    back = ((A > finger_lo - ft - 1e-6) & (A < finger_lo + 1e-6)
                            & (np.abs(B2) < half + ft + 1e-6))
                    if fingers.any() or back.any():
                        continue
                    if int((in_z & (np.abs(B2) < half)).sum()) < empty_thresh:
                        continue
                    R_gn = np.stack([a, b, h], axis=1)
                    g = graspnet_params_to_grasp(R_gn, p + c * b, w, d, height=gripper.finger_height)
                    g.tcp = g.tcp - Z_HI * a
                    g.info["jaw_span"] = float(run[1] - run[0])   # material between the jaws
                    found.append(g)
        if found:
            rng.shuffle(found)
            per_point.append(found)
            n_found += len(found)

    n_kept = sum(len(f) for f in per_point)
    grasps: List[Grasp] = []
    cap = n_kept if max_candidates is None else min(n_kept, max_candidates)
    k = 0
    while len(grasps) < cap:
        for f in per_point:
            if k < len(f):
                grasps.append(f[k])
                if len(grasps) == cap:
                    break
        k += 1
    return CandidateBatch(grasps=grasps, n_surface_points_sampled=n_eff, n_angles=n_angles,
                          n_depths=len(depths), n_widths=1, n_candidates_requested=n_tried,
                          n_candidates_kept=n_kept, n_points_matched=len(per_point))

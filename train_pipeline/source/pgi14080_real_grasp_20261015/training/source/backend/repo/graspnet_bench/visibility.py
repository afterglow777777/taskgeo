"""Visibility-aware collision awareness for the single-view GraspNet-1Billion
pipeline (2026-09-27 task memo; diagnosed on the dev set: the evaluator's own
collision check flags 56.6% of our kept grasps, 52.8% against the object
alone -- even our own tier 1, "no collision on the observation", collides
52% of the time officially).

Root cause: a single depth camera only ever sees the FRONT of an object.
`frames.check_collision` (and the official evaluator's own collision
geometry it mirrors) treats every point that is NOT in the observed cloud as
free space -- correct for a ray that reached the workspace and found
nothing, wrong for a ray that never got there because it hit something
solid first. A grasp whose finger volume sits just behind the visible
surface looks collision-free to `check_collision` (there is no observed
point THERE), but the officially-evaluated grasp is checked against the
object's real (watertight) mesh, which the depth camera's occluded back
side still occupies.

This module distinguishes, per finger-box sample point, three cases along
its camera ray:
  - a further-away observed point on nearly the same ray: KNOWN OCCUPIED
    space in front of it that the ray had to pass through -- but that just
    means "in front of the surface", not what we need here.
  - a nearer observed point on nearly the same ray, i.e. the ray hit
    surface BEFORE reaching this point: the point is BEHIND that surface,
    from the single camera's vantage point unknown/unobserved but not
    plausibly free -- OCCLUDED.
  - no observed point on that ray at all: nothing tells us there IS
    anything there; treated as KNOWN EMPTY, not occlusion.
`occluded_fraction` reports the fraction of a grasp's official two-finger
collision-box sample grid that falls in the second (occluded) case, so a
scorer can discount/demote a grasp whose "collision-free" verdict rests on
occluded evidence rather than on it having actually looked at that space.

Camera convention (verified against scene_loader.py's
`create_point_cloud_from_depth_image`, a plain pinhole back-projection with
no extrinsic/pose transform applied -- docs/graspnet_protocol.md 4.2, and
already relied on identically by direct_scorer.view_dir_in_grasp_frame's
docstring): the scene point cloud this repo builds from one depth image has
the camera AT THE ORIGIN of the frame the points are returned in. So
"distance from the camera" is `numpy.linalg.norm(point)` and "view
direction" is `point / |point|`, with no extrinsics needed.
"""
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .frames import Grasp, grasp_frame_to_world
from .gripper import GripperParams
from .hooks import ScoreResult

#: default finger-box sampling grid per finger, (closing x, pad-width y, approach z)
DEFAULT_N_PER_FINGER: Tuple[int, int, int] = (3, 3, 6)
#: cone half-angle within which an observed point counts as "the same camera
#: ray" as a sample point (task spec: 3 mrad)
DEFAULT_ANGLE_THRESH_RAD = 3e-3
#: an observed point must be at least this much closer to the camera than
#: the sample point to count as occluding it -- keeps sensor-noise right at
#: the true surface from flagging a sample point sitting ON it as occluded
DEFAULT_MARGIN_M = 0.005


def build_visibility_index(points_cam: np.ndarray) -> Tuple[cKDTree, np.ndarray]:
    """Occlusion index for `points_cam` (typically `scene.points_full`:
    objects + table, everything the depth camera actually returned, camera
    frame). Returns `(dir_tree, ranges)`:
      - `dir_tree`: a cKDTree over each point's UNIT view direction
        (camera at the origin, see module docstring).
      - `ranges[i]`: that same point's distance from the camera, indexed
        identically to the points `dir_tree` was built from (a point
        exactly at the origin -- never true for a real depth return -- is
        dropped from both arrays together, so indices still line up).
    Callers should build this once per scene/frame and reuse it across every
    candidate grasp (see direct_scorer.DirectPadSupportScorer._visibility_index
    for the caching pattern this mirrors for collision evidence)."""
    P = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
    ranges = np.linalg.norm(P, axis=1)
    valid = ranges > 1e-9
    P, ranges = P[valid], ranges[valid]
    if len(P) == 0:
        return cKDTree(np.zeros((0, 3))), ranges
    dirs = P / ranges[:, None]
    return cKDTree(dirs), ranges


def finger_sample_points_local(
    width: float,
    depth: float,
    gripper: Optional[GripperParams] = None,
    n_per_finger: Tuple[int, int, int] = DEFAULT_N_PER_FINGER,
) -> np.ndarray:
    """A regular grid of sample points strictly inside both official-geometry
    finger collision boxes, in OUR canonical grasp-local frame (x=closing,
    y=pad width, z=approach, origin=TCP -- frames.py's module docstring: the
    TCP sits exactly at the fingertip line).

    Bounds mirror frames.check_collision's finger boxes exactly, re-expressed
    relative to the TCP instead of the GraspNet `translation` origin (the two
    differ by a fixed `depth` shift along z, per frames.py):
        right finger: x in [ w/2,  w/2 + finger_thickness]
        left  finger: x in [-w/2 - finger_thickness, -w/2]
        both:         y in [-finger_height/2, finger_height/2]
                      z in [-(depth + depth_base), 0]
    Grid cell centers (never the box faces) so every sample point is
    unambiguously inside the box, not on its boundary."""
    gripper = gripper or GripperParams()
    nx, ny, nz = n_per_finger
    half_w = width / 2.0
    ft = gripper.finger_thickness
    half_h = gripper.finger_height / 2.0
    z_lo, z_hi = -(float(depth) + gripper.depth_base), 0.0

    def centers(lo: float, hi: float, n: int) -> np.ndarray:
        edges = np.linspace(lo, hi, n + 1)
        return 0.5 * (edges[:-1] + edges[1:])

    xs_right = centers(half_w, half_w + ft, nx)
    ys = centers(-half_h, half_h, ny)
    zs = centers(z_lo, z_hi, nz)
    Xr, Y, Z = np.meshgrid(xs_right, ys, zs, indexing="ij")
    right = np.stack([Xr.ravel(), Y.ravel(), Z.ravel()], axis=1)
    left = right * np.array([-1.0, 1.0, 1.0])
    return np.concatenate([left, right], axis=0)


def occluded_fraction(
    grasp: Grasp,
    dir_tree: cKDTree,
    ranges: np.ndarray,
    *,
    gripper: Optional[GripperParams] = None,
    n_per_finger: Tuple[int, int, int] = DEFAULT_N_PER_FINGER,
    angle_thresh_rad: float = DEFAULT_ANGLE_THRESH_RAD,
    margin_m: float = DEFAULT_MARGIN_M,
) -> float:
    """Fraction (in [0, 1]) of `grasp`'s two-finger collision-box sample grid
    (`finger_sample_points_local`) that is OCCLUDED: within `angle_thresh_rad`
    of some observed point's view direction (`dir_tree`) AND strictly behind
    it -- that point's range is more than `margin_m` less than the sample
    point's own range. A camera ray with no observation in `dir_tree` at all
    is known EMPTY space, not occlusion, and does not count.

    `dir_tree` / `ranges`: from `build_visibility_index` on the scene's full
    observed cloud (objects + table); build once per frame, reuse across
    every candidate (see that function's docstring)."""
    pts_local = finger_sample_points_local(grasp.width, grasp.depth, gripper, n_per_finger)
    n = len(pts_local)
    if n == 0 or dir_tree.n == 0:
        return 0.0
    pts_cam = grasp_frame_to_world(pts_local, grasp)
    q_range = np.linalg.norm(pts_cam, axis=1)
    valid = q_range > 1e-9
    q_dir = np.zeros_like(pts_cam)
    q_dir[valid] = pts_cam[valid] / q_range[valid][:, None]

    # Exact chordal radius on the unit sphere for an angular threshold (small
    # enough that using angle_thresh_rad directly would already be accurate
    # to ~1e-9 relative error, but the exact conversion costs nothing).
    chord_thresh = 2.0 * np.sin(angle_thresh_rad / 2.0)
    neighbor_lists = dir_tree.query_ball_point(q_dir, r=chord_thresh)

    occluded = 0
    for i, nbrs in enumerate(neighbor_lists):
        if not valid[i] or len(nbrs) == 0:
            continue
        nearest_range = ranges[np.asarray(nbrs, dtype=np.intp)].min()
        if nearest_range < q_range[i] - margin_m:
            occluded += 1
    return occluded / n


#: score_from_official's per-tier score floor (docs/GRASPNET_DESIGN_20260926.md
#: section 3 / direct_scorer.score_from_official's own docstring): every tier
#: 1-3 band spans exactly [base, base + 1), i.e. `result.score - base` (the
#: "(1.1 - mu)"-style delta) always lies in [-0.1, 0.9] there (mu drawn from
#: FRICTION_LIST, 0.2..1.2). Tier 4 (the reject bucket, score in {0, 0.5}) is
#: left alone -- visibility only ever ranks/demotes within the certified tiers.
_TIER_BASE = {1: 3.0, 2: 2.0, 3: 1.0}


def apply_visibility(result: ScoreResult, occ: Optional[float], visibility: str) -> ScoreResult:
    """Rescale a `direct_scorer.score_from_official`-produced `ScoreResult`
    by `occ` (`occluded_fraction`'s return, in [0, 1]) per `visibility`:

      "none"    no-op: returns `result` completely UNCHANGED (same object,
                identity) -- the default, so passing an unused `occ`/
                `visibility_points` through a scorer never alters behaviour.
      "rank"    within tiers 1-3 only, scales the tier's own delta
                (`result.score - tier_base`, see `_TIER_BASE`) by
                `(1 - occ)`: a heavily-occluded grasp keeps its tier but its
                score drifts toward that tier's floor, so a fully visible
                candidate always outranks an equally-good but fully
                occluded one within the same tier.
      "demote"  same rescaling, THEN any tier-1 grasp with `occ > 0.2` is
                moved into the tier-2 score band (`2 + delta * (1 - occ)`,
                using tier 1's own delta/mu, not tier 2's): being more than
                marginally occluded is itself grounds for distrusting a
                "both pads certified" verdict taken from a single view.

    Because every tier's delta lies in [-0.1, 0.9] and `(1 - occ) in [0, 1]`
    can only move a value toward zero, the rescaled delta never leaves that
    same interval -- it can never cross into a neighbouring tier's score
    band by accident, so tiers stay strictly ordered (dictionary order:
    tier first, delta only breaks ties within a tier) exactly as they were
    with `occ` omitted."""
    if visibility not in ("none", "rank", "demote"):
        raise ValueError(f"unknown visibility {visibility!r}")
    if visibility == "none" or occ is None:
        return result

    info = dict(result.info)
    info["occ"] = float(occ)
    info["visibility"] = visibility
    tier = info.get("tier")
    base = _TIER_BASE.get(tier)
    if base is None:  # tier 4 (or anything unrecognised): leave the score alone
        return ScoreResult(score=result.score, valid=result.valid, info=info)

    delta = result.score - base
    new_tier, new_base = tier, base
    if visibility == "demote" and tier == 1 and occ > 0.2:
        new_tier, new_base = 2, 2.0
    # A negative delta is already below the tier base. Multiplying it by
    # (1-occ) would reward a more occluded candidate by raising its score.
    new_score = new_base + min(delta, 0.0) + max(delta, 0.0) * (1.0 - occ)
    if new_tier != tier:
        info["tier_before_visibility"] = tier
        info["tier"] = new_tier
    return ScoreResult(score=float(new_score), valid=result.valid, info=info)

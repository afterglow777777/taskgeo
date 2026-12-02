# -*- coding: utf-8 -*-
"""Exact, fast port of ``graspnet_bench.candidates.propose_candidates_single_view``.

What is kept bit-for-bit from the frozen CPU function
-----------------------------------------------------
* voxel/collision cloud, seed voxels, ``rng.choice`` of seeds, PCA normals
  (the frozen ``estimate_normals`` itself is called);
* every frame axis (view, approach, basis, closing ``b``, height ``h``): the
  same elementwise IEEE expressions (vectorised elementwise numpy is bitwise
  equal to the scalar form; numpy never fuses multiply-add), and every BLAS
  dot product / norm the original evaluates per vector is evaluated per
  vector with the same call (``x.dot(x)``, ``a @ view``);
* every RNG draw (seed choice, ``pairs_per_point`` choice, the per-seed
  shuffle -- done on an index array, which numpy's Generator.shuffle permutes
  with exactly the same draws as the original list), the round-robin cap;
* the continuous output of every returned candidate (width, centre, jaw span):
  the <=256 returned poses are re-evaluated with the original per-pose CPU code
  on the same arrays, so poses are the original floats, not GPU floats; if
  that re-check ever disagrees with the GPU verdict, the whole call is redone
  by the frozen function from the saved RNG state.

What runs on the GPU
--------------------
Only the *discrete* survivor test of every (seed, approach, angle, depth)
pose: height/approach masks, sort, contiguous run around 0, width test,
finger/back-bar box and inner-count tests, all in FP64.  Every comparison
whose operand lies within 1e-10 m of its threshold (GPU and CPU dot products
differ by ~1e-17 m) marks that pose "ambiguous"; an ambiguous pose that the
RNG actually selects is decided by the unchanged original per-pose CPU code.
Guards follow inference_acceleration_20261005/gpu_candidates.py (validated
there on 96 planner calls), applied per pose instead of per seed.

Only the options the planner uses are ported (no max_scene_points, stop_after,
max_closing_tilt_deg, top_down); anything else delegates to the frozen
function with the untouched RNG.
"""
import copy
import itertools
import math

import numpy as np
from scipy.spatial import cKDTree

from . import _frozen

_frozen.setup()

NEAR = 1e-10           # m; GPU/CPU dot-product differences are ~1e-17 m
_SLACK = 1e-6          # the frozen proposer's box-face slack


class ProposalStats(dict):
    pass


def _cross(a, b):
    """np.cross on (...,3) arrays with numpy's own multiply/subtract order."""
    out = np.empty(np.broadcast(a, b).shape)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _rownorm(X):
    """np.linalg.norm of every row (same BLAS x.dot(x) then IEEE sqrt per row)."""
    flat = X.reshape(-1, 3)
    out = np.empty(len(flat))
    for i, row in enumerate(flat):
        out[i] = math.sqrt(row.dot(row))
    return out.reshape(X.shape[:-1])


def _perp(normal):
    """candidates._orthonormal_basis_perp, vectorised over (...,3)."""
    ref = np.zeros(normal.shape)
    # np.dot(normal, (0,0,1)) is exactly normal[2] (the other products are zeros)
    switch = np.abs(normal[..., 2]) > 0.95
    ref[..., 2] = np.where(switch, 0.0, 1.0)
    ref[..., 1] = np.where(switch, 1.0, 0.0)
    u = _cross(normal, ref)
    return u / _rownorm(u)[..., None]


def _all_axes(P, normals, cam, ct, st, cf, sf, cos_t, sin_t):
    """Raw approaches (S,1+K,3), kept mask, and (b, h) for every approach and angle."""
    view = P - cam
    view = view / np.maximum(_rownorm(view), 1e-12)[:, None]
    a0 = -normals
    u0 = _perp(a0)
    v0 = _cross(a0, u0)
    approaches = [a0] + [ct * a0 + st * (c * u0 + s * v0) for c, s in zip(cf, sf)]
    A = np.stack(approaches, axis=1)                                  # (S, 1+K, 3)
    approx = (A * view[:, None, :]).sum(-1)
    kept = approx > 0.0
    for s, k in zip(*np.nonzero(np.abs(approx) <= 1e-12)):           # exact sign when close
        kept[s, k] = bool(A[s, k] @ view[s] > 0.0)
    U = _perp(A)
    V = _cross(A, U)
    Bv = np.stack([c * U + s * V for c, s in zip(cos_t, sin_t)], axis=2)   # (S, 1+K, T, 3)
    Hv = _cross(A[:, :, None, :], Bv)
    return A, kept, Bv, Hv


def _run_around_zero_np(b_sorted, gap):
    """Vectorised graspnet_bench.candidates._run_around_zero (same i0, same run bounds):
    lo = one past the last step (diff >= gap) before i0, hi = the first step at/after i0."""
    i0 = int(np.argmin(np.abs(b_sorted)))
    if abs(b_sorted[i0]) > gap:
        return None
    steps = np.flatnonzero(np.diff(b_sorted) >= gap)
    before = steps[steps < i0]
    after = steps[steps >= i0]
    lo = int(before[-1]) + 1 if len(before) else 0
    hi = int(after[0]) if len(after) else len(b_sorted) - 1
    return b_sorted[lo], b_sorted[hi]


def _cpu_pose(Q, A_all, a, b, h, d, gripper, margin, min_width, empty, gap, finger_length=None, run=None):
    """Original per-pose survivor test and outputs (frozen expressions).

    ``finger_length`` selects the pgi_parser variant of the frozen proposer
    (finger spans [d - finger_length, d] instead of [-depth_base, d])."""
    from graspnet_bench.candidates import _run_around_zero
    ft, db, hh = gripper.finger_thickness, gripper.depth_base, gripper.finger_height / 2.0
    max_w = gripper.max_width
    H = Q @ h
    s = np.abs(H) < hh
    A, B = A_all[s], Q[s] @ b
    if finger_length is not None:
        return _cpu_pose_rgi(A, B, d, d - finger_length, ft, max_w, margin, min_width, empty, gap, run)
    in_z = (A > -db) & (A < d)
    Bs = np.sort(B[in_z & (np.abs(B) < max_w / 2 + ft)])
    if len(Bs) < empty:
        return None
    run = _run_around_zero(Bs, gap)
    if run is None:
        return None
    w = (run[1] - run[0]) + 2 * margin
    if w > max_w:
        return None
    w = max(w, min_width)
    c = 0.5 * (run[0] + run[1])
    B2 = B - c
    half = w / 2
    near_z = (A > -db - 1e-6) & (A < d + 1e-6)
    fingers = near_z & (np.abs(B2) > half - 1e-6) & (np.abs(B2) < half + ft + 1e-6)
    back = ((A > -(db + ft) - 1e-6) & (A < -db + 1e-6) & (np.abs(B2) < half + ft + 1e-6))
    if fingers.any() or back.any():
        return None
    if int((in_z & (np.abs(B2) < half)).sum()) < empty:
        return None
    return w, c, float(run[1] - run[0])


def _cpu_pose_rgi(A, B, d, finger_lo, ft, max_w, margin, min_width, empty, gap, run=None):
    """pgi_parser/package/backend/repo/graspnet_bench/candidates.py lines 465-492.
    ``run`` replaces _run_around_zero (top-down proposals pass the vectorised equivalent)."""
    from graspnet_bench.candidates import _run_around_zero
    _run_around_zero = run or _run_around_zero
    in_z = (A > finger_lo) & (A < d)
    Bs = np.sort(B[in_z & (np.abs(B) < max_w / 2 + ft)])
    if len(Bs) < empty:
        return None
    run = _run_around_zero(Bs, gap)
    if run is None:
        return None
    w = (run[1] - run[0]) + 2 * margin
    if w > max_w:
        return None
    w = max(w, min_width)
    c = 0.5 * (run[0] + run[1])
    B2 = B - c
    half = w / 2
    near_z = (A > finger_lo - 1e-6) & (A < d + 1e-6)
    fingers = near_z & (np.abs(B2) > half - 1e-6) & (np.abs(B2) < half + ft + 1e-6)
    back = ((A > finger_lo - ft - 1e-6) & (A < finger_lo + 1e-6)
            & (np.abs(B2) < half + ft + 1e-6))
    if fingers.any() or back.any():
        return None
    if int((in_z & (np.abs(B2) < half)).sum()) < empty:
        return None
    return w, c, float(run[1] - run[0])


def _gpu_survivors(local, pose_seed, pose_axes, depths, gripper, margin, min_width, empty,
                   gap, device, max_elems, finger_length=None):
    """Discrete survivor test for every pose x depth on the GPU (FP64).

    Returns numpy (P, D) arrays: ok (survives), amb (a comparison lies within
    NEAR of its threshold, decide on CPU).
    """
    import torch
    ft, db, hh = gripper.finger_thickness, gripper.depth_base, gripper.finger_height / 2.0
    max_w = gripper.max_width
    S = len(local)
    lengths = np.fromiter((len(q) for q in local), np.int64, S)
    max_n = max(1, int(lengths.max()) if S else 1)
    P, D = len(pose_seed), len(depths)
    if P == 0:
        return np.zeros((0, D), bool), np.zeros((0, D), bool)
    buf = np.zeros((S, max_n, 3))
    for i, q in enumerate(local):
        buf[i, :len(q)] = q
    with torch.no_grad():
        Qall = torch.as_tensor(buf, device=device)
        lens = torch.as_tensor(lengths, device=device)
        seed_t = torch.as_tensor(pose_seed, device=device)
        axes_t = torch.as_tensor(pose_axes, device=device)              # (P, 3, 3): a, b, h
        ok = torch.zeros((P, D), dtype=torch.bool, device=device)
        amb = torch.zeros((P, D), dtype=torch.bool, device=device)
        step = max(1, int(max_elems // max_n))
        idx = torch.arange(max_n, device=device)[None, :]
        inf = float('inf')

        def near(x, bound):
            return (x - bound).abs() <= NEAR

        for start in range(0, P, step):
            stop = min(P, start + step)
            sidx = seed_t[start:stop]
            q = Qall[sidx]                                                # (p, n, 3)
            valid = idx < lens[sidx][:, None]
            ax = axes_t[start:stop]
            A = (q * ax[:, None, 0]).sum(-1)
            B = (q * ax[:, None, 1]).sum(-1)
            H = (q * ax[:, None, 2]).sum(-1)
            height = valid & (H.abs() < hh)
            amb_h = (valid & near(H.abs(), hh)).any(1)
            row = torch.arange(stop - start, device=device)
            pos = idx[:, :-1].expand(stop - start, -1)
            for di, d in enumerate(depths):
                if finger_length is None:      # frozen: finger spans (-db, d)
                    lo_z, back_lo, back_hi = -db, -(db + ft) - _SLACK, -db + _SLACK
                else:                          # pgi_parser: finger spans (d - L, d)
                    lo_z = d - finger_length
                    back_lo, back_hi = lo_z - ft - _SLACK, lo_z + _SLACK
                amb_b = (height & (near(A, lo_z) | near(A, lo_z - _SLACK) | near(A, back_lo)
                                   | near(A, back_hi))).any(1)
                in_z = height & (A > lo_z) & (A < d)
                material = in_z & (B.abs() < max_w / 2 + ft)
                count = material.sum(1)
                Bs = torch.sort(torch.where(material, B, torch.full_like(B, inf)), dim=1).values
                i0 = Bs.abs().argmin(1)
                b0 = Bs[row, i0]
                if max_n > 1:
                    gaps = Bs[:, 1:] - Bs[:, :-1]
                    live = idx[:, :-1] < (count - 1)[:, None]
                    steps = (gaps >= gap) & live
                    lo = torch.where(steps & (pos < i0[:, None]), pos + 1, torch.zeros_like(pos)).amax(1)
                    hi = torch.where(steps & (pos >= i0[:, None]), pos,
                                     (count - 1).clamp_min(0)[:, None].expand_as(pos)).amin(1)
                    amb_gap = (live & near(gaps, gap)).any(1)
                else:
                    lo = hi = torch.zeros_like(i0)
                    amb_gap = torch.zeros_like(count, dtype=torch.bool)
                left, right = Bs[row, lo], Bs[row, hi]
                span = right - left
                raw_w = span + 2 * margin
                w = raw_w.clamp_min(min_width)
                c = 0.5 * (left + right)
                B2 = (B - c[:, None]).abs()
                half = w[:, None] / 2
                near_z = height & (A > lo_z - _SLACK) & (A < d + _SLACK)
                fingers = near_z & (B2 > half - _SLACK) & (B2 < half + ft + _SLACK)
                back = height & (A > back_lo) & (A < back_hi) & (B2 < half + ft + _SLACK)
                occupied = (in_z & (B2 < half)).sum(1)
                fitted = (count >= empty) & (b0.abs() <= gap)
                finite = torch.isfinite(w) & torch.isfinite(c) & torch.isfinite(span)
                good = (fitted & (raw_w <= max_w) & ~fingers.any(1) & ~back.any(1)
                        & (occupied >= empty) & finite)
                # Routing guards (computational only; thresholds are untouched).
                a_amb = amb_h | amb_b | amb_gap
                a_amb |= (height & (near(A, d) | near(A, d + _SLACK))).any(1)
                a_amb |= (in_z & near(B.abs(), max_w / 2 + ft)).any(1)
                a_amb |= (count > 0) & near(b0.abs(), gap)
                nearest = material & near(B.abs(), b0.abs()[:, None])
                n_lo = torch.where(nearest, B, torch.full_like(B, inf)).amin(1)
                n_hi = torch.where(nearest, B, torch.full_like(B, -inf)).amax(1)
                a_amb |= (n_hi - n_lo) > NEAR
                a_amb |= fitted & (near(raw_w, max_w) | near(raw_w, min_width))
                a_amb |= fitted & (height & (near(B2, half - _SLACK) | near(B2, half + ft + _SLACK)
                                             | near(B2, half))).any(1)
                a_amb |= fitted & ~finite
                ok[start:stop, di] = good
                amb[start:stop, di] = a_amb
        return ok.cpu().numpy(), amb.cpu().numpy()


def propose_candidates_single_view(points, collision_points=None, n_points=300, n_angles=6,
                                   depths=(0.01, 0.02, 0.03, 0.04), gripper=None, tilt_deg=30.0,
                                   n_tilt_azimuths=4, normal_k=30, voxel_m=0.004,
                                   width_margin_m=0.008, min_width=0.01, empty_thresh=10,
                                   max_candidates=256, rng=None, viewpoint=None,
                                   max_scene_points=None, stop_after=None, seed_voxel_m=0.01,
                                   pairs_per_point=8, up=None, max_closing_tilt_deg=None,
                                   top_down=False, *, device='cuda', max_elems=1 << 22,
                                   stats=None, finger_length=None, tcp_shift=None):
    """Drop-in for the frozen function (same arguments, same CandidateBatch).

    ``finger_length``/``tcp_shift`` reproduce the pgi_parser variant of the
    proposer (finger [d - L, d], TCP moved by -Z_HI along the approach); the
    CPU fallback is then whatever ``graspnet_bench.candidates`` is on sys.path
    (the parser's own copy when the parser root is configured)."""
    from graspnet_bench.candidates import (CandidateBatch, estimate_normals, voxel_downsample,
                                          voxel_downsample_indices,
                                          propose_candidates_single_view as original)
    from graspnet_bench.frames import Grasp
    from graspnet_bench.gripper import GripperParams
    stats = stats if stats is not None else ProposalStats()
    stats.clear()
    gripper = gripper or GripperParams()
    rng = rng or np.random.default_rng()
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    kwargs = dict(collision_points=collision_points, n_points=n_points, n_angles=n_angles,
                  depths=depths, gripper=gripper, tilt_deg=tilt_deg,
                  n_tilt_azimuths=n_tilt_azimuths, normal_k=normal_k, voxel_m=voxel_m,
                  width_margin_m=width_margin_m, min_width=min_width, empty_thresh=empty_thresh,
                  max_candidates=max_candidates, viewpoint=viewpoint,
                  max_scene_points=max_scene_points, stop_after=stop_after,
                  seed_voxel_m=seed_voxel_m, pairs_per_point=pairs_per_point, up=up,
                  max_closing_tilt_deg=max_closing_tilt_deg, top_down=top_down)
    unsupported = (max_scene_points is not None or stop_after is not None
                   or max_closing_tilt_deg is not None or top_down)
    finite = (np.isfinite(pts).all()
              and (collision_points is None or np.isfinite(np.asarray(collision_points)).all()))
    if unsupported or not finite or not len(pts) or n_points <= 0 or str(device) == 'cpu':
        stats['path'] = 'original_cpu'
        return original(points, rng=rng, **kwargs)
    stats['path'] = 'gpu_exact'
    initial_state = copy.deepcopy(rng.bit_generator.state)
    n_eff = min(n_points, len(pts))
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
    b_reach = max_w / 2 + 2 * ft + width_margin_m
    radius = float(np.sqrt(b_reach ** 2 + (db + ft + max(depths)) ** 2 + hh ** 2))
    gap = max(ft, 2.5 * voxel_m)
    thetas = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    tilt = np.radians(tilt_deg)
    azimuths = np.linspace(0.0, 2 * np.pi, n_tilt_azimuths, endpoint=False)
    ct, st = np.cos(tilt), np.sin(tilt)
    cf, sf = [np.cos(f) for f in azimuths], [np.sin(f) for f in azimuths]
    cos_t, sin_t = [np.cos(t) for t in thetas], [np.sin(t) for t in thetas]

    P_sel = pts[sel]
    # Same traversal (unsorted) order as the original single-point queries.
    neighbour_lists = tree.query_ball_point(P_sel, r=radius, return_sorted=False)
    counts = np.fromiter((len(ix) for ix in neighbour_lists), np.int64, n_eff)
    flat = np.fromiter(itertools.chain.from_iterable(neighbour_lists), np.int64, int(counts.sum()))
    # coll[ix] - p per seed, elementwise (bitwise the same), as contiguous slices
    local_all = coll[flat] - np.repeat(P_sel, counts, axis=0)
    local = np.split(local_all, np.cumsum(counts)[:-1])
    A_raw, kept, Bv, Hv = _all_axes(P_sel, normals, cam, ct, st, cf, sf, cos_t, sin_t)
    seed_of, slot_of = np.nonzero(kept)                     # seed-major, approach order kept
    n_kept_app = kept.sum(1)
    base = np.r_[0, np.cumsum(n_kept_app)[:-1]] * n_angles
    pose_axes = np.stack([np.repeat(A_raw[seed_of, slot_of][:, None], n_angles, 1),
                          Bv[seed_of, slot_of], Hv[seed_of, slot_of]], axis=2).reshape(-1, 3, 3)
    pose_seed = np.repeat(seed_of, n_angles)
    ok, amb = _gpu_survivors(local, pose_seed, pose_axes, depths, gripper, width_margin_m,
                             min_width, empty_thresh, gap, device, max_elems, finger_length)
    slots = [np.flatnonzero(kept[s]) for s in range(n_eff)]
    stats.update(n_seeds=n_eff, gpu_poses=int(ok.size), gpu_ambiguous_poses=int(amb.sum()),
                 cpu_poses=0)

    def axes_of(s, i_a, j):
        k = slots[s][i_a]
        return A_raw[s, k], Bv[s, k, j], Hv[s, k, j]

    per_point, n_tried = [], 0
    for s in range(n_eff):
        pairs = [(i, j) for i in range(int(n_kept_app[s])) for j in range(n_angles)]
        if pairs_per_point is not None and len(pairs) > pairs_per_point:
            pairs = [pairs[k] for k in rng.choice(len(pairs), pairs_per_point, replace=False)]
        found = []
        for i_a in sorted({i for i, _ in pairs}):
            A_all = None
            for j in [j for i, j in pairs if i == i_a]:
                pid = base[s] + i_a * n_angles + j
                for di, d in enumerate(depths):
                    n_tried += 1
                    if amb[pid, di]:
                        a, b, h = axes_of(s, i_a, j)
                        if A_all is None:
                            A_all = local[s] @ a
                        stats['cpu_poses'] += 1
                        out = _cpu_pose(local[s], A_all, a, b, h, d, gripper, width_margin_m,
                                        min_width, empty_thresh, gap, finger_length)
                        if out is not None:
                            found.append((s, i_a, j, d, out))
                    elif ok[pid, di]:
                        found.append((s, i_a, j, d, None))
        if found:
            perm = np.arange(len(found))
            rng.shuffle(perm)                       # same draws/permutation as shuffling the list
            per_point.append([found[k] for k in perm])

    n_kept = sum(len(f) for f in per_point)
    cap = n_kept if max_candidates is None else min(n_kept, max_candidates)
    chosen, k = [], 0
    while len(chosen) < cap:
        for f in per_point:
            if k < len(f):
                chosen.append(f[k])
                if len(chosen) == cap:
                    break
        k += 1
    grasps = []
    for s, i_a, j, d, out in chosen:
        a, b, h = axes_of(s, i_a, j)
        if out is None:
            # GPU survivor: recompute its outputs with the original CPU expressions on
            # the same arrays (this also re-checks the GPU's discrete verdict).
            out = _cpu_pose(local[s], local[s] @ a, a, b, h, d, gripper, width_margin_m,
                            min_width, empty_thresh, gap, finger_length)
            if out is None:
                stats['path'] = 'original_cpu_after_mismatch'
                rng.bit_generator.state = initial_state
                return original(points, rng=rng, **kwargs)
        w, c, span = out
        R_gn = np.stack([a, b, h], axis=1)
        translation = P_sel[s] + c * b
        tcp = translation + d * R_gn[:, 0]
        g = Grasp(R=R_gn[:, [1, 2, 0]], tcp=tcp, width=float(w), depth=float(d),
                  height=float(gripper.finger_height), score=0.0, obj_id=-1)
        if tcp_shift is not None:
            g.tcp = g.tcp - tcp_shift * a
        g.info["jaw_span"] = float(span)
        grasps.append(g)
    return CandidateBatch(grasps=grasps, n_surface_points_sampled=n_eff, n_angles=n_angles,
                          n_depths=len(depths), n_widths=1, n_candidates_requested=n_tried,
                          n_candidates_kept=n_kept, n_points_matched=len(per_point))


# ---------------------------------------------------------------------------
# [planner_20261112] Top-down proposals for low objects.
# ---------------------------------------------------------------------------
def top_down_depth(local_top_m, clearance_m, max_depth_m):
    """Engagement depth (anchor -> finger front, along the approach) of a top-down grasp.

    The anchor is the local top height ``local_top_m`` (above the table). The finger front
    then sits at ``local_top_m - depth`` above the table, so ``depth = local_top - clearance``
    keeps it ``clearance_m`` above the table; ``max_depth_m`` caps it on taller objects.
    Returns None when no positive depth is possible."""
    d = min(float(local_top_m) - float(clearance_m), float(max_depth_m))
    return d if d > 0 else None


def propose_top_down(points, collision_points, up, height_offset, *, gripper, finger_length, tcp_shift,
                     clearance_m, max_depth_m, n_angles=6, seed_voxel_m=0.01, voxel_m=0.004,
                     width_margin_m=0.008, min_width=0.01, empty_thresh=10, max_candidates=256,
                     stats=None):
    """Top-down candidates: approach = -up (table normal), several yaw angles per seed.

    Seeds are the object points binned in the table plane (``seed_voxel_m`` cells). For every
    (seed, yaw) the anchor is the seed's xy at the local top height: the highest collision
    point inside the closing column (|b| <= max_w/2 + ft, |h| < pad half width). The depth
    comes from ``top_down_depth`` (finger front >= clearance above the table). Width, centring,
    jaw span and the finger/back-bar/inner-count tests are the proposer's own per-pose code
    (``_cpu_pose``, pgi_parser variant), so these grasps follow the same rules as the
    antipodal ones; only the approach direction and depth differ. The TCP is shifted by
    ``-tcp_shift`` along the approach exactly as the antipodal proposer does (origin = pad
    centre). ``height(p) = p @ up + height_offset`` is the height above the table."""
    from graspnet_bench.candidates import voxel_downsample, voxel_downsample_indices
    from graspnet_bench.frames import Grasp
    stats = stats if stats is not None else {}
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    up = np.asarray(up, dtype=np.float64).reshape(3)
    up = up / np.linalg.norm(up)
    a = -up
    u0 = _perp(a[None])[0]
    v0 = _cross(a, u0)
    coll = voxel_downsample(np.asarray(collision_points, dtype=np.float64).reshape(-1, 3), voxel_m)
    coll_h = coll @ up + height_offset
    coll2 = np.stack([coll @ u0, coll @ v0], axis=1)
    tree2 = cKDTree(coll2)
    ft, hh, max_w = gripper.finger_thickness, gripper.finger_height / 2.0, gripper.max_width
    b_reach = max_w / 2 + 2 * ft + width_margin_m
    radius = float(np.hypot(b_reach, hh))
    gap = max(ft, 2.5 * voxel_m)
    plane = pts - np.outer(pts @ up, up)
    seeds = voxel_downsample_indices(plane, seed_voxel_m)
    thetas = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    per_seed, n_tried, n_no_depth = [], 0, 0
    for si in seeds:
        p = pts[si]
        p2 = np.array([p @ u0, p @ v0])
        idx = np.asarray(tree2.query_ball_point(p2, r=radius), dtype=np.int64)
        if not len(idx):
            continue
        rel2 = coll2[idx] - p2
        found = []
        for th in thetas:
            b = np.cos(th) * u0 + np.sin(th) * v0
            h = _cross(a, b)
            b2 = np.array([b @ u0, b @ v0])
            h2 = np.array([h @ u0, h @ v0])
            col = (np.abs(rel2 @ b2) <= max_w / 2 + ft) & (np.abs(rel2 @ h2) < hh)
            if not col.any():
                continue
            top = float(coll_h[idx][col].max())
            n_tried += 1
            d = top_down_depth(top, clearance_m, max_depth_m)
            if d is None:
                n_no_depth += 1
                continue
            anchor = p + (top - (p @ up + height_offset)) * up      # seed xy at the local top
            # _cpu_pose only uses points with |Q @ h| < hh; pass that band (with slack) only.
            Q = coll[idx[np.abs(rel2 @ h2) < hh + 1e-6]] - anchor
            out = _cpu_pose(Q, Q @ a, a, b, h, d, gripper, width_margin_m, min_width, empty_thresh, gap,
                            finger_length, run=_run_around_zero_np)
            if out is None:
                continue
            w, c, span = out
            R_gn = np.stack([a, b, h], axis=1)
            tcp = anchor + c * b + d * a - tcp_shift * a
            g = Grasp(R=R_gn[:, [1, 2, 0]], tcp=tcp, width=float(w), depth=float(d),
                      height=float(gripper.finger_height), score=0.0, obj_id=-1)
            g.info["jaw_span"] = float(span)
            g.info["source"] = "top_down"
            g.info["local_top_m"] = top
            g.info["finger_front_height_m"] = float(top - d)
            found.append(g)
        if found:
            per_seed.append(found)
    # Round-robin over seeds (one yaw per seed per pass), as the antipodal proposer caps.
    grasps, k = [], 0
    n_kept = sum(len(f) for f in per_seed)
    cap = n_kept if max_candidates is None else min(n_kept, max_candidates)
    while len(grasps) < cap:
        for f in per_seed:
            if k < len(f):
                grasps.append(f[k])
                if len(grasps) == cap:
                    break
        k += 1
    stats.update(n_seeds=int(len(seeds)), n_poses=n_tried, n_no_depth=n_no_depth, n_kept=n_kept,
                 n_returned=len(grasps))
    return grasps

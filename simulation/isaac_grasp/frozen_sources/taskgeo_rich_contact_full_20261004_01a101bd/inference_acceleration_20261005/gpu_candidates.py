# -*- coding: utf-8 -*-
"""FP64 single-view proposal port; NumPy RNG and frozen CPU conventions retained.

Configure backend/repo on sys.path as for the original planner. Torch is loaded
only on invocation. CUDA allocator policy is the caller's responsibility.
"""
import copy

import numpy as np
from scipy.spatial import cKDTree


# Per-process diagnostics for the latest invocation. Updated in place so a
# caller holding this dictionary still sees the current call; not thread-local.
last_stats = {}


def _finish(batch):
    last_stats["original_candidate_counts"] = {
        name: int(getattr(batch, name)) for name in (
            "n_surface_points_sampled", "n_angles", "n_depths", "n_widths",
            "n_candidates_requested", "n_candidates_kept", "n_points_matched")}
    last_stats["n_candidates_returned"] = len(batch.grasps)
    cpu_positions = last_stats.pop("_normal_cpu_seed_positions", [])
    if last_stats["execution_path"] == "gpu_geometry":
        last_stats["normal_rows_final_cpu"] = len(set(cpu_positions))
        last_stats["normal_rows_final_gpu"] = batch.n_surface_points_sampled - len(set(cpu_positions))
    else:
        last_stats["normal_rows_final_cpu"] = batch.n_surface_points_sampled
        last_stats["normal_rows_final_gpu"] = 0
        if last_stats["execution_path"] == "original_cpu":
            # The original function does not expose how many seeds it visited
            # before stop_after; report unavailable instead of a misleading 0.
            last_stats["seeds_visited"] = None
            last_stats["cpu_geometry_seeds_visited"] = None
            last_stats["cpu_geometry_seed_flags"] = None
            last_stats["selected_poses_cpu_geometry"] = batch.n_candidates_requested
            last_stats["selected_pairs_cpu_geometry"] = (
                batch.n_candidates_requested // batch.n_depths if batch.n_depths else 0)
            last_stats["cpu_geometry_survivors"] = batch.n_candidates_kept
    requested = batch.n_candidates_requested
    last_stats["selected_gpu_pose_fraction"] = (
        last_stats["selected_poses_gpu_geometry"] / requested if requested else 0.0)
    last_stats["completed"] = True
    return batch


def _torch():
    import torch
    return torch


def _normals_gpu(pts, sel, k, viewpoint, device, chunk_size):
    from graspnet_bench.candidates import estimate_normals
    torch = _torch()
    tree = cKDTree(pts)
    k = min(k, len(pts))
    cam = np.zeros(3) if viewpoint is None else np.asarray(viewpoint, dtype=np.float64)
    result = []
    for start in range(0, len(sel), chunk_size):
        rows = sel[start:start + chunk_size]
        _, idx = tree.query(pts[rows], k=k)
        if k == 1:
            idx = idx.reshape(-1, 1)
        x = torch.as_tensor(tree.data[idx], dtype=torch.float64, device=device)
        centered = x - x.mean(dim=1, keepdim=True)
        values, vectors = torch.linalg.eigh(centered.transpose(1, 2) @ centered)
        normal = vectors[:, :, 0]
        to_view = torch.as_tensor(cam - pts[rows], dtype=torch.float64, device=device)
        orient = (normal * to_view).sum(dim=1)
        normal = torch.where((orient < 0)[:, None], -normal, normal)
        length = torch.linalg.vector_norm(normal, dim=1)
        normal = normal / torch.where(length <= 1e-12, torch.ones_like(length), length)[:, None]
        # Near an eigenspace tie/sign boundary use the unchanged NumPy eigh.
        scale = values.abs().amax(dim=1).clamp_min(1e-30)
        bad = ((values[:, 1] - values[:, 0] <= 1e-10 * scale)
               | (orient.abs() <= 1e-10) | (length <= 1e-12)
               | ~torch.isfinite(normal).all(dim=1))
        normal_np = normal.cpu().numpy()
        bad_np = bad.cpu().numpy()
        last_stats["normal_rows_gpu_computed"] += len(rows)
        last_stats["normal_gpu_chunks"] += 1
        last_stats["normal_pca_boundary_cpu_rows"] += int(bad_np.sum())
        last_stats["_normal_cpu_seed_positions"].extend((start + np.flatnonzero(bad_np)).tolist())
        if bad_np.any():
            normal_np[bad_np] = estimate_normals(pts, k=k, viewpoint=viewpoint,
                                                query_idx=rows[bad_np])
        result.append(normal_np)
    return np.concatenate(result)


def _seed_geometry(p, n, cam, tilt, azimuths, thetas, up_v, max_up, top_down):
    from graspnet_bench.candidates import _orthonormal_basis_perp
    view = p - cam
    view /= max(np.linalg.norm(view), 1e-12)
    a0 = -n
    u0 = _orthonormal_basis_perp(a0)
    v0 = np.cross(a0, u0)
    approaches = [a0] + [np.cos(tilt) * a0 + np.sin(tilt) *
                          (np.cos(f) * u0 + np.sin(f) * v0) for f in azimuths]
    if top_down and up_v is not None:
        approaches.append(-up_v)
    uncertain = abs(abs(a0[2]) - 0.95) <= 1e-10
    uncertain |= any(abs(a @ view) <= 1e-10 for a in approaches)
    approaches = [a for a in approaches if a @ view > 0.0]
    uncertain |= any(abs(abs(a[2]) - 0.95) <= 1e-10 for a in approaches)
    bases = [(_orthonormal_basis_perp(a), None) for a in approaches]
    bases = [(u, np.cross(a, u)) for a, (u, _) in zip(approaches, bases)]
    pairs, axes = [], {}
    for i, (a, (u, v)) in enumerate(zip(approaches, bases)):
        for j, theta in enumerate(thetas):
            b = np.cos(theta) * u + np.sin(theta) * v
            if max_up is not None:
                dot = abs(b @ up_v)
                uncertain |= abs(dot - (max_up + 1e-9)) <= 1e-10
                if dot > max_up + 1e-9:
                    continue
            pairs.append((i, j))
            axes[i, j] = (a, b, np.cross(a, b))
    return pairs, axes, bool(uncertain)


def _cpu_found(p, Q, axes, pairs, depths, gripper, margin, min_width, empty, gap):
    """Frozen original geometry for one seed; caller retains the original RNG."""
    from graspnet_bench.candidates import _run_around_zero
    from graspnet_bench.frames import graspnet_params_to_grasp
    ft, db, hh = gripper.finger_thickness, gripper.depth_base, gripper.finger_height / 2
    max_w = gripper.max_width
    found = []
    for i_a in sorted({i for i, _ in pairs}):
        # Original projects A once per approach, then loops chosen j in RNG order.
        a = axes[next(pair for pair in pairs if pair[0] == i_a)][0]
        A_all = Q @ a
        for pair in [pair for pair in pairs if pair[0] == i_a]:
            a, b, h = axes[pair]
            H = Q @ h
            s = np.abs(H) < hh
            A, B = A_all[s], Q[s] @ b
            for d in depths:
                in_z = (A > -db) & (A < d)
                Bs = np.sort(B[in_z & (np.abs(B) < max_w / 2 + ft)])
                if len(Bs) < empty:
                    continue
                run = _run_around_zero(Bs, gap)
                if run is None:
                    continue
                w = run[1] - run[0] + 2 * margin
                if w > max_w:
                    continue
                w = max(w, min_width)
                c = .5 * (run[0] + run[1])
                B2, half = B - c, w / 2
                near_z = (A > -db - 1e-6) & (A < d + 1e-6)
                fingers = near_z & (np.abs(B2) > half - 1e-6) & (np.abs(B2) < half + ft + 1e-6)
                back = ((A > -(db + ft) - 1e-6) & (A < -db + 1e-6)
                        & (np.abs(B2) < half + ft + 1e-6))
                if fingers.any() or back.any():
                    continue
                if int((in_z & (np.abs(B2) < half)).sum()) < empty:
                    continue
                g = graspnet_params_to_grasp(np.stack([a, b, h], axis=1), p + c * b,
                                            w, d, height=gripper.finger_height)
                g.info["jaw_span"] = float(run[1] - run[0])
                found.append(g)
    return found


def _geometry_gpu(local_points, geometries, depths, gripper, margin, min_width,
                  empty, gap, device, chunk_size):
    """Compute all pairs without drawing RNG, bounded by pose and point chunks."""
    torch = _torch()
    ft, db, hh = gripper.finger_thickness, gripper.depth_base, gripper.finger_height / 2
    max_w = gripper.max_width
    # Padding each seed once avoids copying its cloud 60 times to the GPU.
    max_n = max(1, max(len(q) for q in local_points))
    buf = np.zeros((len(local_points), max_n, 3), dtype=np.float64)
    lengths = np.asarray([len(q) for q in local_points], dtype=np.int64)
    for i, q in enumerate(local_points):
        buf[i, :len(q)] = q
    q_all = torch.as_tensor(buf, dtype=torch.float64, device=device)
    lengths_t = torch.as_tensor(lengths, device=device)
    index = torch.arange(max_n, device=device)[None, :]
    descriptors = [(s, pair, float(d), axes[pair])
                   for s, (pairs, axes, _) in enumerate(geometries)
                   for pair in pairs for d in depths]
    results = [{} for _ in local_points]
    fallback = np.zeros(len(local_points), dtype=bool)
    # Bound intermediates even if a dense local radius contains many points.
    chunk_size = max(1, min(chunk_size, 1048576 // max_n))
    last_stats.update(gpu_pairs_precomputed=sum(len(g[0]) for g in geometries),
                      gpu_poses_precomputed=len(descriptors),
                      pose_chunk_size_effective=chunk_size,
                      max_local_points=max_n,
                      local_points_total=int(lengths.sum()),
                      local_points_padding_bytes=int(buf.nbytes))
    for start in range(0, len(descriptors), chunk_size):
        desc = descriptors[start:start + chunk_size]
        seeds = torch.tensor([r[0] for r in desc], device=device)
        q = q_all[seeds]
        valid = index < lengths_t[seeds, None]
        axes = torch.as_tensor(np.asarray([r[3] for r in desc]), dtype=torch.float64, device=device)
        # FP64 elementwise three-term dot; CUDA FP32/TF32 never enters this path.
        A = (q * axes[:, None, 0]).sum(dim=2)
        B = (q * axes[:, None, 1]).sum(dim=2)
        H = (q * axes[:, None, 2]).sum(dim=2)
        d = torch.tensor([r[2] for r in desc], dtype=torch.float64, device=device)[:, None]
        height = valid & (H.abs() < hh)
        in_z = height & (A > -db) & (A < d)
        material = in_z & (B.abs() < max_w / 2 + ft)
        count = material.sum(dim=1)
        Bs = torch.sort(torch.where(material, B, torch.full_like(B, float("inf"))), dim=1).values
        i0 = Bs.abs().argmin(dim=1)
        row = torch.arange(len(desc), device=device)
        # Infinity padding is excluded from gaps/run indices explicitly.
        steps = (Bs[:, 1:] - Bs[:, :-1] >= gap) & (index[:, :-1] < count[:, None] - 1)
        pos = index[:, :-1].expand(len(desc), -1)
        lo = torch.where(steps & (pos < i0[:, None]), pos + 1, torch.zeros_like(pos)).amax(dim=1) if max_n > 1 else torch.zeros_like(i0)
        hi = torch.where(steps & (pos >= i0[:, None]), pos, (count - 1).clamp_min(0)[:, None]).amin(dim=1) if max_n > 1 else torch.zeros_like(i0)
        left, right = Bs[row, lo], Bs[row, hi]
        span = right - left
        raw_w = span + 2 * margin
        w = raw_w.clamp_min(min_width)
        c = .5 * (left + right)
        B2, half = B - c[:, None], w[:, None] / 2
        near_z = height & (A > -db - 1e-6) & (A < d + 1e-6)
        fingers = near_z & (B2.abs() > half - 1e-6) & (B2.abs() < half + ft + 1e-6)
        back = height & (A > -(db + ft) - 1e-6) & (A < -db + 1e-6) & (B2.abs() < half + ft + 1e-6)
        occupied = (in_z & (B2.abs() < half)).sum(dim=1)
        eligible = ((count >= empty) & (Bs[row, i0].abs() <= gap) & (raw_w <= max_w)
                    & ~fingers.any(dim=1) & ~back.any(dim=1) & (occupied >= empty)
                    & torch.isfinite(w) & torch.isfinite(c) & torch.isfinite(span))
        # Conservative fallback guards are computational routing, not relaxed gates.
        def near(x, boundary):
            return (x - boundary).abs() <= 1e-10
        boundary = (valid & near(H.abs(), hh)).any(dim=1)
        boundary |= (height & (near(A, -db) | near(A, d) | near(A, -db - 1e-6)
                              | near(A, d + 1e-6) | near(A, -(db + ft) - 1e-6)
                              | near(A, -db + 1e-6))).any(dim=1)
        boundary |= (in_z & near(B.abs(), max_w / 2 + ft)).any(dim=1)
        boundary |= ((index[:, :-1] < count[:, None] - 1)
                     & near(Bs[:, 1:] - Bs[:, :-1], gap)).any(dim=1)
        boundary |= (count > 0) & near(Bs[row, i0].abs(), gap)
        # Equidistant argmin may choose a different run under FP64 roundoff.
        nearest = material & near(B.abs(), Bs[row, i0].abs()[:, None])
        nearest_lo = torch.where(nearest, B, torch.full_like(B, float("inf"))).amin(dim=1)
        nearest_hi = torch.where(nearest, B, torch.full_like(B, -float("inf"))).amax(dim=1)
        # Repeated identical coordinates cannot change the chosen run. Only
        # opposing/different nearest coordinates make argmin ordering relevant.
        boundary |= (nearest_hi - nearest_lo) > 1e-10
        fitted = (count >= empty) & (Bs[row, i0].abs() <= gap)
        boundary |= fitted & (near(raw_w, max_w) | near(raw_w, min_width))
        boundary |= fitted & (height & (near(B2.abs(), half - 1e-6)
                                        | near(B2.abs(), half + ft + 1e-6)
                                        | near(B2.abs(), half))).any(dim=1)
        boundary |= fitted & (~torch.isfinite(w) | ~torch.isfinite(c) | ~torch.isfinite(span))
        numeric = torch.stack([w, c, span], dim=1).cpu().numpy()
        ok_np, boundary_np = eligible.cpu().numpy(), boundary.cpu().numpy()
        for r, values, ok, ambiguous in zip(desc, numeric, ok_np, boundary_np):
            s, pair, depth, _ = r
            fallback[s] |= ambiguous
            if ok:
                # Depth index (rather than value) preserves duplicated-depth entries.
                results[s].setdefault(pair, []).append((depth, *values))
        last_stats["gpu_pose_chunks"] += 1
        last_stats["gpu_boundary_pose_count"] += int(boundary_np.sum())
        last_stats["gpu_precomputed_survivor_count"] += int(ok_np.sum())
    last_stats["geometry_boundary_cpu_seed_flags"] = int(fallback.sum())
    return results, fallback


def propose_candidates_single_view(
    points, collision_points=None, n_points=300, n_angles=6,
    depths=(0.01, 0.02, 0.03, 0.04), gripper=None, tilt_deg=30.0,
    n_tilt_azimuths=4, normal_k=30, voxel_m=0.004, width_margin_m=0.008,
    min_width=0.01, empty_thresh=10, max_candidates=256, rng=None,
    viewpoint=None, max_scene_points=None, stop_after=None, seed_voxel_m=0.01,
    pairs_per_point=8, up=None, max_closing_tilt_deg=None, top_down=False,
    *, device="cuda", pose_chunk_size=64, normal_chunk_size=512,
):
    """Original CandidateBatch interface, with optional GPU/chunk controls.

    CPU KD-tree queries, voxel indices, frame axes and every NumPy RNG call are
    retained. CUDA absent or nonfinite/unsupported input uses the original CPU
    function. CUDA failures propagate; allocator OOM never silently drops poses.
    """
    from graspnet_bench.candidates import (CandidateBatch, estimate_normals,
                                          propose_candidates_single_view as original,
                                          voxel_downsample, voxel_downsample_indices)
    from graspnet_bench.frames import graspnet_params_to_grasp
    from graspnet_bench.gripper import GripperParams
    last_stats.clear()
    last_stats.update(
        completed=False, execution_path="pending", device=str(device),
        pose_chunk_size_requested=int(pose_chunk_size),
        normal_chunk_size_requested=int(normal_chunk_size),
        normal_rows_gpu_computed=0, normal_gpu_chunks=0,
        normal_pca_boundary_cpu_rows=0, control_boundary_cpu_normal_rows=0,
        geometry_boundary_cpu_normal_rows=0, _normal_cpu_seed_positions=[],
        gpu_pairs_precomputed=0, gpu_poses_precomputed=0, gpu_pose_chunks=0,
        gpu_boundary_pose_count=0, gpu_precomputed_survivor_count=0,
        geometry_boundary_cpu_seed_flags=0, control_boundary_cpu_seed_flags=0,
        cpu_geometry_seed_flags=0, seeds_visited=0,
        cpu_geometry_seeds_visited=0, gpu_geometry_seeds_visited=0,
        selected_pairs_cpu_geometry=0, selected_pairs_gpu_geometry=0,
        selected_poses_cpu_geometry=0, selected_poses_gpu_geometry=0,
        cpu_geometry_survivors=0, gpu_geometry_survivors=0)
    options = dict(collision_points=collision_points, n_points=n_points, n_angles=n_angles,
                   depths=depths, gripper=gripper, tilt_deg=tilt_deg,
                   n_tilt_azimuths=n_tilt_azimuths, normal_k=normal_k, voxel_m=voxel_m,
                   width_margin_m=width_margin_m, min_width=min_width,
                   empty_thresh=empty_thresh, max_candidates=max_candidates,
                   viewpoint=viewpoint, max_scene_points=max_scene_points,
                   stop_after=stop_after, seed_voxel_m=seed_voxel_m,
                   pairs_per_point=pairs_per_point, up=up,
                   max_closing_tilt_deg=max_closing_tilt_deg, top_down=top_down)
    rng = rng or np.random.default_rng()
    initial_state = copy.deepcopy(rng.bit_generator.state)

    def cpu_all(reason):
        last_stats.update(execution_path="original_cpu", cpu_fallback_reason=reason)
        rng.bit_generator.state = copy.deepcopy(initial_state)
        return _finish(original(points, rng=rng, **options))

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(pts) or n_points <= 0:
        return cpu_all("empty_or_nonpositive_n_points")
    if pose_chunk_size <= 0 or normal_chunk_size <= 0:
        raise ValueError("chunk sizes must be positive")
    finite_arrays = [pts]
    finite_arrays += [np.asarray(x) for x in (collision_points, viewpoint, up) if x is not None]
    scalar_values = [*depths, tilt_deg, voxel_m, width_margin_m, min_width, seed_voxel_m]
    if max_closing_tilt_deg is not None:
        scalar_values.append(max_closing_tilt_deg)
    if (not all(np.isfinite(x).all() for x in finite_arrays)
            or not np.isfinite(scalar_values).all() or len(depths) == 0
            or normal_k <= 0 or n_angles <= 0 or empty_thresh <= 0
            or (up is not None and np.linalg.norm(up) <= 1e-12)):
        return cpu_all("nonfinite_or_unsupported_input")
    try:
        torch = _torch()
    except (ImportError, OSError):
        return cpu_all("torch_import_unavailable")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return cpu_all("cuda_unavailable")
    gripper = gripper or GripperParams()
    if not np.isfinite([gripper.finger_thickness, gripper.depth_base,
                        gripper.finger_height, gripper.max_width]).all():
        return cpu_all("nonfinite_gripper")
    if max_scene_points is not None and len(pts) > max_scene_points:
        pts = pts[rng.choice(len(pts), size=max_scene_points, replace=False)]
    n_eff = min(n_points, len(pts))
    if n_eff == 0:
        last_stats["execution_path"] = "empty_after_scene_subsample"
        return _finish(CandidateBatch([], 0, n_angles, len(depths), 1, 0, 0, 0))
    coll = voxel_downsample(pts if collision_points is None else collision_points, voxel_m)
    tree = cKDTree(coll)
    seeds = voxel_downsample_indices(pts, seed_voxel_m)
    sel = rng.choice(seeds, size=min(n_eff, len(seeds)), replace=False)
    n_eff = len(sel)
    last_stats["execution_path"] = "gpu_geometry"
    with torch.no_grad():
        normals = _normals_gpu(pts, sel, normal_k, viewpoint, device, normal_chunk_size)
    cam = np.zeros(3) if viewpoint is None else np.asarray(viewpoint, dtype=np.float64)
    ft, db, hh = gripper.finger_thickness, gripper.depth_base, gripper.finger_height / 2
    max_w = gripper.max_width
    depths = [float(d) for d in depths]
    radius = float(np.sqrt((max_w / 2 + 2 * ft + width_margin_m) ** 2
                           + (db + ft + max(depths)) ** 2 + hh ** 2))
    gap = max(ft, 2.5 * voxel_m)
    thetas = np.linspace(0., np.pi, n_angles, endpoint=False)
    tilt = np.radians(tilt_deg)
    azimuths = np.linspace(0., 2 * np.pi, n_tilt_azimuths, endpoint=False)
    up_v = None if up is None else np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    max_up = None if up_v is None or max_closing_tilt_deg is None else np.sin(np.radians(max_closing_tilt_deg))
    geometries, local_points = [], []
    for s, (p, normal) in enumerate(zip(pts[sel], normals)):
        geometry = _seed_geometry(p, normal, cam, tilt, azimuths, thetas, up_v, max_up, top_down)
        if geometry[2]:
            last_stats["control_boundary_cpu_normal_rows"] += 1
            last_stats["_normal_cpu_seed_positions"].append(s)
            normals[s] = estimate_normals(pts, k=normal_k, viewpoint=viewpoint, query_idx=sel[s:s + 1])[0]
            geometry = _seed_geometry(p, normals[s], cam, tilt, azimuths, thetas, up_v, max_up, top_down)
        geometries.append(geometry)
        local_points.append(coll[tree.query_ball_point(p, r=radius)] - p)
    with torch.no_grad():
        results, fallback = _geometry_gpu(local_points, geometries, depths, gripper,
                                          width_margin_m, min_width, empty_thresh,
                                          gap, device, pose_chunk_size)
    control_boundary = np.asarray([g[2] for g in geometries])
    last_stats["control_boundary_cpu_seed_flags"] = int(control_boundary.sum())
    fallback |= control_boundary
    last_stats["cpu_geometry_seed_flags"] = int(fallback.sum())
    # Rebuild the original CPU normal/axes before any per-seed RNG draws if a
    # GPU boundary could have changed the survivors or pair eligibility.
    if fallback.any():
        last_stats["geometry_boundary_cpu_normal_rows"] += int(fallback.sum())
        last_stats["_normal_cpu_seed_positions"].extend(np.flatnonzero(fallback).tolist())
        normals[fallback] = estimate_normals(pts, k=normal_k, viewpoint=viewpoint,
                                             query_idx=sel[fallback])
        for s in np.flatnonzero(fallback):
            geometries[s] = _seed_geometry(pts[sel[s]], normals[s], cam, tilt, azimuths,
                                            thetas, up_v, max_up, top_down)
    per_point, n_tried, n_found = [], 0, 0
    for s, p in enumerate(pts[sel]):
        if stop_after is not None and n_found >= stop_after:
            break
        last_stats["seeds_visited"] += 1
        pairs, axes, _ = geometries[s]
        if pairs_per_point is not None and len(pairs) > pairs_per_point:
            pairs = [pairs[k] for k in rng.choice(len(pairs), pairs_per_point, replace=False)]
        n_tried += len(pairs) * len(depths)
        if fallback[s]:
            last_stats["cpu_geometry_seeds_visited"] += 1
            last_stats["selected_pairs_cpu_geometry"] += len(pairs)
            last_stats["selected_poses_cpu_geometry"] += len(pairs) * len(depths)
            found = _cpu_found(p, local_points[s], axes, pairs, depths, gripper,
                               width_margin_m, min_width, empty_thresh, gap)
        else:
            last_stats["gpu_geometry_seeds_visited"] += 1
            last_stats["selected_pairs_gpu_geometry"] += len(pairs)
            last_stats["selected_poses_gpu_geometry"] += len(pairs) * len(depths)
            found = []
            for i_a in sorted({i for i, _ in pairs}):
                for pair in [pair for pair in pairs if pair[0] == i_a]:
                    a, b, h = axes[pair]
                    for depth, width, center, span in results[s].get(pair, []):
                        g = graspnet_params_to_grasp(np.stack([a, b, h], axis=1),
                                                     p + center * b, width, depth,
                                                     height=gripper.finger_height)
                        g.info["jaw_span"] = float(span)
                        found.append(g)
        last_stats["cpu_geometry_survivors" if fallback[s] else "gpu_geometry_survivors"] += len(found)
        if found:
            rng.shuffle(found)
            per_point.append(found)
            n_found += len(found)
    n_kept = sum(len(f) for f in per_point)
    cap = n_kept if max_candidates is None else min(n_kept, max_candidates)
    grasps, k = [], 0
    while len(grasps) < cap:
        for found in per_point:
            if k < len(found):
                grasps.append(found[k])
                if len(grasps) == cap:
                    break
        k += 1
    return _finish(CandidateBatch(grasps, n_eff, n_angles, len(depths), 1, n_tried,
                                  n_kept, len(per_point)))

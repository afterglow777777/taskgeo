# -*- coding: utf-8 -*-
"""Batched window transforms; retain KDTree ordering and all physical gates."""
import numpy as np
import torch
from scipy.spatial import cKDTree


@torch.no_grad()
def window_batch(full, tree, grasps, cfg, spec, device='cuda'):
    import grasp_metrics as gm
    from graspnet_bench.taskgeo_scorer import generator_frame_sign, train_window
    sign = generator_frame_sign(cfg)
    points, ids, jaws, lows, highs = [], [], [], [], []
    for i, g in enumerate(grasps):
        jaw = float(np.clip(float(g.info.get('jaw_span', g.width)), spec.min_open_m, spec.max_open_m))
        box = gm.protection_for_grasp({'R': np.eye(3), 'tcp': np.zeros(3), 'jaw_width_m': jaw}, spec).window_box(1.6)
        lo, hi = np.asarray(box.lo), np.asarray(box.hi)
        radius = float(np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi)))) + 1e-3
        # Preserve the original unsorted KDTree traversal order, which controls
        # the subsequently frozen RNG's mapping to observations.
        P = full[tree.query_ball_point(g.tcp, radius)]
        points.append(P)
        ids.append(np.full(len(P), i, dtype=np.int64))
        jaws.append(jaw)
        lows.append(lo)
        highs.append(hi)
    if not len(grasps) or not sum(map(len, points)):
        return [(np.empty((0, 3)), jaw) for jaw in jaws]
    owner = torch.as_tensor(np.concatenate(ids), device=device)
    X = torch.as_tensor(np.concatenate(points), dtype=torch.float64, device=device)
    tcp = torch.as_tensor(np.stack([g.tcp for g in grasps]), dtype=torch.float64, device=device)
    rot = torch.as_tensor(np.stack([g.R for g in grasps]), dtype=torch.float64, device=device)
    L = torch.bmm((X - tcp[owner])[:, None], rot[owner])[:, 0]
    L *= torch.as_tensor(sign, device=device)
    lo = torch.as_tensor(np.asarray(lows), device=device)[owner]
    hi = torch.as_tensor(np.asarray(highs), device=device)[owner]
    use = ((L >= lo) & (L <= hi)).all(-1)
    near = ((L-lo).abs() <= 128*np.finfo(float).eps) | ((L-hi).abs() <= 128*np.finfo(float).eps)
    L, use, near = L.cpu().numpy(), use.cpu().numpy(), near.any(-1).cpu().numpy()
    start, result = 0, []
    for i, P in enumerate(points):
        end = start + len(P)
        if near[start:end].any():
            result.append(train_window(full, tree, grasps[i], cfg, spec))
        else:
            result.append((L[start:end][use[start:end]], jaws[i]))
        start = end
    return result


@torch.no_grad()
def completion_points_gpu(prediction, raw_points, keep_prob, sign, device='cuda', max_pairs=1000000):
    from prob_patch import completion_points, VIRTUAL_NEAR_M, VIRTUAL_MASS_CAP
    src = np.asarray(prediction.get('source', []), dtype=float).reshape(-1)
    pts = np.asarray(prediction.get('points', np.zeros((0, 3))), dtype=float).reshape(-1, 3) * sign
    conf = np.asarray(prediction.get('conf', np.ones(len(pts))), dtype=float).reshape(-1)
    if len(src) != len(pts) or len(conf) != len(pts) or not len(raw_points):
        return np.zeros((0, 3)), np.zeros(0), 0.
    V, c = pts[src >= .5], np.clip(conf[src >= .5], 0., 1.)
    if not len(V):
        return np.zeros((0, 3)), np.zeros(0), 0.
    P = torch.as_tensor(raw_points, dtype=torch.float64, device=device)
    X = torch.as_tensor(V, dtype=torch.float64, device=device)
    near, ambiguous = [], False
    for start in range(0, len(X), max(1, max_pairs // len(P))):
        Q = X[start:start+max(1, max_pairs // len(P))]
        distance = torch.cdist(Q[None], P[None], compute_mode='donot_use_mm_for_euclid_dist')[0].amin(-1)
        near.append(distance <= VIRTUAL_NEAR_M)
        ambiguous |= bool(((distance - VIRTUAL_NEAR_M).abs() <= 128*np.finfo(float).eps).any())
    if ambiguous:
        return completion_points(prediction, raw_points, keep_prob, sign)
    mask = torch.cat(near).cpu().numpy()
    V, c = V[mask], c[mask]
    if not len(V) or c.sum() <= 0:
        return np.zeros((0, 3)), np.zeros(0), 0.
    mass = min(1., VIRTUAL_MASS_CAP * float(np.clip(keep_prob, 0, 1).sum()) / float(c.sum()))
    return V, c, mass


@torch.no_grad()
def occlusion_batch(grasps, full, device='cuda'):
    from graspnet_bench.visibility import (build_visibility_index, finger_sample_points_local,
        DEFAULT_ANGLE_THRESH_RAD, DEFAULT_MARGIN_M)
    tree, ranges = build_visibility_index(full)
    if tree.n == 0:
        return [0.] * len(grasps)
    points, owner = [], []
    for i, g in enumerate(grasps):
        X = finger_sample_points_local(g.width, g.depth)
        points.append(X @ g.R.T + g.tcp)
        owner.append(np.full(len(X), i, np.int64))
    X = np.concatenate(points)
    q_range = np.linalg.norm(X, axis=1)
    valid = q_range > 1e-9
    q_dir = np.zeros_like(X)
    q_dir[valid] = X[valid] / q_range[valid, None]
    neighbours = tree.query_ball_point(q_dir, 2*np.sin(DEFAULT_ANGLE_THRESH_RAD/2))
    lengths = np.asarray([len(x) for x in neighbours])
    if not lengths.sum():
        return [0.] * len(grasps)
    ids = torch.as_tensor(np.repeat(np.arange(len(X)), lengths), device=device)
    nbr = torch.as_tensor(np.concatenate([np.asarray(x, np.int64) for x in neighbours if len(x)]), device=device)
    rr = torch.as_tensor(ranges, dtype=torch.float64, device=device)
    nearest = torch.full((len(X),), float('inf'), dtype=torch.float64, device=device)
    nearest.scatter_reduce_(0, ids, rr[nbr], reduce='amin', include_self=True)
    occluded = (nearest < torch.as_tensor(q_range - DEFAULT_MARGIN_M, device=device))
    occluded &= torch.as_tensor(valid, device=device)
    ids = torch.as_tensor(np.concatenate(owner), device=device)
    counts = torch.zeros(len(grasps), dtype=torch.float64, device=device)
    counts.index_add_(0, ids, occluded.double())
    return (counts / torch.tensor([len(p) for p in points], device=device)).cpu().tolist()

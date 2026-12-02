# -*- coding: utf-8 -*-
"""raw_scene_evidence.score_scene_batch with the capture radius computed by the
frozen CPU ``graspnet_criterion.point_spacing`` (bitwise the frozen original's
value) in a thread pool, instead of the Oct-5 per-row GPU k-NN loop.  The FP64
GPU collision/empty masks, their boundary guard and CPU re-evaluation are the
Oct-5 code unchanged (copied; the frozen file is not modified)."""
import numpy as np

from . import _frozen

_frozen.setup()

_POOL = {}


def _pool(n):
    if n not in _POOL:
        from concurrent.futures import ThreadPoolExecutor
        _POOL[n] = ThreadPoolExecutor(max_workers=n)
    return _POOL[n]


def score_scene_batch(args_list, device='cuda', threads=8, max_pair_elems=2_000_000):
    import graspnet_criterion as gc
    from graspnet_bench.direct_scorer import _R_LOCAL_GN
    from raw_scene_evidence import drop_in_score_one_task
    args_list = list(args_list)
    if str(device) == 'cpu':
        return [drop_in_score_one_task(a) for a in args_list]
    results = [None] * len(args_list)
    prepared = []
    for index, args in enumerate(args_list):
        pred, sweep, width, view, spec, crit, virtual, criterion, depth = args
        if criterion != 'official':
            results[index] = drop_in_score_one_task(args)
            continue
        scene = np.asarray(sweep, dtype=np.float64).reshape(-1, 3)
        if virtual:
            scene = np.r_[np.asarray(pred, dtype=np.float64).reshape(-1, 3), scene]
        P = np.unique(np.asarray(pred, dtype=np.float64).reshape(-1, 3), axis=0)
        if len(P) < 12 or not np.all(np.isfinite(P)):
            results[index] = drop_in_score_one_task(args)
            continue
        width = min(max(float(width), 0.0), gc.MAX_WIDTH)
        depth = float(depth)
        S = np.unique(np.asarray(scene, dtype=np.float64).reshape(-1, 3), axis=0)
        if not np.all(np.isfinite(S)) or not np.isfinite(width) or not np.isfinite(depth):
            results[index] = drop_in_score_one_task(args)
            continue
        v = None if view is None else np.asarray(view, dtype=np.float64).reshape(3)
        seen = [True, True] if v is None or np.linalg.norm(v) < 1e-12 else [bool(-v[0] > 0), bool(v[0] > 0)]
        prepared.append((index, P, S, width, depth, seen))
    if not prepared:
        return results
    import torch
    spacing = (lambda P: float(gc.DEFAULT_CAPTURE_FACTOR * gc.point_spacing(P)))
    if threads > 1:
        captures = list(_pool(threads).map(spacing, [row[1] for row in prepared]))
    else:
        captures = [spacing(row[1]) for row in prepared]
    with torch.no_grad():
        widths = torch.as_tensor([row[3] for row in prepared], dtype=torch.float64, device=device)
        depths = torch.as_tensor([row[4] for row in prepared], dtype=torch.float64, device=device)
        R = torch.as_tensor(_R_LOCAL_GN, dtype=torch.float64, device=device)
        translations = torch.zeros((len(prepared), 3), dtype=torch.float64, device=device)
        translations[:, 2] = -depths
        offset = translations @ R
        collision_n = torch.zeros(len(prepared), dtype=torch.int64, device=device)
        inner_n = torch.zeros_like(collision_n)
        boundary_n = torch.zeros_like(collision_n)
        scenes = np.concatenate([row[2] for row in prepared])
        owners = np.repeat(np.arange(len(prepared), dtype=np.int64), [len(row[2]) for row in prepared])
        h, db, fw = gc.FINGER_HEIGHT, gc.DEPTH_BASE, gc.FINGER_WIDTH
        for start in range(0, len(scenes), max_pair_elems):
            P = torch.as_tensor(scenes[start:start + max_pair_elems], dtype=torch.float64, device=device)
            ids = torch.as_tensor(owners[start:start + max_pair_elems], dtype=torch.int64, device=device)
            target = P @ R - offset[ids]
            tx, ty, tz = target[:, 0], target[:, 1], target[:, 2]
            w, d = widths[ids], depths[ids]
            mask1 = (tz > -h / 2) & (tz < h / 2)
            mask2 = (tx > -db) & (tx < d)
            mask3 = ty > -(w / 2 + fw)
            mask4 = ty < -w / 2
            mask5 = ty < (w / 2 + fw)
            mask6 = ty > w / 2
            mask7 = (tx > -(db + fw)) & (tx < -db)
            collision = (mask1 & mask2 & mask3 & mask4) | (mask1 & mask2 & mask5 & mask6) | (mask1 & mask3 & mask5 & mask7)
            inner = mask1 & mask2 & (~mask4) & (~mask6)
            collision_n.index_add_(0, ids, collision.to(torch.int64))
            inner_n.index_add_(0, ids, inner.to(torch.int64))
            scale = torch.maximum(torch.ones_like(tx), torch.max(torch.abs(target), dim=1).values)
            scale = torch.maximum(scale, torch.maximum(torch.abs(w), torch.abs(d)))
            tolerance = 64. * np.finfo(np.float64).eps * scale
            near = torch.zeros_like(collision)
            for distance in (tz + h / 2, tz - h / 2, tx + db, tx - d,
                             ty + w / 2 + fw, ty + w / 2, ty - w / 2 - fw,
                             ty - w / 2, tx + db + fw):
                near |= torch.abs(distance) <= tolerance
            boundary_n.index_add_(0, ids, near.to(torch.int64))
        collisions = (collision_n > 0).cpu().numpy()
        empties = (inner_n < gc.EMPTY_THRESH).cpu().numpy()
        boundary = (boundary_n > 0).cpu().numpy()
    score_scene_batch.boundary_rows = int(boundary.sum())
    for j, (index, P, S, width, depth, seen) in enumerate(prepared):
        if boundary[j]:
            g = gc.Grasps(_R_LOCAL_GN[None].copy(), np.array([[0.0, 0.0, -depth]]),
                          np.array([width]), np.array([depth]))
            collision, empty = gc.collision_empty_masks(S, g)
            collisions[j], empties[j] = collision[0], empty[0]
        results[index] = {'collision': bool(collisions[j]), 'empty': bool(empties[j]),
                          'jaw_seen': seen, 'capture_radius': captures[j]}
    return results

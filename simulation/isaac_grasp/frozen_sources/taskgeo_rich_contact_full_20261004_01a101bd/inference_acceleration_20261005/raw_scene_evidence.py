"""Preserve the original scene evidence before rich contacts replace the verdict.

This worker has ``taskgeo_scorer._score_one_task``'s argument contract, but
its official result MUST pass through ``contacts_from_predictions`` before
``score_from_official``.  The normal/contact/friction fields omitted here are
unconditionally overwritten by that rich-contact stage.  It is not a contact
verdict and must not replace the original worker in other planner paths.
"""
import math

import numpy as np

import graspnet_criterion as gc
from graspnet_bench.direct_scorer import _R_LOCAL_GN


def drop_in_score_one_task(args):
    """Return unchanged collision/empty/capture/view evidence for rich scoring.

    The official branch mirrors ``_score_one_task`` -> ``official_on_points``
    -> the scene/spacing parts of ``gc.score_grasps``.  Non-official calls
    delegate to the original worker without any computational replacement.
    """
    pred_points, sweep_points, width, view_dir, spec, crit, virtual_evidence, criterion, depth = args
    if criterion != 'official':
        from graspnet_bench.taskgeo_scorer import _score_one_task
        return _score_one_task(args)

    # Keep the original worker's conversion/concatenation order, including
    # virtual_evidence, even though the R scorer normally disables that flag.
    scene = np.asarray(sweep_points, dtype=np.float64).reshape(-1, 3)
    if virtual_evidence:
        scene = np.r_[np.asarray(pred_points, dtype=np.float64).reshape(-1, 3), scene]
    P = np.unique(np.asarray(pred_points, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(P) < 12:
        # Match the original early result exactly: no spacing, scene unique,
        # collision, or view calculation occurs in official_on_points here.
        return {'found': False, 'mu': -1.0, 'collision': False, 'reason': 'too_few_points',
                'jaw_found': [False, False], 'jaw_alpha': [np.nan, np.nan], 'jaw_seen': [True, True]}
    # Some scipy versions let point_spacing return inf for nonfinite points,
    # whereas the original normal estimator rejects them.  Delegate invalid
    # geometry so removing that estimator cannot bypass its rejection behavior.
    if not np.all(np.isfinite(P)):
        from graspnet_bench.taskgeo_scorer import _score_one_task
        return _score_one_task(args)

    g = gc.Grasps(_R_LOCAL_GN[None].copy(), np.array([[0.0, 0.0, -float(depth)]]),
                  np.array([min(max(float(width), 0.0), gc.MAX_WIDTH)]), np.array([float(depth)]))
    S = np.unique(np.asarray(scene, dtype=np.float64).reshape(-1, 3), axis=0)
    # rich_contact clips this radius for its observed corrected-point layer.
    # Its old contact output is unused, but its exact point-spacing dependency
    # remains necessary; do not use raw points or a constant radius instead.
    capture_radius = gc.DEFAULT_CAPTURE_FACTOR * gc.point_spacing(P)
    collision, empty = gc.collision_empty_masks(S, g)
    v = None if view_dir is None else np.asarray(view_dir, dtype=np.float64).reshape(3)
    seen = [True, True] if v is None or np.linalg.norm(v) < 1e-12 else [bool(-v[0] > 0), bool(v[0] > 0)]
    return {'collision': bool(collision[0]), 'empty': bool(empty[0]),
            'jaw_seen': seen, 'capture_radius': float(capture_radius)}


def _gpu_capture_radii(points, torch, device, max_pair_elems):
    """Exact-distance FP64 k-NN; retain NumPy's even-size median convention.

    cKDTree's default query is exact (eps=0), and P is already unique.
    Direct cdist avoids the norm/GEMM identity's near-distance cancellation.
    Tiny floating-point distance differences remain possible; CPU spacing is
    the default until the deployment's candidate equivalence gate passes.
    """
    radii = []
    for P in points:
        X = torch.as_tensor(P, dtype=torch.float64, device=device)
        k = min(8, len(P) - 1)
        nearest = []
        query_step = max(1, max_pair_elems // min(len(P), max_pair_elems))
        for start in range(0, len(P), query_step):
            Q = X[start:start + query_step]
            reference_step = max(1, max_pair_elems // len(Q))
            best = torch.full((len(Q), k + 1), float('inf'), dtype=torch.float64, device=device)
            for ref in range(0, len(P), reference_step):
                distance = torch.cdist(Q, X[ref:ref + reference_step], p=2.,
                                       compute_mode='donot_use_mm_for_euclid_dist')
                best = torch.topk(torch.cat((best, distance), dim=1), k + 1,
                                  dim=1, largest=False, sorted=True).values
            nearest.append(best[:, k].cpu().numpy())
        spacing = float(np.median(np.concatenate(nearest)) * math.sqrt(math.pi / k))
        radii.append(float(gc.DEFAULT_CAPTURE_FACTOR * spacing))
    return radii


def score_scene_batch(args_list, device='cuda', spacing_device='cpu', max_pair_elems=2_000_000):
    """Batch original official collision/empty checks in FP64 on ``device``.

    Input is a sequence of the original worker's nine-element argument tuples.
    Outputs have the same stage-adapter contract as drop_in_score_one_task.
    ``spacing_device='cpu'`` preserves gc.point_spacing exactly; ``'cuda'``
    enables blocked direct-distance GPU k-NN.  Points near any strict mask
    boundary trigger the unchanged CPU collision/empty routine for that whole
    candidate, rather than relaxing its collision or empty thresholds.
    Torch is imported only for GPU use; ``device='cpu'`` uses the original
    NumPy/SciPy implementation and needs no Torch installation.
    """
    args_list = list(args_list)
    if str(device) == 'cpu':
        return [drop_in_score_one_task(args) for args in args_list]
    if spacing_device not in ('cpu', 'cuda'):
        raise ValueError("spacing_device must be 'cpu' or 'cuda'")
    if max_pair_elems < 1:
        raise ValueError('max_pair_elems must be positive')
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
    if spacing_device == 'cuda':
        captures = _gpu_capture_radii([row[1] for row in prepared], torch, device, max_pair_elems)
    else:
        captures = [float(gc.DEFAULT_CAPTURE_FACTOR * gc.point_spacing(row[1])) for row in prepared]
    widths = torch.as_tensor([row[3] for row in prepared], dtype=torch.float64, device=device)
    depths = torch.as_tensor([row[4] for row in prepared], dtype=torch.float64, device=device)
    R = torch.as_tensor(_R_LOCAL_GN, dtype=torch.float64, device=device)
    translations = torch.zeros((len(prepared), 3), dtype=torch.float64, device=device)
    translations[:, 2] = -depths
    offset = translations @ R
    collision_n = torch.zeros(len(prepared), dtype=torch.int64, device=device)
    inner_n = torch.zeros_like(collision_n)
    boundary_n = torch.zeros_like(collision_n)
    # Each point carries its own candidate index: no padded zero point can
    # enter a collision or inner count, including completely empty scenes.
    scenes = np.concatenate([row[2] for row in prepared])
    owners = np.repeat(np.arange(len(prepared)), [len(row[2]) for row in prepared])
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
        # This guard selects CPU reevaluation, not a different geometric
        # acceptance threshold.  Include all comparisons used by the masks.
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
    for j, (index, P, S, width, depth, seen) in enumerate(prepared):
        if boundary[j]:
            g = gc.Grasps(_R_LOCAL_GN[None].copy(), np.array([[0.0, 0.0, -depth]]),
                          np.array([width]), np.array([depth]))
            collision, empty = gc.collision_empty_masks(S, g)
            collisions[j], empties[j] = collision[0], empty[0]
        results[index] = {'collision': bool(collisions[j]), 'empty': bool(empties[j]),
                          'jaw_seen': seen, 'capture_radius': captures[j]}
    return results

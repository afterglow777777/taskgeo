"""GPU batched geometry prefilter and finger-footprint probability kernel.

These routines operate on existing per-candidate local windows. They never
reuse a candidate-conditioned TaskGeo probability field across candidates.
"""
import numpy as np
import torch


def select_candidates(grasps, scene_points, gripper, budget=64, chunk=64,
                      device="cuda"):
    """Exact two-pad occupancy used by the CPU pilot, evaluated in GPU batches.

    Full observed scene is retained; this only allocates inference budget.
    Float64 preserves the CPU threshold comparisons for a matched audit.
    """
    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        raise RuntimeError("CUDA unavailable")
    if not grasps:
        return [], np.zeros(0, dtype=np.int64)
    P = torch.as_tensor(np.asarray(scene_points), dtype=torch.float64, device=device)
    rotations = torch.as_tensor(np.stack([g.R for g in grasps]), dtype=P.dtype, device=device)
    tcps = torch.as_tensor(np.stack([g.tcp for g in grasps]), dtype=P.dtype, device=device)
    widths = torch.as_tensor([g.width for g in grasps], dtype=P.dtype, device=device)
    depths = torch.as_tensor([g.depth for g in grasps], dtype=P.dtype, device=device)
    spans = torch.as_tensor([g.info.get("jaw_span", g.width) for g in grasps],
                            dtype=P.dtype, device=device)
    support = []
    for start in range(0, len(grasps), chunk):
        stop = min(start + chunk, len(grasps))
        B = stop - start
        local = torch.bmm(P[None].expand(B, -1, -1) - tcps[start:stop, None],
                           rotations[start:stop])
        x, y, z = local.unbind(-1)
        crop = ((x.abs() <= widths[start:stop, None] / 2 + gripper.finger_thickness)
                & (y.abs() <= gripper.finger_height / 2)
                & (z >= -gripper.depth_base)
                & (z <= depths[start:stop, None]))
        left = (crop & ((x + spans[start:stop, None] / 2).abs() < .006)).sum(1)
        right = (crop & ((x - spans[start:stop, None] / 2).abs() < .006)).sum(1)
        support.extend(torch.minimum(left, right).cpu().numpy().tolist())
    values = np.asarray(support, dtype=np.int64)
    selected = sorted(range(len(grasps)), key=lambda i: (-values[i], i))[:budget]
    return selected, values


def finger_regions(raw_points, probabilities, spans, *, device="cuda", chunk=32):
    """Batched convolution at two finger-scale region grids for ragged windows.

    R = sum(K*p) / sum(K), weighted by local sample support. Kernels have
    5/7/10 mm scales along closing/pad/approach axes. The result proposes
    evidence regions for CPU verification; R is never interpreted as a grasp
    success probability. Returns the best region centres and responses for
    each jaw, plus each window's points inside either finger footprint.
    """
    if len(raw_points) != len(probabilities) or len(raw_points) != len(spans):
        raise ValueError("ragged window arrays must align")
    if not raw_points:
        return [], [], []
    centres_all, responses_all, selected_all = [], [], []
    for start in range(0, len(raw_points), chunk):
        stop = min(start + chunk, len(raw_points))
        pts = [np.asarray(x, dtype=np.float32).reshape(-1, 3) for x in raw_points[start:stop]]
        prob = [np.clip(np.asarray(x, dtype=np.float32).reshape(-1), 0, 1)
                for x in probabilities[start:stop]]
        if any(len(p) != len(w) for p, w in zip(pts, prob)):
            raise ValueError("TaskGeo probabilities must align with raw points")
        N = max(len(p) for p in pts)
        X = np.zeros((len(pts), N, 3), np.float32)
        W = np.zeros((len(pts), N), np.float32)
        M = np.zeros((len(pts), N), bool)
        for i, (p, w) in enumerate(zip(pts, prob)):
            X[i, :len(p)] = p
            W[i, :len(p)] = w
            M[i, :len(p)] = True
        X = torch.as_tensor(X, device=device)
        W = torch.as_tensor(W, device=device)
        M = torch.as_tensor(M, device=device)
        span = torch.as_tensor(spans[start:stop], dtype=X.dtype, device=device)
        # Candidate contact locations come from proposal geometry, not p.
        # Search modest offsets within the original physical pad footprint.
        offsets = torch.as_tensor([[dx, y, z]
                                   for dx in (-.006, 0., .006)
                                   for y in (-.005, 0., .005)
                                   for z in (-.010, 0., .010)],
                                  dtype=X.dtype, device=device)
        side_centres = []
        side_scores = []
        for side in (-1., 1.):
            centres = offsets[None] + torch.stack((side * span / 2,
                                                  torch.zeros_like(span),
                                                  torch.zeros_like(span)), 1)[:, None]
            d = (X[:, None] - centres[:, :, None]) / torch.as_tensor(
                [.005, .007, .010], dtype=X.dtype, device=device)
            kernel = torch.exp(-.5 * (d * d).sum(-1)) * M[:, None]
            mass = kernel.sum(-1)
            relevance = (kernel * W[:, None]).sum(-1) / mass.clamp_min(1e-8)
            evidence = relevance * (mass / 6).clamp(max=1)
            best = evidence.argmax(1)
            side_centres.append(centres[torch.arange(len(pts), device=device), best])
            side_scores.append(evidence[torch.arange(len(pts), device=device), best])
        centres = torch.stack(side_centres, 1)
        scores = torch.stack(side_scores, 1)
        # Compact contact geometry for downstream CPU fitting. Collision and
        # approach checks must still query the full observed scene separately.
        delta = (X[:, :, None] - centres[:, None]).abs()
        inside = ((delta[..., 0] <= .010) & (delta[..., 1] <= .010)
                  & (delta[..., 2] <= .016)).any(2) & M
        centres_cpu = centres.cpu().numpy()
        scores_cpu = scores.cpu().numpy()
        inside_cpu = inside.cpu().numpy()
        for i in range(len(pts)):
            centres_all.append(centres_cpu[i])
            responses_all.append(scores_cpu[i])
            selected_all.append(np.flatnonzero(inside_cpu[i, :len(pts[i])]))
    return centres_all, responses_all, selected_all


def compact_contact_points(raw_list, predictions, pred_points, grasps, sign,
                           *, minimum_side=12):
    """Limit contact fitting to GPU relevance regions, retaining a safe fallback.

    The input and returned points are in the grasp frame. The scorer's separate
    observed sweep geometry is intentionally not passed to this function.
    """
    indices = [i for i in sorted(pred_points)
               if raw_list[i] is not None and predictions[i].get("keep_prob") is not None]
    if not indices:
        return pred_points, {}
    centres, responses, _ = finger_regions(
        [raw_list[i] for i in indices],
        [predictions[i]["keep_prob"] for i in indices],
        [float(grasps[i].info.get("jaw_span", grasps[i].width)) for i in indices])
    compact = dict(pred_points)
    stats = {}
    for i, region_centres, response in zip(indices, centres, responses):
        points = np.asarray(pred_points[i], dtype=np.float64).reshape(-1, 3)
        delta = np.abs(points[:, None, :] - region_centres[None, :, :])
        side = ((delta[:, :, 0] <= .010) & (delta[:, :, 1] <= .010)
                & (delta[:, :, 2] <= .016))
        selected = side.any(1)
        counts = side.sum(0)
        fallback = bool(np.any(counts < minimum_side) or selected.sum() < 24)
        if not fallback:
            compact[i] = points[selected]
        stats[i] = {"original_points": int(len(points)),
                    "contact_points": int(len(compact[i])),
                    "region_points": int(selected.sum()),
                    "side_points": [int(x) for x in counts],
                    "fallback": fallback,
                    "region_response": response.tolist()}
    return compact, stats

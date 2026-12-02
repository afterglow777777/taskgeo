# -*- coding: utf-8 -*-
"""Gripper-parameterised ports of the Panda-specific frozen steps.

The frozen R planner hard-codes the Panda inward pad faces (panda_contact),
literal 0.04 m / 0.012 m contact limits (rich_contact), the GraspNet evaluator
finger box (graspnet_criterion / direct_scorer.official_region) and the Panda
margin scales (rich_contact.MARGIN_SCALES).  Each function below is a line-by-
line copy of its frozen counterpart with those constants taken from a
``GripperSpec``; with ``GripperSpec.panda()`` parameters they reproduce the
frozen functions bit for bit (tests/test_custom_gripper.py checks this on real
planner rows), which is the consistency argument for the new-gripper path.

Execution: NumPy on the CPU, vectorised over candidates where that is exact
(the collision/empty masks); the per-candidate PCA/IRLS steps run the frozen
NumPy code per row.  The Panda default path uses the frozen GPU ports instead.
"""
import math

import numpy as np

from . import _frozen

_frozen.setup()

EMPTY_THRESH = 10                     # graspnet_criterion.EMPTY_THRESH
CAPTURE_FACTOR = 1.5                  # graspnet_criterion.DEFAULT_CAPTURE_FACTOR


# ----------------------------------------------------------------- pad masks
def inside_triangles(yz, triangles, tolerance=0.001):
    """panda_contact._inside_triangles (unchanged algorithm)."""
    if not len(yz):
        return np.zeros(0, dtype=bool)
    inside = np.zeros(len(yz), dtype=bool)
    for tri in triangles:
        a, b, c = tri
        ab, ac = b - a, c - a
        den = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(den) < 1e-12:
            continue
        d = yz - a
        u = (d[:, 0] * ac[1] - d[:, 1] * ac[0]) / den
        v = (ab[0] * d[:, 1] - ab[1] * d[:, 0]) / den
        inside |= (u >= 0) & (v >= 0) & (u + v <= 1)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            t = np.clip(((yz - start) @ edge) / (edge @ edge), 0., 1.)
            inside |= np.sum((yz - start - t[:, None] * edge) ** 2, axis=1) <= tolerance ** 2
    return inside


def pad_masks(points, pad_triangles):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return tuple(inside_triangles(points[:, 1:3], tri) for tri in pad_triangles)


# ----------------------------------------------------------------- official box
def official_region(points_local, width, depth, gripper, margin=0.005):
    """direct_scorer.official_region with the collision finger box as a parameter."""
    gr = gripper
    L = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    m = ((np.abs(L[:, 0]) <= width / 2 + gr.finger_thickness + margin)
         & (np.abs(L[:, 1]) <= gr.finger_height / 2 + margin)
         & (L[:, 2] >= -(gr.depth_base + depth + gr.finger_thickness + margin))
         & (L[:, 2] <= 0.01))
    return L[m]


def collision_empty_masks(scene_points, R, t, width, depth, h, db, fw, empty_thresh=EMPTY_THRESH):
    """graspnet_criterion.collision_empty_masks for one grasp with (h, db, fw) parameters."""
    P = np.asarray(scene_points, dtype=np.float64)
    if len(P) == 0:
        return False, 0 < empty_thresh
    tx = P @ R[:, 0] - t @ R[:, 0]
    ty = P @ R[:, 1] - t @ R[:, 1]
    tz = P @ R[:, 2] - t @ R[:, 2]
    w, d = width, depth
    mask1 = (tz > -h / 2) & (tz < h / 2)
    mask2 = (tx > -db) & (tx < d)
    mask3 = ty > -(w / 2 + fw)
    mask4 = ty < -w / 2
    mask5 = ty < (w / 2 + fw)
    mask6 = ty > w / 2
    mask7 = (tx > -(db + fw)) & (tx < -db)
    left = mask1 & mask2 & mask3 & mask4
    right = mask1 & mask2 & mask5 & mask6
    bottom = mask1 & mask3 & mask5 & mask7
    inner = mask1 & mask2 & (~mask4) & (~mask6)
    return bool(np.any(left | right | bottom)), bool(inner.sum() < empty_thresh)


_R_LOCAL_GN = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def scene_evidence(args, gripper):
    """raw_scene_evidence.drop_in_score_one_task with the collision box as a parameter."""
    import graspnet_criterion as gc
    pred_points, sweep_points, width, view_dir, spec, crit, virtual_evidence, criterion, depth = args
    scene = np.asarray(sweep_points, dtype=np.float64).reshape(-1, 3)
    if virtual_evidence:
        scene = np.r_[np.asarray(pred_points, dtype=np.float64).reshape(-1, 3), scene]
    P = np.unique(np.asarray(pred_points, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(P) < 12:
        return {'found': False, 'mu': -1.0, 'collision': False, 'reason': 'too_few_points',
                'jaw_found': [False, False], 'jaw_alpha': [np.nan, np.nan], 'jaw_seen': [True, True]}
    S = np.unique(scene, axis=0)
    capture_radius = CAPTURE_FACTOR * gc.point_spacing(P)
    w = min(max(float(width), 0.0), gripper.max_width)
    # GraspNet grasp in our local frame: R columns (approach, closing, height) = _R_LOCAL_GN,
    # origin depth behind the TCP (direct_scorer.official_on_points); the column
    # projections are exact (unit axis vectors), whatever the BLAS kernel.
    collision, empty = collision_empty_masks(S, _R_LOCAL_GN, np.array([0.0, 0.0, -float(depth)]), w,
                                             float(depth),
                                             gripper.finger_height, gripper.depth_base,
                                             gripper.finger_thickness)
    v = None if view_dir is None else np.asarray(view_dir, dtype=np.float64).reshape(3)
    seen = [True, True] if v is None or np.linalg.norm(v) < 1e-12 else [bool(-v[0] > 0), bool(v[0] > 0)]
    return {'collision': bool(collision), 'empty': bool(empty), 'jaw_seen': seen,
            'capture_radius': float(capture_radius)}


# ----------------------------------------------------------------- contacts
def contacts_from_predictions(raw_result, raw_points, corrected_points, keep_prob, normals,
                              contact_weight, pad_triangles, reach=0.04, layer_radius=0.012,
                              keep_thresh=0.7):
    """rich_contact.contacts_from_predictions with pads / reach / layer radius as parameters."""
    from graspnet_bench.direct_scorer import smallest_friction_ge
    P = np.asarray(raw_points, float).reshape(-1, 3)
    C = np.asarray(corrected_points, float).reshape(-1, 3)
    p = np.asarray(keep_prob, float).reshape(-1)
    if C.shape != P.shape or len(p) != len(P) or not np.all(np.isfinite(C)):
        raise ValueError('Observed correction must align with every raw input point')
    rich = normals is not None
    if rich:
        N = np.asarray(normals, float).reshape(-1, 3)
        cw = np.asarray(contact_weight, float).reshape(-1, 2)
        if N.shape != P.shape or cw.shape != (len(P), 2) or not np.all(np.isfinite(N)) or not np.all(np.isfinite(cw)):
            raise ValueError('Rich normals/contact weights must be finite and aligned')
    masks, corrected_masks = pad_masks(P, pad_triangles), pad_masks(C, pad_triangles)
    capture = float(np.clip(raw_result.get('capture_radius', 0.002), 0.001, 0.004))
    contacts = np.full((2, 3), np.nan)
    angles = [float('nan'), float('nan')]
    normal_vectors = np.full((2, 3), np.nan)
    counts = {'corrected_points_used': 0, 'predicted_normals_used': 0,
              'contact_weights_used': 0, 'normal_fallbacks': 0}
    for jaw in (0, 1):
        eligible = masks[jaw] & (p >= keep_thresh) & (np.abs(P[:, 0]) <= reach)
        eligible &= (P[:, 0] <= 0) if jaw == 0 else (P[:, 0] >= 0)
        if not eligible.any():
            continue
        hit = int(np.argmin(np.where(eligible, P[:, 0], np.inf)) if jaw == 0 else
                  np.argmax(np.where(eligible, P[:, 0], -np.inf)))
        contacts[jaw] = C[hit]
        layer = eligible & corrected_masks[jaw]
        layer &= np.abs(C[:, 0] - C[hit, 0]) <= capture
        layer &= np.sum((C[:, 1:3] - C[hit, 1:3]) ** 2, axis=1) <= layer_radius ** 2
        Q, w = C[layer], p[layer]
        if len(Q) < 4 or w.sum() <= 1e-12:
            continue
        center = np.average(Q, axis=0, weights=w)
        covariance = ((Q - center) * w[:, None]).T @ (Q - center) / w.sum()
        values, vectors = np.linalg.eigh(covariance)
        if values[1] <= 1e-9:
            continue
        counts['corrected_points_used'] += int(layer.sum())
        normal = vectors[:, 0]
        if rich:
            weight = w * np.clip(cw[layer, jaw], 0., 1.)
            valid = np.linalg.norm(N[layer], axis=1) > 0.5
            weight *= valid
            effective = weight.sum() ** 2 / max(float(weight @ weight), 1e-12)
            if effective >= 4 and weight.sum() > 1e-9:
                nr = N[layer]
                nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-8)
                matrix = (nr * weight[:, None]).T @ nr / weight.sum()
                normal = np.linalg.eigh(matrix)[1][:, -1]
                counts['predicted_normals_used'] += int(np.count_nonzero(weight))
                counts['contact_weights_used'] += int(np.count_nonzero(weight))
            else:
                counts['normal_fallbacks'] += 1
        normal_vectors[jaw] = normal
        angles[jaw] = math.degrees(math.acos(min(1., abs(float(normal[0])))))
    found = all(np.isfinite(angles))
    demand = max(math.tan(math.radians(a)) for a in angles) if found else float('inf')
    mu = smallest_friction_ge(demand) if found else None
    result = dict(raw_result)
    result.update(contacts=contacts, jaw_alpha=angles, jaw_normals=normal_vectors,
                  jaw_found=[bool(np.all(np.isfinite(c))) for c in contacts],
                  found=bool(found and mu is not None), mu=float(mu) if mu is not None else -1.,
                  panda_capture_radius=capture,
                  contact_geometry='raw_anchor_corrected_layer_rich_normals' if rich else 'raw_anchor_corrected_layer_PCA',
                  rich_counts=counts)
    return result


# ----------------------------------------------------------------- patch
def completion_points(prediction, raw_points, keep_prob, sign):
    """prob_patch.completion_points (gripper independent; re-exported)."""
    from prob_patch import completion_points as frozen
    return frozen(prediction, raw_points, keep_prob, sign)


def jaw_patch(X, rel, mult, contact, side, mid, original_angle, capture_radius, pad_triangles):
    """prob_patch._jaw_patch with the pad footprint as a parameter."""
    from prob_patch import SIGMA_M, BOX_M, MASS_REF, SPREAD_REF_M, ROBUST_TAU_M, IRLS_ITERS
    fallback_mu = math.tan(math.radians(original_angle)) if np.isfinite(original_angle) else float("inf")
    if not np.all(np.isfinite(contact)):
        return {"mu": fallback_mu, "S": 0.0, "degenerate": True}
    d = X - contact
    use = np.all(np.abs(d) <= BOX_M, axis=1)
    use &= pad_masks(X, pad_triangles)[side]
    use &= np.abs(d[:, 0]) <= capture_radius
    use &= (X[:, 0] <= mid) if side == 0 else (X[:, 0] >= mid)
    if np.count_nonzero(use) < 4:
        return {"mu": fallback_mu, "S": 0.0, "degenerate": True, "n": int(np.count_nonzero(use))}
    K = np.exp(-0.5 * np.sum((d[use] / SIGMA_M) ** 2, axis=1)) * mult[use]
    p = np.clip(rel[use], 0.0, 1.0)
    kmass = float(K.sum())
    w0 = p * K
    pmass = float(w0.sum())
    if kmass < 1e-9 or pmass < 1e-9:
        return {"mu": fallback_mu, "S": 0.0, "degenerate": True}
    P = X[use]
    w = w0.copy()
    normal, eig = None, None
    for _ in range(IRLS_ITERS):
        m = (P * w[:, None]).sum(0) / w.sum()
        Cv = ((P - m) * w[:, None]).T @ (P - m) / w.sum()
        eig, vec = np.linalg.eigh(Cv)
        normal = vec[:, 0]
        r = np.abs((P - m) @ normal)
        w = w0 / (1.0 + (r / ROBUST_TAU_M) ** 2)
        if w.sum() < 1e-12:
            break
    n_eff = w0.sum() ** 2 / max(float(w0 @ w0), 1e-12)
    if n_eff < 4.0 or normal is None:
        return {"mu": fallback_mu, "S": 0.0, "degenerate": True, "n_eff": float(n_eff)}
    nx = abs(float(normal[0]))
    mu = math.sqrt(max(0.0, 1.0 - nx * nx)) / max(nx, 1e-6)
    spread = math.sqrt(max(float(eig[1]), 0.0))
    S = (pmass / kmass) * min(1.0, kmass / MASS_REF) * min(1.0, spread / SPREAD_REF_M)
    return {"mu": mu, "S": float(S), "degenerate": False, "relevance": pmass / kmass,
            "kmass": kmass, "spread_mm": spread * 1e3, "n_eff": float(n_eff)}


def rich_patch_score(base, result, corrected_points, keep_prob, contact_weight, candidate_margin,
                     virtual, pad_triangles, margin_scales):
    """rich_contact.rich_patch_score with pads and margin scales as parameters."""
    if base.info.get('tier') != 1:
        return base
    C = np.asarray(corrected_points, float).reshape(-1, 3)
    p = np.asarray(keep_prob, float).reshape(-1)
    cw = np.asarray(contact_weight, float).reshape(-1, 2)
    margins = np.asarray(candidate_margin, float).reshape(5)
    if len(C) != len(p) or cw.shape != (len(C), 2) or not np.all(np.isfinite(margins)):
        raise ValueError('Rich patch input is inconsistent')
    contacts = np.asarray(result['contacts'], float).reshape(2, 3)
    angles = result['jaw_alpha']
    mid = float(contacts[:, 0].mean()) if np.all(np.isfinite(contacts)) else 0.
    X, mult = C, np.ones(len(C))
    rel = np.clip(p[:, None] * cw, 0., 1.)
    n_virtual = 0
    if virtual is not None and len(virtual[0]) and virtual[2] > 0:
        V, confidence, mass = virtual
        X = np.concatenate([X, V])
        mult = np.concatenate([mult, np.full(len(V), mass)])
        rel = np.concatenate([rel, np.repeat(np.asarray(confidence)[:, None], 2, axis=1)])
        n_virtual = len(V)
    jaws = [jaw_patch(X, rel[:, j], mult, contacts[j], j, mid, angles[j],
                      result['panda_capture_radius'], pad_triangles) for j in (0, 1)]
    mu_star = max(math.tan(math.radians(a)) for a in angles)
    support = min(j['S'] for j in jaws)
    geometric_quality = float(support * np.clip(1.1 - mu_star, 0., 0.9))
    normalized = np.arcsinh(margins / np.asarray(margin_scales, float))
    bottleneck = float(np.min(normalized))
    margin_gate = float(1. / (1. + np.exp(-np.clip(bottleneck, -20., 20.))))
    quality = geometric_quality * margin_gate
    base.score = 3. + quality
    base.info.update(patch_rank='rich_contact_margin_v1', patch_Q=quality,
                     patch_mu=mu_star, patch_support=support, patch_virtual=n_virtual,
                     patch_degenerate=[j['degenerate'] for j in jaws],
                     predicted_margins=margins.tolist(), normalized_margin_bottleneck=bottleneck,
                     margin_gate=margin_gate, geometric_quality=geometric_quality)
    return base


# ----------------------------------------------------------------- driver
class CustomGeometry:
    """Back-end hooks for a non-Panda GripperSpec (see backend.Backend)."""

    def __init__(self, gripper, device='cuda'):
        self.g, self.device = gripper, device
        self.pads = tuple(np.asarray(t, float) for t in gripper.pad_triangles)

    def official_region(self, raw, width, depth):
        return official_region(raw, width, depth, self.g.official)

    def scene_and_contacts(self, rows, row_ids, args_list, sign, keep_thresh, gpu=True, stats=None):
        for i, args in zip(row_ids, args_list):
            rows[i]['res'] = scene_evidence(args, self.g.official)
        for row in rows:
            if 'invalid' in row:
                continue
            pred = row['pred']
            row['res'] = contacts_from_predictions(
                row['res'], row['raw'], np.asarray(pred['observed_points'], float) * sign,
                pred['keep_prob'], np.asarray(pred['normal'], float) * sign, pred['contact_weight'],
                self.pads, reach=self.g.contact_reach_m, layer_radius=self.g.layer_radius_m,
                keep_thresh=keep_thresh)

    def patch(self, rows, results, sign, gpu=True):
        for k, (row, base) in enumerate(zip(rows, results)):
            if 'invalid' in row or base.info.get('tier') != 1:
                continue
            virtual = completion_points(row['pred'], row['corrected'], row['keep_prob'], sign)
            results[k] = rich_patch_score(base, row['res'], row['corrected'], row['keep_prob'],
                                          row['contact_weight'], row['pred']['candidate_margin'],
                                          virtual, self.pads, self.g.margin_scales)

"""Consume corrected visible geometry and rich information in final scoring."""
import math
import numpy as np
from rgi_geometry import (pad_masks, MAX_GAP, CONTACT_RADIUS, CAPTURE_DEFAULT,
                          CAPTURE_MIN, CAPTURE_MAX, MARGIN_SCALES)
from graspnet_bench.direct_scorer import smallest_friction_ge
from prob_patch import _jaw_patch



def contacts_from_predictions(raw_result, raw_points, corrected_points, keep_prob,
                              normals=None, contact_weight=None, keep_thresh=0.7):
    """Raw observed material anchors first contact; corrected points fit its layer.

    Full-scene collision/empty evidence in raw_result is retained. The optional
    normal and contact-weight predictions affect the actual final friction
    demand, rather than only an earlier candidate prefilter.
    """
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
    masks, corrected_masks = pad_masks(P), pad_masks(C)
    capture = float(np.clip(raw_result.get('capture_radius', CAPTURE_DEFAULT), CAPTURE_MIN, CAPTURE_MAX))
    contacts = np.full((2, 3), np.nan)
    angles = [float('nan'), float('nan')]
    normal_vectors = np.full((2, 3), np.nan)
    counts = {'corrected_points_used': 0, 'predicted_normals_used': 0,
              'contact_weights_used': 0, 'normal_fallbacks': 0}
    for jaw in (0, 1):
        eligible = masks[jaw] & (p >= keep_thresh) & (np.abs(P[:, 0]) <= MAX_GAP / 2)
        eligible &= (P[:, 0] <= 0) if jaw == 0 else (P[:, 0] >= 0)
        if not eligible.any():
            continue
        hit = int(np.argmin(np.where(eligible, P[:, 0], np.inf)) if jaw == 0 else
                  np.argmax(np.where(eligible, P[:, 0], -np.inf)))
        contacts[jaw] = C[hit]
        layer = eligible & corrected_masks[jaw]
        layer &= np.abs(C[:, 0] - C[hit, 0]) <= capture
        layer &= np.sum((C[:, 1:3] - C[hit, 1:3]) ** 2, axis=1) <= CONTACT_RADIUS ** 2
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
                # Undirected normals: use the dominant direction of nn^T,
                # avoiding cancellation of equally valid opposite signs.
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


def rich_patch_score(base, result, corrected_points, keep_prob, contact_weight,
                     candidate_margin, virtual=None):
    """Tier-1 quality = contact geometry quality × worst normalized margin gate.

    Both factors are deterministic formulas on predicted geometric quantities.
    This is a ranking proxy, not a calibrated physical-success probability.
    """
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
    jaws = [_jaw_patch(X, rel[:, j], mult, contacts[j], j, mid, angles[j],
                       result['panda_capture_radius']) for j in (0, 1)]
    # Friction is computed from the normals actually used in the contact
    # decision; patch spread/mass remains a guard on observed support.
    mu_star = max(math.tan(math.radians(a)) for a in angles)
    support = min(j['S'] for j in jaws)
    geometric_quality = float(support * np.clip(1.1 - mu_star, 0., 0.9))
    normalized = np.arcsinh(margins / MARGIN_SCALES)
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

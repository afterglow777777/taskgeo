"""FP64 ragged-batch port of rich_contact; imported without importing torch.

Caller must configure the original ROOT/backend/repo import paths. Neither
function applies visibility or changes official collision/empty evidence.
"""
import math
import numpy as np

# Stage-row audit counters, cumulative for the original sequential caller.
# mask_boundary_rows counts a row once per stage when its GPU mesh guard fires;
# the same candidate can therefore contribute in both contacts and patch.
backend_counts = {'contacts_gpu_rows': 0, 'contacts_cpu_fallback_rows': 0,
                  'patch_gpu_rows': 0, 'patch_cpu_fallback_rows': 0,
                  'mask_boundary_rows': 0}


def _torch():
    import torch
    return torch


def _pack(arrays, device, boolean=False):
    torch = _torch()
    shape = (len(arrays), max(1, max(len(a) for a in arrays))) + arrays[0].shape[1:]
    buf = np.zeros(shape, dtype=bool if boolean else np.float64)
    for i, a in enumerate(arrays):
        buf[i, :len(a)] = a
    return torch.as_tensor(buf, device=device)


def _covariance(X, w):
    """X [B,J,N,3], w [B,J,N]; inactive problems use a benign zero matrix."""
    torch = _torch()
    mass = w.sum(-1)
    den = torch.where(mass > 0, mass, torch.ones_like(mass))
    center = (X * w[..., None]).sum(-2) / den[..., None]
    D = X - center[..., None, :]
    cov = (D * w[..., None]).transpose(-1, -2) @ D / den[..., None, None]
    return center, torch.linalg.eigh(cov)


def _near(value, boundary):
    # Only triggers an exact original-CPU fallback, never changes a threshold.
    return np.abs(value - boundary) <= 128 * np.finfo(float).eps * max(abs(boundary), 1e-30)


def _ambiguous_eigenvalues(values, dominant=False):
    gap = values[..., 2] - values[..., 1] if dominant else values[..., 1] - values[..., 0]
    scale = np.maximum(np.max(np.abs(values), axis=-1), 1e-30)
    return gap <= 128 * np.finfo(float).eps * scale


def _length_mask(arrays, device):
    torch = _torch()
    lengths = torch.tensor([len(a) for a in arrays], device=device)
    return torch.arange(max(1, max(len(a) for a in arrays)), device=device)[None] < lengths[:, None]


def _pad_masks_gpu(points, valid):
    """Original inward mesh triangle/edge formulas, over ragged GPU points.

    Returns [B,2,N] mesh masks and [B] near-boundary fallback flags. Mesh
    extraction is the unchanged cached CPU loader; no bounding-box surrogate.
    """
    from panda_contact import _pad_triangles
    torch = _torch()
    yz = points[..., 1:3]
    masks = []
    near = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    eps = 128 * np.finfo(float).eps
    for triangles in _pad_triangles():
        # Original skips triangles with abs(den) < 1e-12.
        ab = triangles[:, 1] - triangles[:, 0]
        ac = triangles[:, 2] - triangles[:, 0]
        den = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        triangles = triangles[np.abs(den) >= 1e-12]
        if not len(triangles):
            masks.append(torch.zeros_like(valid))
            continue
        tri = torch.as_tensor(triangles, dtype=torch.float64, device=points.device)
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac = b - a, c - a
        den = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        d = yz[..., None, :] - a
        u = (d[..., 0] * ac[:, 1] - d[..., 1] * ac[:, 0]) / den
        v = (ab[:, 0] * d[..., 1] - ab[:, 1] * d[..., 0]) / den
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        near_point = (u.abs() <= eps) | (v.abs() <= eps) | ((u + v - 1).abs() <= eps)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            delta = yz[..., None, :] - start
            t = ((delta * edge).sum(-1) / edge.square().sum(-1)).clamp(0., 1.)
            dist2 = (delta - t[..., None] * edge).square().sum(-1)
            inside |= dist2 <= 0.001 ** 2
            near_point |= (dist2 - 0.001 ** 2).abs() <= eps * 0.001 ** 2
        masks.append(inside.any(-1) & valid)
        near |= (near_point.any(-1) & valid).any(-1)
    return torch.stack(masks, dim=1), near


def contacts_batch(rows, sign, keep_thresh=0.7, device='cuda', gpu_masks=True):
    """Update row['res'] from full observed predictions; return the same rows.

    Each non-invalid row contains raw, pred and res. sign is the original
    generator_frame_sign, applied to observed_points and normal only.
    Rows may have different observation lengths, including empty arrays.
    """
    from panda_contact import pad_masks
    from rich_contact import contacts_from_predictions
    from graspnet_bench.direct_scorer import smallest_friction_ge, FRICTION_LIST
    torch = _torch()
    jobs, pending = [], []

    def cpu(row):
        pred = row['pred']
        rich = pred.get('normal') is not None
        row['res'] = contacts_from_predictions(
            row['res'], row['raw'], np.asarray(pred['observed_points'], float) * sign,
            pred['keep_prob'], np.asarray(pred['normal'], float) * sign if rich else None,
            pred.get('contact_weight') if rich else None, keep_thresh=keep_thresh)
        backend_counts['contacts_cpu_fallback_rows'] += 1

    for row in rows:
        if 'invalid' in row:
            continue
        pred = row['pred']
        P = np.asarray(row['raw'], float).reshape(-1, 3)
        C = np.asarray(pred['observed_points'], float).reshape(-1, 3) * sign
        p = np.asarray(pred['keep_prob'], float).reshape(-1)
        if C.shape != P.shape or len(p) != len(P) or not np.all(np.isfinite(C)):
            raise ValueError('Observed correction must align with every raw input point')
        rich = pred.get('normal') is not None
        N = np.asarray(pred['normal'], float).reshape(-1, 3) * sign if rich else np.zeros_like(C)
        cw = np.asarray(pred.get('contact_weight'), float).reshape(-1, 2) if rich else np.zeros((len(C), 2))
        if rich and (N.shape != P.shape or cw.shape != (len(P), 2) or
                     not np.all(np.isfinite(N)) or not np.all(np.isfinite(cw))):
            raise ValueError('Rich normals/contact weights must be finite and aligned')
        capture = float(np.clip(row['res'].get('capture_radius', 0.002), 0.001, 0.004))
        if not np.all(np.isfinite(P)) or not np.all(np.isfinite(p)) or not np.isfinite(capture):
            cpu(row)
            continue
        masks = np.stack(pad_masks(P), axis=1) if not gpu_masks else None
        cmasks = np.stack(pad_masks(C), axis=1) if not gpu_masks else None
        jobs.append((P, C, p, N, cw, masks, cmasks, capture, rich))
        pending.append(row)
    if not jobs:
        return rows
    with torch.no_grad():
        P, C, p, N, cw = [_pack([j[k] for j in jobs], device) for k in range(5)]
        valid = _length_mask([j[0] for j in jobs], device)
        if gpu_masks:
            eligible, near_pad_p = _pad_masks_gpu(P, valid)
            cmask, near_pad_c = _pad_masks_gpu(C, valid)
            near_pad = near_pad_p | near_pad_c
        else:
            eligible = _pack([j[5] for j in jobs], device, True).transpose(1, 2)
            cmask = _pack([j[6] for j in jobs], device, True).transpose(1, 2)
            near_pad = torch.zeros(len(jobs), dtype=torch.bool, device=device)
        eligible &= (p >= keep_thresh)[:, None] & (P[..., 0].abs() <= 0.04)[:, None]
        eligible[:, 0] &= P[..., 0] <= 0
        eligible[:, 1] &= P[..., 0] >= 0
        capture = torch.tensor([j[7] for j in jobs], dtype=torch.float64, device=device)
        rich = torch.tensor([j[8] for j in jobs], dtype=torch.bool, device=device)
        has = eligible.any(-1)
        left = torch.where(eligible[:, 0], P[:, :, 0], float('inf')).argmin(-1)
        right = torch.where(eligible[:, 1], P[:, :, 0], -float('inf')).argmax(-1)
        hit = torch.stack((left, right), dim=1)
        contact = C.gather(1, hit[..., None].expand(-1, -1, 3))
        X = C[:, None].expand(-1, 2, -1, -1)
        D = X - contact[:, :, None]
        dx = D[..., 0].abs()
        radius2 = D[..., 1:].square().sum(-1)
        layer = eligible & cmask & (dx <= capture[:, None, None])
        layer &= radius2 <= 0.012 ** 2
        eps = 128 * np.finfo(float).eps
        near_layer = (eligible & cmask &
                      (((dx - capture[:, None, None]).abs() <= eps * capture[:, None, None]) |
                       ((radius2 - 0.012 ** 2).abs() <= eps * 0.012 ** 2))).any(-1)
        w = torch.where(layer, p[:, None], 0.)
        count = layer.sum(-1)
        mass = w.sum(-1)
        _, (eig, vec) = _covariance(X, w)
        fitted = (count >= 4) & (mass > 1e-12) & (eig[..., 1] > 1e-9)
        normal = vec[..., 0]
        norm = torch.linalg.vector_norm(N, dim=-1)
        weight = w * cw.transpose(1, 2).clamp(0., 1.) * (norm[:, None] > 0.5)
        wm = weight.sum(-1)
        eff = wm.square() / weight.square().sum(-1).clamp_min(1e-12)
        use_rich = fitted & rich[:, None] & (eff >= 4) & (wm > 1e-9)
        nr = N / norm[:, :, None].clamp_min(1e-8)
        NN = nr[:, None].expand(-1, 2, -1, -1)
        matrix = (NN * weight[..., None]).transpose(-1, -2) @ NN
        matrix /= torch.where(wm > 0, wm, torch.ones_like(wm))[..., None, None]
        neig, nvec = torch.linalg.eigh(matrix)
        normal = torch.where(use_rich[..., None], nvec[..., -1], normal)
        out = [t.cpu().numpy() for t in (contact, has, normal, fitted, count, use_rich,
                                       (weight != 0).sum(-1), eig, neig, eff, wm, mass,
                                       near_layer, ((norm - 0.5).abs() <= eps * 0.5).any(-1), near_pad)]
    contacts, has, normals, fitted, counts, use_rich, nr_counts, eig, neig, eff, wm, mass, near_layer, near_norm, near_pad = out
    for i, row in enumerate(pending):
        backend_counts['mask_boundary_rows'] += int(near_pad[i])
        # Eigendirections in repeated eigenspaces are backend-dependent. The
        # CPU reference decides these rows and boundaries of discrete guards.
        ambiguity = fitted[i] & ~use_rich[i] & _ambiguous_eigenvalues(eig[i])
        ambiguity |= use_rich[i] & _ambiguous_eigenvalues(neig[i], True)
        near = _near(eig[i, :, 1], 1e-9) | _near(mass[i], 1e-12)
        if jobs[i][8]:
            near |= _near(eff[i], 4.) | _near(wm[i], 1e-9)
        if np.any(ambiguity | near | near_layer[i]) or near_pad[i] or (jobs[i][8] and near_norm[i]):
            cpu(row)
            continue
        contact = contacts[i].copy()
        contact[~has[i]] = np.nan
        normal = normals[i].copy()
        normal[~fitted[i]] = np.nan
        angles = [math.degrees(math.acos(min(1., abs(float(n[0]))))) if ok else float('nan')
                  for n, ok in zip(normal, fitted[i])]
        found = all(np.isfinite(angles))
        demand = max(math.tan(math.radians(a)) for a in angles) if found else float('inf')
        if found and any(bool(_near(demand, f - 1e-9)) for f in FRICTION_LIST):
            cpu(row)
            continue
        mu = smallest_friction_ge(demand) if found else None
        result = dict(row['res'])
        result.update(contacts=contact, jaw_alpha=angles, jaw_normals=normal,
                      jaw_found=[bool(np.all(np.isfinite(c))) for c in contact],
                      found=bool(found and mu is not None), mu=float(mu) if mu is not None else -1.,
                      panda_capture_radius=jobs[i][7],
                      contact_geometry='raw_anchor_corrected_layer_rich_normals' if jobs[i][8] else 'raw_anchor_corrected_layer_PCA',
                      rich_counts={'corrected_points_used': int(counts[i][fitted[i]].sum()),
                                   'predicted_normals_used': int(nr_counts[i][use_rich[i]].sum()),
                                   'contact_weights_used': int(nr_counts[i][use_rich[i]].sum()),
                                   'normal_fallbacks': int((fitted[i] & ~use_rich[i]).sum()) if jobs[i][8] else 0})
        row['res'] = result
        backend_counts['contacts_gpu_rows'] += 1
    return rows


def patch_batch(rows, results, sign, device='cuda', completion=True, gpu_masks=True, completion_fn=None):
    """Mutate aligned ScoreResults for tier 1 only; caller applies visibility.

    Rows use the existing selected corrected/keep_prob/contact_weight arrays.
    Completion filtering/mass is delegated to the unchanged completion_points.
    """
    from panda_contact import pad_masks
    from prob_patch import (completion_points, SIGMA_M, BOX_M, MASS_REF,
                            SPREAD_REF_M, ROBUST_TAU_M, IRLS_ITERS)
    from rich_contact import rich_patch_score, MARGIN_SCALES
    if completion_fn is not None:
        completion_points = completion_fn
    torch = _torch()
    if len(rows) != len(results):
        raise ValueError('rows and results must be aligned')
    jobs, pending = [], []
    for row, base in zip(rows, results):
        if 'invalid' in row or base.info.get('tier') != 1:
            continue
        C = np.asarray(row['corrected'], float).reshape(-1, 3)
        p = np.asarray(row['keep_prob'], float).reshape(-1)
        cw = np.asarray(row['contact_weight'], float).reshape(-1, 2)
        margins = np.asarray(row['pred']['candidate_margin'], float).reshape(5)
        if len(C) != len(p) or cw.shape != (len(C), 2) or not np.all(np.isfinite(margins)):
            raise ValueError('Rich patch input is inconsistent')
        virtual = completion_points(row['pred'], C, p, sign) if completion else None
        X, mult, rp, rcw = C, np.ones(len(C)), p, cw
        n_virtual = 0
        if virtual is not None and len(virtual[0]) and virtual[2] > 0:
            V, confidence, mass = virtual
            X = np.concatenate([X, V])
            mult = np.concatenate([mult, np.full(len(V), mass)])
            rp = np.concatenate([rp, confidence])
            rcw = np.concatenate([rcw, np.ones((len(V), 2))])
            n_virtual = len(V)
        contacts = np.asarray(row['res']['contacts'], float).reshape(2, 3)
        angles = row['res']['jaw_alpha']
        capture = float(row['res']['panda_capture_radius'])
        if not all(np.all(np.isfinite(a)) for a in (X, mult, rp, rcw)) or not np.isfinite(capture):
            rich_patch_score(base, row['res'], C, p, cw, margins, virtual)
            backend_counts['patch_cpu_fallback_rows'] += 1
            continue
        masks = np.stack(pad_masks(X), axis=1) if not gpu_masks else None
        jobs.append((X, rp, rcw, masks, margins, angles, n_virtual, virtual, mult, contacts, capture))
        pending.append((row, base))
    if not jobs:
        return results
    with torch.no_grad():
        points = _pack([j[0] for j in jobs], device)
        lengths = _length_mask([j[0] for j in jobs], device)
        X = points[:, None].expand(-1, 2, -1, -1)
        rel = (_pack([j[1] for j in jobs], device)[..., None] *
               _pack([j[2] for j in jobs], device)).clamp(0., 1.).transpose(1, 2)
        if gpu_masks:
            use, near_pad = _pad_masks_gpu(points, lengths)
        else:
            use = _pack([j[3] for j in jobs], device, True).transpose(1, 2)
            near_pad = torch.zeros(len(jobs), dtype=torch.bool, device=device)
        contacts = torch.as_tensor(np.stack([j[9] for j in jobs]), dtype=torch.float64, device=device)
        finite = torch.isfinite(contacts).all(-1)
        mid = torch.where(finite.all(-1), contacts[..., 0].mean(-1), 0.)
        capture = torch.tensor([j[10] for j in jobs], dtype=torch.float64, device=device)
        d = X - contacts[..., None, :]
        box = torch.as_tensor(BOX_M, dtype=torch.float64, device=device)
        sigma = torch.as_tensor(SIGMA_M, dtype=torch.float64, device=device)
        eps = 128 * np.finfo(float).eps
        near_selection = (((d.abs() - box).abs() <= eps * box).any(-1) |
                          ((d[..., 0].abs() - capture[:, None, None]).abs() <= eps * capture[:, None, None]) |
                          ((points[..., 0] - mid[:, None]).abs() <= eps * mid[:, None].abs().clamp_min(1e-30))[:, None])
        near_selection = (near_selection & use).any(-1).any(-1)
        use &= (d.abs() <= box).all(-1)
        use &= d[..., 0].abs() <= capture[:, None, None]
        use[:, 0] &= points[..., 0] <= mid[:, None]
        use[:, 1] &= points[..., 0] >= mid[:, None]
        use &= finite[..., None]
        safe_d = torch.where(use[..., None], d, 0.)
        K = torch.exp(-0.5 * (safe_d / sigma).square().sum(-1))
        K *= _pack([j[8] for j in jobs], device)[:, None]
        K = torch.where(use, K, 0.)
        count = use.sum(-1)
        kmass = K.sum(-1)
        w0 = rel * K
        pmass = w0.sum(-1)
        active = (count >= 4) & (kmass >= 1e-9) & (pmass >= 1e-9)
        initially_active = active.clone()
        w = w0.clone()
        eig = torch.zeros((len(jobs), 2, 3), dtype=torch.float64, device=device)
        normal = torch.zeros_like(eig)
        ambiguous = torch.zeros_like(active)
        near_break = torch.zeros_like(active)
        for _ in range(IRLS_ITERS):
            # Mask inactive patches before eig and retain their last IRLS fit
            # after the reference's early-break guard fires.
            step_w = torch.where(active[..., None], w, 0.)
            center, (values, vectors) = _covariance(X, step_w)
            eig = torch.where(active[..., None], values, eig)
            normal = torch.where(active[..., None], vectors[..., 0], normal)
            scale = values.abs().amax(-1).clamp_min(1e-30)
            ambiguous |= active & ((values[..., 1] - values[..., 0]) <= 128 * np.finfo(float).eps * scale)
            residual = ((X - center[..., None, :]) * normal[..., None, :]).sum(-1).abs()
            next_w = w0 / (1. + (residual / ROBUST_TAU_M).square())
            w = torch.where(active[..., None], next_w, w)
            mass = w.sum(-1)
            near_break |= active & ((mass - 1e-12).abs() <= 128 * np.finfo(float).eps * 1e-12)
            active &= mass >= 1e-12
        n_eff = pmass.square() / w0.square().sum(-1).clamp_min(1e-12)
        valid = initially_active & (n_eff >= 4.)
        spread = eig[..., 1].clamp_min(0.).sqrt()
        S = (pmass / kmass.clamp_min(1e-300)) * (kmass / MASS_REF).clamp_max(1.)
        S *= (spread / SPREAD_REF_M).clamp_max(1.)
        S = torch.where(valid, S, 0.)
        support = S.amin(-1)
        # Scalar trig preserves the reference math.radians/tan rounding;
        # its batched multiplication/gating/ranking remains on GPU.
        mu_star = torch.tensor([max(math.tan(math.radians(a)) for a in j[5]) for j in jobs],
                               dtype=torch.float64, device=device)
        geometric = support * (1.1 - mu_star).clamp(0., 0.9)
        margins_gpu = torch.as_tensor(np.stack([j[4] for j in jobs]), dtype=torch.float64, device=device)
        scales = torch.as_tensor(MARGIN_SCALES, dtype=torch.float64, device=device)
        bottleneck = torch.asinh(margins_gpu / scales).amin(-1)
        gate = 1. / (1. + torch.exp(-bottleneck.clamp(-20., 20.)))
        quality = geometric * gate
        out = [t.cpu().numpy() for t in (S, valid, n_eff, kmass, pmass, ambiguous, near_break,
                                       near_pad, near_selection, support, mu_star, geometric, bottleneck, gate, quality)]
    S, valid, n_eff, kmass, pmass, ambiguous, near_break, near_pad, near_selection, support, mu_star, geometric, bottleneck, gate, quality = out
    for i, (row, base) in enumerate(pending):
        backend_counts['mask_boundary_rows'] += int(near_pad[i])
        if np.any(ambiguous[i] | near_break[i] | _near(n_eff[i], 4.) |
                  _near(kmass[i], 1e-9) | _near(pmass[i], 1e-9)) or near_pad[i] or near_selection[i]:
            rich_patch_score(base, row['res'], row['corrected'], row['keep_prob'],
                             row['contact_weight'], jobs[i][4], jobs[i][7])
            backend_counts['patch_cpu_fallback_rows'] += 1
            continue
        margins, angles, n_virtual = jobs[i][4:7]
        base.score = 3. + float(quality[i])
        base.info.update(patch_rank='rich_contact_margin_v1', patch_Q=float(quality[i]),
                         patch_mu=float(mu_star[i]), patch_support=float(support[i]), patch_virtual=n_virtual,
                         patch_degenerate=[not bool(v) for v in valid[i]],
                         predicted_margins=margins.tolist(), normalized_margin_bottleneck=float(bottleneck[i]),
                         margin_gate=float(gate[i]), geometric_quality=float(geometric[i]))
        backend_counts['patch_gpu_rows'] += 1
    return results

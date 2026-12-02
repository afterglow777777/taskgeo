"""FP64 batched SOR + quadratic MLS with the original CPU neighbour queries.

Input arrays have already passed the planner's unchanged 2 mm voxel stage.
No voxel, denoise parameter, surface model, or collision threshold is changed.
CUDA linear algebra is mathematically equivalent, not promised bitwise equal
to NumPy LAPACK.  Deployment must compare coordinates and final decisions.
"""
import numpy as np
from scipy.spatial import cKDTree

from realcad.common import denoise as _cpu_denoise


def denoise_batch(arrays, device='cuda', chunk_size=4096):
    """Apply original SOR(k20,std2), then MLS(k24,order2), on ragged arrays.

    Neighbour distances/indices use original cKDTree ordering.  CUDA performs
    SOR reductions, Gaussian weighting, PCA, polynomial construction, regularized
    6x6 solves, and projection.  A fresh MLS tree is built after SOR.  Any SOR
    threshold ambiguity or unstable PCA eigenspace sends the entire original
    array through original CPU denoise.  Statistics describe those fallbacks.
    """
    arrays = [np.asarray(P, float) for P in arrays]
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    stats = {'arrays': len(arrays), 'sor_boundary_fallback_arrays': 0,
             'mls_degenerate_fallback_arrays': 0, 'mls_gpu_points': 0}
    denoise_batch.last_stats = stats
    if str(device) == 'cpu':
        return [_cpu_denoise(P) for P in arrays]
    if not arrays:
        return []
    results = [None] * len(arrays)
    kept = [None] * len(arrays)
    sor_ids, sor_distances = [], []
    for i, P in enumerate(arrays):
        if not np.all(np.isfinite(P)):
            results[i] = _cpu_denoise(P)
        elif len(P) <= 21:
            kept[i] = P
        else:
            d, _ = cKDTree(P).query(P, k=21)
            sor_ids.append(i)
            sor_distances.append(d[:, 1:])
    # Empty/short/nonfinite arrays can complete without importing Torch.
    if not sor_ids:
        for i, P in enumerate(kept):
            if P is not None:
                results[i] = P.copy()
        return results

    import torch
    distance = torch.as_tensor(np.concatenate(sor_distances), dtype=torch.float64, device=device)
    owner_np = np.repeat(np.arange(len(sor_ids)), [len(d) for d in sor_distances])
    owner = torch.as_tensor(owner_np, dtype=torch.int64, device=device)
    count = torch.as_tensor([len(d) for d in sor_distances], dtype=torch.float64, device=device)
    md = distance.mean(dim=1)
    means = torch.zeros(len(sor_ids), dtype=torch.float64, device=device)
    means.index_add_(0, owner, md)
    means /= count
    variance = torch.zeros_like(means)
    variance.index_add_(0, owner, (md - means[owner]) ** 2)
    threshold = means + 2. * torch.sqrt(variance / count)
    keep = (md <= threshold[owner]).cpu().numpy()
    md_np, threshold_np = md.cpu().numpy(), threshold.cpu().numpy()
    start = 0
    for j, i in enumerate(sor_ids):
        n = len(arrays[i])
        # This margin selects whole-array CPU reevaluation only.  The actual
        # SOR acceptance comparison above remains md <= mean + 2*std(ddof=0).
        tolerance = 256. * np.finfo(np.float64).eps * max(1., float(np.max(np.abs(md_np[start:start + n])))) * max(1, n)
        if np.any(np.abs(md_np[start:start + n] - threshold_np[j]) <= tolerance):
            results[i] = _cpu_denoise(arrays[i])
            stats['sor_boundary_fallback_arrays'] += 1
        else:
            kept[i] = arrays[i][keep[start:start + n]]
        start += n
    del distance, owner, count, md, means, variance, threshold

    # Each row here is one original point's MLS plane/polynomial problem.
    # Concatenation permits unrelated windows to share batched GPU linalg.
    mls_ids, centers, neighbours, distances, owners = [], [], [], [], []
    for i, P in enumerate(kept):
        if P is None:
            continue
        if len(P) < 24:
            results[i] = P.copy()
            continue
        d, idx = cKDTree(P).query(P, k=24)
        mls_ids.append(i)
        centers.append(P)
        neighbours.append(P[idx])
        distances.append(d)
        owners.append(np.full(len(P), i, dtype=np.int64))
    if not mls_ids:
        return results
    all_P = np.concatenate(centers)
    all_Q = np.concatenate(neighbours)
    all_d = np.concatenate(distances)
    all_owner = np.concatenate(owners)
    projected = np.empty_like(all_P)
    fallback = set()
    eye = torch.eye(6, dtype=torch.float64, device=device)[None]
    for start in range(0, len(all_P), chunk_size):
        end = min(start + chunk_size, len(all_P))
        P = torch.as_tensor(all_P[start:end], dtype=torch.float64, device=device)
        Q = torch.as_tensor(all_Q[start:end], dtype=torch.float64, device=device)
        d = torch.as_tensor(all_d[start:end], dtype=torch.float64, device=device)
        h = torch.clamp(d[:, -1], min=1e-9)
        w = torch.exp(-(d / h[:, None]) ** 2)
        wsum = w.sum(dim=1, keepdim=True)
        mu = (w[..., None] * Q).sum(dim=1) / wsum
        Qc = Q - mu[:, None, :]
        C = torch.einsum('nk,nki,nkj->nij', w, Qc, Qc) / wsum[..., None]
        values, V = torch.linalg.eigh(C)
        # Repeated/near-repeated eigenvalues permit basis rotations, and the
        # polynomial ridge is not invariant to arbitrary tangent rotations.
        # These rows are reevaluated with original NumPy, not approximated.
        eigen_scale = torch.clamp(torch.max(torch.abs(values), dim=1).values, min=1e-30)
        gap = torch.min(values[:, 1:] - values[:, :-1], dim=1).values
        unstable = gap <= 1e-8 * eigen_scale
        fallback.update(all_owner[start:end][unstable.cpu().numpy()].tolist())
        nrm, e1, e2 = V[:, :, 0], V[:, :, 2], V[:, :, 1]
        u = torch.einsum('nki,ni->nk', Qc, e1)
        v = torch.einsum('nki,ni->nk', Qc, e2)
        t = torch.einsum('nki,ni->nk', Qc, nrm)
        A = torch.stack((torch.ones_like(u), u, v, u * u, u * v, v * v), dim=-1)
        AtW = A * w[..., None]
        M = torch.einsum('nki,nkj->nij', AtW, A)
        trace = M.diagonal(dim1=1, dim2=2).sum(dim=1)
        M = M + eye * (1e-12 + 1e-9 * trace[:, None, None])
        b = torch.einsum('nki,nk->ni', AtW, t)
        c = torch.linalg.solve(M, b[..., None])[..., 0]
        pc = P - mu
        up = torch.einsum('ni,ni->n', pc, e1)
        vp = torch.einsum('ni,ni->n', pc, e2)
        ap = torch.stack((torch.ones_like(up), up, vp, up * up, up * vp, vp * vp), dim=-1)
        tp = torch.einsum('ni,ni->n', ap, c)
        out = mu + up[:, None] * e1 + vp[:, None] * e2 + tp[:, None] * nrm
        out_np = out.cpu().numpy()
        nonfinite = ~np.all(np.isfinite(out_np), axis=1)
        fallback.update(all_owner[start:end][nonfinite].tolist())
        projected[start:end] = out_np
        stats['mls_gpu_points'] += end - start
    start = 0
    for i in mls_ids:
        n = len(kept[i])
        if i in fallback:
            results[i] = _cpu_denoise(arrays[i])
            stats['mls_degenerate_fallback_arrays'] += 1
        else:
            results[i] = projected[start:start + n].copy()
        start += n
    return results

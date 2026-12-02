"""Frozen SOR+MLS functions extracted without unrelated evaluation imports."""
import numpy as np
from scipy.spatial import cKDTree

DENOISE_PARAMS = {'method': 'statistical_outlier_removal + MLS(poly order 2)',
                  'sor_k': 20, 'sor_std_ratio': 2.0,
                  'mls_k': 24, 'mls_poly_order': 2,
                  'mls_weight': 'gaussian, h = distance to the k-th neighbour'}

def statistical_outlier_removal(P, k=DENOISE_PARAMS['sor_k'],
                                std_ratio=DENOISE_PARAMS['sor_std_ratio']):
    """PCL/Open3D StatisticalOutlierRemoval: drop points whose mean distance
    to their k nearest neighbours exceeds mean + std_ratio * std."""
    P = np.asarray(P, float)
    if len(P) <= k + 1:
        return P, np.ones(len(P), bool)
    d, _ = cKDTree(P).query(P, k=k + 1)
    md = d[:, 1:].mean(1)
    keep = md <= md.mean() + std_ratio * md.std()
    return P[keep], keep

def mls_project(P, k=DENOISE_PARAMS['mls_k'], order=DENOISE_PARAMS['mls_poly_order']):
    """Moving-least-squares projection (PCL MovingLeastSquares, projection
    method SIMPLE): per point, Gaussian-weighted PCA plane of its k nearest
    neighbours, weighted polynomial height fit of the given order in that
    plane's frame, point projected onto the polynomial."""
    P = np.asarray(P, float)
    n = len(P)
    if n < max(k, 8):
        return P.copy()
    d, idx = cKDTree(P).query(P, k=k)
    Q = P[idx]                                            # (n,k,3)
    h = np.maximum(d[:, -1], 1e-9)
    w = np.exp(-(d / h[:, None]) ** 2)                    # (n,k)
    wsum = w.sum(1, keepdims=True)
    mu = (w[..., None] * Q).sum(1) / wsum                 # (n,3)
    Qc = Q - mu[:, None, :]
    C = np.einsum('nk,nki,nkj->nij', w, Qc, Qc) / wsum[..., None]
    _, V = np.linalg.eigh(C)                              # ascending
    nrm, e1, e2 = V[:, :, 0], V[:, :, 2], V[:, :, 1]
    u = np.einsum('nki,ni->nk', Qc, e1)
    v = np.einsum('nki,ni->nk', Qc, e2)
    t = np.einsum('nki,ni->nk', Qc, nrm)
    if order >= 2:
        A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
    else:
        A = np.stack([np.ones_like(u), u, v], -1)
    AtW = A * w[..., None]
    M = np.einsum('nki,nkj->nij', AtW, A)
    M += np.eye(M.shape[-1])[None] * (1e-12 + 1e-9 * np.trace(M, axis1=1, axis2=2)[:, None, None])
    b = np.einsum('nki,nk->ni', AtW, t)
    c = np.linalg.solve(M, b[..., None])[..., 0]
    pc = P - mu
    up = np.einsum('ni,ni->n', pc, e1)
    vp = np.einsum('ni,ni->n', pc, e2)
    if order >= 2:
        ap = np.stack([np.ones_like(up), up, vp, up * up, up * vp, vp * vp], -1)
    else:
        ap = np.stack([np.ones_like(up), up, vp], -1)
    tp = np.einsum('ni,ni->n', ap, c)
    return mu + up[:, None] * e1 + vp[:, None] * e2 + tp[:, None] * nrm

def denoise(P):
    """The standard-denoise baseline: SOR then MLS (parameters: DENOISE_PARAMS)."""
    kept, _ = statistical_outlier_removal(P)
    return mls_project(kept)

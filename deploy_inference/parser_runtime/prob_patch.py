"""Probability-aware contact-patch scorer (extension of
graspnet_bench/patch_rank.py:score_patch, which is left untouched).

What patch_rank.score_patch already does (kept): anchors are the official
jaw contacts; every raw observed window point enters with its continuous
TaskGeo keep_prob p as a weight (no threshold); p-weighted plane normal ->
patch mu; p-weighted support.

What this extension changes:
  * K: anisotropic finger-pad kernel instead of an isotropic 6 mm ball --
    Gaussian with sigma (closing, pad-width, approach) = (5, 7, 10) mm (the
    same kernel the compact region selector uses), truncated to the pad box
    |dx|<=10, |dy|<=10, |dz|<=16 mm around the jaw's official contact, and to
    the jaw's own side of the contact midpoint.
  * Robust plane: IRLS weighted PCA, weights p*K*1/(1+(r/1mm)^2), 3 passes.
  * mu_j from the robust p-weighted normal alone:
      mu_j = sqrt(1-n_x^2)/|n_x|   (n_x: normal . closing axis).
  * Support S_j = (sum p K / sum K) * min(1, sum K / 6) * min(1, spread/2 mm)
    (mean relevance under the pad kernel, with the kernel sample-mass and
    in-plane-extent guards used by gpu_kernel / patch_rank).
  * Optional completion (TaskGeo source-1 points): only those within 8 mm of
    an observed point; each counts as a fractional sample s with relevance
    c (its confidence), s = min(1, 0.2 * sum(p_obs) / sum(c)); contact
    geometry only -- never collision, never tier.
  * Candidate quality: mu* = max_j mu_j, S = min_j S_j,
      Q = S * clip(1.1 - mu*, 0, 0.9)          in [0, 0.9]
    Tier-1 score = 3 + Q (visibility then scales Q by 1-occ as for every
    other tier-1 score). A degenerate jaw patch (< 4 effective points or
    zero mass) gives S_j = 0 and mu_j = tan(official angle).
"""
import math

import numpy as np
from scipy.spatial import cKDTree
from rgi_geometry import pad_masks, SCALE, CAPTURE_DEFAULT

SIGMA_M = np.array([0.005, 0.007, 0.010]) * SCALE
BOX_M = np.array([0.010, 0.010, 0.016]) * SCALE
MASS_REF = 6.0
SPREAD_REF_M = 0.002 * SCALE
ROBUST_TAU_M = 0.001 * SCALE
IRLS_ITERS = 3
VIRTUAL_NEAR_M = 0.008 * SCALE
VIRTUAL_MASS_CAP = 0.2


def completion_points(prediction, raw_points, keep_prob, sign):
    """(V, c, s): TaskGeo virtual points (our grasp frame) near the
    observation, their confidences, and the fractional sample weight s."""
    src = np.asarray(prediction.get("source", []), dtype=float).reshape(-1)
    pts = np.asarray(prediction.get("points", np.zeros((0, 3))), dtype=float).reshape(-1, 3) * sign
    conf = np.asarray(prediction.get("conf", np.ones(len(pts))), dtype=float).reshape(-1)
    if len(src) != len(pts) or len(conf) != len(pts) or not len(raw_points):
        return np.zeros((0, 3)), np.zeros(0), 0.0
    V, c = pts[src >= 0.5], np.clip(conf[src >= 0.5], 0.0, 1.0)
    if len(V):
        near = cKDTree(raw_points).query(V, k=1)[0] <= VIRTUAL_NEAR_M
        V, c = V[near], c[near]
    if not len(V) or c.sum() <= 0:
        return np.zeros((0, 3)), np.zeros(0), 0.0
    s = min(1.0, VIRTUAL_MASS_CAP * float(np.clip(keep_prob, 0, 1).sum()) / float(c.sum()))
    return V, c, s


def _jaw_patch(X, rel, mult, contact, side, mid, original_angle, capture_radius):
    """X points, rel relevance p (or c), mult sample multiplicity (1 or s)."""
    fallback_mu = math.tan(math.radians(original_angle)) if np.isfinite(original_angle) else float("inf")
    if not np.all(np.isfinite(contact)):
        return {"mu": fallback_mu, "S": 0.0, "degenerate": True}
    d = X - contact
    use = np.all(np.abs(d) <= BOX_M, axis=1)
    use &= pad_masks(X)[side]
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
        C = ((P - m) * w[:, None]).T @ (P - m) / w.sum()
        eig, vec = np.linalg.eigh(C)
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


def score_prob_patch(base, raw, points, keep_prob, virtual=None):
    """Replace a tier-1 official score by 3 + Q (see module docstring).
    `virtual` = (V, c, s) from completion_points or None."""
    if base.info.get("tier") != 1:
        return base
    contacts = np.asarray(raw.get("contacts", np.full((2, 3), np.nan)), dtype=float).reshape(2, 3)
    angles = raw.get("jaw_alpha", [float("nan"), float("nan")])
    X = np.asarray(points, dtype=float).reshape(-1, 3)
    rel = np.asarray(keep_prob, dtype=float).reshape(-1)
    if len(rel) != len(X):
        raise ValueError("keep_prob must align with every raw observed point")
    mult = np.ones(len(X))
    n_virtual = 0
    if virtual is not None and len(virtual[0]) and virtual[2] > 0:
        V, c, s = virtual
        X = np.concatenate((X, V), axis=0)
        rel = np.concatenate((rel, c))
        mult = np.concatenate((mult, np.full(len(V), float(s))))
        n_virtual = int(len(V))
    mid = float((contacts[0, 0] + contacts[1, 0]) / 2) if np.all(np.isfinite(contacts[:, 0])) else 0.0
    capture_radius = float(raw.get("panda_capture_radius", CAPTURE_DEFAULT))
    jaws = [_jaw_patch(X, rel, mult, contacts[j], j, mid, angles[j],
                       capture_radius) for j in (0, 1)]
    mu_star = max(j["mu"] for j in jaws)
    S = min(j["S"] for j in jaws)
    Q = float(S * np.clip(1.1 - mu_star, 0.0, 0.9))
    base.score = 3.0 + Q
    base.info.update(patch_rank="prob_patch_v2", patch_mu=float(mu_star), patch_support=float(S),
                     patch_Q=Q, patch_virtual=n_virtual,
                     patch_degenerate=[bool(j["degenerate"]) for j in jaws])
    return base

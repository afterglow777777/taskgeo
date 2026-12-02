#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ferrari–Canny grasp stability and contact mechanics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, cKDTree

try:
    from scipy.spatial import QhullError
except ImportError:      # pragma: no cover
    from scipy.spatial.qhull import QhullError


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
PLA_PROPS = {
    "E_Pa": 3.5e9,
    "nu": 0.36,           # Poisson's ratio 0.35–0.36
    "shore_D": 80,        # Shore D 78–88 / Rockwell 85–88R

    # 0.30±0.04 (ball-on-disc)、0.24 (SAE 1020)。

    "mu_range": (0.24, 0.67),
    "mu_default": 0.4,
}


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
@dataclass
class Criteria:
    """Thresholds and material parameters for the grasp certificate."""


    jaw_max_m: float = 0.140
    jaw_min_m: float = 0.001


    mu: float = PLA_PROPS["mu_default"]
    cone_edges: int = 8


    pad_E_Pa: float = PLA_PROPS["E_Pa"]
    pad_nu: float = PLA_PROPS["nu"]
    pad_radius_m: float = 0.010
    pad_kappa: float = 0.0
    pad_conformal: bool = False
    grip_force_N: float = 20.0
    object_rigid: bool = True


    curv_k: int = 40





    tilt_delta_max_deg: float = 15.0
    area_min_ratio: float = 0.50       # Lower-bound check.
    area_min_m2: float = 4.0e-6
    contact_probe_r_m: float = 0.006






    contact_tolerance_m: float = 3.0e-4

    pad_cell_m: float = 5.0e-4

    pad_cell_spacing_factor: float = 1.5


    require_force_closure: bool = True

    def theta_mu_deg(self) -> float:
        return math.degrees(math.atan(self.mu))

    @property
    def antipodal_max_deg(self) -> float:
        """Antipodal tolerance of two friction-cone half angles."""
        return 2.0 * self.theta_mu_deg()

    def E_star(self) -> float:
        """Effective elastic modulus for the deforming pad and object."""
        e = self.pad_E_Pa / (1.0 - self.pad_nu ** 2)
        if not self.object_rigid:
            e *= 0.5
        return e


DEFAULT = Criteria()


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def orient_consistently(P, N, k=12, reference=None, return_components=False):
    """Propagate consistent surface-normal orientation along the k-nearest-neighbor graph."""
    P = np.asarray(P, dtype=np.float64)
    N = np.array(N, dtype=np.float64, copy=True)
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    visited = np.zeros(len(P), dtype=bool)




    comp = np.full(len(P), -1, dtype=np.int64)
    n_comp = 0
    for seed in range(len(P)):
        if visited[seed]:
            continue
        visited[seed] = True
        comp[seed] = n_comp
        stack = [seed]
        while stack:
            i = stack.pop()
            for j in idx[i]:
                j = int(j)
                if visited[j]:
                    continue
                if N[j] @ N[i] < 0:
                    N[j] *= -1.0
                visited[j] = True
                comp[j] = n_comp
                stack.append(j)
        n_comp += 1



    #




    if n_comp > 1:
        for c in range(n_comp):
            m = comp == c
            if np.einsum("ij,ij->i", N[m], P[m] - P[m].mean(axis=0)).mean() < 0:
                N[m] = -N[m]
    elif reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        if np.einsum("ij,ij->i", N, P - ref).mean() < 0:
            N = -N



    return (N, comp) if return_components else N


def estimate_normals(P, k=24, inward_reference=None, consistent=True):
    """Estimate normals from the smallest PCA direction in each local neighborhood."""
    P = np.asarray(P, dtype=np.float64)
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    Q = P[idx]                                   # (N, k, 3)
    Qc = Q - Q.mean(axis=1, keepdims=True)

    C = np.einsum("nki,nkj->nij", Qc, Qc)
    w, v = np.linalg.eigh(C)
    N = v[:, :, 0]
    ref = P.mean(axis=0) if inward_reference is None else np.asarray(inward_reference)
    if consistent:


        N = orient_consistently(P, N, k=max(6, k // 2), reference=ref)
    d = P - ref
    apart = np.einsum("ij,ij->i", N, d) > 0
    if apart.mean() < 0.5:
        N = -N
    return N


def tangent_basis(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def cone_wrench_vertices(n, r, mu, m, tau_n_max=0.0):
    """Return wrench vertices for a soft-finger contact, including torsion about the contact normal."""
    u, v = tangent_basis(n)
    phi = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    tang = np.cos(phi)[:, None] * u[None, :] + np.sin(phi)[:, None] * v[None, :]
    f = -n[None, :] + mu * tang
    f = np.vstack([f, f])
    sgn = np.concatenate([np.ones(m), -np.ones(m)])[:, None]
    tau = np.cross(np.tile(r, (len(f), 1)), f) + sgn * max(tau_n_max, 0.0) * n[None, :]
    out = np.hstack([f, tau])
    return np.vstack([out, np.zeros(6)])


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def estimate_curvature(P, N, tree, i, k=40):
    """Fit a quadratic surface in the tangent plane and estimate local principal curvatures."""
    p, n = P[i], N[i]
    kk = min(k + 1, len(P))
    _, idx = tree.query(p, k=kk)
    idx = np.atleast_1d(idx)[np.atleast_1d(idx) != i]
    if len(idx):
        idx = idx[(N[idx] @ n) > 0.0]
    if len(idx) < 8:
        return 0.0, 0.0, 0.0
    Q = P[idx] - p
    u, v = tangent_basis(n)
    x, y, z = Q @ u, Q @ v, Q @ n
    A = np.stack([x * x, x * y, y * y], axis=1)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    a, b, c = (float(t) for t in coef)
    ev = np.linalg.eigvalsh(np.array([[2 * a, b], [b, 2 * c]]))





    k1, k2 = sorted((float(ev[0]), float(ev[1])), key=abs, reverse=True)
    rms = float(np.sqrt(np.mean((A @ coef - z) ** 2)))
    return k1, k2, rms


def hertz_contact(k1, k2, F_N, E_star, pad_radius_m, rms_m=None, pad_kappa=0.0):
    """Approximate Hertz contact between a pad and a curved surface."""
    ksum = k1 + k2 - 2.0 * pad_kappa
    if abs(ksum) <= 1e-6:
        return pad_radius_m, math.pi * pad_radius_m ** 2, float("inf")
    R_eff = 2.0 / abs(ksum)
    a = (3.0 * F_N * R_eff / (4.0 * E_star)) ** (1.0 / 3.0)
    a = min(a, pad_radius_m)
    return a, math.pi * a * a, R_eff


def torsion_limit_mu(a_m, mu):
    """Return the torsion limit for uniform pressure over a circular contact patch."""
    return (2.0 / 3.0) * mu * a_m


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
_DIR_CACHE = {}


def unit_directions(dim, n, seed=0):
    """Use Fibonacci sphere directions in 3D and normalized Gaussian directions otherwise."""
    key = (dim, n, seed)
    if key in _DIR_CACHE:
        return _DIR_CACHE[key]
    if dim == 3:
        i = np.arange(n) + 0.5
        phi = np.arccos(1.0 - 2.0 * i / n)
        theta = math.pi * (1.0 + 5.0 ** 0.5) * i
        d = np.stack([np.sin(phi) * np.cos(theta),
                      np.sin(phi) * np.sin(theta),
                      np.cos(phi)], axis=1)
    else:
        rng = np.random.default_rng(seed)
        d = rng.normal(size=(n, dim))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
    _DIR_CACHE[key] = d
    return d


def support_eps(pts, dim, n_dir=None):
    """Estimate the origin-centered convex-hull inradius by its minimum support value."""
    pts = np.asarray(pts, dtype=np.float64)
    n_dir = n_dir or (512 if dim == 3 else 4096)
    d = unit_directions(dim, n_dir)
    h = (pts @ d.T).max(axis=0)
    return float(h.min())


def hull_eps(pts):
    """Return the convex-hull inradius and origin-inside flag. Degenerate hulls have zero radius."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 4:
        return 0.0, False
    try:
        h = ConvexHull(pts)
    except QhullError:
        return 0.0, False
    eq = h.equations
    A, b = eq[:, :-1], eq[:, -1]
    na = np.linalg.norm(A, axis=1)
    dist = -b / np.maximum(na, 1e-15)
    inside = bool(np.all(b <= 1e-9))
    eps = float(dist.min()) if inside else 0.0
    return eps, inside


def wrench_interior(W):
    """Strict 6-D hull interior: full rank and a positive convex combination.

    Column scaling conditions the LP; it does not change membership.
    A positive coefficient for every vertex represents an interior point.
    """
    W = np.unique(np.asarray(W, dtype=float), axis=0)
    scale = np.maximum(np.max(np.abs(W), axis=0), 1e-12)
    V = W / scale
    if np.linalg.matrix_rank(V - V[0], tol=1e-9) < 6:
        return False
    n = len(V)
    c = np.r_[np.zeros(n), -1.0]
    eq = np.zeros((7, n + 1)); eq[:6, :n] = V.T; eq[6, :n] = 1
    ub = np.c_[-np.eye(n), np.ones(n)]
    sol = linprog(c, A_ub=ub, b_ub=np.zeros(n), A_eq=eq,
                  b_eq=np.r_[np.zeros(6), 1.0], bounds=(0, None), method="highs")
    return bool(sol.success and sol.x[-1] > 1e-8)


def pair_wrench_metrics(p1, p2, n1, n2, com, mu, m, char_len,
                        tau_n_max1=0.0, tau_n_max2=0.0, compute_6d=False, n_dir=256):
    """Coupled 6-D closure; projected support values are diagnostics only."""
    w1 = cone_wrench_vertices(n1, p1 - com, mu, m, tau_n_max1)
    w2 = cone_wrench_vertices(n2, p2 - com, mu, m, tau_n_max2)
    W = (w1[:, None, :] + w2[None, :, :]).reshape(-1, 6)
    Wn = W.copy(); Wn[:, 3:] /= max(char_len, 1e-12)
    out = {"eps_f": support_eps(W[:, :3], 3, n_dir),
           "eps_tau": support_eps(Wn[:, 3:], 3, n_dir),
           "force_closure": wrench_interior(Wn)}
    if compute_6d:
        out["eps6"], _ = hull_eps(Wn)
        try:
            out["volume6"] = float(ConvexHull(Wn).volume)
        except QhullError:
            out["volume6"] = 0.0
    return out


def contact_model(P, N, tree, i, crit):
    """Build the local contact mechanics model at point i."""
    k1, k2, rms = estimate_curvature(P, N, tree, i, crit.curv_k)
    pk = (k1 + k2) / 2.0 if crit.pad_conformal else crit.pad_kappa
    a, area, R_eff = hertz_contact(k1, k2, crit.grip_force_N,
                                   crit.E_star(), crit.pad_radius_m,
                                   pad_kappa=pk)
    return {
        "k1": k1, "k2": k2, "k_sum": k1 + k2,
        "a": a, "area": area, "R_eff": R_eff,
        "tau_n_max": torsion_limit_mu(a, crit.mu),
        "rms": rms,
    }


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def eval_pair(P, N, i, j, com, crit, char_len, tree, with_gws=True, patch_cache=None):
    """Evaluate a contact pair, returning None when the geometric prescreen fails."""
    p1, p2 = P[i], P[j]
    n1, n2 = N[i], N[j]
    d = p2 - p1
    L = float(np.linalg.norm(d))
    if L < 1e-9 or L < crit.jaw_min_m or L > crit.jaw_max_m:
        return None
    ax = d / L

    # Friction-cone check.
    cos1 = float(-ax @ n1)
    cos2 = float(ax @ n2)
    th_mu = math.atan(crit.mu)
    th1 = math.acos(np.clip(cos1, -1.0, 1.0))
    th2 = math.acos(np.clip(cos2, -1.0, 1.0))
    if th1 > th_mu + 1e-9 or th2 > th_mu + 1e-9:
        return None

    # Antipodal contact geometry.
    anti = math.degrees(math.acos(np.clip(-float(n1 @ n2), -1.0, 1.0)))
    if anti > crit.antipodal_max_deg:
        return None


    if patch_cache is not None:
        c1 = patch_cache[i]
        c2 = patch_cache[j]
    else:
        c1 = contact_model(P, N, tree, i, crit)
        c2 = contact_model(P, N, tree, j, crit)

    out = {
        "i": int(i), "j": int(j),
        "span_m": L,
        "theta1_deg": math.degrees(th1),
        "theta2_deg": math.degrees(th2),
        "antipodal_deg": anti,
        "axis": ax,




        "ref_point": 0.5 * (p1 + p2),
        "area1": c1["area"], "area2": c2["area"],
        "a1": c1["a"], "a2": c2["a"],
        "kappa1": c1["k1"], "kappa2": c2["k1"],
        "tau_n_max1": c1["tau_n_max"], "tau_n_max2": c2["tau_n_max"],
    }
    if with_gws:
        out.update(pair_wrench_metrics(p1, p2, n1, n2, out["ref_point"], crit.mu,
                                       crit.cone_edges, char_len,
                                       c1["tau_n_max"], c2["tau_n_max"]))
    return out


def passes_full_criteria(g, crit):
    """Apply the physical checks that remain after geometric prescreening."""
    fail = []
    if crit.require_force_closure and not g.get("force_closure", False):
        fail.append("no_force_closure")
    return (len(fail) == 0), fail


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def _prescreen(P, N, crit, n_search):
    """Vectorize the opening, friction-cone and antipodal prescreen."""
    Ntot = len(P)
    if n_search and n_search < Ntot:
        sel = np.linspace(0, Ntot - 1, n_search).astype(int)
    else:
        sel = np.arange(Ntot)
    Q, M = P[sel], N[sel]

    diff = Q[None, :, :] - Q[:, None, :]             # (n, n, 3) d = p_j - p_i
    L = np.linalg.norm(diff, axis=2)
    ok = (L >= max(crit.jaw_min_m, 1e-9)) & (L <= crit.jaw_max_m)
    with np.errstate(invalid="ignore", divide="ignore"):
        ax = diff / np.maximum(L, 1e-12)[:, :, None]
    cos1 = -np.einsum("ijk,ik->ij", ax, M)           # -ax · n_i
    cos2 = np.einsum("ijk,jk->ij", ax, M)            #  ax · n_j
    ct = math.cos(math.atan(crit.mu))
    ok &= (cos1 >= ct) & (cos2 >= ct)
    nidot = -np.einsum("ik,jk->ij", M, M)            # -n_i · n_j
    anti = np.degrees(np.arccos(np.clip(nidot, -1.0, 1.0)))
    ok &= (anti <= crit.antipodal_max_deg)
    ok &= np.triu(np.ones_like(ok, dtype=bool), 1)   # Remove duplicate samples.
    I, J = np.nonzero(ok)
    return sel, I, J, anti[I, J], L[I, J]


def feasible_grasps(P, N, crit=DEFAULT, com=None, n_search=1024,
                    max_pairs=600, with_gws=True, char_len=None):
    """Find all feasible grasps and characterize their contact regions."""
    P = np.asarray(P, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    com = P.mean(axis=0) if com is None else np.asarray(com)
    char_len = float(np.linalg.norm(P - com, axis=1).max()) if char_len is None else char_len
    tree = cKDTree(P)

    sel, I, J, anti, span = _prescreen(P, N, crit, n_search)
    n_pool = len(I)
    if n_pool > max_pairs:
        # Antipodal contact geometry.
        order = np.argsort(anti)[:max_pairs]
        I, J, anti, span = I[order], J[order], anti[order], span[order]


    patch_cache = {int(g): contact_model(P, N, tree, int(g), crit) for g in sel}

    feas, raw = [], []
    for a, b, ad, sp in zip(I, J, anti, span):
        gi, gj = int(sel[a]), int(sel[b])
        g = eval_pair(P, N, gi, gj, com, crit, char_len, tree,
                      with_gws=with_gws, patch_cache=patch_cache)
        if g is None:
            continue
        g["antipodal_deg"] = float(ad)
        raw.append(g)
        ok, fail = passes_full_criteria(g, crit)
        if ok:
            feas.append(g)
    feas.sort(key=lambda x: (-x.get("eps_f", 0.0), -x.get("eps_tau", 0.0)))

    best_tau = max(feas, key=lambda x: x.get("eps_tau", 0.0)) if feas else None

    mask = np.zeros(len(P), dtype=bool)
    for g in feas:
        mask[g["i"]] = True
        mask[g["j"]] = True
    return {
        "feasible": feas,
        "best_tau": best_tau,
        "eps_f_max": float(feas[0]["eps_f"]) if feas else 0.0,
        "eps_tau_max": float(best_tau["eps_tau"]) if best_tau else 0.0,
        "region_mask": mask,
        "pair_pool": n_pool,
        "raw_pairs": raw,
        "n_search_used": len(sel),
        "char_len": char_len,
    }


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
@dataclass
class GripperSpec:
    """Parallel-jaw gripper geometry for computing approach and collision constraints."""
    min_open_m: float = 0.001
    pad_depth_m: float = 0.022
    approach_distance_m: float = 0.060
    max_open_m: float = 0.140
    finger_length_m: float = 0.045
    finger_width_m: float = 0.022
    finger_thickness_m: float = 0.008
    clearance_m: float = 0.002




    check_closure_sweep: bool = True


    closure_sweep_tol_m: float = 0.0005
    collision_geometry: str = "swept_fingers"
    backbar_depth_m: float = 0.0


def approach_candidates(closing_axis, n=16):
    """Sample approach directions on the unit circle orthogonal to the closing axis."""
    u, v = tangent_basis(closing_axis)
    phi = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.cos(phi)[:, None] * u[None, :] + np.sin(phi)[:, None] * v[None, :]


def protection_for_grasp(gp, spec=None, contact_radius_m=None):
    """Single swept-volume definition shared by growth, labels and collision."""
    from rgi14_spec import protect_region
    spec = spec or GripperSpec()
    cfg = {"gripper": {"max_gap_mm": spec.max_open_m * 1000,
        "pad_width_mm": spec.finger_width_m * 1000,
        "pad_depth_mm": spec.pad_depth_m * 1000,
        "finger_thickness_mm": spec.finger_thickness_m * 1000,
        "finger_length_mm": spec.finger_length_m * 1000,
        "approach_distance_mm": spec.approach_distance_m * 1000,
        "opening_clearance_mm": spec.clearance_m * 1000,
        "collision_geometry": spec.collision_geometry,
        "backbar_depth_mm": spec.backbar_depth_m * 1000}}
    tcp, R = np.asarray(gp["tcp"]), np.asarray(gp["R"])
    contacts = [(np.asarray(gp[k]) - tcp) @ R for k in ("p1", "p2")] if "p1" in gp else None
    return protect_region(cfg, gp["jaw_width_m"], contacts,
        spec.finger_width_m / 4 if contact_radius_m is None else contact_radius_m)


def _finger_collision(P, tcp, closing, approach, jaw, spec):
    """Check approach and closure sweeps; allow only the final contact plane."""
    if not spec.min_open_m <= jaw <= spec.max_open_m:
        return True, 0.0
    R = np.column_stack([closing, np.cross(approach, closing), approach])
    L = (np.asarray(P) - tcp) @ R
    gp = {"tcp": tcp, "R": R, "jaw_width_m": jaw}
    envelope = protection_for_grasp(gp, spec)
    tol = spec.closure_sweep_tol_m
    for box in envelope.boxes:
        if box.name.startswith("closure") and not spec.check_closure_sweep:
            continue
        hit = box.mask(L)
        # Intended contact is at |x|=jaw/2. Never exempt approach obstacles.
        if box.name.startswith("closure") or box.name.startswith("finger"):
            hit &= np.abs(L[:, 0]) > jaw / 2 + tol
        if hit.any():
            return True, 0.0
    return False, spec.clearance_m


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------




PAD_SIDES = (-1, 1)


def _pad_frame(gp):
    return (np.asarray(gp["R"], dtype=np.float64),
            np.asarray(gp["tcp"], dtype=np.float64))


def pad_grid(spec, cell_m):
    """Cell centres tiling the pad footprint exactly.

    The footprint is |y| <= finger_width/2, |z| <= pad_depth/2. The cell count
    per axis is round(extent / cell_m) (>= 1) and the cell size is re-derived
    from it, so cells tile the footprint without spilling past the pad edge.
    Returns (y_centres, z_centres, cell_y, cell_z).
    """
    hy, hz = spec.finger_width_m / 2.0, spec.pad_depth_m / 2.0
    ny = max(1, int(round(2 * hy / cell_m)))
    nz = max(1, int(round(2 * hz / cell_m)))
    cy, cz = 2 * hy / ny, 2 * hz / nz
    return (-hy + (np.arange(ny) + 0.5) * cy, -hz + (np.arange(nz) + 0.5) * cz, cy, cz)


def pad_heightmap_from_field(value_fn, gp, spec, side, cell_m=5e-4, step_m=1e-4,
                             sub=3, x_start_m=None, bisect_iters=16, chunk=12,
                             material_boxes=None):
    """Exact-solid height map for finger `side` (value_fn(X) <= 0 inside, X world).

    h(cell) = max over the cell of side·x of the outermost material, the same
    quantity the point-cloud map takes (max over the cell's points). The max
    over the cell's area is sampled by `sub`×`sub` rays per cell (at the
    centres of a sub-grid). Every ray starts at x = side·x_start (default: the
    fully opened finger's outer face, max_open/2 + finger_thickness) and
    marches inward (toward -side·x) through the whole column in `step_m`
    steps; the first sample with value <= 0 is bracketed and bisected to
    ~1e-9 m. No material on any ray of a cell -> NaN (empty cell). Material
    already at the start -> h = x_start and ``saturated`` is set (the implied
    width then exceeds max_open). Deterministic; consumes no RNG.

    material_boxes: optional (n, 2, 3) grasp-frame boxes (lo, hi) whose union
    is guaranteed to contain all material (e.g. dilated primitive AABBs). It
    only shortens each ray's march to the boxes it crosses; the result is the
    same (if a ray starts inside material the bound was wrong and the map is
    recomputed without it).
    """
    R, tcp = _pad_frame(gp)
    yc, zc, cy, cz = pad_grid(spec, cell_m)
    ny, nz = len(yc), len(zc)
    oy = ((np.arange(sub) + 0.5) / sub - 0.5) * cy
    oz = ((np.arange(sub) + 0.5) / sub - 0.5) * cz
    # rays in row-major cell order, sub*sub consecutive rays per cell
    cell_y = np.repeat(yc, nz)
    cell_z = np.tile(zc, ny)
    Y = (cell_y[:, None] + np.repeat(oy, sub)[None, :]).ravel()
    Z = (cell_z[:, None] + np.tile(oz, sub)[None, :]).ravel()
    n_r = len(Y)
    x_face = float(x_start_m if x_start_m is not None
                   else spec.max_open_m / 2.0 + spec.finger_thickness_m)
    x0 = np.full(n_r, x_face)            # side·x at march start, per ray
    x_end = np.full(n_r, -x_face)        # side·x at march end, per ray
    if material_boxes is not None:
        B = np.asarray(material_boxes, dtype=np.float64).reshape(-1, 2, 3)
        cover = ((Y[:, None] >= B[None, :, 0, 1]) & (Y[:, None] <= B[None, :, 1, 1])
                 & (Z[:, None] >= B[None, :, 0, 2]) & (Z[:, None] <= B[None, :, 1, 2]))
        s_lo = np.minimum(side * B[:, 0, 0], side * B[:, 1, 0])
        s_hi = np.maximum(side * B[:, 0, 0], side * B[:, 1, 0])
        top = np.where(cover, s_hi[None, :], -np.inf).max(axis=1)
        bot = np.where(cover, s_lo[None, :], np.inf).min(axis=1)
        x0 = np.minimum(x_face, top + step_m)
        x_end = np.maximum(-x_face, bot - step_m)
    n_steps = np.floor(np.maximum(x0 - x_end, -step_m) / step_m).astype(int) + 1  # <=0: no material

    def world(xs, y, z):
        L = np.stack([side * xs, y, z], axis=-1)
        return tcp + L @ R.T

    k_hit = np.full(n_r, -1, dtype=int)
    active = np.flatnonzero(n_steps > 0)
    s0 = 0
    while len(active):
        m = chunk
        jj = s0 + np.arange(m)
        X = world((x0[active, None] - jj[None, :] * step_m).ravel(),
                  np.repeat(Y[active], m), np.repeat(Z[active], m))
        inside = (np.asarray(value_fn(X)) <= 0).reshape(len(active), m)
        inside &= jj[None, :] < n_steps[active, None]
        got = inside.any(axis=1)
        k_hit[active[got]] = s0 + np.argmax(inside[got], axis=1)
        s0 += m
        active = active[~got & (n_steps[active] > s0)]
    h_ray = np.full(n_r, np.nan)
    sat = k_hit == 0
    if material_boxes is not None and np.any(sat & (x0 < x_face)):
        return pad_heightmap_from_field(value_fn, gp, spec, side, cell_m, step_m, sub,
                                        x_start_m, bisect_iters, chunk, None)
    h_ray[sat] = x0[sat]
    todo = np.flatnonzero(k_hit > 0)
    if len(todo):
        hi = x0[todo] - (k_hit[todo] - 1) * step_m     # outside (side·x)
        lo = x0[todo] - k_hit[todo] * step_m           # inside
        for _ in range(bisect_iters):
            mid = 0.5 * (lo + hi)
            ins = np.asarray(value_fn(world(mid, Y[todo], Z[todo]))) <= 0
            lo = np.where(ins, mid, lo)
            hi = np.where(ins, hi, mid)
        h_ray[todo] = 0.5 * (lo + hi)
    per = h_ray.reshape(ny * nz, sub * sub)
    has = np.isfinite(per).any(axis=1)
    best = np.argmax(np.where(np.isfinite(per), per, -np.inf), axis=1)
    rows = np.arange(ny * nz)
    h = np.where(has, per[rows, best], np.nan)
    Ys = Y.reshape(ny * nz, sub * sub)[rows, best]
    Zs = Z.reshape(ny * nz, sub * sub)[rows, best]
    shape = (ny, nz)
    return {"side": int(side), "h": h.reshape(shape), "y": Ys.reshape(shape),
            "z": Zs.reshape(shape), "cell_m": float(cell_m), "cell_yz_m": (cy, cz),
            "source": "exact_field", "rays_per_cell": int(sub * sub),
            "saturated": bool(np.any(sat & (x0 >= x_face))), "x_start_m": x_face}


def median_nn_spacing(points):
    """Median nearest-neighbour distance of a point cloud (metres)."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 2:
        return float("nan")
    d, _ = cKDTree(P).query(P, k=2)
    return float(np.median(d[:, 1]))


def pad_cell_for_points(points, crit=None):
    """Adaptive point-cloud cell: c = max(crit.pad_cell_m, factor × s_nn).

    s_nn is the cloud's median nearest-neighbour spacing and factor is
    ``crit.pad_cell_spacing_factor``. Cells must be coarse enough that a
    sampling gap is not read as missing support; the floor keeps the dense
    case on the same 0.5 mm grid as the exact-solid label.
    """
    crit = crit or DEFAULT
    s = median_nn_spacing(points)
    if not np.isfinite(s):
        return float(crit.pad_cell_m)
    return float(max(crit.pad_cell_m, crit.pad_cell_spacing_factor * s))


def pad_heightmap_from_points(points, gp, spec, side, cell_m):
    """Point-cloud height map: h(cell) = max over points in the cell of side·x.

    Only points inside the pad footprint are binned. The representative sample
    of a cell is the point that attains the max (its own y, z are kept for the
    support-plane fit). Cells without points -> NaN.
    """
    R, tcp = _pad_frame(gp)
    yc, zc, cy, cz = pad_grid(spec, cell_m)
    hy, hz = spec.finger_width_m / 2.0, spec.pad_depth_m / 2.0
    ny, nz = len(yc), len(zc)
    h = np.full((ny, nz), np.nan)
    Ys = np.broadcast_to(yc[:, None], (ny, nz)).copy()
    Zs = np.broadcast_to(zc[None, :], (ny, nz)).copy()
    P = np.asarray(points, dtype=np.float64)
    if len(P):
        L = (P - tcp) @ R
        m = (np.abs(L[:, 1]) <= hy) & (np.abs(L[:, 2]) <= hz)
        L = L[m]
        if len(L):
            iy = np.clip(np.floor((L[:, 1] + hy) / cy).astype(int), 0, ny - 1)
            iz = np.clip(np.floor((L[:, 2] + hz) / cz).astype(int), 0, nz - 1)
            key = iy * nz + iz
            sx = side * L[:, 0]
            order = np.lexsort((-sx, key))
            _, first = np.unique(key[order], return_index=True)
            best = order[first]
            kk = key[best]
            h.flat[kk] = sx[best]
            Ys.flat[kk] = L[best, 1]
            Zs.flat[kk] = L[best, 2]
    return {"side": int(side), "h": h, "y": Ys, "z": Zs, "cell_m": float(cell_m),
            "cell_yz_m": (cy, cz), "source": "points", "saturated": False}


def _support_plane_angle(y, z, h, side, cell):
    """Angle (deg) between the fitted support-plane normal and the closing axis.

    Least-squares plane h = a + g·(y, z) through the supported samples,
    decomposed along the principal in-plane directions of the samples. A
    direction in which the samples have (almost) no spread (std < 0.35·cell:
    a single row of cells) cannot fix the slope; the support is then a line /
    edge contact and its normal is the pad normal, so that slope is 0.
    Returns (angle_deg, normal_in_grasp_frame, line_contact).
    """
    U = np.column_stack([y, z])
    n = len(U)
    if n < 2:
        return 0.0, [float(side), 0.0, 0.0], True
    Uc = U - U.mean(0)
    hc = h - h.mean()
    w, V = np.linalg.eigh(Uc.T @ Uc / n)
    g = np.zeros(2)
    line = False
    for k in range(2):
        u = Uc @ V[:, k]
        if np.sqrt(max(w[k], 0.0)) < 0.35 * cell:
            line = True
            continue
        g += (float(u @ hc) / float(u @ u)) * V[:, k]
    # Outward surface normal (object side) of the plane side·x = a + g·(y,z).
    nrm = np.array([side, -side * g[0], -side * g[1]], dtype=np.float64)
    nrm /= np.linalg.norm(nrm)
    return math.degrees(math.atan(float(np.linalg.norm(g)))), nrm.tolist(), line


def pad_support_from_heightmap(hm, crit=None, delta_m=None):
    """Per-side pad support from one height map (shared by label and verdict).

    x_contact = max h (the pad closes until first contact); supported cells are
    h >= x_contact - δ with δ = crit.contact_tolerance_m; support area =
    n_supported · cell area; normal = support-plane fit (see
    `_support_plane_angle`). Returns a JSON-safe dict.

    Because h is the max over a cell, a cell counts as soon as it contains
    supported material: the area is an outer, cell-resolution measure (it can
    exceed the true contact area by up to a half-cell band around the
    perimeter). Label and verdict share this bias, so they stay comparable.
    """
    crit = crit or DEFAULT
    delta = crit.contact_tolerance_m if delta_m is None else float(delta_m)
    h = hm["h"]
    cy, cz = hm["cell_yz_m"]
    ok = np.isfinite(h)
    out = {"cell_m": float(hm["cell_m"]), "cell_area_m2": float(cy * cz),
           "n_observed_cells": int(ok.sum()), "source": hm.get("source"),
           "saturated": bool(hm.get("saturated", False))}
    if not ok.any():
        out.update(area_m2=0.0, n_cells=0, x_contact=None, normal_angle_deg=None,
                   normal=None, line_contact=False, empty=True)
        return out
    xc = float(np.nanmax(h))
    sup = ok & (h >= xc - delta)
    ang, nrm, line = _support_plane_angle(hm["y"][sup], hm["z"][sup], h[sup],
                                          hm["side"], min(cy, cz))
    out.update(area_m2=float(sup.sum() * cy * cz), n_cells=int(sup.sum()),
               x_contact=xc, normal_angle_deg=float(ang), normal=nrm,
               line_contact=bool(line), empty=False)
    return out


def pad_sweep_check(points, gp, spec, x_contact=None):
    """Finger sweep for the pad model.

    1. The existing check, unchanged: `_finger_collision` at the nominated jaw
       (approach boxes + closure boxes from jaw/2 outward).
    2. Extra travel: if the pad of side s first touches *inside* the nominated
       plane (x_contact[s] < jaw/2, e.g. material was removed there), the finger
       also sweeps side·x ∈ (x_contact + tol, jaw/2 + tol] over its whole inner
       face (|y| <= finger_width/2, z ∈ [-pad_depth/2, finger_length]); any
       point there is hit before the pad arrives. Pass None for a side whose
       contact plane is not trusted (unobserved face) to skip its extension.
    """
    R, tcp = _pad_frame(gp)
    jaw = float(gp["jaw_width_m"])
    P = np.asarray(points, dtype=np.float64)
    nominated = bool(_finger_collision(P, tcp, R[:, 0], R[:, 2], jaw, spec)[0])
    extra = {}
    if len(P) and x_contact:
        L = (P - tcp) @ R
        tol = spec.closure_sweep_tol_m
        col = ((np.abs(L[:, 1]) <= spec.finger_width_m / 2.0)
               & (L[:, 2] >= -spec.pad_depth_m / 2.0) & (L[:, 2] <= spec.finger_length_m))
        for s in PAD_SIDES:
            xc = x_contact.get(s)
            if xc is None or not np.isfinite(xc) or xc >= jaw / 2.0:
                continue
            sx = s * L[:, 0]
            extra[s] = bool(np.any(col & (sx > xc + tol) & (sx <= jaw / 2.0 + tol)))
    blocked = nominated or any(extra.values())
    return blocked, {"nominated_blocked": nominated,
                     "extra_travel_blocked": {str(k): v for k, v in extra.items()}}


def pad_support_evaluate(heightmaps, gp, spec, crit=None, sweep_points=None,
                         observed=None):
    """Pad-support grasp state from two height maps — THE shared criterion.

    Valid iff, for both sides, support area >= crit.area_min_m2 and the support
    normal lies inside the friction cone (angle <= atan(mu)); the nominated jaw
    and the implied closing width x_c(-1) + x_c(+1) lie in
    [spec.min_open_m, spec.max_open_m]; and `pad_sweep_check` is clear.

    ``observed[s] = False`` marks a side whose pad face was not observed (a
    partial view seen from behind). Failures that rest on that side's height
    map then give 'unknown' / 'pad_face_unobserved' instead of 'invalid'.
    Failures backed by observed evidence (an observed side, or points inside
    the sweep) still give 'invalid'.

    Returns {'state', 'reasons', 'sides': {'-1': {...}, '1': {...}},
             'closing_width_m', 'area_min_m2', 'cone_half_angle_deg', ...}.
    """
    crit = crit or DEFAULT
    observed = observed or {s: True for s in PAD_SIDES}
    cone = math.degrees(math.atan(crit.mu))
    sides = {s: pad_support_from_heightmap(heightmaps[s], crit) for s in PAD_SIDES}
    invalid, unknown = [], []

    def flag(reason, s=None):
        if s is not None and not observed.get(s, True):
            if "pad_face_unobserved" not in unknown:
                unknown.append("pad_face_unobserved")
        elif reason not in invalid:
            invalid.append(reason)

    jaw = float(gp["jaw_width_m"])
    if not spec.min_open_m <= jaw <= spec.max_open_m:
        flag("jaw_out_of_range")
    xc = {s: sides[s]["x_contact"] for s in PAD_SIDES}
    width = (xc[-1] + xc[1]) if all(v is not None for v in xc.values()) else None
    if width is not None and not spec.min_open_m <= width <= spec.max_open_m:
        bad = [s for s in PAD_SIDES if not observed.get(s, True)]
        flag("jaw_out_of_range", bad[0] if bad else None)
    for s in PAD_SIDES:
        d = sides[s]
        d["support_ok"] = bool(d["area_m2"] >= crit.area_min_m2)
        d["normal_ok"] = bool(d["normal_angle_deg"] is not None
                              and d["normal_angle_deg"] <= cone)
        d["observed"] = bool(observed.get(s, True))
        if not d["support_ok"]:
            flag("pad_support_insufficient", s)
        elif not d["normal_ok"]:
            flag("pad_normal_outside_cone", s)
    sweep = None
    if sweep_points is not None:
        trusted = {s: xc[s] for s in PAD_SIDES if observed.get(s, True)}
        blocked, sweep = pad_sweep_check(sweep_points, gp, spec, trusted)
        if blocked:
            flag("sweep_blocked")
    state = "invalid" if invalid else ("unknown" if unknown else "valid")
    return {"state": state, "reasons": invalid + unknown,
            "sides": {str(s): sides[s] for s in PAD_SIDES},
            "closing_width_m": width, "nominated_jaw_m": jaw,
            "area_min_m2": float(crit.area_min_m2),
            "cone_half_angle_deg": float(cone),
            "contact_tolerance_m": float(crit.contact_tolerance_m),
            "sweep": sweep, "model": "pad_support_v1"}


def pad_certificate_from_field(value_fn, gp, spec, crit=None, sweep_points=None,
                               cell_m=None, step_m=1e-4, sub=3, material_boxes=None):
    """Pad-support certificate on an exact implicit solid (label side).

    `sweep_points` are surface samples of the same solid for the finger-sweep
    check (the mesh samples the generator already uses); None skips it.
    `material_boxes`: optional grasp-frame boxes bounding the material (speed only).
    """
    crit = crit or DEFAULT
    c = crit.pad_cell_m if cell_m is None else cell_m
    hms = {s: pad_heightmap_from_field(value_fn, gp, spec, s, c, step_m, sub=sub,
                                       material_boxes=material_boxes)
           for s in PAD_SIDES}
    out = pad_support_evaluate(hms, gp, spec, crit, sweep_points)
    out["cell_m"] = float(c)
    return out


def pad_certificate_from_points(points, gp, spec, crit=None, view_dir=None, cell_m=None):
    """Pad-support verdict on a point cloud (observation side).

    Cell size: c = max(crit.pad_cell_m, crit.pad_cell_spacing_factor · s_nn),
    s_nn = median nearest-neighbour spacing of `points` (see
    `pad_cell_for_points`), unless `cell_m` is given.

    Visibility (partial views). `view_dir` uses the convention of
    `inverse_pipeline.visible_indices`: the z-buffer keeps, per pixel, the
    point with the LARGEST p·v, i.e. the camera sits at +inf·v looking along
    -v, and a surface is seen iff its outward normal n has n·v > 0. The object
    face that pad s presses on has outward normal +s·x̂ (the pad's own face
    normal is -s·x̂), so that face is observed iff s·(x̂·v) > 0 and
    back-facing iff s·(x̂·v) <= 0. None or a zero vector = full view.
    """
    crit = crit or DEFAULT
    P = np.asarray(points, dtype=np.float64)
    c = pad_cell_for_points(P, crit) if cell_m is None else float(cell_m)
    hms = {s: pad_heightmap_from_points(P, gp, spec, s, c) for s in PAD_SIDES}
    observed = {s: True for s in PAD_SIDES}
    v = None if view_dir is None else np.asarray(view_dir, dtype=np.float64).reshape(3)
    if v is not None and np.linalg.norm(v) > 1e-12:
        v = v / np.linalg.norm(v)
        xdir = np.asarray(gp["R"], dtype=np.float64)[:, 0]
        for s in PAD_SIDES:
            observed[s] = bool(s * float(xdir @ v) > 0.0)
    out = pad_support_evaluate(hms, gp, spec, crit, sweep_points=P, observed=observed)
    out["cell_m"] = c
    out["view"] = "full" if v is None or np.linalg.norm(v) <= 1e-12 else "partial"
    return out


def grasp_params_from_pair(P, N, i, j, com=None, spec=None, obj_axis=None,
                           n_approach=16, tree=None):
    """Recover executable grasp geometry from the contact pair and collision checks."""
    P = np.asarray(P, dtype=np.float64)
    spec = spec or GripperSpec()
    tree = cKDTree(P) if tree is None else tree

    p1, p2 = P[i], P[j]
    d = p2 - p1
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return None
    closing = d / L
    tcp = 0.5 * (p1 + p2)

    cands = approach_candidates(closing, n_approach)
    opts = []
    for ap in cands:
        hit, gap = _finger_collision(P, tcp, closing, ap, L, spec)
        opts.append({"approach": ap, "collision": bool(hit), "gap_m": gap,
                     "ok": (not hit) and (gap >= spec.clearance_m or gap == float("inf"))})
    ok_opts = [o for o in opts if o["ok"]]
    if not ok_opts:
        return None
    pool = ok_opts



    best = max(pool, key=lambda o: (o["ok"], 1e9 if o["gap_m"] == float("inf") else o["gap_m"]))
    approach = best["approach"]

    y_hat = np.cross(approach, closing)
    R = np.column_stack([closing, y_hat, approach])


    if obj_axis is None:
        com = P.mean(axis=0) if com is None else np.asarray(com)
        obj_axis = P[np.argmax(np.linalg.norm(P - com, axis=1))] - com
    a = np.asarray(obj_axis, dtype=np.float64)
    a = a - (a @ closing) * closing
    roll = 0.0
    if np.linalg.norm(a) > 1e-9:
        bu, bv = tangent_basis(closing)
        roll = math.degrees(math.atan2(a @ bv, a @ bu))

    D = spec.approach_distance_m
    return {
        "i": int(i), "j": int(j),
        "tcp": tcp, "R": R,
        "closing_axis": closing,
        "approach_axis": approach,
        "approach_ok": bool(best["ok"]),
        "approach_gap_m": float(best["gap_m"]),
        "approach_options": opts,
        "n_approach_ok": len(ok_opts),
        "jaw_width_m": L,
        "pregrasp_tcp": tcp + approach * D,
        "pregrasp_dist_m": float(D),
        "roll_deg": roll,
        "spec": spec,
    }


def external_wrench_margin(W6n, w_ext):
    """Largest load factor lambda with -lambda*w_ext in the coupled hull."""
    W = np.asarray(W6n, dtype=float)
    w = np.asarray(w_ext, dtype=float)
    if np.linalg.norm(w) < 1e-15:
        return float("inf"), True
    scale = np.maximum(np.maximum(np.max(abs(W), axis=0), abs(w)), 1e-12)
    n = len(W)
    eq = np.zeros((7, n + 1))
    eq[:6, :n] = (W / scale).T; eq[:6, -1] = w / scale
    eq[6, :n] = 1
    sol = linprog(np.r_[np.zeros(n), -1.0], A_eq=eq,
                  b_eq=np.r_[np.zeros(6), 1.0], bounds=(0, None), method="highs")
    margin = float(sol.x[-1]) if sol.success else 0.0
    return margin, bool(sol.success and margin >= 1 - 1e-8)


def gravity_wrench_margin(gp, mass_kg, com, crit, N=None, P=None, char_len=None,
                          g=9.81):
    """Evaluate gravity as a full wrench, including moment about the grasp center."""
    tcp = np.asarray(gp["tcp"], dtype=np.float64)
    r_com = np.asarray(com, dtype=np.float64) - tcp
    f_ext = np.array([0.0, 0.0, -float(mass_kg) * g])
    tau_ext = np.cross(r_com, f_ext)

    F = float(crit.grip_force_N)
    L = float(char_len) if char_len else float(np.linalg.norm(r_com)) + 1e-9
    if P is not None and N is not None:
        i, j = gp["i"], gp["j"]
        w1 = cone_wrench_vertices(N[i], P[i] - tcp, crit.mu, crit.cone_edges,
                                  gp.get("tau_n_max1", 0.0))
        w2 = cone_wrench_vertices(N[j], P[j] - tcp, crit.mu, crit.cone_edges,
                                  gp.get("tau_n_max2", 0.0))
        W6 = (w1[:, None, :] + w2[None, :, :]).reshape(-1, 6)
    else:
        W6 = np.zeros((1, 6))
    W6n = np.hstack([W6[:, :3], W6[:, 3:] / L])
    w_ext = np.concatenate([f_ext / F, tau_ext / (F * L)])
    margin, ok = external_wrench_margin(W6n, w_ext)
    return {
        "margin": margin, "ok": bool(ok),
        "force_N": float(np.linalg.norm(f_ext)),
        "moment_Nm": float(np.linalg.norm(tau_ext)),
        "com_offset_m": float(np.linalg.norm(r_com)),
    }


def gravity_margin(f_vertices, mass_kg, grip_force_N, g=9.81, up=(0.0, 0.0, 1.0)):
    """Force-only reference metric. Use gravity_wrench_margin for the full certificate."""
    f = np.asarray(f_vertices, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    u = u / max(np.linalg.norm(u), 1e-15)
    capacity = float((f @ u).max()) * grip_force_N
    weight = float(mass_kg) * g
    return capacity / max(weight, 1e-15), capacity, weight


def gws_forces(n1, n2, r1, r2, mu, m, tau_n_max1, tau_n_max2):
    """Return the force components of the grasp-wrench-space vertices."""
    w1 = cone_wrench_vertices(n1, r1, mu, m, tau_n_max1)
    w2 = cone_wrench_vertices(n2, r2, mu, m, tau_n_max2)
    return (w1[:, None, :3] + w2[None, :, :3]).reshape(-1, 3)


def solve_grasp(P, N, pair, com=None, spec=None, tree=None, obj_axis=None,
                n_approach=16, mass_kg=None, crit=None):
    """Extend a contact-pair verdict to an executable grasp."""
    gp = grasp_params_from_pair(P, N, pair["i"], pair["j"], com=com, spec=spec,
                                obj_axis=obj_axis, tree=tree, n_approach=n_approach)
    if gp is None:
        return None
    gp.update({k: pair[k] for k in ("eps_f", "eps_tau", "force_closure",
                                    "antipodal_deg", "span_m", "area1", "area2",
                                    "tau_n_max1", "tau_n_max2")
               if k in pair})

    gp["p1"] = np.asarray(P[pair["i"]], dtype=np.float64)
    gp["p2"] = np.asarray(P[pair["j"]], dtype=np.float64)
    gp["char_len"] = float(np.linalg.norm(P - np.asarray(com if com is not None
                                                         else P.mean(0)),
                                          axis=1).max())
    if mass_kg and crit is not None and com is not None:
        com = np.asarray(com, dtype=np.float64)
        char_len = float(np.linalg.norm(P - com, axis=1).max())
        gw = gravity_wrench_margin(gp, mass_kg, com, crit, N=N, P=P,
                                   char_len=char_len)
        gp["gravity_margin"] = gw["margin"]
        gp["gravity_ok"] = gw["ok"]
        gp["gravity_force_N"] = gw["force_N"]
        gp["gravity_moment_Nm"] = gw["moment_Nm"]
        gp["com_offset_m"] = gw["com_offset_m"]
    return gp



# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def protected_region_mask(X, gp, spec=None, margin_m=0.001, contact_radius_m=None):
    envelope = protection_for_grasp(gp, spec, contact_radius_m)
    local = (np.asarray(X) - np.asarray(gp["tcp"])) @ np.asarray(gp["R"])
    return envelope.mask(local, margin_m)


def growth_anchors(P, gp, spec=None, n_bins=48, outside=True, margin_m=0.001,
                   max_radius_frac=0.5, rng=None):
    """Find primitive-placement anchors inside or outside the protected region."""
    spec = spec or GripperSpec()
    rng = rng or np.random.default_rng(0)
    P = np.asarray(P, dtype=np.float64)
    obj_R = float(np.linalg.norm(P - P.mean(0), axis=1).max())
    r_sub = max_radius_frac * obj_R

    inside = protected_region_mask(P, gp, spec, margin_m=margin_m + r_sub)
    if outside:
        cand = P[~inside]
    else:
        core = protected_region_mask(P, gp, spec, margin_m=margin_m)
        cand = P[core]
    if len(cand) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    take = min(n_bins, len(cand))
    idx = rng.choice(len(cand), size=take, replace=False)
    return cand[idx], np.full(take, r_sub)


def contact_intact(P_new, gp, crit, spec=None, tol_m=0.004, baseline=None):
    """Check whether both baseline contact surfaces survive a geometry intervention."""
    spec = spec or GripperSpec()
    P_new = np.asarray(P_new, dtype=np.float64)
    tree = cKDTree(P_new)
    out = {"ok": True, "reason": "ok", "tilt": [], "area": []}
    r_probe = crit.contact_probe_r_m

    for tag, p0 in (("1", gp["p1"]), ("2", gp["p2"])):
        dist, idx = tree.query(p0)
        out[f"d{tag}"] = float(dist)
        if dist > tol_m:
            out.update(ok=False, reason=f"Contact point {tag} displacement: {dist*1000:.2f} mm")
            return out
        idx = int(idx)
        nb = [j for j in tree.query_ball_point(P_new[idx], r_probe) if j != idx]
        if len(nb) < 6:
            out.update(ok=False, reason=f"Too few samples in contact patch {tag}")
            out["area"].append(0.0); out["tilt"].append(180.0)
            return out
        Q = P_new[nb]
        n0 = P_new[idx]
        Qc = Q - Q.mean(0)
        _, _, vt = np.linalg.svd(Qc, full_matrices=False)
        nl = vt[2]




        h = Qc @ nl
        rms = float(np.sqrt(np.mean(h ** 2)))

        h0 = (Q - n0) @ nl
        dperp = (Q - n0) - np.outer(h0, nl)
        rr = np.linalg.norm(dperp, axis=1)
        r_eff = float(np.percentile(rr, 90)) if len(rr) else 0.0
        tilt = math.degrees(math.atan2(rms, max(r_eff, 1e-9)))
        flat = np.abs(h) <= max(rms, 1e-9) * 2.0
        a_eff = (math.pi * r_eff ** 2) if flat.any() else 0.0
        out["tilt"].append(tilt)
        out["area"].append(a_eff)

    if baseline is None:
        out["baseline"] = {"tilt": out["tilt"], "area": out["area"]}
        return out

    for i, tag in enumerate("12"):
        bt, ba = baseline["tilt"][i], baseline["area"][i]
        dt = out["tilt"][i] - bt
        lo = max(crit.area_min_ratio * ba, crit.area_min_m2)
        if dt > crit.tilt_delta_max_deg:
            out.update(ok=False,
                       reason=f"Contact patch {tag} tilt increase {dt:.1f} deg > {crit.tilt_delta_max_deg:.0f} deg"
                              f"（{bt:.1f}°→{out['tilt'][i]:.1f}°）")
            return out
        if out["area"][i] < lo:
            out.update(ok=False,
                       reason=f"Contact patch {tag} area {out['area'][i]*1e6:.2f} mm2 < "
                              f"{lo*1e6:.2f} mm2 (baseline {ba*1e6:.2f})")
            return out
    return out


def min_curvature_radius(crit=DEFAULT, a_min_m=None):
    """Invert the Hertz contact formula for the minimum local curvature radius."""
    a_min = a_min_m if a_min_m is not None else crit.pad_radius_m * 0.1
    return 4.0 * crit.E_star() * a_min ** 3 / (3.0 * crit.grip_force_N)


def antipodal_arc_min_deg(crit=DEFAULT):
    """Return the minimum circumferential arc needed for opposed normals."""
    return 180.0


if __name__ == "__main__":
    c = Criteria()
    print('Grasp criteria')
    print("-" * 72)
    for k, v in asdict(c).items():
        print(f"  {k:22s} {v}")
    print("-" * 72)
    print('Derived values')
    print(f"  Friction cone half-angle {c.theta_mu_deg():.2f} deg (= atan(mu))")
    print(f"  Maximum antipodal deviation {c.antipodal_max_deg:.2f} deg (= twice the half-angle)")
    print(f"  Effective modulus {c.E_star()/1e9:.3f} GPa (= E/(1-nu**2))")
    print(f"  Minimum curvature radius {min_curvature_radius(c)*1000:.2f} mm "
          f"(Hertz, minimum radius = 10% of pad radius)")
    print(f"  Minimum antipodal circumferential arc {antipodal_arc_min_deg(c):.0f} deg (geometric)")
    print("-" * 72)
    print('PLA material parameters')
    for k, v in PLA_PROPS.items():
        print(f"  {k:22s} {v}")

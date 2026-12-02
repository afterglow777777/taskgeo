# -*- coding: utf-8 -*-
"""Shared definitions for the real-CAD transfer test (realcad/).

Everything here either imports the generator/evaluator function it needs or
composes a few of them; the only genuinely new code is the denoise baseline
(SOR + MLS), the pad verdict with a *separate* finger-sweep cloud, and the
core-region fidelity metrics.

Frames and units
----------------
All clouds handled here are in the canonical GRASP frame (x = closing,
y = pad width, z = approach, TCP at the origin), metres, exactly what
``grasp_reducer.to_grasp_frame(points, T_world_from_grasp)`` returns for the
stored pairs.  "V1 scale" = the RGI-14 scale the models were trained at; a
real object is shrunk by ``s`` before anything else, so a real-scale length L
corresponds to ``s * L`` here and a V1-scale length l to ``l / s`` in reality.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / 'models')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grasp_metrics as gm  # noqa: E402
import rgi14_spec as rs  # noqa: E402
import window_pair as wp  # noqa: E402

#: RGI-14 max gap (17 mm) / GraspNet max width (0.1 m): keeps the
#: object-to-gripper size ratio of the real benchmark.
S_DEFAULT = 17.0 / 100.0
#: Hit threshold of every existing point-set metric (eval_compare --thresh-mm 2).
THRESH_M = 0.002
#: Extra, tighter threshold (0.5 mm V1 ~ 2.9 mm real): 2 mm V1 is 11.8 mm at
#: real scale, too loose to see surface errors of a few real millimetres.
THRESH_TIGHT_M = 0.0005
#: Margin of the core box, identical to eval_compare.CORE_MARGIN_M /
#: models/train_select._CORE_MARGIN_M / reducer_v2 core_margin_mm (tested).
CORE_MARGIN_M = 0.0015
#: Real-scale sensor noise levels (mm, std-dev); converted to V1 scale with s.
REAL_NOISE_MM = (0.0, 0.5, 1.0, 2.0)
#: Extra V1-scale level for continuity with the earlier synthetic sweep.
EXTRA_V1_NOISE_MM = (0.5,)

#: Denoise baseline parameters (stated once, used everywhere).
DENOISE_PARAMS = {'method': 'statistical_outlier_removal + MLS(poly order 2)',
                  'sor_k': 20, 'sor_std_ratio': 2.0,
                  'mls_k': 24, 'mls_poly_order': 2,
                  'mls_weight': 'gaussian, h = distance to the k-th neighbour'}

PAD_REASONS = tuple(wp._PAD_REASON_PRIORITY)


def v1_noise_levels_mm(s=S_DEFAULT, real=REAL_NOISE_MM, extra=EXTRA_V1_NOISE_MM):
    """[(v1_sigma_mm, real_sigma_mm_or_None, tag)] in evaluation order."""
    out = [(round(float(r) * s, 6), float(r), f'real{r:g}mm') for r in real]
    have = {v for v, _, _ in out}
    for e in extra:
        if round(float(e), 6) not in have:
            out.append((round(float(e), 6), None, f'v1_{e:g}mm'))
    return out


def load_rgi_cfg(config=None):
    """RGI-14 config exactly as inverse_pipeline.run() prepares it."""
    cfg = rs.load_config(config)
    cfg['physics']['mass_mode'] = 'uniform_density'
    cfg['sampling']['task'] = cfg['sampling'].get('task', 'pinch') or 'pinch'
    return cfg


def canonical_gp(jaw_width_m, spec):
    """Nominated grasp in its own frame (inverse_pipeline.seed_template ~l.166,
    analytic_eval._nominated_gp)."""
    A = float(jaw_width_m) / 2.0
    return {'R': np.eye(3), 'tcp': np.zeros(3), 'p1': np.array([-A, 0.0, 0.0]),
            'p2': np.array([A, 0.0, 0.0]), 'jaw_width_m': float(jaw_width_m),
            'approach_ok': True, 'spec': spec,
            'pregrasp_dist_m': spec.approach_distance_m}


def to_frame(points, R, tcp):
    """World -> grasp frame of (R, tcp) (window_pair._to_grasp_frame)."""
    return (np.asarray(points, float) - np.asarray(tcp, float)) @ np.asarray(R, float)


# ---------------------------------------------------------------------------
# Core region (eval_compare.core_mask_of semantics, numpy, no torch import)
# ---------------------------------------------------------------------------
def core_mask(points_g, jaw_m, pad_width_m, pad_depth_m, margin_m=CORE_MARGIN_M):
    """|x| <= jaw/2 + m, |y| <= pad_width/2 + m, |z| <= pad_depth/2 + m."""
    P = np.asarray(points_g, float)
    if not len(P):
        return np.zeros(0, bool)
    return ((np.abs(P[:, 0]) <= jaw_m / 2.0 + margin_m)
            & (np.abs(P[:, 1]) <= pad_width_m / 2.0 + margin_m)
            & (np.abs(P[:, 2]) <= pad_depth_m / 2.0 + margin_m))


def core_mask_from_query(points_g, query, margin_m=CORE_MARGIN_M):
    q = np.asarray(query, float)
    return core_mask(points_g, q[0], q[3], q[4], margin_m)


def core_band_mask(points_g, query, thresh_m=THRESH_M):
    """Core box dilated by the hit threshold: the reference surface that has
    to exist so that 'precision inside the core box' has no boundary effect."""
    return core_mask_from_query(points_g, query, CORE_MARGIN_M + thresh_m)


# ---------------------------------------------------------------------------
# Standard denoise baseline
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Pad verdict with a separate finger-sweep cloud
# ---------------------------------------------------------------------------
def _observed_sides(gp, view_dir):
    """Exactly gm.pad_certificate_from_points' visibility rule."""
    observed = {s: True for s in gm.PAD_SIDES}
    v = None if view_dir is None else np.asarray(view_dir, float).reshape(3)
    if v is not None and np.linalg.norm(v) > 1e-12:
        v = v / np.linalg.norm(v)
        xdir = np.asarray(gp['R'], float)[:, 0]
        for s in gm.PAD_SIDES:
            observed[s] = bool(s * float(xdir @ v) > 0.0)
    return observed


def _pad_verdict_impl(contact_points, gp, spec, crit, view_dir=None, sweep_points=None):
    """Shared implementation of pad_verdict / pad_verdict_detail (E15,
    realcad/stability_speed.py). Returns (state, primary_reason, all_reasons,
    full_result_dict_or_None); the fourth element is gm.pad_support_evaluate's
    own return value (has 'sides': {'-1'/'1': {'area_m2', 'normal_angle_deg',
    ...}}) and is None on every early-abstain path (missing_action_query /
    jaw_out_of_range / insufficient_unique_observations), where it was never
    computed.
    """
    if not all(k in gp for k in ('R', 'tcp', 'p1', 'p2', 'jaw_width_m')):
        return 'unknown', 'missing_action_query', ['missing_action_query'], None
    if not spec.min_open_m <= gp['jaw_width_m'] <= spec.max_open_m:
        return 'invalid', 'jaw_out_of_range', ['jaw_out_of_range'], None
    if contact_points is None or len(contact_points) == 0:
        return 'unknown', 'insufficient_unique_observations', ['insufficient_unique_observations'], None
    P = np.unique(np.asarray(contact_points, float), axis=0)
    if len(P) < 12:
        return 'unknown', 'insufficient_unique_observations', ['insufficient_unique_observations'], None
    S = P if sweep_points is None else np.asarray(sweep_points, float)
    c = gm.pad_cell_for_points(P, crit)
    hms = {s: gm.pad_heightmap_from_points(P, gp, spec, s, c) for s in gm.PAD_SIDES}
    res = gm.pad_support_evaluate(hms, gp, spec, crit, sweep_points=S,
                                  observed=_observed_sides(gp, view_dir))
    if res['state'] == 'valid':
        return 'valid', 'pad_support_sampled_geometry_only_not_load_certificate', [], res
    for r in PAD_REASONS:
        if r in res['reasons']:
            return res['state'], r, list(res['reasons']), res
    return res['state'], res['reasons'][0], list(res['reasons']), res


def pad_verdict(contact_points, gp, spec, crit, view_dir=None, sweep_points=None):
    """window_pair.geometry_verdict(contact_model='pad') on `contact_points`,
    except that the finger-sweep check (gm.pad_sweep_check inside
    gm.pad_support_evaluate) runs on `sweep_points` when given.

    sweep_points=None (or the same array) is byte-identical to
    wp.geometry_verdict(..., contact_model='pad') -- tested.
    Returns (state, primary_reason, all_reasons).
    """
    state, reason, reasons, _res = _pad_verdict_impl(contact_points, gp, spec, crit,
                                                      view_dir=view_dir, sweep_points=sweep_points)
    return state, reason, reasons


def pad_verdict_detail(contact_points, gp, spec, crit, view_dir=None, sweep_points=None):
    """Same semantics as pad_verdict, but also returns the full
    gm.pad_support_evaluate() result dict (None on the early-abstain paths).
    Used by realcad/stability_speed.py (E15) to read the per-side support
    area / normal angle needed for the noise-redraw and grasp-pose-jitter
    stability statistics (mu_req = tan(max pad normal angle), support area).
    Returns (state, primary_reason, all_reasons, result_dict_or_None).
    """
    return _pad_verdict_impl(contact_points, gp, spec, crit, view_dir=view_dir,
                             sweep_points=sweep_points)


def primary_reason(reasons, state):
    if state == 'valid':
        return 'valid'
    for r in PAD_REASONS:
        if r in (reasons or []):
            return r
    return (reasons or ['unspecified'])[0]


# ---------------------------------------------------------------------------
# Core-region fidelity
# ---------------------------------------------------------------------------
def _nn(src, dst):
    if not len(src):
        return np.zeros(0)
    if not len(dst):
        return np.full(len(src), np.inf)
    return cKDTree(np.asarray(dst, float)).query(np.asarray(src, float))[0]


def core_fidelity(out_g, query, gt_visible_g=None, gt_full_g=None, thresh_m=THRESH_M):
    """Coverage/precision of `out_g` against the reference surface, CORE ONLY.

    coverage_visible: core gt points (save_pairs' own gt_points, visibility as
        in the generator) with an output point closer than thresh -- the same
        number eval_compare reports as core_coverage.
    coverage_full:    same against the full, unoccluded dense core surface.
    precision:        output points inside the core box that are within thresh
        of the reference band (core box dilated by thresh, full surface; falls
        back to gt_visible when no full reference is stored).
    Distances use '<' like eval_compare/reducer_v2.
    """
    out = np.asarray(out_g, float) if out_g is not None else np.zeros((0, 3))
    res = {}
    for key, ref in (('visible', gt_visible_g), ('full', gt_full_g)):
        if ref is None or not len(ref):
            res[f'coverage_{key}'] = None
            continue
        ref = np.asarray(ref, float)
        m = core_mask_from_query(ref, query)
        if not m.any():
            res[f'coverage_{key}'] = None
            continue
        d = _nn(ref[m], out)
        res[f'coverage_{key}'] = float(np.mean(d < thresh_m))
        res[f'coverage_{key}_tight'] = float(np.mean(d < THRESH_TIGHT_M))
    ref = gt_full_g if gt_full_g is not None and len(gt_full_g) else gt_visible_g
    res['precision_reference'] = ('full_band' if gt_full_g is not None and len(gt_full_g)
                                  else 'gt_points')
    mo = core_mask_from_query(out, query) if len(out) else np.zeros(0, bool)
    res['n_out_core'] = int(mo.sum())
    if ref is None or not len(ref) or not mo.any():
        res.update(precision=None, precision_tight=None, dist_median_mm=None, dist_p90_mm=None)
        return res
    d = _nn(out[mo], ref)
    res['precision'] = float(np.mean(d < thresh_m))
    res['precision_tight'] = float(np.mean(d < THRESH_TIGHT_M))
    res['dist_median_mm'] = float(np.median(d) * 1e3)
    res['dist_p90_mm'] = float(np.percentile(d, 90) * 1e3)
    return res


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


# ---------------------------------------------------------------------------
# TaskGeo: false-fill / unobserved-surface recovery / evidence levels
# ---------------------------------------------------------------------------
#: V1-scale thresholds (mm) for the false-fill / recovery metrics (task
#: protocol: 0.5 mm and 2 mm V1).
FALSE_FILL_TAUS_MM_V1 = (0.5, 2.0)
#: A full-CAD core-surface point closer than this to some point of the
#: view's visible reference cloud is treated as "already observed in this
#: view"; farther than this it counts as unobserved/occluded surface for the
#: recovery metric. Reuses THRESH_M (the hit threshold every other metric in
#: this module already uses to call two points "the same").
UNOBSERVED_EPS_M = THRESH_M

#: Usable (leakage-safe) GraspNet objects whose name suggests a through-hole,
#: handle or loop -- the per-object false-fill table (task protocol #3).
#: 'gnXXX' ids match realcad pair_id / base_id prefixes and
#: object_split.json's usable_object_names.
LOOP_HANDLE_OBJECTS = {
    'gn007': 'mug (handle loop)',
    'gn008': 'power drill (trigger-guard loop)',
    'gn009': 'scissors (finger loops)',
    'gn070': 'tape (spool through-hole)',
}


def false_fill_rate(out_g, gt_full_g, taus_m=FALSE_FILL_TAUS_MM_V1):
    """Fraction of `out_g` farther than tau from the dense, unoccluded,
    full-CAD core surface, for each tau (mm, V1 scale) in `taus_m` --
    points that do not correspond to ANY real surface (a filled-in hole
    shows up here). Returns {'false_fill_rate@<tau>mm': float_or_None,
    'n_out': int}; None when there is no output or no full reference.
    """
    out = np.asarray(out_g, float) if out_g is not None else np.zeros((0, 3))
    res = {'n_out': int(len(out))}
    if gt_full_g is None or not len(gt_full_g) or not len(out):
        for tau in taus_m:
            res[f'false_fill_rate@{tau:g}mm'] = None
        return res
    d = _nn(out, np.asarray(gt_full_g, float))
    for tau in taus_m:
        res[f'false_fill_rate@{tau:g}mm'] = float(np.mean(d > (tau / 1000.0)))
    return res


def unobserved_recovery(out_g, gt_visible_g, gt_full_g, taus_m=FALSE_FILL_TAUS_MM_V1,
                        eps_m=UNOBSERVED_EPS_M):
    """Fraction of the full-CAD core surface that is NOT visible in this
    view (farther than `eps_m` from every point of `gt_visible_g`) and lies
    within tau of an `out_g` point, for each tau. `n_unobserved` reports the
    denominator; the ratio is None when it is zero (e.g. full/_view0 pairs,
    where almost nothing is unobserved) or there is no full reference.
    """
    res = {}
    if gt_full_g is None or not len(gt_full_g):
        res['n_unobserved'] = 0
        for tau in taus_m:
            res[f'unobserved_recovery@{tau:g}mm'] = None
        return res
    full = np.asarray(gt_full_g, float)
    if gt_visible_g is not None and len(gt_visible_g):
        d_vis = _nn(full, np.asarray(gt_visible_g, float))
        unvis = full[d_vis > eps_m]
    else:
        unvis = full
    res['n_unobserved'] = int(len(unvis))
    out = np.asarray(out_g, float) if out_g is not None else np.zeros((0, 3))
    if not len(unvis):
        for tau in taus_m:
            res[f'unobserved_recovery@{tau:g}mm'] = None
        return res
    if not len(out):
        for tau in taus_m:
            res[f'unobserved_recovery@{tau:g}mm'] = 0.0
        return res
    d = _nn(unvis, out)
    for tau in taus_m:
        res[f'unobserved_recovery@{tau:g}mm'] = float(np.mean(d < (tau / 1000.0)))
    return res


def taskgeo_evidence_verdict(state_a, reason_a, state_b, reason_b):
    """Combine the two TaskGeo evidence-level pad verdicts into the report's
    evidence-level taxonomy (task protocol #2):

        a = pad_verdict on observed-kept points only
        b = pad_verdict on observed-kept UNION virtual points

        state_a == 'valid'      -> level 'high',     (state, reason) = ('valid', 'valid_high')
        elif state_b == 'valid' -> level 'assisted',  (state, reason) = ('valid', 'valid_assisted')
        else                    -> level 'low',        (state, reason) = (state_b, reason_b)

    Returns (level, state, reason). The "valid = high only" decision variant
    is simply (state_a, reason_a): level == 'high' iff state_a == 'valid', so
    trusting only observed-kept evidence IS the plain verdict on `a`.
    """
    if state_a == 'valid':
        return 'high', 'valid', 'valid_high'
    if state_b == 'valid':
        return 'assisted', 'valid', 'valid_assisted'
    return 'low', state_b, reason_b

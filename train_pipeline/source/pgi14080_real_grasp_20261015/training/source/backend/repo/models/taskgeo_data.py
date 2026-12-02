"""Load schema-v3 observation and task-geometry pairs. Each sample is one view of a grasp."""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.append(_p)

import torch  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

from taskgeo import (DEFAULT_SCALE_RULES, VIS_UNKNOWN, _unit, _view_basis, behind_queries,  # noqa: E402
                     clip_norm, core_box, estimate_normals, median_nn_spacing, normalize_inputs,
                     sample_noise_sigma, scale_params, surface_residual, visibility_state)



ROLE_GROWTH = 4
KIND_POSITIVE, KIND_NEGATIVE, KIND_CONTROL = 0, 1, 2
KIND_NAMES = {KIND_POSITIVE: 'positive', KIND_NEGATIVE: 'negative', KIND_CONTROL: 'control'}
_POSITIVE_PID = re.compile(r'^base_\d+_v\d+_K\d+$')
N_F_FIXED = 512


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def list_pair_files(root: str) -> List[str]:
    """Discover data files in the same order as PairDataset."""
    files = sorted(glob.glob(os.path.join(root, '*.npz')))
    if not files:
        files = sorted(glob.glob(os.path.join(root, 'pairs', '*.npz')))
    if not files:
        raise ValueError(f'No *.npz files found under {root} or its pairs/ subdirectory')
    return files


def split_pid(path: str) -> Tuple[str, int]:
    stem = Path(path).stem
    pid, _, v = stem.rpartition('_view')
    if not pid or not v.isdigit():
        raise ValueError(f'pair_id does not match <pid>_view<k>: {stem}')
    return pid, int(v)


def load_records(root: str) -> Dict[str, dict]:
    path = os.path.join(root, 'pairs.json')
    if not os.path.exists(path):
        raise ValueError(f'Missing {path}. Splitting by base requires an explicit pair_id to base_id map.')
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    out = {}
    for r in data.get('records', []):
        key = r.get('pair_id') or r.get('variant_id') or r.get('id')
        if key and r.get('base_id'):
            out[str(key)] = r
    return out


def agt_split_bases(bases: Sequence[str], seed: int, val_frac: float,
                    test_frac: float) -> Tuple[set, set, set]:
    """Reproduce the original PairDataset split by base object."""
    ids = sorted(set(bases))
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    n = len(ids)
    if n < 3:
        raise ValueError('At least 3 independent bases are required for train/val/test')
    n_test = max(1, int(n * test_frac))
    n_val = min(n - n_test - 1, max(1, int(n * val_frac)))
    return set(ids[n_test + n_val:]), set(ids[n_test:n_test + n_val]), set(ids[:n_test])


def rcore_train_bases(files: Sequence[str], records: Dict[str, dict],
                      train_fraction: float, seed: int) -> set:
    """Get R_core and R_plain training bases from the frozen partition function."""
    from grasp_reducer import base_id, split_by_base
    paths = [Path(f) for f in files]
    tr, _, _, _ = split_by_base(paths, records, train_fraction, seed)
    return {base_id(p, records) for p in tr}




SPLIT_FRAC_DEFAULTS = {'agt': (0.15, 0.15), 'agt+rcore': (0.15, 0.15), 'none': (0.10, 0.05)}
HOLDOUT_MODES = ('auto', 'agt', 'agt+rcore', 'none')


def dataset_gripper(root: str) -> dict:
    """Read the gripper name from the configuration or infer it from the query."""
    path = os.path.join(root, 'config_used.json')
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as f:
                g = (json.load(f).get('config') or {}).get('gripper') or {}
            if g:
                return {'name': str(g.get('name', '')), 'min_gap_mm': g.get('min_gap_mm'),
                        'max_gap_mm': g.get('max_gap_mm'), 'source': path}
        except (OSError, ValueError):
            pass
    files = list_pair_files(root)
    qs = []
    for f in files[:: max(1, len(files) // 20)][:20]:
        with np.load(f, allow_pickle=False) as z:
            qs.append(np.asarray(z['query'], dtype=np.float64))
    q = np.median(np.stack(qs), axis=0)
    return {'name': '', 'min_gap_mm': float(q[1] * 1e3), 'max_gap_mm': float(q[2] * 1e3),
            'source': 'median query of sampled npz (no config_used.json)'}


def is_rgi14(gripper: dict) -> bool:
    if str(gripper.get('name', '')).upper().startswith('RGI-14'):
        return True
    try:
        return (abs(float(gripper['min_gap_mm']) - 3.0) < 1e-3
                and abs(float(gripper['max_gap_mm']) - 17.0) < 1e-3)
    except (KeyError, TypeError, ValueError):
        return False


def resolve_holdout(root: str, holdout: str) -> Tuple[str, str]:
    """Resolve automatic holdouts to the legacy RGI split or an ordinary base split."""
    if holdout != 'auto':
        return holdout, 'explicit'
    g = dataset_gripper(root)
    if is_rgi14(g):
        return 'agt+rcore', f"RGI-14 gripper ({g.get('name') or 'min/max gap 3/17 mm'}; {g['source']})"
    return 'none', (f"non-RGI gripper {g.get('name') or '?'} "
                    f"(max gap {g.get('max_gap_mm')} mm; {g['source']})")


def build_splits(root: str, seed: int = 0, val_frac: Optional[float] = None,
                 test_frac: Optional[float] = None, rcore_train_fraction: float = 0.8,
                 holdout: str = 'agt+rcore', train_base_fraction: float = 1.0) -> dict:
    """Split pair records by base, keeping all views and variants together."""
    mode, reason = resolve_holdout(root, holdout)
    if mode not in SPLIT_FRAC_DEFAULTS:
        raise ValueError(f'holdout must be one of {HOLDOUT_MODES}, got {holdout!r}')
    dv, dt = SPLIT_FRAC_DEFAULTS[mode]
    val_frac = dv if val_frac is None else float(val_frac)
    test_frac = dt if test_frac is None else float(test_frac)
    if not 0.0 < train_base_fraction <= 1.0:
        raise ValueError(f'train_base_fraction must lie in (0, 1], got {train_base_fraction}')
    files = list_pair_files(root)
    records = load_records(root)
    stems = [Path(f).stem for f in files]
    missing = [s for s in stems if s not in records]
    if missing:
        raise ValueError(f'Missing base_id mapping for {len(missing)} files: {missing[:3]}')
    base_of = {f: str(records[Path(f).stem]['base_id']) for f in files}
    tr_a, va_a, te_a = agt_split_bases(list(base_of.values()), seed, val_frac, test_frac)
    if len(set(base_of.values())) == len(files):
        raise ValueError('The pairs.json mapping assigned every file its own base')
    excluded = set()
    if mode == 'agt+rcore':
        rc_tr = rcore_train_bases(files, records, rcore_train_fraction, seed)
        excluded = tr_a - rc_tr
        train_bases = tr_a & rc_tr
    else:
        train_bases = tr_a
    n_train_full = len(train_bases)
    dropped = set()
    if train_base_fraction < 1.0:
        order = sorted(train_bases)
        perm = np.random.default_rng([int(seed), 20260925]).permutation(len(order))
        keep_n = max(1, int(round(len(order) * train_base_fraction)))
        kept = {order[i] for i in perm[:keep_n]}
        dropped = train_bases - kept
        train_bases = kept
    view0 = {}
    for f in files:
        pid, v = split_pid(f)
        if v == 0:
            view0[pid] = f
    no_v0 = [f for f in files if split_pid(f)[0] not in view0]

    def pick(bases):
        return [f for f in files if base_of[f] in bases and split_pid(f)[0] in view0]

    n_bases = len(set(base_of.values()))
    out = {'train': pick(train_bases), 'val': pick(va_a), 'test': pick(te_a),
           'view0': view0, 'base_of': base_of, 'records': records,
           'bases': {'train': sorted(train_bases), 'val': sorted(va_a), 'test': sorted(te_a),
                     'unused_rcore_holdout': sorted(excluded),
                     'unused_train_fraction': sorted(dropped)},
           'summary': {'n_files': len(files), 'n_bases': n_bases,
                       'train_bases': len(train_bases), 'val_bases': len(va_a),
                       'test_bases': len(te_a), 'excluded_rcore_holdout_bases': len(excluded),
                       'train_bases_before_fraction': n_train_full,
                       'excluded_train_fraction_bases': len(dropped),
                       'unused_bases': n_bases - len(train_bases) - len(va_a) - len(te_a),
                       'skipped_no_view0_pairs': len(no_v0), 'holdout': mode,
                       'holdout_requested': holdout, 'holdout_reason': reason,
                       'seed': seed, 'val_frac': val_frac, 'test_frac': test_frac,
                       'rcore_train_fraction': rcore_train_fraction,
                       'train_base_fraction': float(train_base_fraction)}}
    for k in ('train', 'val', 'test'):
        out['summary'][f'n_{k}_pairs'] = len(out[k])
        if not out[k]:
            raise ValueError(f'Split {k} is empty')
    return out


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def _to_grasp(X, T) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    return (np.asarray(X, dtype=np.float64) - T[:3, 3]) @ T[:3, :3]


def load_sample(path: str, view0_path: str) -> dict:
    """Load a sample and its complete-view reference into the grasp frame in metres."""
    with np.load(path, allow_pickle=False) as z:
        T = z['T_world_from_grasp']
        P = _to_grasp(z['input_points'], T)
        G = _to_grasp(z['gt_points'], T)
        roles = z['input_roles'].astype(np.int64)
        q = z['query'].astype(np.float64)
        vd = np.asarray(z['view_direction'], dtype=np.float64) @ np.asarray(T, np.float64)[:3, :3]
        gt_role = str(z['gt_role']) if 'gt_role' in z.files else ''
    if os.path.abspath(view0_path) == os.path.abspath(path):
        Fp = G.copy()
    else:
        with np.load(view0_path, allow_pickle=False) as z0:
            Fp = _to_grasp(z0['gt_points'], z0['T_world_from_grasp'])
    pid, v = split_pid(path)
    if gt_role:
        kind = KIND_POSITIVE if gt_role == 'base_only' else (
            KIND_CONTROL if pid.endswith('_valid_control') else KIND_NEGATIVE)
    else:
        kind = KIND_POSITIVE if _POSITIVE_PID.match(pid) else (
            KIND_CONTROL if pid.endswith('_valid_control') else KIND_NEGATIVE)
    return {'points': P, 'roles': roles, 'gt': G, 'F': Fp, 'query': q, 'view_dir': vd,
            'kind': kind, 'pid': pid, 'view': v}


def keep_labels(P, G, Fp, rules: dict) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Mark points close to the complete task surface or the view-specific target. The complete-view reference avoids excluding target points due to view-dependent projection."""
    kappa = rules['keep_eps_per_gt_spacing']
    eps_gt = kappa * median_nn_spacing(G)
    d_norm = cKDTree(G).query(P, k=1)[0] / eps_gt
    eps_F = float('nan')
    if Fp is not None and len(Fp):
        eps_F = kappa * median_nn_spacing(Fp)
        d_norm = np.minimum(d_norm, cKDTree(Fp).query(P, k=1)[0] / eps_F)
    return d_norm < 1.0, d_norm, float(eps_gt), float(eps_F)


def make_example(s: dict, rules: dict, norm_scale: float, n_queries: int,
                 rng: np.random.Generator, sigma_frac: Optional[float] = None,
                 extras: bool = False, base_ref: Optional[np.ndarray] = None) -> dict:
    """Construct one tensor sample, using the same two-stage noise law for training and validation."""
    rules = {**DEFAULT_SCALE_RULES, **rules}
    P, G, Fp, q = s['points'], s['gt'], s['F'], s['query']
    vd, vn = _unit(s['view_dir'])
    partial = vn > 1e-9
    s_obs = median_nn_spacing(P)                       # Remove duplicate samples.
    prm = scale_params(P, q, rules, obs_spacing=s_obs)
    s_F = median_nn_spacing(Fp)
    eps_surf = rules['eps_surf_per_F_spacing'] * s_F
    rho = rules['cover_per_F_spacing'] * s_F
    d_max = prm['d_max']
    sigma = (sample_noise_sigma(rng, prm['max_gap'], rules) if sigma_frac is None
             else float(sigma_frac) * prm['sigma_max'])
    Pn = P + rng.normal(0.0, sigma, size=P.shape)


    keep, d_keep_norm, eps_keep, eps_keep_F = keep_labels(P, G, Fp, rules)

    Rf = np.unique(np.concatenate([G, Fp], axis=0), axis=0)
    nR = estimate_normals(Rf)
    _, to_surf = surface_residual(Pn, Rf, nR, rho, tree=cKDTree(Rf))
    obs_off = clip_norm(to_surf, d_max)


    nF = n_queries // 2
    nU = n_queries // 4
    nB = n_queries - nF - nU
    jit = eps_surf * np.exp(rng.uniform(math.log(0.5), math.log(3.0), size=(nF, 1)))
    qF = Fp[rng.integers(0, len(Fp), nF)] + rng.normal(size=(nF, 3)) * jit
    lo = np.minimum(P.min(0), Fp.min(0)) - d_max
    hi = np.maximum(P.max(0), Fp.max(0)) + d_max
    qB = behind_queries(Pn, vd, nB, prm, rng) if partial else np.zeros((0, 3))
    nU = n_queries - nF - len(qB)
    lo_c, hi_c = core_box(q, rules)
    qU = np.concatenate([rng.uniform(lo_c, hi_c, size=(nU // 2, 3)),
                         rng.uniform(lo, hi, size=(nU - nU // 2, 3))], axis=0)
    Q = np.concatenate([qF, qU, qB], axis=0)
    state = visibility_state(Q, Pn, vd, prm['r'], prm['m'])
    nFn = estimate_normals(Fp)
    treeF = cKDTree(Fp)
    dq, to_q = surface_residual(Q, Fp, nFn, rho, tree=treeF)
    q_label = dq < eps_surf
    q_off = clip_norm(to_q, d_max)

    ns = float(norm_scale)
    out = {
        'x': torch.from_numpy(normalize_inputs(Pn, q, vd, ns)),
        'keep': torch.from_numpy(keep.astype(np.float32)),
        'obs_off': torch.from_numpy((obs_off / ns).astype(np.float32)),
        'queries': torch.from_numpy((Q / ns).astype(np.float32)),
        'q_state': torch.from_numpy(state.astype(np.int64)),
        'q_label': torch.from_numpy(q_label.astype(np.float32)),
        'q_off': torch.from_numpy((q_off / ns).astype(np.float32)),
        'd_max': torch.tensor(d_max / ns, dtype=torch.float32),
    }
    if extras:
        if len(Fp) != N_F_FIXED:
            sel = rng.choice(len(Fp), N_F_FIXED, replace=len(Fp) < N_F_FIXED)
            F_fix, nF_fix = Fp[sel], nFn[sel]
        else:
            F_fix, nF_fix = Fp, nFn
        F_state = visibility_state(F_fix, Pn, vd, prm['r'], prm['m'])
        if s['kind'] == KIND_POSITIVE:
            fail = np.zeros(len(P), bool)
            fail_valid = True
        elif base_ref is not None and len(base_ref):
            db, _ = cKDTree(base_ref).query(P, k=1)
            fail = keep & (db > eps_keep)
            fail_valid = True
        else:
            fail = np.zeros(len(P), bool)
            fail_valid = False
        f32 = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))
        out.update({
            'roles': torch.from_numpy(s['roles']),
            'kind': torch.tensor(s['kind']),
            'partial': torch.tensor(bool(partial)),
            'fail_mask': torch.from_numpy(fail),
            'fail_valid': torch.tensor(bool(fail_valid)),
            'obs_m': f32(Pn), 'clean_m': f32(P), 'F_m': f32(F_fix), 'F_normals': f32(nF_fix),
            'F_state': torch.from_numpy(F_state.astype(np.int64)),
            'query12': f32(q), 'view_dir': f32(vd),
            'rho': f32(rho), 'eps_surf': f32(eps_surf), 'eps_keep': f32(eps_keep),
            's_obs': f32(s_obs), 'r': f32(prm['r']), 'm': f32(prm['m']),
            'sigma': f32(sigma), 'd_max_m': f32(d_max), 'max_gap': f32(prm['max_gap']),

            'd_gt_eps': f32(d_keep_norm),
        })
    return out


class TaskGeoDataset(Dataset):
    """Sample schema-v3 pairs. Evaluation fixes noise and queries by seed and sample index."""

    def __init__(self, files: Sequence[str], view0_of_pid: Dict[str, str], rules: dict,
                 norm_scale: float, n_queries: int = 1024, train: bool = True, seed: int = 0,
                 extras: bool = False, base_refs: Optional[Dict[str, np.ndarray]] = None,
                 base_of: Optional[Dict[str, str]] = None,
                 val_sigma_frac: Optional[float] = None):
        self.files = list(files)
        self.view0 = view0_of_pid
        self.rules = dict(rules)
        self.norm_scale = float(norm_scale)
        self.n_queries = int(n_queries)
        self.train = bool(train)
        self.seed = int(seed)
        self.extras = bool(extras)
        self.base_refs = base_refs or {}
        self.base_of = base_of or {}

        self.val_sigma_frac = val_sigma_frac

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        path = self.files[idx]
        pid, _ = split_pid(path)
        s = load_sample(path, self.view0[pid])
        if self.train:
            rng = np.random.default_rng()
            sigma_frac = None
        else:
            rng = np.random.default_rng([self.seed, int(idx)])
            sigma_frac = self.val_sigma_frac
        base_ref = self.base_refs.get(self.base_of.get(path, ''), None)
        return make_example(s, self.rules, self.norm_scale, self.n_queries, rng,
                            sigma_frac=sigma_frac, extras=self.extras, base_ref=base_ref)


def worker_init(worker_id: int) -> None:
    """Set a fallback NumPy global seed for the worker."""
    np.random.seed((torch.initial_seed() + worker_id) % (2 ** 32))


def build_base_refs(files: Sequence[str], view0_of_pid: Dict[str, str],
                    base_of: Dict[str, str], bases: set, max_per_base: int = 3) -> Dict[str, np.ndarray]:
    """Build the reference base surface from positive complete-view targets sharing the same seed geometry and grasp frame."""
    by_base: Dict[str, List[str]] = {}
    for pid, f in sorted(view0_of_pid.items()):
        b = base_of.get(f)
        if b in bases and _POSITIVE_PID.match(pid):
            by_base.setdefault(b, []).append(f)
    refs = {}
    for b, fs in by_base.items():
        parts = []
        for f in fs[:max_per_base]:
            with np.load(f, allow_pickle=False) as z:
                if 'gt_role' in z.files and str(z['gt_role']) != 'base_only':
                    continue
                parts.append(_to_grasp(z['gt_points'], z['T_world_from_grasp']))
        if parts:
            refs[b] = np.concatenate(parts, axis=0)
    return refs


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def resolve_scale_rules(files: Sequence[str], view0_of_pid: Dict[str, str], n_pairs: int = 300,
                        seed: int = 0, base_rules: Optional[dict] = None,
                        coverage_quantile: float = 0.98, log=print) -> Tuple[dict, dict]:
    """Estimate data-dependent geometry scales from training records and report the resulting millimetre quantities."""
    rules = {**DEFAULT_SCALE_RULES, **(base_rules or {})}
    rng = np.random.default_rng(seed)
    files = list(files)
    partial = [f for f in files if split_pid(f)[1] > 0]
    full = [f for f in files if split_pid(f)[1] == 0]
    pick_p = [partial[i] for i in rng.choice(len(partial), min(n_pairs, len(partial)),
                                             replace=False)] if partial else []
    pick_f = [full[i] for i in rng.choice(len(full), min(max(n_pairs // 3, 1), len(full)),
                                          replace=False)] if full else []
    ratios, leaks, stats = [], [], {'s_obs_partial': [], 's_obs_full': [], 's_F': [], 's_gt': [],
                                    'max_gap': []}
    for f in pick_p + pick_f:
        s = load_sample(f, view0_of_pid[split_pid(f)[0]])
        s_F, s_gt, s_obs = (median_nn_spacing(s['F']), median_nn_spacing(s['gt']),
                            median_nn_spacing(s['points']))
        stats['s_F'].append(s_F)
        stats['s_gt'].append(s_gt)
        stats['max_gap'].append(float(s['query'][2]))
        stats['s_obs_partial' if s['view'] > 0 else 's_obs_full'].append(s_obs)
        if s['view'] > 0 and np.isfinite(s_F) and s_F > 0:
            d, _ = cKDTree(s['F']).query(s['gt'], k=1)
            ratios.append(d / s_F)


            z, _ = _unit(s['view_dir'])
            B = _view_basis(z)
            r = rules['r_per_obs_spacing'] * s_obs
            dl, _ = cKDTree(np.unique(s['points'], axis=0) @ B).query(s['gt'] @ B, k=1)
            leaks.append(float(np.mean(dl > r)))

    flip_n = flip_all = flip_g = n_g = 0
    for f in pick_p:
        s = load_sample(f, view0_of_pid[split_pid(f)[0]])
        new, _, _, _ = keep_labels(s['points'], s['gt'], s['F'], rules)
        old, _, _, _ = keep_labels(s['points'], s['gt'], None, rules)
        g = s['roles'] == ROLE_GROWTH
        flip_n += int((new & ~old).sum()); flip_all += len(new)
        flip_g += int((new & ~old & g).sum()); n_g += int(g.sum())
    if ratios:
        kappa = float(np.quantile(np.concatenate(ratios), coverage_quantile))
        kappa = float(np.clip(round(kappa, 2), 1.5, 4.0))
        rules['cover_per_F_spacing'] = kappa
        rules['keep_eps_per_gt_spacing'] = kappa
    else:
        log('[scale] No partial views in the training set; using the default coverage scale')
    med = {k: (float(np.median(v)) if v else float('nan')) for k, v in stats.items()}
    mg = med['max_gap']
    sig = rules['sigma_max_per_max_gap'] * mg
    sig_low = min(rules.get('sigma_low_per_max_gap', rules['sigma_max_per_max_gap']) * mg, sig)
    r_p = rules['r_per_obs_spacing'] * med['s_obs_partial']
    resolved = {
        'n_pairs_sampled': len(pick_p) + len(pick_f),
        'coverage_quantile': coverage_quantile,
        'kappa_cover': rules['cover_per_F_spacing'],
        'max_gap_mm': mg * 1e3,
        'sigma_max_mm': sig * 1e3,
        'sigma_low_mm': sig_low * 1e3,
        'sigma_low_mass': rules.get('sigma_low_mass', 0.5),
        'd_max_mm': rules['d_max_per_sigma_max'] * sig * 1e3,
        's_obs_partial_mm': med['s_obs_partial'] * 1e3,
        's_obs_full_mm': med['s_obs_full'] * 1e3,
        's_F_mm': med['s_F'] * 1e3,
        's_gt_mm': med['s_gt'] * 1e3,
        'eps_keep_mm': rules['keep_eps_per_gt_spacing'] * med['s_gt'] * 1e3,
        'eps_surf_mm': rules['eps_surf_per_F_spacing'] * med['s_F'] * 1e3,
        'rho_mm': rules['cover_per_F_spacing'] * med['s_F'] * 1e3,
        'r_partial_mm': r_p * 1e3,
        'm_partial_mm': max(rules['m_per_r'] * r_p, rules['m_per_sigma_max'] * sig) * 1e3,
        'norm_scale_auto_m': rules['norm_scale_per_max_gap'] * mg,
        'ray_leak_rate_at_r': float(np.mean(leaks)) if leaks else float('nan'),
        'eps_keep_F_mm': rules['keep_eps_per_gt_spacing'] * med['s_F'] * 1e3,

        'keep_flip_frac_all': flip_n / max(flip_all, 1),
        'keep_flip_frac_growth_role': flip_g / max(n_g, 1),
    }
    return rules, resolved

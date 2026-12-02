"""TaskGeo 训练数据：直接读现有 schema v3 pairs，不重新生成。

每条样本 = 某个抓取 pid 的某个视角 v（``pair_id = f"{pid}_view{v}"``）。
所有标签都由已有字段离线导出：

* keep 标签：干净输入点在 F 或本视角 ``gt_points`` 的 ε 内（``keep_labels``；
  2026-09-25 前只看本视角 gt，是个标签 bug，见该函数文档）。阈值不写死 1.5 mm，
  而是 κ × 各自参考点云的间距，κ 由数据实测，见 ``resolve_scale_rules``。
* 观测偏移目标：带噪输入点投到 (本视角 gt ∪ F) 的局部切平面上的位移，截到 d_max。
* 完整任务表面 F = 同一 pid 的 view0 ``gt_points``（view0 是无遮挡的完整表面）。
  每条记录各自有随机刚体变换，两边都先变回抓取系。view0 缺失的 pid 跳过。
* 查询点（默认 1024）：1/2 在 F 附近抖动（尺度 0.5–3 ε_surf 对数均匀）、
  1/4 均匀（一半在核心区、一半在窗口盒）、1/4 在观测表面背后。
  可见性状态由**本视角带噪观测** + 视线方向算（``taskgeo.visibility_state``）；
  只有 UNKNOWN 的查询进表面损失；标签 = 到 F 的切平面距离 < ε_surf；
  偏移目标 = 投到 F 切平面，截到 d_max。view0 没有未知区。
* 在线增广：输入点加高斯噪声，σ 两段式抽样（各一半：U[0, 2%·gap] 与 U[2%·gap, σ_max]，
  σ_max 默认 4%·gap），标签始终由干净点算。
  **不做 patch dropout**：裸点云上挖掉的洞在可见性判断里和"看穿了"
  （已知空）无法区分，会教模型把真实的已知空当成遮挡。

数据划分（``build_splits``）：RGI-14 数据集与 A_gt（models/data.PairDataset，
seed 0 / val 0.15 / test 0.15）逐 base 相同，并用 ``holdout='agt+rcore'`` 再把 R_core
（grasp_reducer.split_by_base，train 0.8 / seed 0）的留出 base 也从训练集里拿掉——
两次运行的划分并不一致，只有这样两边的留出物体才都保持没见过。其他夹爪的新数据集
没有旧模型要对齐，训练脚本的 ``--holdout auto`` 会改用普通按 base 划分
（val 0.10 / test 0.05），不浪费 base。
"""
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

#: 与 window_pair.ROLE_GROWTH 相同（测试里核对）。这里不 import window_pair，
#: 免得每个 DataLoader worker 都拉起 grasp_metrics / rgi14_spec。
ROLE_GROWTH = 4
KIND_POSITIVE, KIND_NEGATIVE, KIND_CONTROL = 0, 1, 2
KIND_NAMES = {KIND_POSITIVE: 'positive', KIND_NEGATIVE: 'negative', KIND_CONTROL: 'control'}
_POSITIVE_PID = re.compile(r'^base_\d+_v\d+_K\d+$')
N_F_FIXED = 512   #: 验证 extras 里 F 的固定点数（便于成批堆叠）


# ---------------------------------------------------------------------------
# 文件、pid、划分
# ---------------------------------------------------------------------------

def list_pair_files(root: str) -> List[str]:
    """与 data.PairDataset 相同的文件发现顺序。"""
    files = sorted(glob.glob(os.path.join(root, '*.npz')))
    if not files:
        files = sorted(glob.glob(os.path.join(root, 'pairs', '*.npz')))
    if not files:
        raise ValueError(f'在 {root} 及其 pairs/ 子目录下都找不到 *.npz')
    return files


def split_pid(path: str) -> Tuple[str, int]:
    stem = Path(path).stem
    pid, _, v = stem.rpartition('_view')
    if not pid or not v.isdigit():
        raise ValueError(f'pair_id 不是 <pid>_view<k> 形式: {stem}')
    return pid, int(v)


def load_records(root: str) -> Dict[str, dict]:
    path = os.path.join(root, 'pairs.json')
    if not os.path.exists(path):
        raise ValueError(f'缺少 {path}：没有显式 pair_id -> base_id 映射就不能按 base 划分')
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
    """逐字复刻 data.PairDataset.__init__ 的 base 划分（tests 里与原实现对拍）。"""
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
    """R_core/R_plain 的训练 base（直接调 grasp_reducer.split_by_base）。"""
    from grasp_reducer import base_id, split_by_base
    paths = [Path(f) for f in files]
    tr, _, _, _ = split_by_base(paths, records, train_fraction, seed)
    return {base_id(p, records) for p in tr}


#: 各划分模式的默认 (val_frac, test_frac)。agt / agt+rcore 必须与 A_gt 相同，
#: none 用于新数据集（没有旧模型要对齐，不必留 30%）。
SPLIT_FRAC_DEFAULTS = {'agt': (0.15, 0.15), 'agt+rcore': (0.15, 0.15), 'none': (0.10, 0.05)}
HOLDOUT_MODES = ('auto', 'agt', 'agt+rcore', 'none')


def dataset_gripper(root: str) -> dict:
    """数据集用的夹爪：优先读 config_used.json（生成器开跑就写），否则看样本的 query。"""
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
    """'auto' -> RGI-14 数据集用 'agt+rcore'（与旧 RGI 模型的留出集对齐，结果可比），
    其他夹爪的数据集用 'none'（普通按 base 划分）。返回 (模式, 理由)。"""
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
    """按 base 划分。

    holdout:
      'agt'        与 A_gt 逐 base 相同（data.PairDataset 的划分）；
      'agt+rcore'  同上，再把 R_core 的留出 base 从训练集拿掉（旧 RGI 结果可比）；
      'none'       普通按 base 划分（同一算法，默认 val 0.10 / test 0.05）；
      'auto'       见 ``resolve_holdout``。
    val_frac / test_frac 为 None 时取该模式的默认值（SPLIT_FRAC_DEFAULTS）。
    train_base_fraction < 1：只保留按 seed 固定的一部分**训练** base（数据量曲线用），
    val/test 不变；不同比例取的是同一个随机排列的前缀，所以小比例的 base 集合
    嵌套在大比例的里面。
    """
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
        raise ValueError('每个文件都成了独立 base —— pairs.json 的 base_id 映射坏了')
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
            raise ValueError(f'split {k} 为空')
    return out


# ---------------------------------------------------------------------------
# 读样本、造标签
# ---------------------------------------------------------------------------

def _to_grasp(X, T) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    return (np.asarray(X, dtype=np.float64) - T[:3, 3]) @ T[:3, :3]


def load_sample(path: str, view0_path: str) -> dict:
    """一条记录 + 它的 view0，全部变回抓取系（米）。"""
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
    """keep 标签：干净输入点在 F（view0 的完整任务表面）或本视角 gt 的 ε 内。

    只用本视角 gt 是个标签 bug：inverse_pipeline.visible_indices 按各自点云的投影范围
    分像素，观测（带生长的整个物体）和 gt（只有基体）落在两套不同的像素网格上，
    观测里看得到的基体表面点，gt-only 的 z-buffer 不一定选中（实测约 14% 的
    "标签 0"外围点其实在 F 上）。任务表面上的点不管哪套 z-buffer 选没选中都算。
    两个参考各用自己的覆盖半径 κ×间距（F 覆盖两面，更稀）。Fp=None（缺 view0）
    时退回只用本视角 gt。

    返回 (keep, d_norm, eps_gt, eps_F)；d_norm = min(d_gt/eps_gt, d_F/eps_F)，<1 即 keep。
    """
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
    """由一个 ``load_sample`` 结果造出一条训练样本（numpy -> torch 张量字典）。

    sigma_frac=None：σ 按两段式分布抽（``taskgeo.sample_noise_sigma``，训练与验证都用；
    验证时 rng 按 (seed, idx) 固定，所以每个 epoch 是同一组噪声）；
    给定值：σ = sigma_frac·σ_max（单元测试用）。
    extras=True 时附带验证指标需要的原始量（米制）。
    """
    rules = {**DEFAULT_SCALE_RULES, **rules}
    P, G, Fp, q = s['points'], s['gt'], s['F'], s['query']
    vd, vn = _unit(s['view_dir'])
    partial = vn > 1e-9
    s_obs = median_nn_spacing(P)                       # 干净观测（去重）
    prm = scale_params(P, q, rules, obs_spacing=s_obs)
    s_F = median_nn_spacing(Fp)
    eps_surf = rules['eps_surf_per_F_spacing'] * s_F
    rho = rules['cover_per_F_spacing'] * s_F
    d_max = prm['d_max']
    sigma = (sample_noise_sigma(rng, prm['max_gap'], rules) if sigma_frac is None
             else float(sigma_frac) * prm['sigma_max'])
    Pn = P + rng.normal(0.0, sigma, size=P.shape)

    # --- 观测分支 ---
    keep, d_keep_norm, eps_keep, eps_keep_F = keep_labels(P, G, Fp, rules)
    # 偏移目标：投到 F ∪ 本视角 gt 的局部切平面（与 keep 标签同一参考集）
    Rf = np.unique(np.concatenate([G, Fp], axis=0), axis=0)
    nR = estimate_normals(Rf)
    _, to_surf = surface_residual(Pn, Rf, nR, rho, tree=cKDTree(Rf))
    obs_off = clip_norm(to_surf, d_max)

    # --- 查询分支 ---
    nF = n_queries // 2
    nU = n_queries // 4
    nB = n_queries - nF - nU
    jit = eps_surf * np.exp(rng.uniform(math.log(0.5), math.log(3.0), size=(nF, 1)))
    qF = Fp[rng.integers(0, len(Fp), nF)] + rng.normal(size=(nF, 3)) * jit
    lo = np.minimum(P.min(0), Fp.min(0)) - d_max
    hi = np.maximum(P.max(0), Fp.max(0)) + d_max
    qB = behind_queries(Pn, vd, nB, prm, rng) if partial else np.zeros((0, 3))
    nU = n_queries - nF - len(qB)
    lo_c, hi_c = core_box(q, rules)        # 一半均匀撒核心区（与推理采样同分布），一半撒整个窗口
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
            # 干净输入点到 keep 参考（F ∪ 本视角 gt）的距离，以各自 ε 为单位（<1 即 keep）
            'd_gt_eps': f32(d_keep_norm),
        })
    return out


class TaskGeoDataset(Dataset):
    """schema v3 pairs -> TaskGeo 样本。train=True 时噪声/查询随机；否则按 (seed, idx) 固定。"""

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
        #: None = 验证也按训练的两段式分布抽 σ（按 idx 固定）；给数值 = 固定 σ/σ_max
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
    """每个 worker 自己的 numpy 全局种子（本模块用 default_rng()，这里只为保险）。"""
    np.random.seed((torch.initial_seed() + worker_id) % (2 ** 32))


def build_base_refs(files: Sequence[str], view0_of_pid: Dict[str, str],
                    base_of: Dict[str, str], bases: set, max_per_base: int = 3) -> Dict[str, np.ndarray]:
    """base_id -> 该 base 的"纯基体"表面（抓取系）：同一 base 下至多 max_per_base 个
    正样本 view0 的 gt_points 之并。同一 base 的所有变体共享 seed 几何与抓取系
    （inverse_pipeline.seed_template 只依赖 base 编号），所以正样本的 F 就是
    负样本里"基体"那一部分；负样本 gt 中离它远的点 = 失败几何（干预）。"""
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
# 尺度规则：由数据解出
# ---------------------------------------------------------------------------

def resolve_scale_rules(files: Sequence[str], view0_of_pid: Dict[str, str], n_pairs: int = 300,
                        seed: int = 0, base_rules: Optional[dict] = None,
                        coverage_quantile: float = 0.98, log=print) -> Tuple[dict, dict]:
    """从训练集抽样解出数据相关的常数，并统计各尺度参数的实际取值（mm）。

    覆盖系数 κ：同一 pid 的部分视角 gt 与 view0 gt(=F) 是同一表面的两组独立
    随机样本，dist(gt_v -> F)/间距(F) 的 ``coverage_quantile`` 分位数就是
    "真实表面点在 κ 个间距内能找到样本"的 κ。它同时用作 ε_keep（对本视角 gt）
    与覆盖半径 ρ（对 F）的系数。
    """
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
            # 射线漏空率：本视角可见表面样本（gt_v）的视线在 r 内找不到任何观测点的比例。
            # 漏空 -> 被误判为已知空 -> 少补（安全方向）。实测 RGI 约 1.5%。
            z, _ = _unit(s['view_dir'])
            B = _view_basis(z)
            r = rules['r_per_obs_spacing'] * s_obs
            dl, _ = cKDTree(np.unique(s['points'], axis=0) @ B).query(s['gt'] @ B, k=1)
            leaks.append(float(np.mean(dl > r)))
    # 旧标签（只看本视角 gt）-> 新标签（F ∪ gt）翻转的比例，用解出的 κ 算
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
        log('[scale] 训练集里没有部分视角，覆盖系数用默认值')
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
        # 部分视角上 keep 标签 0->1 的比例（相对只看本视角 gt 的旧规则）
        'keep_flip_frac_all': flip_n / max(flip_all, 1),
        'keep_flip_frac_growth_role': flip_g / max(n_g, 1),
    }
    return rules, resolved

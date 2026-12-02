"""TaskGeo 训练：观测分支（keep + 有界去噪偏移）+ 查询分支（未知区表面补全）。

  python models/train_taskgeo.py --data artifacts/rgi_scale/data --out runs/taskgeo \
      --epochs 24 --batch-size 32 --epoch-pairs 40000 --num-workers 8 --device cuda

四项损失（仅此四项）：
  BCE(keep, 按 batch 类别平衡) + smooth-L1(观测偏移 / d_max, 只在 keep 正例上)
  + BCE(表面, 只在 UNKNOWN 查询上, 类别平衡) + smooth-L1(查询偏移 / d_max, 只在未知正例上)
偏移都除以本样本的 d_max，所以损失与尺度无关。

每个 epoch 在留出 base 的固定子集上验证（history.json），best.pt 的选择规则：
  score = keep_F1 + 0.5 × unknown_recovery − 2 × false_fill
即：观测分支的 keep F1 是主体；补全要加分必须"补得到"，而每一个假填充点
的代价是一个被找回点的 4 倍（按比例计）。什么都不补的模型 score = keep_F1，
补全只有在 recovery > 4 × false_fill 时才会让分数变高。
另外对每个验证样本断言：虚拟点落在已知空（VIS_FREE）的数量恰为 0。

噪声：σ 两段式抽样——各一半落在 U[0, σ_low] 与 U[σ_low, σ_max]，σ_low = 2%·gap，
σ_max = --sigma-max-frac × gap（默认 4%），gap = query[2] 最大开口。验证用同一分布
（按样本固定），keep F1 / 偏移残差按低/高两段分别报告。

外围点（nuisance）指标的口径（2026-09-25 修正）
------------------------------------------------
window_pair.classify_roles 的 role 4 是"外围"：核心管、手指扫掠体、接触球以外的
一切点，**其中包括基体自身的表面**。实测服务器数据上 role 4 点有 67–78% 落在 gt 的
ε_keep 内（中位 0.6 ε），按 gt 标签本就该保留，所以"role 4 被丢掉的比例"
的上限只有 ~0.33，旧指标 0.373 反映的是口径而不是模型。现在：
  nuisance_removal            = keep 标签为 0 的外围点里被模型丢掉的比例（主指标）
  discard_recall              = 所有 keep 标签为 0 的点里被丢掉的比例
  nuisance_removal_role4      = 旧口径（全部 role 4），仅供与旧结果对照
  nuisance_label_ceiling      = role 4 里标签为 0 的比例（旧口径的上限）
  growth_dist_hist            = role 4 点到 gt 的距离 / ε_keep 的直方图
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from taskgeo import (VIS_FREE, VIS_UNKNOWN, TaskGeoNet, infer_items,  # noqa: E402
                     init_from_selectionnet, surface_residual, visibility_state)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from train_select import SeededEpochSampler, build_lr_lambda  # noqa: E402
import taskgeo_data as td  # noqa: E402

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

SELECTION_RULE = 'score = keep_f1 + 0.5*unknown_recovery - 2.0*false_fill'
#: 外围点到 gt 距离（以 ε_keep 为单位）的直方图分箱；<1 即按标签应保留
GROWTH_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, float('inf')))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 损失
# ---------------------------------------------------------------------------

def balanced_bce(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """按 batch 类别平衡的 BCE：正负两类各占一半权重。只有一类时退化为普通 BCE。"""
    if mask is not None:
        logits, labels = logits[mask], labels[mask]
    if labels.numel() == 0:
        return logits.sum() * 0.0
    pos = labels > 0.5
    n = labels.numel()
    n_pos, n_neg = int(pos.sum()), n - int(pos.sum())
    raw = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    if n_pos == 0 or n_neg == 0:
        return raw.mean()
    w = torch.where(pos, torch.full_like(raw, 0.5 * n / n_pos), torch.full_like(raw, 0.5 * n / n_neg))
    return (raw * w).mean()


def offset_loss(pred: torch.Tensor, target: torch.Tensor, d_max: torch.Tensor,
                mask: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    """smooth-L1((pred-target)/d_max)，只在 mask 上。"""
    if not bool(mask.any()):
        return pred.sum() * 0.0
    e = (pred - target) / d_max.view(-1, 1, 1)
    e = e[mask]
    return F.smooth_l1_loss(e, torch.zeros_like(e), beta=beta)


def compute_losses(out: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], w: Dict[str, float]):
    keep = b['keep']
    unk = b['q_state'] == VIS_UNKNOWN
    qpos = unk & (b['q_label'] > 0.5)
    parts = {
        'keep': balanced_bce(out['keep_logit'], keep),
        'obs_off': offset_loss(out['obs_offset'], b['obs_off'], b['d_max'], keep > 0.5),
        'surf': balanced_bce(out['surf_logit'], b['q_label'], unk),
        'q_off': offset_loss(out['query_offset'], b['q_off'], b['d_max'], qpos),
    }
    total = sum(w[k] * v for k, v in parts.items())
    return total, parts


# ---------------------------------------------------------------------------
# 验证
# ---------------------------------------------------------------------------

class _Acc:
    """流式计数器。"""

    def __init__(self):
        self.c: Dict[str, float] = {}

    def add(self, k, v):
        self.c[k] = self.c.get(k, 0.0) + float(v)

    def get(self, k, default=0.0):
        return self.c.get(k, default)

    def ratio(self, a, b):
        d = self.c.get(b, 0.0)
        return float(self.c.get(a, 0.0) / d) if d > 0 else None


@torch.no_grad()
def evaluate(model, loader, cfg, device, weights, n_queries: int, max_batch: int,
             desc: str = 'val') -> Dict:
    model.eval()
    ns = float(cfg['norm_scale'])
    acc = _Acc()
    rec_vals, loss_hist = [], []
    idx_base = 0
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model(b['x'], b['queries'], b['d_max'])
        total, parts = compute_losses(out, b, weights)
        loss_hist.append(dict({k: float(v) for k, v in parts.items()}, total=float(total)))
        kp = torch.sigmoid(out['keep_logit'])
        pred = kp >= 0.5
        lab = b['keep'] > 0.5
        acc.add('k_tp', (pred & lab).sum()); acc.add('k_fp', (pred & ~lab).sum())
        acc.add('k_fn', (~pred & lab).sum())
        # 偏移残差（米）：去噪后 vs 不去噪，只在 keep 正例上
        res = ((out['obs_offset'] - b['obs_off']).norm(dim=-1) * ns)[lab]
        base = (b['obs_off'].norm(dim=-1) * ns)[lab]
        acc.add('off_res_sum', res.sum()); acc.add('off_base_sum', base.sum()); acc.add('off_n', lab.sum())
        # 训练式查询上的表面分类（只看 UNKNOWN）
        unk = b['q_state'] == VIS_UNKNOWN
        sp = (torch.sigmoid(out['surf_logit']) >= 0.5) & unk
        sl = (b['q_label'] > 0.5) & unk
        acc.add('q_tp', (sp & sl).sum()); acc.add('q_fp', (sp & ~sl).sum()); acc.add('q_fn', (~sp & sl).sum())
        # 外围点：见模块文档的口径说明
        growth = b['roles'] == td.ROLE_GROWTH
        acc.add('growth_n', growth.sum()); acc.add('growth_drop', (growth & ~pred).sum())
        g0 = growth & ~lab
        acc.add('growth_l0_n', g0.sum()); acc.add('growth_l0_drop', (g0 & ~pred).sum())
        acc.add('l0_n', (~lab).sum()); acc.add('l0_drop', (~lab & ~pred).sum())
        dg = b['d_gt_eps'][growth]
        for i_bin, (lo_b, hi_b) in enumerate(GROWTH_BINS):
            acc.add(f'gbin{i_bin}', ((dg >= lo_b) & (dg < hi_b)).sum())
        # 噪声分段：低段 σ <= σ_low
        high = (b['sigma'] > cfg['noise']['sigma_low_frac'] * b['max_gap']).view(-1, 1)
        err = (out['obs_offset'] - b['obs_off']).norm(dim=-1) * ns
        raw = b['obs_off'].norm(dim=-1) * ns
        for name, sel in (('lo', ~high), ('hi', high)):
            acc.add(f'k_tp_{name}', (pred & lab & sel).sum())
            acc.add(f'k_fp_{name}', (pred & ~lab & sel).sum())
            acc.add(f'k_fn_{name}', (~pred & lab & sel).sum())
            acc.add(f'off_res_{name}', err[lab & sel].sum())
            acc.add(f'off_base_{name}', raw[lab & sel].sum())
            acc.add(f'off_n_{name}', (lab & sel).sum())
            acc.add(f'k_n_{name}', sel.sum() * lab.shape[1])
        # 负样本/对照：失败几何（干预）被保留的比例
        fv = b['fail_valid'].view(-1, 1)
        for kind, name in ((td.KIND_NEGATIVE, 'neg'), (td.KIND_CONTROL, 'ctl')):
            fm = b['fail_mask'] & fv & (b['kind'] == kind).view(-1, 1)
            acc.add(f'fail_{name}_n', fm.sum()); acc.add(f'fail_{name}_keep', (fm & pred).sum())

        # --- 推理路径（与 TaskGeoPredictor 完全相同）---
        B = b['x'].shape[0]
        cpu = {k: v.cpu().numpy() for k, v in batch.items() if k in
               ('obs_m', 'query12', 'view_dir', 's_obs', 'r', 'm', 'F_m', 'F_normals', 'F_state',
                'rho', 'eps_surf', 'partial')}
        items = [{'points_grasp': cpu['obs_m'][i], 'query12': cpu['query12'][i],
                  'view_dir_grasp': cpu['view_dir'][i], 'obs_spacing': float(cpu['s_obs'][i]),
                  'seed': 7919 * (idx_base + i) + 17} for i in range(B)]
        idx_base += B
        res_items = infer_items(model, cfg, items, device, n_queries=n_queries, max_batch=max_batch)
        for i, ro in enumerate(res_items):
            V = ro['points'][ro['source'] == 1].astype(np.float64)
            obs, vd = cpu['obs_m'][i].astype(np.float64), cpu['view_dir'][i].astype(np.float64)
            r, m = float(cpu['r'][i]), float(cpu['m'][i])
            Fm, rho = cpu['F_m'][i].astype(np.float64), float(cpu['rho'][i])
            acc.add('n_pairs', 1)
            acc.add('n_virtual', len(V))
            if len(V):
                st = visibility_state(V, obs, vd, r, m)
                n_free = int((st == VIS_FREE).sum())
                assert n_free == 0, f'{n_free} 个虚拟点落在已知空里——门控失效'
                assert bool(cpu['partial'][i]), '全视角不应该产出虚拟点'
                dF, _ = cKDTree(Fm).query(V, k=1)
                acc.add('v_false', (dF > rho).sum())
                dt, _ = surface_residual(V, Fm, cpu['F_normals'][i], rho)
                acc.add('v_tight', (dt < float(cpu['eps_surf'][i])).sum())
            if bool(cpu['partial'][i]):
                Fu = Fm[cpu['F_state'][i] == VIS_UNKNOWN]
                acc.add('n_partial', 1)
                acc.add('n_virtual_partial', len(V))
                if len(Fu):
                    if len(V):
                        d, _ = cKDTree(V).query(Fu, k=1)
                        rec_vals.append(float(np.mean(d < rho)))
                    else:
                        rec_vals.append(0.0)

    tp, fp, fn = acc.get('k_tp'), acc.get('k_fp'), acc.get('k_fn')
    kp_ = tp / max(tp + fp, 1.0)
    kr_ = tp / max(tp + fn, 1.0)
    kf1 = 2 * kp_ * kr_ / max(kp_ + kr_, 1e-12)
    qtp, qfp, qfn = acc.get('q_tp'), acc.get('q_fp'), acc.get('q_fn')
    n_v = acc.get('n_virtual')
    false_fill = acc.get('v_false') / n_v if n_v > 0 else 0.0
    recovery = float(np.mean(rec_vals)) if rec_vals else 0.0
    mean_loss = {k: float(np.mean([h[k] for h in loss_hist])) for k in loss_hist[0]} if loss_hist else {}
    m = {
        'loss': mean_loss,
        'keep_precision': kp_, 'keep_recall': kr_, 'keep_f1': kf1,
        'offset_residual_mm': 1e3 * acc.get('off_res_sum') / max(acc.get('off_n'), 1.0),
        'offset_residual_no_correction_mm': 1e3 * acc.get('off_base_sum') / max(acc.get('off_n'), 1.0),
        'surf_query_precision': qtp / max(qtp + qfp, 1.0), 'surf_query_recall': qtp / max(qtp + qfn, 1.0),
        'unknown_recovery': recovery, 'n_recovery_pairs': len(rec_vals),
        'false_fill': false_fill,
        'virtual_tight_precision': (acc.get('v_tight') / n_v) if n_v > 0 else None,
        'virtual_in_known_free': 0,
        'mean_virtual_per_partial_pair': acc.get('n_virtual_partial') / max(acc.get('n_partial'), 1.0),
        'nuisance_removal': acc.ratio('growth_l0_drop', 'growth_l0_n'),
        'discard_recall': acc.ratio('l0_drop', 'l0_n'),
        'nuisance_removal_role4': acc.ratio('growth_drop', 'growth_n'),
        'nuisance_label_ceiling': acc.ratio('growth_l0_n', 'growth_n'),
        'growth_dist_hist': {f'[{lo_b},{hi_b})': acc.get(f'gbin{i}') / max(acc.get('growth_n'), 1.0)
                             for i, (lo_b, hi_b) in enumerate(GROWTH_BINS)},
        'failure_preservation_neg': acc.ratio('fail_neg_keep', 'fail_neg_n'),
        'failure_preservation_ctl': acc.ratio('fail_ctl_keep', 'fail_ctl_n'),
        'n_pairs': int(acc.get('n_pairs')),
    }
    for name in ('lo', 'hi'):
        tp_, fp_, fn_ = acc.get(f'k_tp_{name}'), acc.get(f'k_fp_{name}'), acc.get(f'k_fn_{name}')
        p_, r_ = tp_ / max(tp_ + fp_, 1.0), tp_ / max(tp_ + fn_, 1.0)
        n_off = max(acc.get(f'off_n_{name}'), 1.0)
        # None 只表示这一段没有验证样本；有样本但 TP=0 时 F1 就是 0
        m[f'keep_f1_noise_{name}'] = (2 * p_ * r_ / max(p_ + r_, 1e-12)
                                      if acc.get(f'k_n_{name}') > 0 else None)
        m[f'offset_residual_mm_noise_{name}'] = 1e3 * acc.get(f'off_res_{name}') / n_off
        m[f'offset_residual_no_correction_mm_noise_{name}'] = 1e3 * acc.get(f'off_base_{name}') / n_off
    m['score'] = kf1 + 0.5 * recovery - 2.0 * false_fill
    return m


# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description='Train TaskGeo (observed + query branches)')
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=24)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--epoch-pairs', type=int, default=40000,
                    help='每个 epoch 从训练集无放回抽这么多对（每 epoch 重抽）；0 = 全量')
    ap.add_argument('--val-pairs', type=int, default=1500,
                    help='验证用留出集的固定子集大小（每 epoch 同一批）；0 = 全量')
    ap.add_argument('--test-pairs', type=int, default=3000,
                    help='训练结束后在 A_gt 的 test base 上用 best.pt 评估的对数；0 = 跳过')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-queries', type=int, default=1024, help='训练时每个样本的查询点数')
    ap.add_argument('--val-queries', type=int, default=2048, help='验证推理路径每个样本的查询点数')
    ap.add_argument('--warmup-epochs', type=float, default=1.0)
    ap.add_argument('--min-lr-ratio', type=float, default=0.02)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--amp', dest='amp', action='store_true', default=True)
    ap.add_argument('--no-amp', dest='amp', action='store_false')
    ap.add_argument('--init-from', default='',
                    help='可选：SelectionNet 检查点（A_gt/best_model.pt）按形状初始化主干和观测头，'
                         '并沿用其 sidecar 的归一化尺度')
    ap.add_argument('--norm-scale', type=float, default=0.0, help='0 = 由数据解出（或随 --init-from）')
    ap.add_argument('--holdout', choices=list(td.HOLDOUT_MODES), default='auto',
                    help="auto（默认）：数据集 config_used.json 的夹爪是 RGI-14 -> agt+rcore（与旧 RGI "
                         "模型的留出集对齐）；否则 none（普通按 base 划分，val 0.10 / test 0.05）")
    ap.add_argument('--split-seed', type=int, default=0, help='A_gt / R_core 都是 seed 0')
    ap.add_argument('--val-frac', type=float, default=None,
                    help='默认随划分模式：agt / agt+rcore 0.15（与 A_gt 相同），none 0.10')
    ap.add_argument('--test-frac', type=float, default=None,
                    help='默认随划分模式：agt / agt+rcore 0.15（与 A_gt 相同），none 0.05')
    ap.add_argument('--rcore-train-fraction', type=float, default=0.8)
    ap.add_argument('--train-base-fraction', type=float, default=1.0,
                    help='只用按 seed 固定的这一比例的训练 base（数据量曲线）；val/test 不变。'
                         '不同比例嵌套：0.075 的 base 都在 0.25 的里面')
    ap.add_argument('--scale-pairs', type=int, default=300, help='解尺度常数时抽样的训练对数')
    ap.add_argument('--sigma-max-frac', type=float, default=0.04,
                    help='噪声上界 σ_max = 此值 × 最大开口 query[2]（旧版 0.02）。d_max = 2.5σ_max、'
                         'm = max(2r, 3σ_max) 随之变化，推理时按检查点里存的值')
    ap.add_argument('--sigma-low-frac', type=float, default=0.02,
                    help='两段式噪声的分界 σ_low = 此值 × 最大开口')
    ap.add_argument('--sigma-low-mass', type=float, default=0.5,
                    help='σ 落在低段 U[0, σ_low] 的概率，其余落在 U[σ_low, σ_max]')
    ap.add_argument('--dmax-frac', type=float, default=None,
                    help='观测/查询偏移上界 d_max = 此值 × 最大开口，与噪声上界脱钩'
                         '（不给则沿用 d_max = 2.5σ_max）。s04 的 2.5×0.04 = 0.10 在真实 CAD 上'
                         '让"判可抓"精度下降；0.05 即第一版的上界')
    ap.add_argument('--max-hours', type=float, default=0.0,
                    help='墙钟预算（小时）。下一个 epoch 预计会超时就提前停；0 = 不限')
    ap.add_argument('--max-steps', type=int, default=0, help='调试用：每个 epoch 最多这么多步')
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--w-keep', type=float, default=1.0)
    ap.add_argument('--w-obs-off', type=float, default=1.0)
    ap.add_argument('--w-surf', type=float, default=1.0)
    ap.add_argument('--w-q-off', type=float, default=1.0)
    return ap.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        log('CUDA 不可用，改用 CPU')
        args.device = 'cpu'
    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == 'cuda')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 划分 ---
    sp = td.build_splits(args.data, seed=args.split_seed, val_frac=args.val_frac,
                         test_frac=args.test_frac, rcore_train_fraction=args.rcore_train_fraction,
                         holdout=args.holdout, train_base_fraction=args.train_base_fraction)
    ss = sp['summary']
    log(f"划分模式 {ss['holdout']}（请求 {ss['holdout_requested']}：{ss['holdout_reason']}），"
        f"val {ss['val_frac']} / test {ss['test_frac']}")
    log(f"  base：共 {ss['n_bases']} = train {ss['train_bases']} + val {ss['val_bases']} + "
        f"test {ss['test_bases']} + 未用 {ss['unused_bases']}（R_core 留出 "
        f"{ss['excluded_rcore_holdout_bases']}，train-base-fraction {ss['train_base_fraction']} "
        f"丢掉 {ss['excluded_train_fraction_bases']}/{ss['train_bases_before_fraction']}）")
    log(f"  点云：train {ss['n_train_pairs']} / val {ss['n_val_pairs']} / test {ss['n_test_pairs']}，"
        f"缺 view0 跳过 {ss['skipped_no_view0_pairs']}")

    # --- 尺度 ---
    noise = {'sigma_max_frac': args.sigma_max_frac, 'sigma_low_frac': args.sigma_low_frac,
             'sigma_low_mass': args.sigma_low_mass,
             'scheme': 'p=sigma_low_mass: U[0, sigma_low_frac*gap]; else U[sigma_low_frac*gap, '
                       'sigma_max_frac*gap]; gap = query[2]; val uses the same law, fixed per sample'}
    if not (args.sigma_max_frac > 0 and args.sigma_low_frac >= 0 and 0 <= args.sigma_low_mass <= 1):
        raise ValueError(f'bad noise settings {noise}')
    base_rules = {'sigma_max_per_max_gap': args.sigma_max_frac,
                  'sigma_low_per_max_gap': args.sigma_low_frac,
                  'sigma_low_mass': args.sigma_low_mass}
    if args.dmax_frac is not None:
        if not args.dmax_frac > 0:
            raise ValueError(f'--dmax-frac must be positive, got {args.dmax_frac}')
        # 规则里只有 d_max_per_sigma_max；换算后 d_max = dmax_frac × 最大开口
        base_rules['d_max_per_sigma_max'] = args.dmax_frac / args.sigma_max_frac
        noise['dmax_frac'] = args.dmax_frac
    rules, resolved = td.resolve_scale_rules(
        sp['train'], sp['view0'], n_pairs=args.scale_pairs, seed=args.seed,
        base_rules=base_rules)
    norm_scale, norm_src = resolved['norm_scale_auto_m'], 'auto: norm_scale_per_max_gap x median max_gap'
    init_sidecar = None
    if args.init_from:
        sc = Path(args.init_from).with_name('best_model.json')
        if sc.exists():
            init_sidecar = json.loads(sc.read_text(encoding='utf-8'))
            if init_sidecar.get('scale'):
                norm_scale, norm_src = float(init_sidecar['scale']), f'init sidecar {sc}'
    if args.norm_scale > 0:
        norm_scale, norm_src = args.norm_scale, 'cli'
    log('尺度参数（中位数，由数据/夹爪尺寸解出）:')
    for k, v in resolved.items():
        log(f'    {k:>22s} = {v:.4f}' if isinstance(v, float) else f'    {k:>22s} = {v}')
    log(f'    {"norm_scale_m":>22s} = {norm_scale:.4f}  ({norm_src})')

    # --- 数据 ---
    val_bases = {sp['base_of'][f] for f in sp['val']}
    test_bases = {sp['base_of'][f] for f in sp['test']}
    refs = td.build_base_refs(sp['val'] + sp['test'], sp['view0'], sp['base_of'], val_bases | test_bases)
    log(f'失败几何参考: {len(refs)} 个留出 base 有正样本基体')
    common = dict(view0_of_pid=sp['view0'], rules=rules, norm_scale=norm_scale)
    train_ds = td.TaskGeoDataset(sp['train'], n_queries=args.n_queries, train=True, **common)
    val_ds = td.TaskGeoDataset(sp['val'], n_queries=args.n_queries, train=False, seed=args.seed,
                               extras=True, base_refs=refs, base_of=sp['base_of'], **common)
    test_ds = td.TaskGeoDataset(sp['test'], n_queries=args.n_queries, train=False, seed=args.seed + 1,
                                extras=True, base_refs=refs, base_of=sp['base_of'], **common)
    lk = dict(num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
              worker_init_fn=td.worker_init)
    if args.num_workers > 0:
        lk.update(persistent_workers=True, prefetch_factor=4)
    train_sampler = None
    if args.epoch_pairs > 0:
        train_sampler = SeededEpochSampler(len(train_ds), args.epoch_pairs, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler,
                                  drop_last=True, **lk)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **lk)
    val_sampler = SeededEpochSampler(len(val_ds), args.val_pairs or len(val_ds), seed=args.seed)
    val_bs = max(1, min(args.batch_size, 16))
    val_loader = DataLoader(val_ds, batch_size=val_bs, sampler=val_sampler, **lk)

    # --- 模型 ---
    model = TaskGeoNet()
    copied = []
    if args.init_from:
        copied = init_from_selectionnet(model, args.init_from)
        log(f'从 {args.init_from} 拷贝了 {len(copied)} 个张量')
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    weights = {'keep': args.w_keep, 'obs_off': args.w_obs_off, 'surf': args.w_surf, 'q_off': args.w_q_off}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader) if not args.max_steps else min(len(train_loader), args.max_steps)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = int(round(args.warmup_epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, build_lr_lambda(warmup, total_steps, args.min_lr_ratio, 'cosine'))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    cfg = {
        'norm_scale': float(norm_scale), 'norm_scale_source': norm_src, 'noise': noise,
        'scale_rules': rules, 'resolved_scale_mm': resolved,
        'n_input': 2048, 'n_queries_train': args.n_queries,
        'model': {'k': model.k, 'edge_dims': [64, 64, 128], 'q_k': model.q_k, 'q_feat': 128,
                  'in_channels': TaskGeoNet.IN_CHANNELS, 'arch': model.arch,
                  'local_geo': model.local_geo_enabled},
        'input_layout': 'xyz/norm_scale(3) + query12 (q[:9]/norm_scale, q[10]/35) + view_dir(3), grasp frame',
        'view_dir_convention': 'object -> camera (inverse_pipeline.visible_indices keeps max x.view)',
        'selection_rule': SELECTION_RULE,
        'split': sp['summary'], 'split_bases': sp['bases'], 'args': vars(args), 'n_params': n_params,
        'init_from': args.init_from, 'init_copied': copied, 'amp': use_amp,
        'steps_per_epoch': steps_per_epoch, 'total_steps': total_steps, 'warmup_steps': warmup,
        'loss_weights': weights,
    }
    (out_dir / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=float),
                                         encoding='utf-8')
    log(f'模型参数 {n_params}，AMP={use_amp}，steps/epoch={steps_per_epoch}，total={total_steps}，'
        f'train={len(train_ds)} val={len(val_sampler)}/{len(val_ds)} test={len(test_ds)}')

    history: List[Dict] = []
    best_score, best_epoch = -float('inf'), -1
    epoch_times = []
    step = 0
    for epoch in range(args.epochs):
        if args.max_hours > 0 and epoch_times:
            elapsed = (time.time() - t_start) / 3600
            if elapsed + 1.15 * np.mean(epoch_times) / 3600 > args.max_hours:
                log(f'时间预算 {args.max_hours} h：已用 {elapsed:.2f} h，下一个 epoch 会超时，提前停止')
                break
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        # 在 GPU 上累加，只在打日志时同步一次
        run = {k: torch.zeros((), device=device) for k in ('total', 'keep', 'obs_off', 'surf', 'q_off')}
        n_b, n_s, t_last = 0, 0, time.time()
        for bi, batch in enumerate(train_loader):
            if args.max_steps and bi >= args.max_steps:
                break
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(b['x'], b['queries'], b['d_max'])
            total, parts = compute_losses(out, b, weights)
            opt.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            n_b += 1
            n_s += b['x'].shape[0]
            run['total'] += total.detach()
            for k, v in parts.items():
                run[k] += v.detach()
            if args.log_every and (bi + 1) % args.log_every == 0:
                dt = time.time() - t_last
                log(f'  ep {epoch + 1} step {bi + 1}/{steps_per_epoch} '
                    + ' '.join(f'{k}={float(run[k]) / n_b:.4f}' for k in run)
                    + f' | {args.log_every * args.batch_size / max(dt, 1e-9):.0f} 对/s'
                    + f' lr={opt.param_groups[0]["lr"]:.2e}')
                t_last = time.time()
        train_time = time.time() - t0
        tv = time.time()
        vm = evaluate(model, val_loader, cfg, device, weights, args.val_queries, max_batch=32)
        val_time = time.time() - tv
        ep_time = time.time() - t0
        epoch_times.append(ep_time)
        rec = {'epoch': epoch + 1, 'train_loss': {k: float(v) / max(n_b, 1) for k, v in run.items()},
               'val': vm, 'lr': opt.param_groups[0]['lr'], 'train_time_s': train_time,
               'val_time_s': val_time, 'pairs_per_s': n_s / max(train_time, 1e-9), 'step': step}
        history.append(rec)
        (out_dir / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2,
                                                         default=float), encoding='utf-8')
        fmt = lambda x: 'NA' if x is None else f'{x:.3f}'
        log(f'epoch {epoch + 1}/{args.epochs}  train={rec["train_loss"]["total"]:.4f}  '
            f'val={vm["loss"].get("total", float("nan")):.4f}  '
            f'keepP/R={vm["keep_precision"]:.3f}/{vm["keep_recall"]:.3f}  '
            f'off={vm["offset_residual_mm"]:.3f}mm(无修正 {vm["offset_residual_no_correction_mm"]:.3f})  '
            f'rec={vm["unknown_recovery"]:.3f}  ff={vm["false_fill"]:.3f}  '
            f'nV={vm["mean_virtual_per_partial_pair"]:.0f}  '
            f'nuis={fmt(vm["nuisance_removal"])}(role4 {fmt(vm["nuisance_removal_role4"])}/上限 '
            f'{fmt(vm["nuisance_label_ceiling"])})  '
            f'F1低/高噪={fmt(vm["keep_f1_noise_lo"])}/{fmt(vm["keep_f1_noise_hi"])}  '
            f'off高噪={vm["offset_residual_mm_noise_hi"]:.3f}mm(无修正 '
            f'{vm["offset_residual_no_correction_mm_noise_hi"]:.3f})  '
            f'fail={fmt(vm["failure_preservation_neg"])}  score={vm["score"]:.4f}  '
            f'({train_time:.0f}+{val_time:.0f}s, {rec["pairs_per_s"]:.0f} 对/s)')
        ck = {'state_dict': model.state_dict(), 'config': cfg, 'epoch': epoch + 1, 'val_metrics': vm}
        torch.save(ck, out_dir / 'last.pt')
        if vm['score'] > best_score:
            best_score, best_epoch = vm['score'], epoch + 1
            torch.save(ck, out_dir / 'best.pt')
            log(f'  -> best.pt（score={best_score:.4f}）')

    summary = {'best_epoch': best_epoch, 'best_score': best_score, 'selection_rule': SELECTION_RULE,
               'epochs_run': len(history), 'wall_time_h': (time.time() - t_start) / 3600}
    if args.test_pairs and (out_dir / 'best.pt').exists():
        ck = torch.load(out_dir / 'best.pt', map_location=device)
        model.load_state_dict(ck['state_dict'])
        ts = SeededEpochSampler(len(test_ds), args.test_pairs, seed=args.seed + 1)
        tl = DataLoader(test_ds, batch_size=val_bs, sampler=ts, **lk)
        tm = evaluate(model, tl, cfg, device, weights, args.val_queries, max_batch=32, desc='test')
        summary['test'] = tm
        log(f'TEST（A_gt test base，{tm["n_pairs"]} 对）: keepP/R={tm["keep_precision"]:.3f}/'
            f'{tm["keep_recall"]:.3f} rec={tm["unknown_recovery"]:.3f} ff={tm["false_fill"]:.3f} '
            f'nuis={tm["nuisance_removal"]} (role4 {tm["nuisance_removal_role4"]}, 上限 '
            f'{tm["nuisance_label_ceiling"]}) fail={tm["failure_preservation_neg"]}')
    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                          encoding='utf-8')
    log(f'完成：best epoch {best_epoch}，score {best_score:.4f}，用时 {summary["wall_time_h"]:.2f} h')


if __name__ == '__main__':
    main()

"""Train the observation keep/denoising branch and the occluded surface-completion branch."""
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

GROWTH_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, float('inf')))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def balanced_bce(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """Balance positive and negative BCE classes equally when both are present."""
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
    """Evaluate smooth-L1 offsets in units of d_max on masked points."""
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

# ---------------------------------------------------------------------------

class _Acc:
    """Accumulate metrics across streaming batches."""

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

        res = ((out['obs_offset'] - b['obs_off']).norm(dim=-1) * ns)[lab]
        base = (b['obs_off'].norm(dim=-1) * ns)[lab]
        acc.add('off_res_sum', res.sum()); acc.add('off_base_sum', base.sum()); acc.add('off_n', lab.sum())

        unk = b['q_state'] == VIS_UNKNOWN
        sp = (torch.sigmoid(out['surf_logit']) >= 0.5) & unk
        sl = (b['q_label'] > 0.5) & unk
        acc.add('q_tp', (sp & sl).sum()); acc.add('q_fp', (sp & ~sl).sum()); acc.add('q_fn', (~sp & sl).sum())

        growth = b['roles'] == td.ROLE_GROWTH
        acc.add('growth_n', growth.sum()); acc.add('growth_drop', (growth & ~pred).sum())
        g0 = growth & ~lab
        acc.add('growth_l0_n', g0.sum()); acc.add('growth_l0_drop', (g0 & ~pred).sum())
        acc.add('l0_n', (~lab).sum()); acc.add('l0_drop', (~lab & ~pred).sum())
        dg = b['d_gt_eps'][growth]
        for i_bin, (lo_b, hi_b) in enumerate(GROWTH_BINS):
            acc.add(f'gbin{i_bin}', ((dg >= lo_b) & (dg < hi_b)).sum())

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

        fv = b['fail_valid'].view(-1, 1)
        for kind, name in ((td.KIND_NEGATIVE, 'neg'), (td.KIND_CONTROL, 'ctl')):
            fm = b['fail_mask'] & fv & (b['kind'] == kind).view(-1, 1)
            acc.add(f'fail_{name}_n', fm.sum()); acc.add(f'fail_{name}_keep', (fm & pred).sum())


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
                assert n_free == 0, f'Visibility gate returned {n_free} virtual points in known-free space'
                assert bool(cpu['partial'][i]), 'Full-view observations should yield zero virtual points'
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
                    help='Training pairs drawn without replacement per epoch. Zero uses the full set.')
    ap.add_argument('--val-pairs', type=int, default=1500,
                    help='Fixed held-out subset size for validation. Zero uses the full set.')
    ap.add_argument('--test-pairs', type=int, default=3000,
                    help='Pairs to evaluate with best.pt on A_gt test bases after training. Zero skips this evaluation.')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-queries', type=int, default=1024, help='Training queries per sample')
    ap.add_argument('--val-queries', type=int, default=2048, help='Validation inference queries per sample')
    ap.add_argument('--warmup-epochs', type=float, default=1.0)
    ap.add_argument('--min-lr-ratio', type=float, default=0.02)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--amp', dest='amp', action='store_true', default=True)
    ap.add_argument('--no-amp', dest='amp', action='store_false')
    ap.add_argument('--init-from', default='',
                    help='Optional SelectionNet checkpoint to initialize compatible backbone and observation head weights'
                         ' and adopt its recorded normalization scale.')
    ap.add_argument('--norm-scale', type=float, default=0.0, help='Zero estimates the scale from the data or loads it with --init-from.')
    ap.add_argument('--holdout', choices=list(td.HOLDOUT_MODES), default='auto',
                    help='auto selects agt+rcore for RGI-14 data based on config_used.json'
                         ' and none otherwise (ordinary base split, val 0.10 and test 0.05).')
    ap.add_argument('--split-seed', type=int, default=0, help='A_gt and R_core both use seed 0')
    ap.add_argument('--val-frac', type=float, default=None,
                    help='Validation default is 0.15 for agt/agt+rcore and 0.10 for none.')
    ap.add_argument('--test-frac', type=float, default=None,
                    help='Test default is 0.15 for agt/agt+rcore and 0.05 for none.')
    ap.add_argument('--rcore-train-fraction', type=float, default=0.8)
    ap.add_argument('--train-base-fraction', type=float, default=1.0,
                    help='Use this fraction of training bases, chosen by seed. Validation and test are unchanged.'
                         'Training fractions are nested.')
    ap.add_argument('--scale-pairs', type=int, default=300, help='Number of sampled training pairs for estimating scales')
    ap.add_argument('--sigma-max-frac', type=float, default=0.04,
                    help='Noise maximum as a fraction of the maximum jaw opening (query[2]). Historical default was 0.02.'
                         ' d_max and m follow the saved checkpoint scales unless separately specified.')
    ap.add_argument('--sigma-low-frac', type=float, default=0.02,
                    help='Low-noise cutoff as a fraction of the maximum jaw opening')
    ap.add_argument('--sigma-low-mass', type=float, default=0.5,
                    help='Probability of uniform low noise over [0, sigma_low]. Otherwise, sample uniformly up to sigma_max.')
    ap.add_argument('--dmax-frac', type=float, default=None,
                    help='Offset cap as a fraction of maximum jaw opening, independent of noise.'
                         ' If omitted, use d_max = 2.5 * sigma_max.'
                         ' The legacy offset cap was 0.05.')
    ap.add_argument('--max-hours', type=float, default=0.0,
                    help='Wall-clock budget in hours. Stop before an epoch expected to exceed it. Zero disables the limit.')
    ap.add_argument('--max-steps', type=int, default=0, help='Debug limit on steps per epoch')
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
        log('CUDA unavailable; using CPU')
        args.device = 'cpu'
    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == 'cuda')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)


    sp = td.build_splits(args.data, seed=args.split_seed, val_frac=args.val_frac,
                         test_frac=args.test_frac, rcore_train_fraction=args.rcore_train_fraction,
                         holdout=args.holdout, train_base_fraction=args.train_base_fraction)
    ss = sp['summary']
    log(f"Split mode {ss['holdout']} (requested {ss['holdout_requested']}: {ss['holdout_reason']}), "
        f"val {ss['val_frac']} / test {ss['test_frac']}")
    log(f"  Bases: {ss['n_bases']} = {ss['train_bases']} train + {ss['val_bases']} val + "
        f"{ss['test_bases']} test + {ss['unused_bases']} unused (R_core holdout "
        f"{ss['excluded_rcore_holdout_bases']}，train-base-fraction {ss['train_base_fraction']} "
        f"excluded {ss['excluded_train_fraction_bases']}/{ss['train_bases_before_fraction']}).")
    log(f"  Point clouds: {ss['n_train_pairs']} train / {ss['n_val_pairs']} val / {ss['n_test_pairs']} test; "
        f"skipped {ss['skipped_no_view0_pairs']} without view0")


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
    log('Median geometry scales estimated from data and gripper dimensions:')
    for k, v in resolved.items():
        log(f'    {k:>22s} = {v:.4f}' if isinstance(v, float) else f'    {k:>22s} = {v}')
    log(f'    {"norm_scale_m":>22s} = {norm_scale:.4f}  ({norm_src})')


    val_bases = {sp['base_of'][f] for f in sp['val']}
    test_bases = {sp['base_of'][f] for f in sp['test']}
    refs = td.build_base_refs(sp['val'] + sp['test'], sp['view0'], sp['base_of'], val_bases | test_bases)
    log(f'Reference geometry: {len(refs)} held-out bases with positive examples')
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


    model = TaskGeoNet()
    copied = []
    if args.init_from:
        copied = init_from_selectionnet(model, args.init_from)
        log(f'From {args.init_from}, copied {len(copied)} tensors')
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
    log(f'Parameters {n_params}, AMP={use_amp}, steps/epoch={steps_per_epoch}, total={total_steps}, '
        f'train={len(train_ds)} val={len(val_sampler)}/{len(val_ds)} test={len(test_ds)}')

    history: List[Dict] = []
    best_score, best_epoch = -float('inf'), -1
    epoch_times = []
    step = 0
    for epoch in range(args.epochs):
        if args.max_hours > 0 and epoch_times:
            elapsed = (time.time() - t_start) / 3600
            if elapsed + 1.15 * np.mean(epoch_times) / 3600 > args.max_hours:
                log(f'Time budget {args.max_hours} h. Elapsed {elapsed:.2f} h; stopping before an epoch expected to exceed the budget.')
                break
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()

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
                    + f' | {args.log_every * args.batch_size / max(dt, 1e-9):.0f} pairs/s'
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
            f'off={vm["offset_residual_mm"]:.3f}mm (uncorrected {vm["offset_residual_no_correction_mm"]:.3f})  '
            f'rec={vm["unknown_recovery"]:.3f}  ff={vm["false_fill"]:.3f}  '
            f'nV={vm["mean_virtual_per_partial_pair"]:.0f}  '
            f'nuis={fmt(vm["nuisance_removal"])} (role4 {fmt(vm["nuisance_removal_role4"])} / upper bound '
            f'{fmt(vm["nuisance_label_ceiling"])})  '
            f'F1 low/high noise={fmt(vm["keep_f1_noise_lo"])}/{fmt(vm["keep_f1_noise_hi"])}  '
            f'off high noise={vm["offset_residual_mm_noise_hi"]:.3f}mm (uncorrected '
            f'{vm["offset_residual_no_correction_mm_noise_hi"]:.3f})  '
            f'fail={fmt(vm["failure_preservation_neg"])}  score={vm["score"]:.4f}  '
            f'({train_time:.0f}+{val_time:.0f}s, {rec["pairs_per_s"]:.0f} pairs/s)')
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
        log(f'TEST (A_gt test bases, {tm["n_pairs"]} pairs): keepP/R={tm["keep_precision"]:.3f}/'
            f'{tm["keep_recall"]:.3f} rec={tm["unknown_recovery"]:.3f} ff={tm["false_fill"]:.3f} '
            f'nuis={tm["nuisance_removal"]} (role4 {tm["nuisance_removal_role4"]}, upper bound '
            f'{tm["nuisance_label_ceiling"]}) fail={tm["failure_preservation_neg"]}')
    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                          encoding='utf-8')
    log(f'Finished: best epoch {best_epoch}, score {best_score:.4f}, duration {summary["wall_time_h"]:.2f} h')


if __name__ == '__main__':
    main()

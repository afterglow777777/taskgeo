"""DGCNN-based point cloud role selection training."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

_torch_dll_dirs=[]
if os.name=='nt':
    for _p in (Path(sys.prefix)/'bin',Path(sys.prefix)/'Library'/'bin'):
        if _p.is_dir(): _torch_dll_dirs.append(os.add_dll_directory(str(_p)))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

# Configure Windows console encoding
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 让脚本既能从 workbuddy_v1/ 跑（python models/train_select.py），
# 也能从 models/ 里跑，还能被当模块 import。
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from data import make_loaders, synthetic_dataset, collate_fn


class EdgeConv(nn.Module):
    """
    EdgeConv (DGCNN)。输入 (B, N, C)，邻接图由调用方预先算好并在各层之间复用。

    与原始 DGCNN 的差异（刻意为之）：原版每层在**特征空间**重算 kNN，
    这里固定用**空间**邻接图。理由有二：
      1) 我们要学的正是"局部几何拓扑与操作的关系"，空间邻域才是那个归纳偏置；
      2) 每层重算 cdist 在 CPU 上是主要开销，复用一次能省掉 2/3。
    """

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(2 * c_in, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """x: (B, N, C_in)   idx: (B, N, k)  ->  (B, N, C_out)"""
        B, N, C = x.shape
        k = idx.shape[-1]
        # 批内偏移展平索引：绝不能让不同样本的点互为邻居
        offset = torch.arange(B, device=x.device).view(B, 1, 1) * N
        flat = (idx + offset).reshape(-1)
        nb = x.reshape(B * N, C)[flat].view(B, N, k, C)
        xc = x.unsqueeze(2).expand(B, N, k, C)
        e = torch.cat([xc, nb - xc], dim=-1)          # (B,N,k,2C)
        e = e.permute(0, 3, 1, 2).contiguous()        # (B,2C,N,k)
        return self.mlp(e).max(dim=-1)[0].permute(0, 2, 1).contiguous()


#: kNN 分块的单块元素数上限，控制距离矩阵的峰值显存（~4 bytes/元素）。
_KNN_MAX_ELEMS = 3e7


def knn_graph(pos: torch.Tensor, k: int) -> torch.Tensor:
    """
    **逐样本**的 kNN 邻接图。pos (B,N,3) -> (B,N,k)。

    原实现把 batch 展平成 (B*N,3) 再做 cdist，于是不同物体的点被连成了邻居，
    而且距离矩阵变成 (B*N)^2（B=8、N=2048 时约 1 GB/层）。这里逐样本算，
    矩阵是 (B,N,N)，语义也才正确。
    """
    B, N, _ = pos.shape
    # 分块算。整批一次算会materialise (B,N,N) 的距离矩阵：B=32、N=2048 时
    # 就是 536 MB，而且 torch 1.13 的 CUDA topk 在这个规模上会直接
    # "illegal memory access"（实测 batch=24 正常、32 崩）。
    # 分块之后峰值显存与 batch 解耦，大 batch 也能跑。
    chunk = max(1, int(_KNN_MAX_ELEMS // max(N * N, 1)))
    outs = []
    for i in range(0, B, chunk):
        p = pos[i:i + chunk]
        d = torch.cdist(p, p)
        outs.append(d.topk(k + 1, dim=-1, largest=False).indices[..., 1:])
        del d
    return torch.cat(outs, dim=0)


class SelectionNet(nn.Module):
    """
    逐点 5 类角色分类（0/1 接触面, 2 连接核, 3 阻挡, 4 外围）。
    降维结果 = 预测角色 != 4 的点集。
    """

    def __init__(
        self,
        in_channels: int = 15,
        num_classes: int = 5,
        k: int = 16,
        edge_dims: Tuple[int, int, int] = (64, 64, 128),
    ):
        super().__init__()
        self.k = k
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.edge1 = EdgeConv(64, edge_dims[0])
        self.edge2 = EdgeConv(edge_dims[0], edge_dims[1])
        self.edge3 = EdgeConv(edge_dims[1], edge_dims[2])
        cat_dim = 64 + sum(edge_dims)

        # 全局特征：对逐点特征做 max-pool，再广播回每个点。
        # 原实现注释里写了 global max pooling 但实际没做，等于模型完全没有
        # 全局上下文 —— 而"这块几何在整个窗口里算不算外围"本来就需要全局参照。
        self.global_mlp = nn.Sequential(
            nn.Conv1d(cat_dim, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv1d(cat_dim + 256, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Conv1d(256, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """pos: (B, N, 3) -> logits (B, N, num_classes)"""
        if pos.dim() != 3 or pos.shape[-1] != 15:
            raise ValueError(f"expected conditioned (B,N,15), got {tuple(pos.shape)}")
        idx = knn_graph(pos[..., :3], self.k)
        f0 = self.stem(pos.transpose(1, 2)).transpose(1, 2)     # (B,N,64)
        f1 = self.edge1(f0, idx)
        f2 = self.edge2(f1, idx)
        f3 = self.edge3(f2, idx)
        cat = torch.cat([f0, f1, f2, f3], dim=-1).transpose(1, 2)   # (B,C,N)
        g = self.global_mlp(cat).max(dim=-1, keepdim=True)[0]       # (B,256,1)
        g = g.expand(-1, -1, cat.shape[-1])
        out = self.head(torch.cat([cat, g], dim=1))                 # (B,n_cls,N)
        return out.transpose(1, 2).contiguous()                     # (B,N,n_cls)


def compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 5,
) -> Dict[str, float]:
    """Compute overall accuracy and per-class IoU."""
    assert preds.shape == targets.shape
    flat=targets.astype(np.int64).ravel()*num_classes+preds.astype(np.int64).ravel()
    confusion=np.bincount(flat,minlength=num_classes*num_classes).reshape(num_classes,num_classes)
    return metrics_from_confusion(confusion)


def metrics_from_confusion(confusion: np.ndarray) -> Dict[str, float]:
    """Streaming-equivalent metrics from rows=true, columns=predicted counts."""
    confusion=np.asarray(confusion,dtype=np.int64)
    total=max(int(confusion.sum()),1)
    tp=np.diag(confusion).astype(float)
    fp=confusion.sum(axis=0)-tp
    fn=confusion.sum(axis=1)-tp
    ious=(tp/(tp+fp+fn+1e-6)).tolist()
    keep_tp=float(confusion[:-1,:-1].sum())
    keep_fp=float(confusion[-1,:-1].sum())
    keep_fn=float(confusion[:-1,-1].sum())
    return {
        "overall_acc": float(tp.sum()/total),
        "mean_iou": float(np.mean(ious)),
        "per_class_iou": ious,
        "reduction_iou": keep_tp/(keep_tp+keep_fp+keep_fn+1e-6),
        "baseline_keep_all": float(confusion[:-1,:].sum()/total),
        "baseline_discard_all": float(confusion[-1,:].sum()/total),
        "pred_keep_frac": float(confusion[:,:-1].sum()/total),
        "true_keep_frac": float(confusion[:-1,:].sum()/total),
    }


def class_weights_from_counts(class_counts: np.ndarray) -> np.ndarray:
    """Inverse-frequency weights without letting an absent class dominate."""
    counts=np.asarray(class_counts,dtype=np.float64)
    present=counts>0
    if not present.any(): raise ValueError("No labelled points in training split")
    weights=np.zeros_like(counts,dtype=np.float64)
    weights[present]=1.0/counts[present]
    weights[present]*=float(present.sum())/weights[present].sum()
    return weights.astype(np.float32)


class SeededEpochSampler(Sampler):
    """
    确定性的、逐 epoch 重新抽样的无放回子集采样器。

    用途双重：
      --epoch-pairs：每个 epoch 从训练集里重新抽 N 个样本（调用方在每个 epoch
      开始前调用 `set_epoch`，`__iter__` 据此换一个种子重新抽样）。
      --val-pairs：验证集固定子集 -- 调用方永远不调用 `set_epoch`，所以
      `epoch` 恒为 0，每次 `__iter__` 都抽出同一批索引，epoch 间可比。

    没有直接用 `torch.utils.data.RandomSampler(replacement=False,
    num_samples=N)`：该行为虽然新版 torch 支持，但依赖的是未在文档中承诺的
    实现细节（"先做一次全排列再截断"），换 torch 版本可能悄悄变成有放回或
    直接报错。这里自己实现，语义在所有 torch 版本上都一样。
    """

    def __init__(self, data_source_len: int, num_samples: int, seed: int):
        self.n = int(data_source_len)
        self.num_samples = max(1, min(int(num_samples), self.n))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.RandomState(self.seed + 1000 * self.epoch)
        idx = rng.choice(self.n, self.num_samples, replace=False)
        return iter(idx.tolist())

    def __len__(self) -> int:
        return self.num_samples


def build_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float, schedule: str):
    """
    返回一个 step -> lr 乘子的函数，交给 `torch.optim.lr_scheduler.LambdaLR`。

    warmup_steps 步内从 0.1x 线性升到 1.0x（如果 warmup_steps<=0 则跳过）；
    之后 schedule=="constant" 恒为 1.0x，schedule=="cosine" 余弦退火到
    min_lr_ratio，且**在最后一步（step=total_steps-1）精确落到 min_lr_ratio**，
    而不是渐近逼近 -- 这样最后一个 epoch 的 lr 是可预测的。
    """
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(0, min(int(warmup_steps), total_steps))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step / warmup_steps)
        if schedule == "constant":
            return 1.0
        denom = max(1, total_steps - warmup_steps - 1)
        prog = min(max((step - warmup_steps) / denom, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return lr_lambda


def _run_epoch(model, loader, criterion, optimizer, device, train, scheduler=None):
    """
    跑一个 epoch。训练与验证共用同一套前向/统计，避免两份代码算出不同口径。

    注意 batch 是**真的成批**的：(B,N,3) 一次前向、一次反传。原实现在 batch
    内又套了一层 `for points, roles in zip(...)`，等于 batch_size 恒为 1，
    既拿不到批并行，也让 BatchNorm 的统计量退化。

    confusion 的边长取自 model.num_classes，而不是硬编码 5：--label gt 模式下
    只有 2 类（keep/discard），硬编码会把 truth*5+pred 的索引算错。

    scheduler（如提供）按**迭代**步进，只在 train=True 时步进 -- 验证/测试
    过一遍数据不该消耗学习率日程的步数。
    """
    model.train(train)
    total_loss, n_batch = 0.0, 0
    nc = model.num_classes
    confusion=np.zeros((nc,nc),dtype=np.int64)
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if train else "eval", leave=False):
            pts = batch["points"].to(device)          # (B,N,3)
            roles = batch["roles"].to(device).long()  # (B,N)
            logits = model(pts)                       # (B,N,C)
            C = logits.shape[-1]
            loss = criterion(logits.reshape(-1, C), roles.reshape(-1))
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += float(loss.item())
            n_batch += 1
            pred=logits.argmax(dim=-1).reshape(-1)
            truth=roles.reshape(-1)
            counts=torch.bincount(truth*nc+pred,minlength=nc*nc).reshape(nc,nc)
            confusion+=counts.cpu().numpy()
    metrics=metrics_from_confusion(confusion)
    metrics["reduction_IoU"]=metrics["reduction_iou"]
    return total_loss / max(n_batch, 1), metrics


def train_epoch(model, loader, criterion, optimizer, device, scheduler=None):
    return _run_epoch(model, loader, criterion, optimizer, device, True, scheduler=scheduler)


def val_epoch(model, loader, criterion, device):
    return _run_epoch(model, loader, criterion, None, device, False)


# ---------------------------------------------------------------------------
# Geometric test evaluation (config A vs. causal GT, point-generation-comparable)
# ---------------------------------------------------------------------------

#: Core-region safety margin added to each half-extent, metres (1.5 mm). See
#: rgi14_spec.py:94 CoreEnvelope docstring for the axis convention this
#: assumes: grasp frame, x = closing axis, y = pad lateral, z = approach.
_CORE_MARGIN_M = 0.0015
_GEO_EPS_MM = 2.0


def _pair_query_state(npz_path: str) -> str:
    """Read just the `query_state` scalar field from a pair's npz. Cheap:
    np.load is lazy, this decodes one small array, not the whole archive."""
    try:
        with np.load(npz_path) as d:
            if "query_state" in d.files:
                return str(d["query_state"])
    except Exception:
        pass
    return "unknown"


def _geo_agg(records: List[Dict]) -> Dict:
    n = len(records)
    if n == 0:
        return {"n_pairs": 0, "coverage_at_2mm": None, "precision_at_2mm": None,
                "f1_at_2mm": None, "core_coverage_at_2mm": None, "n_core_pairs": 0}
    core_vals = [r["core_coverage"] for r in records if r["core_coverage"] is not None]
    return {
        "n_pairs": n,
        "coverage_at_2mm": float(np.mean([r["coverage"] for r in records])),
        "precision_at_2mm": float(np.mean([r["precision"] for r in records])),
        "f1_at_2mm": float(np.mean([r["f1"] for r in records])),
        "core_coverage_at_2mm": float(np.mean(core_vals)) if core_vals else None,
        "n_core_pairs": len(core_vals),
    }


def geometric_test_eval(model, test_ds, device, num_classes: int,
                         max_pairs: int, seed: int,
                         eps_mm: float = _GEO_EPS_MM) -> Dict:
    """
    在 TEST split 上，以「抓取系坐标系、米制」重新评估 config A 的几何质量，
    使其可与直接生成点的模型在同一因果 GT 上比较。

    kept = 预测类别 != 最后一类（与 5 类 role / 2 类 gt 两种模式通用，
    "discard"/"outer" 恒为最后一类，见 SelectionNet 类文档与
    viz_predictions.predict_config_a 的同一约定）。

    role 模式下这衡量的是"role 定义的 keep 集合与因果 GT 的关系"，不是
    直接对 GT 训练出来的几何精度 -- 两种 label 模式都跑这个评估，报告里要
    分清楚。
    """
    n = len(test_ds)
    n_sample = n if not max_pairs or max_pairs <= 0 else min(int(max_pairs), n)
    rng = np.random.RandomState(seed)
    idxs = rng.choice(n, n_sample, replace=False) if n_sample < n else np.arange(n)
    eps_m = eps_mm / 1000.0
    scale = float(test_ds.scale)

    records: List[Dict] = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for i in idxs:
            i = int(i)
            item = test_ds[i]
            if "gt_points" not in item:
                continue  # no causal GT for this pair; cannot score it

            pts15 = item["points"].unsqueeze(0).to(device)  # (1,N,15)
            logits = model(pts15)
            pred = logits[0].argmax(dim=-1).cpu().numpy()
            keep = pred != (num_classes - 1)

            points_m = item["points"][:, :3].numpy().astype(np.float64) * scale
            gt_m = item["gt_points"].numpy().astype(np.float64) * scale
            kept_m = points_m[keep]

            if len(kept_m) > 0:
                dist_gt_to_kept, _ = cKDTree(kept_m).query(gt_m, k=1)
                dist_kept_to_gt, _ = cKDTree(gt_m).query(kept_m, k=1)
                coverage = float(np.mean(dist_gt_to_kept <= eps_m))
                precision = float(np.mean(dist_kept_to_gt <= eps_m))
            else:
                dist_gt_to_kept = np.full(len(gt_m), np.inf)
                coverage = 0.0
                precision = 0.0

            f1 = (2.0 * precision * coverage / (precision + coverage)
                  if (precision + coverage) > 0 else 0.0)

            # Raw (metre) query, recovered from the conditioned/scaled tail
            # that data.py tiled onto every point (columns 3:15). This is
            # exactly data.py's `query[:9]/=scale; query[10]/=35.0`, inverted.
            q_raw = item["points"][0, 3:15].numpy().astype(np.float64).copy()
            q_raw[:9] *= scale
            q_raw[10] *= 35.0
            jaw, pad_w, pad_d = q_raw[0], q_raw[3], q_raw[4]
            core_mask = ((np.abs(gt_m[:, 0]) <= jaw / 2.0 + _CORE_MARGIN_M) &
                         (np.abs(gt_m[:, 1]) <= pad_w / 2.0 + _CORE_MARGIN_M) &
                         (np.abs(gt_m[:, 2]) <= pad_d / 2.0 + _CORE_MARGIN_M))
            core_coverage = (float(np.mean(dist_gt_to_kept[core_mask] <= eps_m))
                              if core_mask.any() else None)

            path = test_ds.files[i]
            pair_id = Path(path).stem
            records.append({
                "coverage": coverage, "precision": precision, "f1": f1,
                "core_coverage": core_coverage,
                "view": "full" if pair_id.endswith("_view0") else "partial",
                "query_state": _pair_query_state(path),
            })
    model.train(was_training)

    out = {"eps_mm": eps_mm, "n_sampled": len(idxs), "overall": _geo_agg(records)}
    out["by_view"] = {v: _geo_agg([r for r in records if r["view"] == v])
                       for v in ("full", "partial")}
    states = sorted(set(r["query_state"] for r in records))
    out["by_query_state"] = {s: _geo_agg([r for r in records if r["query_state"] == s])
                              for s in states}
    return out


def main():
    parser = argparse.ArgumentParser(description="Train point cloud selection model")
    parser.add_argument("--data", type=str, default=None, help="Data directory")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    parser.add_argument("--out", type=str, default="./checkpoints", help="Output directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="Generate and train on synthetic data")
    parser.add_argument("--label", type=str, default="role", choices=["role", "gt"],
                         help="Per-point label source: 'role' (default, unchanged) uses the "
                              "5-class input_roles field; 'gt' derives a binary keep/discard "
                              "label from distance to gt_points (causal ground truth).")
    parser.add_argument("--gt-eps-mm", type=float, default=1.5,
                         help="Distance threshold (mm) for --label gt. Ignored otherwise.")
    parser.add_argument("--lr-schedule", type=str, default="cosine", choices=["constant", "cosine"],
                         help="LR shape after warm-up. 'cosine' (default) anneals to "
                              "--min-lr-ratio * lr at the final training step; 'constant' "
                              "holds lr flat after warm-up.")
    parser.add_argument("--warmup-epochs", type=float, default=1.0,
                         help="Linear warm-up duration in epochs, from 0.1*lr to lr.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.02,
                         help="Cosine floor as a fraction of --lr, reached at the final step.")
    parser.add_argument("--epoch-pairs", type=int, default=0,
                         help="Draw this many distinct random TRAIN pairs per epoch (fresh, "
                              "seeded draw each epoch). 0 (default) = full train set, unchanged "
                              "behaviour.")
    parser.add_argument("--val-pairs", type=int, default=0,
                         help="Cap validation to a FIXED seeded subset of this many pairs (same "
                              "subset every epoch, so epochs stay comparable). 0 (default) = "
                              "full val split, unchanged behaviour.")
    parser.add_argument("--class-count-pairs", type=int, default=20000,
                         help="Compute class weights from a seeded random subset of at most this "
                              "many train pairs, reading labels directly (no model, no full pass).")
    parser.add_argument("--base-fraction", type=float, default=1.0,
                         help="Train split keeps a deterministic seeded random subset of this "
                              "fraction of its bases. val/test are never affected. 1.0 (default) "
                              "= unchanged behaviour.")
    parser.add_argument("--geo-eval-pairs", type=int, default=4000,
                         help="Geometric test evaluation (grasp-frame metres, causal GT) is "
                              "computed on a fixed seeded subset of at most this many TEST "
                              "pairs. 0 = every test pair.")

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Setup device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
    else:
        device = args.device

    # Prepare data
    if args.synthetic:
        data_dir = "./synthetic_data"
        print(f"Generating synthetic dataset in {data_dir}")
        synthetic_dataset(data_dir, n=64, seed=0)
    else:
        if args.data is None:
            raise ValueError("--data must be specified if not using --synthetic")
        data_dir = args.data

    print(f"Loading data from {data_dir}")
    num_classes = 2 if args.label == "gt" else 5
    train_loader, val_loader, test_loader = make_loaders(
        data_dir,batch_size=args.batch_size,seed=args.seed,
        num_workers=args.num_workers,pin_memory=args.pin_memory,
        label_mode=args.label,gt_eps_mm=args.gt_eps_mm,
        train_base_fraction=args.base_fraction)
    train_ds, val_ds, test_ds = train_loader.dataset, val_loader.dataset, test_loader.dataset
    print(f"Split sizes (pairs): train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
          + (f"  [base_fraction={args.base_fraction}]" if args.base_fraction != 1.0 else ""))

    loader_common = dict(num_workers=args.num_workers, pin_memory=args.pin_memory,
                          persistent_workers=(args.num_workers > 0))

    # --epoch-pairs: replace the train loader with one drawing a fresh, seeded,
    # without-replacement subset of N pairs each epoch (SeededEpochSampler
    # advances with `set_epoch` inside the training loop below). 0 = untouched,
    # byte-for-byte the old full-train-set-every-epoch behaviour.
    train_sampler = None
    if args.epoch_pairs and args.epoch_pairs > 0:
        train_sampler = SeededEpochSampler(len(train_ds), args.epoch_pairs, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler,
                                   collate_fn=collate_fn, **loader_common)

    # --val-pairs: replace the val loader with one drawing a FIXED seeded
    # subset (set_epoch is never called, so it's the same subset every time).
    if args.val_pairs and args.val_pairs > 0:
        val_sampler = SeededEpochSampler(len(val_ds), args.val_pairs, seed=args.seed)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, sampler=val_sampler,
                                 collate_fn=collate_fn, **loader_common)

    # Compute class weights from a seeded random subset of at most
    # --class-count-pairs train pairs, reading labels directly off the
    # dataset (no DataLoader batching, no model) -- NOT a full loader pass,
    # which on a real-scale run costs a full epoch of data loading (npz I/O +
    # the --label gt per-point cKDTree query) before training even starts.
    # Counted from the actual labels produced by the requested label_mode, so
    # --label gt gets weights fit to its own (binary) class balance rather
    # than the 5-class role counts.
    cc_rng = np.random.RandomState(args.seed)
    n_cc = min(args.class_count_pairs, len(train_ds)) if args.class_count_pairs > 0 else len(train_ds)
    cc_idx = cc_rng.choice(len(train_ds), n_cc, replace=False)
    class_counts=np.zeros(num_classes,dtype=np.int64)
    for i in tqdm(cc_idx, desc="class_counts", leave=False):
        item = train_ds[int(i)]
        class_counts+=np.bincount(item["roles"].numpy().reshape(-1),minlength=num_classes)
    class_weights=torch.from_numpy(class_weights_from_counts(class_counts)).to(device)

    print(f"Class weights (from {n_cc} sampled train pairs): {class_weights}")

    # Create model
    model = SelectionNet(num_classes=num_classes).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # LR schedule, stepped per iteration. steps_per_epoch is derived from the
    # loader actually in use (len(train_loader) reflects --epoch-pairs when
    # set, since DataLoader.__len__ delegates to len(sampler)), so total_steps
    # matches the real number of optimizer.step() calls regardless of
    # --epoch-pairs.
    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    lr_lambda = build_lr_lambda(warmup_steps, total_steps, args.min_lr_ratio, args.lr_schedule)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    print(f"LR schedule: {args.lr_schedule}, steps_per_epoch={steps_per_epoch}, "
          f"total_steps={total_steps}, warmup_steps={warmup_steps}, min_lr_ratio={args.min_lr_ratio}")

    # Training loop
    os.makedirs(args.out, exist_ok=True)
    best_reduction_iou = -float("inf")
    best_checkpoint = None
    history: List[Dict] = []

    print("\nStarting training...")
    print("Epoch | Train Loss | Val Loss | Reduction IoU | Baseline Keep |       LR | Time(s)")
    print("-" * 90)

    epoch_times = []

    for epoch in range(args.epochs):
        epoch_start = time.time()

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_metrics = train_epoch(model, train_loader, criterion, optimizer, device,
                                                  scheduler=scheduler)
        val_loss, val_metrics = val_epoch(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        reduction_iou = val_metrics["reduction_iou"]
        baseline_keep = val_metrics["baseline_keep_all"]

        print(f"{epoch+1:5d} | {train_loss:10.4f} | {val_loss:8.4f} | {reduction_iou:13.4f} | "
              f"{baseline_keep:12.4f} | {current_lr:8.6f} | {epoch_time:7.2f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_reduction_iou": reduction_iou,
            "lr": current_lr,
            "epoch_time_s": epoch_time,
        })

        # Save best checkpoint
        if reduction_iou > best_reduction_iou:
            best_reduction_iou = reduction_iou
            checkpoint_path = os.path.join(args.out, "best_model.pt")
            torch.save(model.state_dict(), checkpoint_path)
            best_checkpoint = checkpoint_path
            print(f"  -> Saved best model (reduction_iou={reduction_iou:.4f})")

    print("\n" + "="*65)
    avg_epoch_time = np.mean(epoch_times)
    print(f"Average time per epoch: {avg_epoch_time:.2f} seconds")
    print(f"Best reduction_iou: {best_reduction_iou:.4f}")

    # Final test evaluation
    if best_checkpoint:
        model.load_state_dict(torch.load(best_checkpoint))

    test_loss, test_metrics = val_epoch(model, test_loader, criterion, device)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Reduction IoU: {test_metrics['reduction_iou']:.4f}")
    print(f"Test Baseline Keep: {test_metrics['baseline_keep_all']:.4f}")
    print(f"Test Baseline Discard: {test_metrics['baseline_discard_all']:.4f}")
    print(f"Test Overall Accuracy: {test_metrics['overall_acc']:.4f}")
    print(f"Test Mean IoU: {test_metrics['mean_iou']:.4f}")

    # Geometric test evaluation: causal-GT quality in grasp-frame metres, on a
    # fixed seeded subset of the TEST split, so config A is comparable with a
    # point-generating model evaluated on the same causal GT.
    print("\nRunning geometric test evaluation...")
    geometric_test = geometric_test_eval(model, test_ds, device, num_classes,
                                          args.geo_eval_pairs, args.seed)
    geo_overall = geometric_test["overall"]
    print(f"Geometric test ({geo_overall['n_pairs']} pairs, eps={geometric_test['eps_mm']}mm): "
          f"coverage={geo_overall['coverage_at_2mm']} precision={geo_overall['precision_at_2mm']} "
          f"f1={geo_overall['f1_at_2mm']} core_coverage={geo_overall['core_coverage_at_2mm']} "
          f"(n_core_pairs={geo_overall['n_core_pairs']})")

    # Save metrics
    metrics_path = os.path.join(args.out, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "test_metrics": test_metrics,
            "best_reduction_iou": best_reduction_iou,
            "avg_epoch_time": avg_epoch_time,
            "n_params": n_params,
            "history": history,
            "geometric_test": geometric_test,
            "config": {
                "label_mode": args.label,
                "gt_eps_mm": args.gt_eps_mm,
                "lr_schedule": args.lr_schedule,
                "warmup_epochs": args.warmup_epochs,
                "min_lr_ratio": args.min_lr_ratio,
                "epoch_pairs": args.epoch_pairs,
                "val_pairs": args.val_pairs,
                "class_count_pairs": args.class_count_pairs,
                "base_fraction": args.base_fraction,
                "geo_eval_pairs": args.geo_eval_pairs,
            },
        }, f, indent=2, default=float)

    print(f"\nMetrics saved to {metrics_path}")

    # Sidecar so downstream loaders (viz_predictions.py, analyze_baselines.py,
    # ...) don't have to guess how this checkpoint's inputs/labels are shaped.
    in_channels = model.stem[0].in_channels
    sidecar = {
        "label_mode": args.label,
        "num_classes": num_classes,
        "gt_eps_mm": args.gt_eps_mm,
        "in_channels": in_channels,
        "scale": float(train_ds.scale),
        "seed": args.seed,
        "val_frac": float(train_ds.val_frac),
        "test_frac": float(train_ds.test_frac),
        "base_fraction": args.base_fraction,
    }
    sidecar_path = os.path.join(args.out, "best_model.json")
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2, default=float)
    print(f"Sidecar saved to {sidecar_path}")


if __name__ == "__main__":
    main()

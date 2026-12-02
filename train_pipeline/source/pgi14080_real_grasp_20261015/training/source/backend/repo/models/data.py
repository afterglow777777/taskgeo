"""Point cloud dataset for role-based selection."""
import glob
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset, DataLoader


class PairDataset(Dataset):
    """Point cloud selection dataset split by base_id."""

    TARGET_KEYS = ("target_points", "gt_points")
    LABEL_MODES = ("role", "gt")

    def __init__(
        self,
        root: str,
        split: str = "train",
        val_frac: float = 0.15,
        test_frac: float = 0.15,
        seed: int = 0,
        scale: float = 0.05,
        target_key: str = "target_points",
        label_mode: str = "role",
        gt_eps_mm: float = 1.5,
        train_base_fraction: float = 1.0,
    ):
        """
        Args:
            root: Directory containing *.npz files and pairs.json
            split: "train", "val", or "test"
            val_frac: Fraction of data for validation
            test_frac: Fraction of data for test
            seed: Random seed for reproducibility
            scale: Fixed scale for normalization (in meters)
            target_key: Diffusion supervision target. Must be exactly
                ``target_points`` (observed-surface selection) or ``gt_points``
                (causal geometry). The selected field is mandatory.
            label_mode: Per-point selection label used as ``roles`` in the
                returned sample. ``"role"`` (default) is the original 5-class
                ``input_roles`` field from the npz -- byte-for-byte the old
                behaviour. ``"gt"`` derives a binary keep/discard label per
                input point from nearest-neighbour distance to ``gt_points``
                (the causal ground truth): class 0 = keep (within
                ``gt_eps_mm``), class 1 = discard.
            gt_eps_mm: Distance threshold in millimetres used by
                ``label_mode="gt"``. Ignored otherwise.
            train_base_fraction: Only applies when split=="train". Keeps a
                deterministic seeded random subset of that fraction of the
                TRAIN bases (val/test bases and their file assignment are
                computed identically regardless of this value, so val/test
                are never affected). 1.0 (default) is a no-op -- the full
                train base set is kept, byte-for-byte the old behaviour.
                Must be in (0, 1]; at least one base is always kept.
        """
        self.root = root
        self.split = split
        self.scale = scale
        self.val_frac = val_frac
        self.test_frac = test_frac
        self.train_base_fraction = float(train_base_fraction)
        if target_key not in self.TARGET_KEYS:
            raise ValueError(
                f"target_key must be one of {self.TARGET_KEYS}, got {target_key!r}")
        self.target_key = target_key
        if label_mode not in self.LABEL_MODES:
            raise ValueError(
                f"label_mode must be one of {self.LABEL_MODES}, got {label_mode!r}")
        self.label_mode = label_mode
        self.gt_eps_mm = float(gt_eps_mm)

        # Load file list. The generator writes npz into a `pairs/` subdirectory
        # next to pairs.json, so accept both layouts.
        npz_files = sorted(glob.glob(os.path.join(root, "*.npz")))
        if not npz_files:
            npz_files = sorted(glob.glob(os.path.join(root, "pairs", "*.npz")))
        if not npz_files:
            raise ValueError(
                "在 {} 及其 pairs/ 子目录下都找不到 *.npz".format(root))

        # Validate the requested protocol up front. A partially generated
        # directory must fail before training, rather than fail midway through
        # an epoch or silently substitute the other target representation.
        missing_target = []
        for path in npz_files:
            with np.load(path) as item:
                if self.target_key not in item.files:
                    missing_target.append(Path(path).name)
        if missing_target:
            raise ValueError(
                f"Selected target_key={self.target_key!r} is missing from "
                f"{len(missing_target)} files: {missing_target[:3]}")

        # label_mode="gt" derives labels from gt_points, independent of
        # target_key (target_key may still be "target_points"). Fail up
        # front rather than mid-epoch if gt_points is missing.
        if self.label_mode == "gt":
            missing_gt = []
            for path in npz_files:
                with np.load(path) as item:
                    if "gt_points" not in item.files:
                        missing_gt.append(Path(path).name)
            if missing_gt:
                raise ValueError(
                    f"label_mode='gt' requires gt_points, missing from "
                    f"{len(missing_gt)} files: {missing_gt[:3]}")

        # Load pairs.json if available: build an explicit
        # per-file-stem -> base_id map. This must be a real MAPPING, not a set
        # of base_ids. Mapping `stem -> stem` makes every variant its own
        # "base", which silently defeats the whole point of grouping by base
        # and lets growth variants of one object straddle train/val/test.
        pairs_file = os.path.join(root, "pairs.json")
        stem_to_base = {}
        if os.path.exists(pairs_file):
            with open(pairs_file, encoding="utf-8") as f:
                data = json.load(f)
            for record in data.get("records", []):
                key = (record.get("pair_id") or record.get("variant_id")
                       or record.get("id"))
                base = record.get("base_id")
                if key and base:
                    stem_to_base[str(key)] = str(base)

        # Real data require an explicit source mapping; never guess from filenames.
        missing = [Path(f).stem for f in npz_files if Path(f).stem not in stem_to_base]
        if missing:
            raise ValueError(f"Missing base_id mapping for {len(missing)} files: {missing[:3]}")
        self.file_to_base_id = {f: stem_to_base[Path(f).stem] for f in npz_files}
        # Get unique base_ids and deterministically split
        unique_base_ids = sorted(set(self.file_to_base_id.values()))
        self.n_base_ids_from_json = len(unique_base_ids)
        rng = np.random.RandomState(seed)
        rng.shuffle(unique_base_ids)

        n_total = len(unique_base_ids)
        if n_total < 3:
            raise ValueError("At least 3 independent bases are required for train/val/test")
        if not (0 < test_frac < 1 and 0 < val_frac < 1 and test_frac + val_frac < 1):
            raise ValueError("Invalid split fractions")
        n_test = max(1, int(n_total * test_frac))
        n_val = min(n_total - n_test - 1, max(1, int(n_total * val_frac)))

        test_bases = set(unique_base_ids[:n_test])
        val_bases = set(unique_base_ids[n_test:n_test + n_val])
        train_bases = set(unique_base_ids[n_test + n_val:])

        # train_base_fraction subsamples the TRAIN bases only, deterministically
        # from the same seeded `rng` (already advanced past the split shuffle
        # above, so this draw is still fully determined by `seed`). val_bases /
        # test_bases and every other split's file list are untouched -- this
        # branch only ever runs while building the split=="train" instance, and
        # each split gets its own fresh PairDataset with its own local `rng`.
        if split == "train" and self.train_base_fraction < 1.0:
            if not (0.0 < self.train_base_fraction <= 1.0):
                raise ValueError("train_base_fraction must be in (0, 1]")
            train_list = sorted(train_bases)
            rng.shuffle(train_list)
            keep_n = max(1, int(round(len(train_list) * self.train_base_fraction)))
            train_bases = set(train_list[:keep_n])

        # Assign files to split
        if split == "train":
            self.files = [f for f in npz_files if self.file_to_base_id[f] in train_bases]
        elif split == "val":
            self.files = [f for f in npz_files if self.file_to_base_id[f] in val_bases]
        elif split == "test":
            self.files = [f for f in npz_files if self.file_to_base_id[f] in test_bases]
        else:
            raise ValueError(f"Unknown split: {split}")

        if not self.files:
            raise ValueError(f"No files in split {split}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict:
        npz_file = self.files[idx]
        with np.load(npz_file,allow_pickle=False) as data:
            points=data["input_points"].astype(np.float32)
            roles=data["input_roles"].astype(np.int64)
            if "query" not in data.files or "T_world_from_grasp" not in data.files:
                raise ValueError("Old unconditioned dataset: regenerate with inverse_pipeline.py")
            T=data["T_world_from_grasp"].astype(np.float32)
            canonical=(points-T[:3,3])@T[:3,:3]
            if self.label_mode == "gt":
                # Binary causal-GT label: 0=keep (near gt_points), 1=discard.
                # Distances are computed in the grasp frame in metres, i.e.
                # BEFORE the /self.scale normalisation applied below, so
                # gt_eps_mm means the same physical distance regardless of
                # `scale`.
                gt_raw = data["gt_points"].astype(np.float64)
                gt_canonical = (gt_raw - T[:3, 3].astype(np.float64)) @ T[:3, :3].astype(np.float64)
                dist, _ = cKDTree(gt_canonical).query(canonical.astype(np.float64), k=1)
                eps_m = self.gt_eps_mm / 1000.0
                roles = np.where(dist <= eps_m, 0, 1).astype(np.int64)
            query=data["query"].astype(np.float32).copy()
            if query.shape!=(12,): raise ValueError("Expected 12 query parameters")
            query[:9]/=self.scale; query[10]/=35.0
            conditioned=np.concatenate([canonical/self.scale,
                                        np.tile(query,(len(points),1))],axis=1)
            out={"points":torch.from_numpy(conditioned),
                 "roles":torch.from_numpy(roles),
                 "center":torch.zeros(3),
                 "scale":torch.tensor(self.scale,dtype=torch.float32),
                 "T_world_from_grasp":torch.from_numpy(T)}
            # Targets are copied while the archive is open; no np.load handle
            # survives a DataLoader worker iteration.
            if "target_points" in data.files:
                tgt=data["target_points"].astype(np.float32)
                out["target_points"]=torch.from_numpy(((tgt-T[:3,3])@T[:3,:3])/self.scale)
                out["input_points"]=out["points"]
            if "target_roles" in data.files:
                out["target_roles"]=torch.from_numpy(data["target_roles"].astype(np.int64))
            if "gt_points" in data.files:
                gt=data["gt_points"].astype(np.float32)
                out["gt_points"]=torch.from_numpy(((gt-T[:3,3])@T[:3,:3])/self.scale)
        # __init__ has checked every file, so this lookup is deliberately
        # strict. Keep a protocol-neutral key for the diffusion data path.
        out["diffusion_target"] = out[self.target_key]
        return out


def collate_fn(batch: List[Dict]) -> Dict:
    """
    成批堆叠。点数是**固定的**（生成端已经重采样到 n_input / n_target，
    正是为了不让点数携带标签信息），所以直接 stack 成 (B,N,3) / (B,N)。

    原实现返回 python list，下游不得不在 batch 内再套一层循环逐样本前向，
    batch_size 实际恒为 1：既没有批并行，BatchNorm 的统计量也会退化。
    """
    keys = ("points", "roles", "center", "scale",
            "target_points", "target_roles", "input_points", "T_world_from_grasp",
            "gt_points", "diffusion_target")
    return {k: torch.stack([item[k] for item in batch])
            for k in keys if all(k in item for item in batch)}


def make_loaders(
    root: str,
    batch_size: int = 8,
    num_workers: int = 0,
    pin_memory: bool = False,
    **kw,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, test dataloaders."""
    train_ds = PairDataset(root, split="train", **kw)
    val_ds = PairDataset(root, split="val", **kw)
    test_ds = PairDataset(root, split="test", **kw)

    common=dict(num_workers=num_workers,pin_memory=pin_memory,
                persistent_workers=(num_workers>0))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        **common,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        **common,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        **common,
    )

    return train_loader, val_loader, test_loader


def synthetic_dataset(
    output_dir: str,
    n: int = 64,
    seed: int = 0,
) -> None:
    """Generate a small synthetic dataset for testing."""
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.RandomState(seed)
    records = []

    for i in range(n):
        base_id = f"synthetic_{i:04d}"
        variant_id = f"synthetic_{i:04d}_v0_K0"

        # Create a simple learnable task: core slab + random noise
        N = 2048
        points = rng.randn(N, 3).astype(np.float32) * 0.1

        # Core region: a thin slab at z ~ 0.05
        core_mask = np.abs(points[:, 2]) < 0.02
        points[core_mask] += np.array([0, 0, 0.05], dtype=np.float32)

        # Assign roles
        roles = np.zeros(N, dtype=np.int16)
        roles[core_mask] = 2  # Core

        # Some blocker points (role 3) near the core
        blocker_mask = (core_mask == False) & (np.abs(points[:, 2] - 0.05) < 0.03)
        roles[blocker_mask] = 3

        # Sparse growth points (role 4)
        growth_mask = rng.random(N) < 0.1
        roles[growth_mask] = 4

        # Target: all non-growth points
        target_idx = roles != 4
        kept = np.flatnonzero(target_idx)
        sampled = rng.choice(kept, 512, replace=len(kept)<512)
        target_points = points[sampled]
        target_roles = roles[sampled]

        # Dummy transform
        T = np.eye(4, dtype=np.float64)

        # Save
        npz_path = os.path.join(output_dir, f"{variant_id}.npz")
        np.savez(
            npz_path,
            input_points=points,
            input_roles=roles,
            target_points=target_points,
            target_roles=target_roles,
            T_world_from_grasp=T,
            query=np.zeros(12, dtype=np.float32),
        )

        records.append({
            "base_id": base_id,
            "variant_id": variant_id,
            "kind": "synthetic",
        })

    # Write pairs.json
    pairs_path = os.path.join(output_dir, "pairs.json")
    with open(pairs_path, "w") as f:
        json.dump({"records": records}, f)

    print(f"Generated {n} synthetic samples in {output_dir}")

"""Training and generation settings. Defaults are the formal gripper_cheap run of 2026-11-07/08."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Dict, Optional

# PGI recipe: peak LR of the rich60 cosine at epoch 11, times sqrt(2) for batch 128, then
# square-root batch scaling (Malladi et al. 2022) - the same expression as training/contract.py.
_RICH60_COSINE_AT_11 = 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * 11 / 60))
REFERENCE_BATCH = 128

# Measured on gripper_cheap (2 variants per base): GB per 100 bases on disk.
DISK_GB_PER_100 = dict(grasp=2.6, tip=1.9, labels=1.2)
DISK_MARGIN = 1.2      # +20 %
DISK_FLOOR_GB = 1.0    # logs, checkpoints and plans once all data exist

# Values in the PGI reference plan (rich60c) that train_only.py compares against.
REFERENCE_RECIPE = dict(num_workers=8, seed=20261004, warmup_epochs=1.0, min_lr_ratio=0.01)


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 192
    lr_rule: str = "sqrt"            # "sqrt": PGI peak LR x sqrt(batch/128); "fixed": use peak_lr
    peak_lr: Optional[float] = None
    warmup_epochs: float = 1.0
    min_lr_ratio: float = 0.01
    seed: int = 20261004
    num_workers: int = 14            # data loader processes; sample seeds do not depend on it
    train_bases: int = 310
    heldout_bases: int = 32
    variants: int = 2                # generator variants per base (grasp and fingertip stages)
    diversity_patch: bool = True     # curved family, lobe/fin mix, wider B, low-heavy complexity cycle
    legacy_mix_prob: float = 0.3     # lobe/fin probability per growth step (diversity patch only)
    gpu_field: bool = True           # Warp double-precision implicit field, array-identical to numpy
    tip_fast: bool = True            # batched field calls in generation/tip.py (bit-identical; GPU field only)
    min_free_gb: Optional[float] = None  # None: estimate from the base count (disk_need_gb); a number overrides
    retries: int = 4                 # tries per generation stage, as run_all.sh

    def disk_need_gb(self, grasp_done=False, tip_done=False) -> float:
        """Free space needed for the stages not yet finished: measured gripper_cheap sizes per 100 bases
        at 2 variants, scaled linearly with bases and variants, plus 20 % margin."""
        if self.min_free_gb is not None:
            return float(self.min_free_gb)
        k = (self.train_bases + self.heldout_bases) / 100 * self.variants / 2
        gb = (0 if grasp_done else (DISK_GB_PER_100["grasp"] + DISK_GB_PER_100["labels"]) * k) \
            + (0 if tip_done else DISK_GB_PER_100["tip"] * k)
        return max(DISK_MARGIN * gb, DISK_FLOOR_GB)

    def validate(self):
        e = []
        if self.epochs < 1:
            e.append("epochs >= 1")
        if self.batch_size < 2 or self.batch_size % 2:
            e.append("batch_size must be even (batch_probe.py)")
        if self.lr_rule not in ("sqrt", "fixed"):
            e.append("lr_rule is 'sqrt' or 'fixed'")
        if self.lr_rule == "fixed" and not (self.peak_lr and self.peak_lr > 0):
            e.append("lr_rule='fixed' needs peak_lr > 0")
        if self.lr_rule == "sqrt" and self.peak_lr is not None:
            e.append("peak_lr is only used with lr_rule='fixed'")
        if self.train_bases < 1 or self.heldout_bases < 1:
            e.append("train_bases and heldout_bases >= 1")
        if self.variants < 1 or self.num_workers < 0 or self.retries < 1:
            e.append("variants >= 1, num_workers >= 0, retries >= 1")
        if not (0 <= self.legacy_mix_prob <= 1):
            e.append("legacy_mix_prob in [0, 1]")
        if self.min_free_gb is not None and self.min_free_gb < 0:
            e.append("min_free_gb is null (estimate) or >= 0")
        if e:
            raise ValueError("TrainConfig invalid: " + "; ".join(e))

    @property
    def lr(self) -> float:
        if self.lr_rule == "fixed":
            return float(self.peak_lr)
        return 1e-3 * _RICH60_COSINE_AT_11 * 2 ** .5 * (self.batch_size / REFERENCE_BATCH) ** .5

    @property
    def bound(self) -> int:
        """Candidate base ids; same ratio to the target as the formal run (768 for 342)."""
        return max(768, math.ceil((self.train_bases + self.heldout_bases) * 768 / 342))

    def changes_from_default(self) -> Dict[str, dict]:
        d = TrainConfig()
        return {f.name: dict(default=getattr(d, f.name), value=getattr(self, f.name))
                for f in fields(self) if getattr(self, f.name) != getattr(d, f.name)}

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "TrainConfig":
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})

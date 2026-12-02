"""Auxiliary supervision for RichTaskGeoNet, retaining frozen TaskGeo losses."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F

_MODELS = Path(__file__).resolve().parent / "backend" / "repo" / "models"
if str(_MODELS) not in sys.path:
    sys.path.insert(0, str(_MODELS))
from train_taskgeo import compute_losses as compute_e60_losses  # noqa: E402
from rich_model import DEFAULT_MARGIN_SCALES, MARGIN_NAMES, encode_margins  # noqa: E402


DEFAULT_LOSS_WEIGHTS = {
    "keep": 1.0, "obs_off": 1.0, "surf": 1.0, "q_off": 1.0,
    "normal": 1.0, "contact": 1.0, "candidate": 1.0,
}


def _safe_mean(values: torch.Tensor, valid: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    if not bool(valid.any()):
        return torch.where(torch.isfinite(anchor), anchor, torch.zeros_like(anchor)).sum() * 0.0
    return values[valid].mean()


def compute_rich_losses(out: Mapping[str, torch.Tensor],
                        batch: Mapping[str, torch.Tensor],
                        weights: Mapping[str, float] | None = None,
                        margin_scales: Sequence[float] = DEFAULT_MARGIN_SCALES
                        ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, int]]:
    """Return total, named loss parts, and validity/censoring counts.

    The four E60 losses call the frozen implementation.  Target Inf/NaN is
    censored and counted, never converted to a negative margin.  A nonfinite
    *prediction* under a valid target is a model error and raises.
    """
    w = dict(DEFAULT_LOSS_WEIGHTS)
    if weights is not None:
        unknown = set(weights) - set(w)
        if unknown:
            raise KeyError(f"unknown rich loss weights: {sorted(unknown)}")
        w.update({k: float(v) for k, v in weights.items()})
    _, legacy = compute_e60_losses(out, batch, w)
    parts = dict(legacy)
    stats: dict[str, int] = {}

    normal = out["normal"]
    normal_target = batch["normal"].to(normal.dtype)
    normal_mask = batch["normal_mask"].bool()
    if normal.shape != normal_target.shape or normal_mask.shape != normal.shape[:-1]:
        raise ValueError("normal prediction/target/mask shape mismatch")
    nfinite = torch.isfinite(normal_target).all(dim=-1)
    stats["normal_nonfinite_target"] = int((normal_mask & ~nfinite).sum().item())
    nv = normal_mask & nfinite
    if bool(nv.any()) and not bool(torch.isfinite(normal[nv]).all()):
        raise FloatingPointError("nonfinite predicted normal at valid label")
    target_unit = F.normalize(torch.where(nv[..., None], normal_target, torch.zeros_like(normal_target)),
                              dim=-1, eps=1e-8)
    safe_normal = torch.where(nv[..., None], normal, torch.zeros_like(normal))
    dot = (safe_normal * target_unit).sum(dim=-1).abs().clamp(max=1.0)
    parts["normal"] = _safe_mean(1.0 - dot, nv, normal)
    stats["normal_valid"] = int(nv.sum().item())

    logits = out["contact_logits"]
    contact = batch["contact_weight"].to(logits.dtype)
    contact_mask = batch["contact_mask"].bool()
    if logits.shape != contact.shape or contact_mask.shape != contact.shape or logits.shape[-1] != 2:
        raise ValueError("contact prediction/target/mask shape mismatch")
    cfinite = torch.isfinite(contact) & (contact >= 0) & (contact <= 1)
    stats["contact_bad_target"] = int((contact_mask & ~cfinite).sum().item())
    cv = contact_mask & cfinite
    if bool(cv.any()) and not bool(torch.isfinite(logits[cv]).all()):
        raise FloatingPointError("nonfinite contact logit at valid label")
    safe_target = torch.where(cv, contact, torch.zeros_like(contact))
    safe_logits = torch.where(cv, logits, torch.zeros_like(logits))
    parts["contact"] = _safe_mean(F.binary_cross_entropy_with_logits(safe_logits, safe_target,
                                                                       reduction="none"), cv, logits)
    stats["contact_valid"] = int(cv.sum().item())

    latent = out["margin_latent"]
    target = batch["candidate_margin"].to(latent.dtype)
    mask = batch["candidate_mask"].bool()
    if latent.shape != target.shape or mask.shape != target.shape or latent.shape[-1] != len(MARGIN_NAMES):
        raise ValueError("candidate margin prediction/target/mask shape mismatch")
    finite = torch.isfinite(target)
    stats["margin_nonfinite_target"] = int((mask & ~finite).sum().item())
    valid = mask & finite
    if bool(valid.any()) and not bool(torch.isfinite(latent[valid]).all()):
        raise FloatingPointError("nonfinite predicted margin at valid label")
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    safe_latent = torch.where(valid, latent, torch.zeros_like(latent))
    encoded = encode_margins(safe_target, margin_scales)
    err = F.smooth_l1_loss(safe_latent, encoded, reduction="none", beta=0.1)
    for j, name in enumerate(MARGIN_NAMES):
        parts[name] = _safe_mean(err[:, j], valid[:, j], latent[:, j])
        stats[name + "_valid"] = int(valid[:, j].sum().item())
        stats[name + "_nonfinite_target"] = int((mask[:, j] & ~finite[:, j]).sum().item())

    active = [name for name in MARGIN_NAMES if stats[name + "_valid"] > 0]
    parts["candidate"] = (sum(parts[name] for name in active) / len(active)
                          if active else _safe_mean(latent, torch.zeros_like(valid), latent))
    stats["candidate_active_dimensions"] = len(active)
    total = sum(w[k] * parts[k] for k in DEFAULT_LOSS_WEIGHTS)
    return total, parts, stats

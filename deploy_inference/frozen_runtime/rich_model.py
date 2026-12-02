"""TaskGeo with auxiliary geometric contact and candidate-margin heads.

The frozen TaskGeo input and its four original outputs are unchanged.  Extra
heads see only the existing conditioned input features, never certificates or
training labels.  Candidate margins are returned in their physical units;
the head itself predicts asinh(margin / scale) for stable training.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import torch
from torch import nn

_MODELS = Path(__file__).resolve().parent / "backend" / "repo" / "models"
if str(_MODELS) not in sys.path:
    sys.path.insert(0, str(_MODELS))
from taskgeo import TaskGeoNet  # noqa: E402


MARGIN_NAMES = ("mu_margin", "support_margin", "clearance_margin",
                "load_margin", "width_margin")
DEFAULT_MARGIN_SCALES = (0.4, 1.0, 0.002, 1.0, 0.01)


def _checked_scales(scales: Sequence[float]) -> tuple[float, ...]:
    result = tuple(float(s) for s in scales)
    if len(result) != len(MARGIN_NAMES) or not all(0 < s < float("inf") for s in result):
        raise ValueError("margin_scales must contain five finite positive values")
    return result


def encode_margins(margins: torch.Tensor, scales: Sequence[float] = DEFAULT_MARGIN_SCALES) -> torch.Tensor:
    """Finite physical margins -> unconstrained training coordinates."""
    s = margins.new_tensor(_checked_scales(scales))
    return torch.asinh(margins / s)


def decode_margins(latent: torch.Tensor, scales: Sequence[float] = DEFAULT_MARGIN_SCALES) -> torch.Tensor:
    """Bounded decode prevents sinh overflow; output order is MARGIN_NAMES."""
    s = latent.new_tensor(_checked_scales(scales))
    return torch.sinh(latent.clamp(-10.0, 10.0)) * s


class RichTaskGeoNet(TaskGeoNet):
    """Strict E60 backbone plus auxiliary heads for local and candidate evidence."""

    def __init__(self, *args, margin_scales: Sequence[float] = DEFAULT_MARGIN_SCALES, **kwargs):
        super().__init__(*args, **kwargs)
        self.margin_scales = _checked_scales(margin_scales)
        point_dim = self.cat_dim + 256 + 3
        self.rich_point_head = nn.Sequential(
            nn.Conv1d(point_dim, 128, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 5, 1))
        self.rich_candidate_head = nn.Sequential(
            nn.Linear(256 + 2 * self.cat_dim, 128), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, len(MARGIN_NAMES)))
        # Closing is the grasp-frame x axis.  A small nonzero normal weight
        # keeps signless cosine supervision trainable even near this prior.
        with torch.no_grad():
            final = self.rich_point_head[-1]
            nn.init.normal_(final.weight[:3], mean=0.0, std=1e-3)
            final.bias[:3].copy_(final.bias.new_tensor((1.0, 0.0, 0.0)))
            final.bias[3:].fill_(-2.0)

    def observed_rich(self, pos: torch.Tensor, idx: torch.Tensor,
                      cat: torch.Tensor, g: torch.Tensor, d_max: torch.Tensor,
                      x: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unoriented unit normals and -x/+x contact logits per input point.

        ``x`` is accepted for the inference interface but adds no new fields:
        ``cat`` already encodes the original query-conditioned 18-channel x.
        """
        del idx, x
        scale = d_max.to(pos.dtype).reshape(-1, 1, 1).clamp_min(1e-8)
        p = (pos / scale).transpose(1, 2).to(cat.dtype)
        features = torch.cat((cat, g.unsqueeze(-1).expand(-1, -1, cat.shape[-1]), p), dim=1)
        raw = self.rich_point_head(features).transpose(1, 2).float()
        normal = nn.functional.normalize(raw[..., :3], dim=-1, eps=1e-8)
        return normal, raw[..., 3:]

    def _candidate_latent(self, cat: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        # Each point feature is query-conditioned through the unchanged x input.
        pooled = torch.cat((g, cat.max(dim=-1).values, cat.mean(dim=-1)), dim=1)
        return self.rich_candidate_head(pooled).float()

    def candidate_rich(self, cat: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Return five physical candidate margins in MARGIN_NAMES order."""
        return decode_margins(self._candidate_latent(cat, g), self.margin_scales)

    def forward_rich(self, x: torch.Tensor, queries: torch.Tensor,
                     d_max: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode once; preserve all original TaskGeo outputs and add rich outputs."""
        cat, g, idx = self.encode(x)
        keep_logit, obs_off = self.observed(x[..., :3], idx, cat, g, d_max)
        surf_logit, q_off = self.query(x[..., :3], cat, g, queries, d_max)
        normal, contact_logits = self.observed_rich(x[..., :3], idx, cat, g, d_max, x=x)
        latent = self._candidate_latent(cat, g)
        return {
            "keep_logit": keep_logit, "obs_offset": obs_off,
            "surf_logit": surf_logit, "query_offset": q_off,
            "normal": normal, "contact_logits": contact_logits,
            "margin_latent": latent, "margins": decode_margins(latent, self.margin_scales),
        }

    def forward(self, x: torch.Tensor, queries: torch.Tensor,
                d_max: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.forward_rich(x, queries, d_max)

    def load_e60_base(self, checkpoint_path: str | Path, map_location: str = "cpu") -> dict:
        """Load every E60 tensor exactly; only the newly added heads may be missing."""
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if not isinstance(state, dict):
            raise TypeError("E60 checkpoint must contain a state_dict")
        base_keys = set(TaskGeoNet().state_dict())
        own_keys = set(self.state_dict())
        if own_keys - base_keys != {k for k in own_keys if k.startswith(("rich_point_head.", "rich_candidate_head."))}:
            raise RuntimeError("unexpected non-base parameters in rich model")
        missing_base = base_keys - set(state)
        extra = set(state) - base_keys
        if missing_base or extra:
            raise RuntimeError(f"E60 backbone mismatch: missing={sorted(missing_base)}, unexpected={sorted(extra)}")
        for key in base_keys:
            if tuple(state[key].shape) != tuple(self.state_dict()[key].shape):
                raise RuntimeError(f"E60 tensor shape mismatch: {key}")
        incompat = self.load_state_dict(state, strict=False)
        expected_missing = own_keys - base_keys
        if set(incompat.missing_keys) != expected_missing or incompat.unexpected_keys:
            raise RuntimeError("E60 load did not preserve the complete frozen backbone")
        return ckpt if isinstance(ckpt, dict) else {"state_dict": state}

"""CPU protocol primitives for the paired multi-dataset Panda benchmark.

The geometry/perception backend owns each depth render. This module owns the
method-independent DEX noise draw, immutable first-observation evidence and
the episode stop state. It never interprets an adapter exception as no grasp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

import numpy as np
import skimage
from skimage.transform import resize


DEX_REFERENCE_SHA256 = "dcf149cda2da91ad8135b5b71e0c4dd7bed92ff55c1259b53f8fbcabd7b9d6ec"
DEX_REFERENCE = "GIGA/src/vgn/utils/misc.py:apply_dex_noise"
DEX_PARAMETERS = dict(gamma_shape=1000, gamma_scale=.001,
                      gp_sigma=.005, gp_scale=4.0, gp_rate=.5)


def stream_seed(base_seed, scene_id, observation_index, domain, method=None):
    """Separate scene/noise/method streams with stable, named SHA-256 derivation."""
    if not isinstance(base_seed, int) or base_seed < 0 or observation_index < 0:
        raise ValueError("nonnegative integer seed and observation index required")
    if domain not in ("scene", "noise", "method"):
        raise ValueError("unknown RNG domain")
    if (domain == "method") != (method is not None):
        raise ValueError("only method streams include method identity")
    payload = json.dumps(["paired_rng_v1", base_seed, str(scene_id), int(observation_index),
                          domain, method], separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def apply_dex_noise(depth_m, *, base_seed, scene_id, observation_index,
                    preserve_invalid=True):
    """Local-RNG equivalent of official GIGA/EQUI DEX gamma + resized GP noise.

    A common noise seed excludes method identity. An explicit invalid-mask
    restoration prevents zero-depth background from becoming false geometry.
    This mask restoration is a documented benchmark adaptation.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2 or not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("depth must be finite nonnegative HxW image in metres")
    rng = np.random.RandomState(stream_seed(base_seed, scene_id, observation_index, "noise"))
    valid = depth > 0
    gamma = float(rng.gamma(1000, .001))
    noisy = depth.copy() * gamma
    gp_applied = bool(rng.rand() < .5)
    if gp_applied:
        h, w = depth.shape
        field = rng.randn(int(h / 4.0), int(w / 4.0)) * .005
        noisy += resize(field, depth.shape, order=1, anti_aliasing=False, mode="constant")
    if preserve_invalid:
        noisy[~valid] = 0.0
    # Negative finite noise has no physical depth; keep the original valid mask
    # and mark newly nonpositive samples invalid rather than inventing surfaces.
    noisy[noisy <= 0] = 0.0
    return noisy.astype(np.float32), dict(
        schema="dex_depth_noise_v1", reference=DEX_REFERENCE,
        reference_sha256=DEX_REFERENCE_SHA256,
        parameters=DEX_PARAMETERS, rng="numpy.RandomState/MT19937",
        gamma_draw=gamma, gp_applied=gp_applied,
        resize_implementation="skimage.transform.resize", skimage_version=skimage.__version__,
        seed=stream_seed(base_seed, scene_id, observation_index, "noise"),
        scene_id=str(scene_id), observation_index=int(observation_index),
        preserve_original_invalid_mask=bool(preserve_invalid),
        valid_before=int(valid.sum()), valid_after=int((noisy > 0).sum()))


def observation_digest(depth, rgb, K, R, eye):
    """Hash exact delivered numeric tensors; include shape/dtype to avoid aliasing."""
    sha = hashlib.sha256(b"paired_observation_v1\0")
    for name, value in (("depth", depth), ("rgb", rgb), ("K", K), ("R", R), ("eye", eye)):
        arr = np.ascontiguousarray(value)
        if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
            raise ValueError(f"{name} contains invalid or nonnumeric values")
        sha.update(name.encode() + b"\0")
        sha.update(json.dumps([arr.shape, arr.dtype.str]).encode() + b"\0")
        sha.update(arr.tobytes())
    return sha.hexdigest()


@dataclass
class EpisodeState:
    scene_id: str
    method: str
    initial_objects: int = 5
    max_attempts: int = 20
    attempts: list = field(default_factory=list)
    consecutive_physical_failures: int = 0
    stop_reason: str | None = None
    invalid_reason: str | None = None

    def __post_init__(self):
        if self.initial_objects != 5 or self.max_attempts < 2:
            raise ValueError("protocol requires five initial objects and a positive safety budget")

    @property
    def valid(self):
        return self.invalid_reason is None

    def record(self, outcome, *, remaining, detail=None):
        if self.stop_reason is not None:
            raise RuntimeError("episode has already stopped")
        if not isinstance(remaining, int) or remaining < 0 or remaining > self.initial_objects:
            raise ValueError("invalid remaining-object count")
        if outcome not in ("physical_success", "physical_failure", "no_candidate",
                           "model_error", "interface_error", "safety_veto", "contact_audit_error"):
            raise ValueError("unknown attempt outcome")
        if outcome == "physical_success":
            self.consecutive_physical_failures = 0
        elif outcome == "physical_failure":
            self.consecutive_physical_failures += 1
        elif outcome in ("model_error", "interface_error", "safety_veto", "contact_audit_error"):
            self.invalid_reason = outcome
            self.stop_reason = "invalid_halt"
        elif outcome == "no_candidate":
            self.stop_reason = "no_candidate"
        if self.stop_reason is None:
            if remaining == 0:
                self.stop_reason = "cleared"
            elif self.consecutive_physical_failures >= 2:
                self.stop_reason = "two_consecutive_physical_failures"
        self.attempts.append(dict(index=len(self.attempts), outcome=outcome,
                                  remaining=remaining, detail=detail,
                                  consecutive_physical_failures=self.consecutive_physical_failures))
        if self.stop_reason is None and len(self.attempts) >= self.max_attempts:
            self.invalid_reason = "safety_budget_exhausted"
            self.stop_reason = "invalid_halt"
        return self.stop_reason

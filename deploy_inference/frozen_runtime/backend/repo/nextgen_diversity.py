"""Opt-in E20 geometry families and growth features.

The caller owns the grasp certificate and mesh checks. Every new additive or
subtractive primitive must pass the existing conservative entire-volume
protection test before it is returned. No labels or query fields are changed.
"""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np

from solid_growth import Solid, bounds, field_value, primitive, separated


FAMILIES = ("sharp_box", "thin_plate", "cylinder_can", "handle_ring",
            "concave_cup", "multi_part")
FEATURES = ("fin", "boss", "notch", "attachment", "ring", "cup")


class NoCertifiedFeatureSite(ValueError):
    """The requested feature could not be placed outside the protected sweep."""


def effective_clearance_m(default_margin_m: float, override_m: Optional[float],
                          roughness_amp_m: float, blend_m: float) -> float:
    """Minimum entire-primitive clearance outside the protected sweep.

    Default exactly matches current Grower.sep_margin. An explicit smaller
    margin may bring a feature closer, but never inside noise/blend reach.
    """
    values = (default_margin_m, roughness_amp_m, blend_m)
    if any(v < 0 for v in values) or (override_m is not None and override_m < 0):
        raise ValueError("Clearance, roughness and blend must be nonnegative")
    margin = default_margin_m if override_m is None else override_m
    return max(margin + roughness_amp_m, blend_m / 4)


def choose_family(sampling: dict, rng):
    """None means use the old seed path without consuming any random draw."""
    weights = sampling.get("seed_family_weights")
    if weights is None:
        return None
    if set(weights) - set(FAMILIES) or any(float(v) < 0 for v in weights.values()):
        raise ValueError("seed_family_weights contains unknown or negative weights")
    values = np.asarray([float(weights.get(name, 0)) for name in FAMILIES])
    if not np.isfinite(values).all() or values.sum() <= 0:
        raise ValueError("seed_family_weights must contain positive finite mass")
    return str(rng.choice(FAMILIES, p=values / values.sum()))


def _frame(axis):
    axis = np.array(axis, float, copy=True)
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, [1, 0, 0] if abs(axis[0]) < .9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    return np.column_stack((axis, u, np.cross(axis, u)))


def _surface_point(solid, anchor, direction):
    """Locate the outward crossing for a surface-open notch."""
    for distance in np.linspace(0, .04, 161):
        p = anchor + distance * direction
        if solid.value(p[None, :])[0] >= 0:
            return p
    raise ValueError("No exterior surface on notch ray")


def feature_primitives(kind, seed: Solid, anchor, direction, size_m: float):
    """Return (positive, negative) CSG parts; metres, geometry only."""
    if kind not in FEATURES or size_m <= 0:
        raise ValueError(f"Unknown feature or invalid size: {kind}")
    a = np.asarray(anchor, float)
    frame = _frame(direction)
    d, u, v = frame.T
    s = float(size_m)
    if kind == "boss":
        return [primitive("ellipsoid", a + .7 * s * d, axes=[s, .85*s, .85*s])], []
    if kind == "fin":
        return [primitive("box", a + s*d, half=[1.5*s, .3*s, 1.2*s], R=frame)], []
    if kind == "attachment":
        return [primitive("capsule", a=a, b=a+3*s*d, r=.45*s)], []
    if kind == "notch":
        surface = _surface_point(seed, a, d)
        return [], [primitive("ellipsoid", surface-.2*s*d,
                              axes=[.8*s, .8*s, .8*s])]
    if kind == "cup":
        # Open axial cavity, with a connected solid base and a positive wall.
        outer = primitive("cylinder", a+2*s*d, half_length=2.4*s, r=2*s, R=frame)
        inner = primitive("cylinder", a+2.8*s*d, half_length=2*s, r=1.2*s, R=frame)
        return [outer], [inner]
    if kind == "ring":
        center = a + 3.3*s*d
        radius = 1.5*s
        n = 12
        points = [center + radius*(np.cos(t)*d + np.sin(t)*u)
                  for t in np.linspace(0, 2*np.pi, n+1)]
        parts = [primitive("capsule", a=a, b=points[n//2], r=.75*s)]
        parts += [primitive("capsule", a=points[i], b=points[i+1], r=.75*s)
                  for i in range(n)]
        return parts, []
    raise AssertionError(kind)


def _candidate_anchors(seed, rng):
    bb = [bounds(p) for p in seed.positive]
    lo = np.min([b[0] for b in bb], axis=0)
    hi = np.max([b[1] for b in bb], axis=0)
    candidates = rng.uniform(lo, hi, (2048, 3))
    inside = seed.value(candidates) < -.00015
    return candidates[inside]


def safe_feature(seed: Solid, protect, kind: str, size_m: float,
                 clearance_m: float, rng):
    """Try attachment sites; never relax the protected-volume certificate."""
    if clearance_m < 0:
        raise ValueError("clearance_m must be nonnegative")
    sites = _candidate_anchors(seed, rng)
    if not len(sites):
        raise NoCertifiedFeatureSite("No interior attachment sites")
    clear = protect.corner_clearance_m(sites)
    # Farthest from the protected swept volume first; failed candidates cost
    # only cheap analytic checks, so no output geometry silently violates it.
    for anchor in sites[np.argsort(-clear)[:256]]:
        direction = np.array(anchor, float, copy=True)
        if np.linalg.norm(direction) < 1e-8:
            continue
        direction /= np.linalg.norm(direction)
        try:
            positive, negative = feature_primitives(kind, seed, anchor, direction, size_m)
        except ValueError:
            continue
        if not all(separated(p, protect, clearance_m) for p in positive + negative):
            continue
        if positive and field_value(positive[0], anchor[None, :])[0] >= 0:
            continue  # attachment must start inside the existing object
        result = seed.clone()
        result.positive.extend(positive)
        result.negative.extend(negative)
        return result, positive, negative
    raise NoCertifiedFeatureSite(f"No certified {kind} site for size={size_m*1000:.2f} mm")


def diverse_seed(seed: Solid, root, protect, family: str, rng,
                 feature_size_m: float, clearance_m: float):
    """A family-specific solid built from a certified legacy contact core.

    `root` and nominated grasp remain from the legacy seed; the production
    caller must still run its normal point/pad certificate on the final solid.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown seed family: {family}")
    result = seed.clone()
    main = copy.deepcopy(result.positive[0])
    if main.get("kind") != "superquadric":
        raise ValueError("Expected a superquadric legacy contact core")
    a, b, c = main["axes"]
    if family == "sharp_box":
        result.positive[0] = primitive("box", [0, 0, 0], half=[a, b, c])
    elif family == "thin_plate":
        result.positive[0] = primitive("box", [0, 0, 0], half=[a, b, .45*c])
    elif family == "cylinder_can":
        result.positive[0] = primitive("cylinder", [0, 0, 0], half_length=a, r=max(b, c))
    elif family == "handle_ring":
        result, _, _ = safe_feature(result, protect, "ring", feature_size_m,
                                    clearance_m, rng)
    elif family == "concave_cup":
        result, _, _ = safe_feature(result, protect, "cup", feature_size_m,
                                    clearance_m, rng)
    elif family == "multi_part":
        for kind in ("attachment", "boss"):
            result, _, _ = safe_feature(result, protect, kind, feature_size_m,
                                        clearance_m, rng)
    if result.value(np.asarray(root)[None, :])[0] >= 0:
        raise ValueError("Modified seed lost its interior root")
    return result

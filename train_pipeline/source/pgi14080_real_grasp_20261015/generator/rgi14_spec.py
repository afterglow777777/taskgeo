#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Derive operable and protected envelopes from a parallel-jaw gripper specification."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np



for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "rgi14.json"


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def load_config(path=None) -> dict:
    """Read the gripper configuration and fail if its geometry or force settings are invalid."""
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    g, p = cfg["gripper"], cfg["physics"]

    if not 0 <= g["min_gap_mm"] < g["max_gap_mm"]:
        raise ValueError('min_gap must be nonnegative and smaller than max_gap')
    if abs(g["max_gap_mm"] - g["min_gap_mm"] - g["stroke_mm"]) > 1e-6:
        raise ValueError(
            f"Opening range does not match stroke: {g['max_gap_mm']} - {g['min_gap_mm']} "
            f"!= {g['stroke_mm']} mm")
    if p["friction_coefficient"] <= 0:
        raise ValueError('Friction coefficient must be positive')
    if not 0 < p["normal_force_per_finger_N"] <= g["max_normal_force_per_finger_N"]:
        raise ValueError('Normal force exceeds the gripper limit')
    for k in ("pad_width_mm", "pad_depth_mm", "finger_thickness_mm",
              "finger_length_mm"):
        if g[k] <= 0:
            raise ValueError(f"{k} must be positive")
    if g["approach_distance_mm"] < 0:
        raise ValueError('approach_distance_mm must be nonnegative')
    model = g.get("collision_geometry", "swept_fingers")
    if model not in ("swept_fingers",) + GRASPNET_PROFILES:
        raise ValueError(f"Unknown gripper collision geometry: {model}")
    if model in GRASPNET_PROFILES:
        from graspnet_bench.gripper import GripperParams
        official = GripperParams()
        expected = {"max_gap_mm": official.max_width * 1000,
                    "pad_width_mm": official.finger_height * 1000,
                    "finger_thickness_mm": official.finger_thickness * 1000,
                    "pad_depth_mm": 2 * official.depth_base * 1000,
                    "backbar_depth_mm": official.finger_thickness * 1000}
        for key, value in expected.items():
            if key not in g or abs(g[key] - value) > 1e-6:
                raise ValueError(f"GraspNet evaluator geometry requires {key}={value} mm")
        if g["approach_distance_mm"] != 0:
            raise ValueError("GraspNet evaluator geometry is static; approach_distance_mm must be 0")
    return cfg


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoreEnvelope:
    """Operable core in metres. The x, y and z axes are closing, lateral and approach."""

    w_min_m: float
    w_max_m: float
    half_y_m: float
    half_z_m: float

    @property
    def box_m(self):
        """Full three-axis extent, using the maximum opening along x."""
        return np.array([self.w_max_m, 2 * self.half_y_m, 2 * self.half_z_m])

    def contains(self, X, width_m=None):
        """Test whether gripper-frame points lie within the operable core."""
        X = np.asarray(X, dtype=np.float64)
        hx = (width_m if width_m else self.w_max_m) / 2.0
        return ((np.abs(X[:, 0]) <= hx)
                & (np.abs(X[:, 1]) <= self.half_y_m)
                & (np.abs(X[:, 2]) <= self.half_z_m))

    def sample_width(self, rng, mode="stratified", index=0, strata=12, step_m=0.001):
        """Sample target openings with the selected grid or random sampling law."""
        lo, hi = self.w_min_m, self.w_max_m
        if mode == "grid":
            v = np.arange(lo, hi + 1e-12, step_m)
            return float(rng.choice(v))
        if mode == "continuous":
            return float(rng.uniform(lo, hi))
        if mode != "stratified":
            raise ValueError(f"Unknown opening sampling mode: {mode}")
        j = index % strata
        return float(lo + (hi - lo) * (j + rng.random()) / strata)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in the gripper frame with three-component lower and upper bounds."""

    lo: tuple
    hi: tuple
    name: str = ""

    def clearance_m(self, X):
        """Euclidean distance to the box, equal to zero inside."""
        X = np.asarray(X, dtype=np.float64)
        lo, hi = np.asarray(self.lo), np.asarray(self.hi)
        d = np.maximum(np.maximum(lo - X, X - hi), 0.0)
        return np.linalg.norm(d, axis=1)

    def mask(self, X, margin_m=0.0):
        X = np.asarray(X, dtype=np.float64)
        lo, hi = np.asarray(self.lo) - margin_m, np.asarray(self.hi) + margin_m
        return np.all((X >= lo) & (X <= hi), axis=1)


@dataclass(frozen=True)
class ProtectEnvelope:
    """Protected envelope represented by the union of the two swept finger volumes."""

    boxes: tuple
    contact_pts_local: tuple = ()
    contact_radius_m: float = 0.0

    def mask(self, X, margin_m=0.0):
        """Return a mask for gripper-frame points inside the protected region."""
        X = np.asarray(X, dtype=np.float64)
        hit = np.zeros(len(X), dtype=bool)
        for b in self.boxes:
            hit |= b.mask(X, margin_m)
        for p in self.contact_pts_local:
            hit |= np.linalg.norm(X - np.asarray(p), axis=1) <= self.contact_radius_m + margin_m
        return hit

    def corner_clearance_m(self, X):
        """Distance to the protected volume, equal to zero inside."""
        X = np.asarray(X, dtype=np.float64)
        d = np.full(len(X), np.inf)
        for b in self.boxes:
            d = np.minimum(d, b.clearance_m(X))
        for p in self.contact_pts_local:
            d = np.minimum(d, np.maximum(
                np.linalg.norm(X - np.asarray(p), axis=1) - self.contact_radius_m, 0.0))
        return d

    @property
    def volume_m3(self):
        """Approximate protected volume from the boxes."""
        return float(sum(np.prod(np.asarray(b.hi) - np.asarray(b.lo)) for b in self.boxes))

    def bounds_m(self):
        """Return the overall enclosing axis-aligned box."""
        lo = np.min([np.asarray(b.lo) for b in self.boxes], axis=0)
        hi = np.max([np.asarray(b.hi) for b in self.boxes], axis=0)
        return lo, hi

    def scaled(self, s):
        """Scale the protected envelope about its center to obtain a larger sensing window."""
        lo, hi = self.bounds_m()
        c = (lo + hi) / 2.0
        return ProtectEnvelope(
            tuple(Box(tuple(c + (np.asarray(b.lo) - c) * s),
                      tuple(c + (np.asarray(b.hi) - c) * s), b.name) for b in self.boxes),
            self.contact_pts_local, self.contact_radius_m * s)

    def window_box(self, s):
        """Envelope of the sensing window as a single scaled axis-aligned box."""
        lo, hi = self.bounds_m()
        c, h = (lo + hi) / 2.0, (hi - lo) / 2.0 * s
        return Box(tuple(c - h), tuple(c + h), "sensor_window")




SUB_PRIMITIVE_CIRCUMRADIUS = {
    "sphere": 1.0,
    "cylinder": math.sqrt(2.0),
    "box": math.sqrt(3.0),
}


def safe_growth_margin(r_m, kind):
    """Compute the required protected-region expansion from a primitive bounding sphere."""
    try:
        return r_m * SUB_PRIMITIVE_CIRCUMRADIUS[kind]
    except KeyError:
        raise ValueError(f"Unknown primitive type: {kind}") from None


def envelopes_from_config(cfg, task="pinch"):
    """Compute operable and protected envelopes from the gripper and task specification."""
    g = cfg["gripper"]
    mm = 1e-3
    clr = g["opening_clearance_mm"] * mm
    if task == "pinch":
        pad_y_frac, pad_z_frac, w_lo_margin = 1.0, 1.0, 0.5 * mm
    elif task == "clamp":
        pad_y_frac, pad_z_frac, w_lo_margin = 0.85, 0.70, 1.0 * mm
    else:
        raise ValueError(f"Unsupported task type: {task}. Expected pinch or clamp.")

    core = CoreEnvelope(
        w_min_m=g["min_gap_mm"] * mm + w_lo_margin,
        w_max_m=g["max_gap_mm"] * mm - 2 * clr,
        half_y_m=g["pad_width_mm"] * mm / 2.0 * pad_y_frac,
        half_z_m=g["pad_depth_mm"] * mm / 2.0 * pad_z_frac,
    )
    if core.w_min_m >= core.w_max_m:
        raise ValueError('Clearance and compliance leave no usable opening')


    protect = protect_region(cfg, jaw_width_m=core.w_min_m, contact_pts_local=None)
    return core, protect


#: Gripper profiles with the GraspNet evaluator's static fingers + back bar.
GRASPNET_PROFILES = ("graspnet_eval", "graspnet_eval_tip")


def protect_region(cfg, jaw_width_m, contact_pts_local=None,
                   contact_radius_m=None, pad_depth_frac=1.0):
    """Build the two finger sweeps for the actual commanded opening."""
    g = cfg["gripper"]
    mm = 1e-3
    th = g["finger_thickness_mm"] * mm
    fw = g["pad_width_mm"] * mm
    fl = g["finger_length_mm"] * mm
    D = g["approach_distance_mm"] * mm
    pd = g["pad_depth_mm"] * mm * pad_depth_frac
    clr = g["opening_clearance_mm"] * mm
    if g.get("collision_geometry") == "graspnet_eval_tip":
        # The official evaluator's geometry with the contact on the right line:
        # dex-net closes the jaws on the FINGERTIP line (centre = translation
        # + depth * approach, graspnet_criterion.py step 3). With the contacts
        # at z = 0 and the gripper on the -z side (as in the graspnet_eval
        # seeds), the fingers run from the tip line back to the bar:
        # z in (-(depth_base + depth), 0), depth_base = pad_depth / 2 and
        # depth = finger_length; the back bar is behind them.
        half = jaw_width_m / 2.0
        span = pd / 2 + fl
        bb = g["backbar_depth_mm"] * mm
        boxes = [Box((-half-th, -fw/2, -span), (-half, fw/2, 0.0), "finger_L"),
                 Box((half, -fw/2, -span), (half+th, fw/2, 0.0), "finger_R"),
                 Box((-half-th, -fw/2, -span-bb), (half+th, fw/2, -span), "backbar")]
        if contact_pts_local is None:
            contact_pts_local = ((-half, 0.0, 0.0), (half, 0.0, 0.0))
        r_c = contact_radius_m if contact_radius_m is not None else fw / 4.0
        return ProtectEnvelope(tuple(boxes), tuple(contact_pts_local), float(r_c))
    if g.get("collision_geometry") == "graspnet_eval":
        # LEGACY (all data up to 2026-09-26): the evaluator's boxes with the
        # origin at its translation, i.e. the dex-net contact line 40 mm away
        # from the seed contacts (official force closure 0% on seeds). Kept
        # byte-identical so existing data / checkpoints stay reproducible.
        # Axes here are (closing, height, approach), a permutation of its
        # (approach, closing, height) frame. Fixed depth is configured below.
        half = jaw_width_m / 2.0
        boxes = [Box((-half-th, -fw/2, -pd/2), (-half, fw/2, fl), "finger_L"),
                 Box((half, -fw/2, -pd/2), (half+th, fw/2, fl), "finger_R"),
                 Box((-half-th, -fw/2, -pd/2-g["backbar_depth_mm"]*mm),
                     (half+th, fw/2, -pd/2), "backbar")]
        if contact_pts_local is None:
            contact_pts_local = ((-half, 0.0, 0.0), (half, 0.0, 0.0))
        r_c = contact_radius_m if contact_radius_m is not None else fw / 4.0
        return ProtectEnvelope(tuple(boxes), tuple(contact_pts_local), float(r_c))
    open_w = min(g["max_gap_mm"] * mm, jaw_width_m + 2.0 * (th + clr))

    boxes = []
    for side, tag in ((-1.0, "L"), (+1.0, "R")):
        x_in, x_out = jaw_width_m / 2.0, open_w / 2.0 + th
        lo_x, hi_x = (x_in, x_out) if side > 0 else (-x_out, -x_in)

        boxes.append(Box((lo_x, -fw / 2.0, -pd / 2.0),
                         (hi_x, fw / 2.0, fl), f"closure_{tag}"))

        ax_in, ax_out = open_w / 2.0, open_w / 2.0 + th
        alo, ahi = (ax_in, ax_out) if side > 0 else (-ax_out, -ax_in)
        boxes.append(Box((alo, -fw / 2.0, -pd / 2.0),
                         (ahi, fw / 2.0, D + fl), f"approach_{tag}"))

    if contact_pts_local is None:
        contact_pts_local = ((-jaw_width_m / 2.0, 0.0, 0.0),
                             (jaw_width_m / 2.0, 0.0, 0.0))
    r_c = contact_radius_m if contact_radius_m is not None else fw / 4.0
    return ProtectEnvelope(tuple(boxes), tuple(contact_pts_local), float(r_c))


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def criteria_from_config(cfg, **overrides):
    """Build the grasp certificate parameters from the gripper configuration."""
    import grasp_metrics as gm
    g, p = cfg["gripper"], cfg["physics"]
    pad = cfg.get("pad_material", {})
    mm = 1e-3
    kw = dict(
        jaw_max_m=g["max_gap_mm"] * mm,
        jaw_min_m=g["min_gap_mm"] * mm,
        mu=p["friction_coefficient"],
        pad_E_Pa=pad.get("E_Pa", gm.PLA_PROPS["E_Pa"]),
        pad_nu=pad.get("nu", gm.PLA_PROPS["nu"]),
        pad_radius_m=g["pad_width_mm"] * mm / 2.0,
        grip_force_N=p["normal_force_per_finger_N"],


        contact_probe_r_m=min(1.5 * mm, g["pad_width_mm"] * mm / 4.0),


        contact_tolerance_m=g.get("contact_tolerance_mm",
                                  gm.Criteria.contact_tolerance_m * 1e3) * mm,
    )
    kw.update(overrides)
    return gm.Criteria(**kw)


def spec_from_config(cfg, **overrides):
    """Build the grasp collision specification from the gripper configuration."""
    import grasp_metrics as gm
    g = cfg["gripper"]
    mm = 1e-3
    kw = dict(
        max_open_m=g["max_gap_mm"] * mm,
        finger_length_m=g["finger_length_mm"] * mm,
        finger_width_m=g["pad_width_mm"] * mm,
        finger_thickness_m=g["finger_thickness_mm"] * mm,
        clearance_m=g["opening_clearance_mm"] * mm,
        min_open_m=g["min_gap_mm"] * mm,
        pad_depth_m=g["pad_depth_mm"] * mm,
        approach_distance_m=g["approach_distance_mm"] * mm,
        collision_geometry=g.get("collision_geometry", "swept_fingers"),
        backbar_depth_m=g.get("backbar_depth_mm", 0.0) * mm,
    )
    kw.update(overrides)
    return gm.GripperSpec(**kw)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def report(cfg, task="pinch"):
    core, prot = envelopes_from_config(cfg, task)
    g, p = cfg["gripper"], cfg["physics"]
    mm = 1e3
    L = 78
    print("=" * L)
    print(f"RGI-14 envelope derivation for task {task}")
    print("=" * L)
    print(f"\n[Gripper] Stroke {g['stroke_mm']} mm; opening {g['min_gap_mm']}-{g['max_gap_mm']} mm"
          f"   Force per finger <= {g['max_normal_force_per_finger_N']} N")
    print(f"   Custom pads {g['pad_width_mm']} x {g['pad_depth_mm']} mm"
          f"   Finger thickness {g['finger_thickness_mm']} / length {g['finger_length_mm']} mm")

    print(f"\n[Operable core]")
    print(f"    Closure x: {core.w_min_m*mm:6.2f} to {core.w_max_m*mm:6.2f} mm"
          f"   min_gap + allowance to max_gap - 2*clearance")
    print(f"    Lateral y: +/- {core.half_y_m*mm:5.2f} mm")
    print(f"    Approach z: +/- {core.half_z_m*mm:5.2f} mm")
    print(f"    Volume: {np.prod(core.box_m)*1e9:8.1f} mm3")

    lo, hi = prot.bounds_m()
    naive = float(np.prod(hi - lo))
    print(f"\n[Protected envelope] Union of the two finger sweeps")
    for b in prot.boxes:
        blo, bhi = np.asarray(b.lo) * mm, np.asarray(b.hi) * mm
        print(f"    {b.name:<12} x [{blo[0]:6.2f},{bhi[0]:6.2f}]  "
              f"y [{blo[1]:6.2f},{bhi[1]:6.2f}]  z [{blo[2]:6.2f},{bhi[2]:6.2f}] mm")
    print(f"    Contact protection sphere radius {prot.contact_radius_m*mm:.2f} mm at "
          + " , ".join(f"({p[0]*mm:.2f},{p[1]*mm:.2f},{p[2]*mm:.2f})"
                       for p in prot.contact_pts_local))
    print(f"    Protected volume {prot.volume_m3*1e9:8.1f} mm3"
          f"    Enclosing AABB {naive*1e9:8.1f} mm3"
          f"    Legacy single box uses {naive/max(prot.volume_m3,1e-15):.1f} times this volume")

    print(f"\n[Minimum opening {g['min_gap_mm']} mm]")
    print(f"    Local thickness below {core.w_min_m*mm:.1f} mm cannot be grasped.")
    print(f"    The legacy 2F-140 minimum jaw opening of 1.0 mm was not enforced.")
    print(f"    Legacy thickness sampling logU(0.05, 1.0) on {core.w_max_m*mm:.0f} mm objects")
    print(f"    can generate {core.w_max_m*mm*0.05:.2f} mm plates outside the graspable range.")

    print(f"\n[Primitive bounding-sphere corrections]")
    for k, f in SUB_PRIMITIVE_CIRCUMRADIUS.items():
        print(f"    {k:<10} bounding-sphere radius / nominal radius = {f:.3f}"
              + ('   Legacy approximation underestimates this radius' + f"{(f-1)*100:.0f}%" if f > 1 else '   Legacy approximation is exact'))

    mu = p["friction_coefficient"]
    print(f"\n[Derived grasp criteria]")
    print(f"    Friction angle theta_mu = atan({mu}) = {math.degrees(math.atan(mu)):.2f} deg"
          f"    Maximum antipodal deviation = 2 * theta_mu = {2*math.degrees(math.atan(mu)):.2f} deg")
    pad = cfg.get("pad_material", {})
    E, nu = pad.get("E_Pa", 3.5e9), pad.get("nu", 0.36)
    Es = E / (1 - nu ** 2)
    F = p["normal_force_per_finger_N"]
    print(f"    E* = {Es/1e9:.2f} GPa (pad-dominated deformation); nominal grip force {F} N")
    print(f"    {'Curvature radius':>18} {'Hertz radius':>16} {'Contact area':>12}")
    for R_mm in (1.75, 4.0, 8.0):
        a = (3 * F * (R_mm * 1e-3) / (4 * Es)) ** (1 / 3)
        print(f"    {R_mm:>16.2f}mm{a*1e3:>14.3f}mm{math.pi*(a*1e3)**2:>10.3f}mm2")
    print(f"    Pad area limit pi*({g['pad_width_mm']/2})**2 = "
          f"{math.pi*(g['pad_width_mm']/2)**2:.1f} mm2. Curved contacts generally occupy less area.")
    print("=" * L)
    return core, prot


def self_check(cfg, task="pinch"):
    """Check the geometric relations required between the envelopes."""
    core, prot = envelopes_from_config(cfg, task)
    rng = np.random.default_rng(0)
    checks = []


    mid = np.zeros((200, 3))
    mid[:, 0] = rng.uniform(-core.w_min_m / 2 * 0.9, core.w_min_m / 2 * 0.9, 200)
    mid[:, 1] = rng.uniform(-core.half_y_m * 0.9, core.half_y_m * 0.9, 200)
    mid[:, 2] = rng.uniform(-core.half_z_m * 0.9, core.half_z_m * 0.9, 200)
    far_from_contact = prot.corner_clearance_m(mid) > 0
    checks.append(('The object can occupy the cavity between the fingers',
                   bool(far_from_contact.any())))

    cp = np.asarray(prot.contact_pts_local)
    checks.append(('Contact points lie in the protected region', bool(prot.mask(cp).all())))

    outer = np.array([[core.w_min_m / 2 + 1e-4, 0.0, 0.0],
                      [-(core.w_min_m / 2 + 1e-4), 0.0, 0.0]])
    checks.append(('Points just outside the contact surface lie in the protected region',
                   bool(prot.mask(outer).all())))
    checks.append(('The opening interval is nonempty', core.w_min_m < core.w_max_m))
    checks.append(('Opening lower bound >= gripper minimum',
                   core.w_min_m >= cfg["gripper"]["min_gap_mm"] * 1e-3))
    checks.append(('Opening upper bound <= gripper maximum',
                   core.w_max_m <= cfg["gripper"]["max_gap_mm"] * 1e-3))

    for mode in ("grid", "continuous", "stratified"):
        ws = [core.sample_width(rng, mode, index=i) for i in range(400)]
        checks.append((f"All sampled openings for mode {mode} lie within bounds",
                       all(core.w_min_m - 1e-12 <= w <= core.w_max_m + 1e-12 for w in ws)))


    X = rng.uniform(-0.05, 0.08, size=(40000, 3))
    for m in (0.001, 0.003, 0.006):
        outside = ~prot.mask(X, margin_m=m)
        clr = prot.corner_clearance_m(X[outside])
        checks.append((f"Test points outside the {m*1e3:.0f} mm expansion are farther than the expansion distance",
                       bool(len(clr) and clr.min() > m - 1e-9)))


    for kind, f in SUB_PRIMITIVE_CIRCUMRADIUS.items():
        r = 0.002
        m = safe_growth_margin(r, kind)
        outside = ~prot.mask(X, margin_m=m)
        clr = prot.corner_clearance_m(X[outside])
        checks.append((f"Expanded 2 mm primitive {kind} stays outside the protected region",
                       bool(len(clr) and clr.min() >= r * f - 1e-9)))

    print(f"\n{'Check':<46} {'Result':>8}")
    print("-" * 78)
    n_fail = 0
    for name, ok in checks:
        n_fail += (not ok)
        print(f"{name:<46}{'PASS' if ok else 'FAIL':>8}")
    print("-" * 78)
    print(f"RESULT: {len(checks)-n_fail}/{len(checks)} PASS"
          + ("" if n_fail == 0 else f"   << {n_fail} FAILED"))
    return n_fail == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description='Derive the RGI-14 gripper envelopes')
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=["pinch", "clamp"], default="pinch")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    report(cfg, args.task)
    return 0 if self_check(cfg, args.task) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Gripper physical parameters (mm / N) and the rules that derive gripper.json from them.

Every derived value below is the PGI-140-80 value scaled by the same rule that produced
gripper_cheap (2026-11-07). At max_gap = 70 mm each rule returns the PGI number, so the
rules are an extension of the frozen PGI design, not new constants.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

# Reference jaw of the frozen PGI design: margins and evidence voxels scale with max_gap / 70.
PGI_MAX_GAP_MM = 70.0
PGI_MARGIN_SCALES = (0.4, 1.0, 0.00175, 1.0, 0.00875)
PGI_EVIDENCE_VOXEL_M = 0.00175
# Generator length scale s = max_gap / 80 mm (pipeline.py of the PGI run; Panda opening 80 mm).
GENERATOR_REF_GAP_MM = 80.0
GENERATOR_BLEND_CAP_MM = 1.5  # blend must not exceed the protection margin law of the frozen run

# Values that are the same for PGI and gripper_cheap and do not depend on the gripper.
FIXED_PHYSICS = dict(mass_mode="uniform_density", total_mass_kg=0.1, density_kg_m3=1200.0,
                     gravity_m_s2=[0.0, 0.0, -9.81], external_force_N=[0.0, 0.0, 0.0],
                     external_torque_about_com_Nm=[0.0, 0.0, 0.0], load_safety_factor=2.0,
                     friction_cone_sides=12, mass_mc_samples=20000)
FIXED_SAMPLING = dict(task="pinch", gap_mode="stratified", gap_strata=12, template_prior="balanced",
                      prior_mix_uniform=0.5, mixed_surface_probability=0.35, random_rigid_transform=True,
                      view_pixels=96, contact_core_v1=True)
# Generator diversity patch v1 (2026-11-07): B upper limit doubled (0.9375 -> 1.875 x pad width),
# complexity bins cycle low, low, medium, high instead of low, medium, high.
DIVERSITY_SAMPLING = dict(seed_b_max_pad_width_ratio=1.875, step_bin_cycle=["low", "low", "medium", "high"])
FIXED_PLANNER = dict(voxel_m=0.001, seed_voxel_m=0.008, depths_m=[0.0075, 0.015], n_points=300, n_angles=6,
                     max_candidates=256, budget=64)
PREGRASP_VETO_POINTS = 3

TAG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,40}$")


def _m(mm: float) -> float:
    """mm -> m, rounded so that 90 -> 0.09 and 6.5 -> 0.0065 exactly as written by hand."""
    return round(float(mm) / 1000.0, 12)


def _num(x: float):
    """Keep integers written as floats (5.0), like the hand-written files."""
    return float(x)


@dataclass
class GripperSpec:
    """What a user fills in. Lengths in mm, forces in N, frame: TCP at the pad centre,
    x = closing direction, y = pad width, z = approach (fingers point to +z)."""
    name: str
    min_gap_mm: float
    max_gap_mm: float
    pad_width_mm: float
    pad_depth_mm: float
    finger_thickness_mm: float      # total x envelope of one finger including the pad
    finger_width_mm: float          # y size of the finger
    finger_length_mm: float         # finger root lies at z = -finger_length
    body_boxes_mm: List[List[List[float]]]  # [[x0,y0,z0],[x1,y1,z1]] per box, below the finger root
    approach_distance_mm: float
    friction_coefficient: float
    normal_force_per_finger_N: float
    max_normal_force_per_finger_N: Optional[float] = None  # default: the normal force
    mechanical_total_stroke_mm: Optional[float] = None     # default: max_gap - min_gap
    opening_clearance_mm: float = 1.5
    pad_compliance_mm: float = 0.15
    protection_margin_mm: float = 0.4
    finger_mass_kg: float = 0.05
    body_mass_kg: float = 0.8
    finger_speed_m_s: float = 0.04
    tag: Optional[str] = None       # identifier for directories and profile names; default = name
    # Free text copied into gripper.json; no number is taken from here.
    device: Optional[str] = None
    drawing: Optional[str] = None
    design_authorization: Optional[str] = None
    geometry_provenance: Optional[str] = None
    gripper_notes: Dict[str, str] = field(default_factory=dict)   # e.g. operating_gap_note
    physics_note: Optional[str] = None
    extra_sections: Dict[str, object] = field(default_factory=dict)  # pad_material, printed_pads, ...
    # Optional independent check table typed from the drawing (see verify.py). Keys in mm / N:
    # min_open, max_open, total_stroke, pad_w, pad_d, finger_total, finger_w, z_lo, z_hi, approach,
    # mu, force, body_box_sizes; optional single_finger_stroke, pad_t, finger_body.
    drawing_table: Optional[Dict[str, object]] = None

    @property
    def id(self) -> str:
        return self.tag or self.name

    def validate(self) -> List[str]:
        """Raise on impossible values; return warnings for values whose code path is not GPU-tested."""
        e = []
        if not TAG_RE.match(self.id):
            e.append("tag must match %s (used in directory names): %r" % (TAG_RE.pattern, self.id))
        for k in ("min_gap_mm", "max_gap_mm", "pad_width_mm", "pad_depth_mm", "finger_thickness_mm",
                  "finger_width_mm", "finger_length_mm", "approach_distance_mm", "normal_force_per_finger_N",
                  "opening_clearance_mm"):
            v = getattr(self, k)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                e.append("%s must be a positive number, got %r" % (k, v))
        if not e and self.min_gap_mm >= self.max_gap_mm:
            e.append("min_gap_mm must be below max_gap_mm")
        if not (0 < self.friction_coefficient < 2):
            e.append("friction_coefficient must be in (0, 2)")
        if not self.body_boxes_mm:
            e.append("body_boxes_mm needs at least one box")
        for b in self.body_boxes_mm:
            if len(b) != 2 or any(len(c) != 3 for c in b) or any(lo >= hi for lo, hi in zip(b[0], b[1])):
                e.append("body box must be [[x0,y0,z0],[x1,y1,z1]] with x0<x1, y0<y1, z0<z1: %r" % (b,))
        if e:
            raise ValueError("GripperSpec invalid:\n  " + "\n  ".join(e))
        w = []
        if self.min_gap_mm != 5.0 or self.approach_distance_mm != 50.0:
            w.append("fingertip constants JAW_M/APPROACH_M are rewritten from the spec (PGI and gripper_cheap "
                     "both used 5 mm / 50 mm); this path has no GPU run yet, run smoke_gpu.sh first")
        if self.pad_depth_mm != 30.0:
            w.append("planner depths_m [7.5, 15] mm are frozen PGI values (pad depth 30 mm in both runs); "
                     "check they still fit a %.1f mm pad" % self.pad_depth_mm)
        top = max(b[1][2] for b in self.body_boxes_mm)
        if abs(top + self.finger_length_mm) > 1e-9:
            w.append("highest body box top z=%g mm is not at the finger root z=%g mm" % (top, -self.finger_length_mm))
        return w

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "GripperSpec":
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})


def generator_scale(spec: GripperSpec) -> float:
    return spec.max_gap_mm / GENERATOR_REF_GAP_MM


def margin_scales(spec: GripperSpec) -> List[float]:
    s = spec.max_gap_mm / PGI_MAX_GAP_MM
    return [float(spec.friction_coefficient), 1.0, round(PGI_MARGIN_SCALES[2] * s, 12), 1.0,
            round(PGI_MARGIN_SCALES[4] * s, 12)]


def body_bbox_mm(spec: GripperSpec):
    lo = [min(b[0][i] for b in spec.body_boxes_mm) for i in range(3)]
    hi = [max(b[1][i] for b in spec.body_boxes_mm) for i in range(3)]
    return [round(h - l, 9) for l, h in zip(lo, hi)]


def derive_gripper_json(spec: GripperSpec, diversity: bool = True) -> dict:
    """gripper.json for the generator, labels, fingertip stage and training.

    diversity=False gives the PGI schema (no diversity-patch sampling keys).
    """
    spec.validate()
    dx, dy, dz = body_bbox_mm(spec)
    s70 = spec.max_gap_mm / PGI_MAX_GAP_MM
    g = dict(name=spec.name, min_gap_mm=_num(spec.min_gap_mm), max_gap_mm=_num(spec.max_gap_mm),
             stroke_mm=_num(round(spec.max_gap_mm - spec.min_gap_mm, 9)),
             max_normal_force_per_finger_N=_num(spec.max_normal_force_per_finger_N
                                                if spec.max_normal_force_per_finger_N is not None
                                                else spec.normal_force_per_finger_N),
             pad_width_mm=_num(spec.pad_width_mm), pad_depth_mm=_num(spec.pad_depth_mm),
             finger_thickness_mm=_num(spec.finger_thickness_mm), finger_width_mm=_num(spec.finger_width_mm),
             finger_length_mm=_num(spec.finger_length_mm),
             body_width_mm=_num(dx), body_height_mm=_num(dz), body_length_mm=_num(dy),
             approach_distance_mm=_num(spec.approach_distance_mm),
             opening_clearance_mm=_num(spec.opening_clearance_mm), pad_compliance_mm=_num(spec.pad_compliance_mm),
             protection_margin_mm=_num(spec.protection_margin_mm),
             mechanical_total_stroke_mm=_num(spec.mechanical_total_stroke_mm
                                             if spec.mechanical_total_stroke_mm is not None
                                             else spec.max_gap_mm - spec.min_gap_mm))
    g.update(spec.gripper_notes)
    physics = dict(friction_coefficient=float(spec.friction_coefficient),
                   normal_force_per_finger_N=_num(spec.normal_force_per_finger_N))
    physics.update(json.loads(json.dumps(FIXED_PHYSICS)))
    if spec.physics_note is not None:
        physics["note"] = spec.physics_note
    sampling = dict(FIXED_SAMPLING)
    if diversity:
        sampling.update(json.loads(json.dumps(DIVERSITY_SAMPLING)))
    voxel = round(PGI_EVIDENCE_VOXEL_M * s70, 12)
    planner = dict(width_margin_m=_m(spec.opening_clearance_mm),
                   min_width_m=_m(spec.min_gap_mm + spec.opening_clearance_mm))
    planner.update(json.loads(json.dumps(FIXED_PLANNER)))
    planner.update(evidence_voxel_m=voxel, pregrasp_veto_depth_m=voxel, pregrasp_veto_points=PREGRASP_VETO_POINTS)
    out = dict(geometry_status="design_specified")
    for k in ("device", "drawing", "design_authorization", "geometry_provenance"):
        if getattr(spec, k) is not None:
            out[k] = getattr(spec, k)
    out["finger_z_bounds_m"] = [_m(-spec.finger_length_mm), _m(spec.pad_depth_mm / 2)]
    out["body_boxes_m"] = [[[_m(v) for v in c] for c in b] for b in spec.body_boxes_mm]
    out["gripper"] = g
    out["physics"] = physics
    out["sampling"] = sampling
    out.update(json.loads(json.dumps(spec.extra_sections)))
    out["simulation_proxy"] = dict(finger_mass_kg=float(spec.finger_mass_kg), body_mass_kg=float(spec.body_mass_kg),
                                   finger_speed_m_s=float(spec.finger_speed_m_s))
    out["planner"] = planner
    out["margin_scales"] = margin_scales(spec)
    return out


def gripper_json_bytes(d: dict) -> bytes:
    return (json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def numeric_diff(a, b, path="") -> List[str]:
    """Field-by-field comparison; numbers must be equal as floats, strings and keys identical."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append("%s/%s only in %s" % (path, k, "derived" if k in a else "reference"))
            else:
                out += numeric_diff(a[k], b[k], path + "/" + k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append("%s length %d != %d" % (path, len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += numeric_diff(x, y, "%s[%d]" % (path, i))
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) \
            or a is None or b is None:
        if a != b or type(a) != type(b):
            out.append("%s %r != %r" % (path, a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if float(a) != float(b):
            out.append("%s %r != %r" % (path, a, b))
    else:
        out.append("%s type %s != %s" % (path, type(a).__name__, type(b).__name__))
    return out


DERIVATION_RULES = [
    ("gripper.stroke_mm", "max_gap - min_gap (generator schema span)"),
    ("gripper.body_width/length/height_mm", "x / y / z extent of the union of body_boxes"),
    ("gripper.mechanical_total_stroke_mm", "user value, default max_gap - min_gap"),
    ("finger_z_bounds_m", "[-finger_length, +pad_depth/2]: pad centred on the TCP, finger root below"),
    ("planner.width_margin_m", "opening_clearance"),
    ("planner.min_width_m", "min_gap + opening_clearance"),
    ("planner.evidence_voxel_m = pregrasp_veto_depth_m", "1.75 mm x max_gap/70 (PGI value scaled with the jaw)"),
    ("margin_scales", "[mu, 1, 0.00175 x max_gap/70, 1, 0.00875 x max_gap/70]"),
    ("E60 norm_scale", "norm_scale_per_max_gap (3, frozen) x max_gap in m"),
    ("generator s", "max_gap/80; pitch .75 s, extent 100 s, blend min(1.5 s, 1.5) mm"),
    ("fingertip MU / label cone", "mu; cone half-angle atan(mu)"),
    ("fingertip JAW_M / APPROACH_M", "min_gap / approach_distance"),
    ("sampling (diversity on)", "seed_b_max_pad_width_ratio 1.875, step_bin_cycle low,low,medium,high"),
]

"""PGI approved design boxes in the existing Tool triangle-mesh interface.

These are the declared conservative finger/body proxies, not manufacturer CAD.
No planner thresholds or scale-dependent defaults from the grasp package apply.
"""
import json
from pathlib import Path

import numpy as np

JAW_M = .005
APPROACH_M = .05
CONFIG_PATH = Path(__file__).resolve().parents[1] / "gripper.json"


def load_config(path=None):
    config = json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8-sig"))
    if config.get("geometry_status") != "design_specified":
        raise ValueError("The approved PGI design_specified geometry is required")
    gripper = config["gripper"]
    for key in ("min_gap_mm", "max_gap_mm", "pad_width_mm", "pad_depth_mm",
                "finger_thickness_mm", "finger_length_mm", "approach_distance_mm"):
        value = float(gripper[key])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Invalid PGI geometry field: " + key)
    if not (np.isclose(gripper["min_gap_mm"] / 1000, JAW_M, rtol=0, atol=1e-12)
            and JAW_M < gripper["max_gap_mm"] / 1000
            and np.isclose(gripper["approach_distance_mm"] / 1000, APPROACH_M,
                           rtol=0, atol=1e-12)):
        raise ValueError("PGI mode-2 requires the approved 5 mm jaw and 50 mm approach")
    bounds = np.asarray(config["finger_z_bounds_m"], float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("Invalid PGI finger z bounds")
    if not config.get("body_boxes_m"):
        raise ValueError("PGI body collision boxes are required")
    for box in config["body_boxes_m"]:
        _checked_box(*box)
    return config


def _checked_box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if (lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all()
            or not np.all(hi > lo)):
        raise ValueError("PGI box must have finite increasing xyz bounds")
    return lo, hi


def box_mesh(lo, hi):
    """Closed outward-wound AABB triangles, without meshing/random sampling."""
    lo, hi = _checked_box(lo, hi)
    vertices = np.array([[x, y, z] for x in (lo[0], hi[0])
                         for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                      [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)
    return vertices, faces


def design_meshes(config, jaw=JAW_M):
    """Same boxes as package/rgi_geometry.finger_boxes; no old Panda offsets."""
    g = config["gripper"]
    if not np.isclose(float(jaw), JAW_M, rtol=0, atol=1e-12):
        raise ValueError("Only the declared PGI mode-2 jaw is supported")
    half, thickness, width = jaw / 2, g["finger_thickness_mm"] / 1000, g["pad_width_mm"] / 1000
    loz, hiz = config["finger_z_bounds_m"]
    meshes = {
        "left_finger": box_mesh([-half - thickness, -width / 2, loz], [-half, width / 2, hiz]),
        "right_finger": box_mesh([half, -width / 2, loz], [half + thickness, width / 2, hiz]),
    }
    vertices, faces = [], []
    for lo, hi in config["body_boxes_m"]:
        v, f = box_mesh(lo, hi)
        offset = sum(len(item) for item in vertices)
        vertices.append(v)
        faces.append(f + offset)
    meshes["palm"] = (np.concatenate(vertices), np.concatenate(faces))
    return meshes


def build_tool(tools, config):
    """Reuse the frozen Tool/Face construction and its front normal cutoff."""
    meshes = design_meshes(config)
    axis, cutoff = tools.FAMILIES["front"]
    masks, selected = {}, []
    for name, (v, f) in meshes.items():
        normals, _ = tools.triangle_normals(v[f])
        masks[name] = normals @ axis > cutoff if name != "palm" else np.zeros(len(f), bool)
        selected.append(v[f][masks[name]])
    face = tools._face("union_front", "both_fingers", np.concatenate(selected), axis)
    return tools.Tool("front", JAW_M, meshes, masks, face)

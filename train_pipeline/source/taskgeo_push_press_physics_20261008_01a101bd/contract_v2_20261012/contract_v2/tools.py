"""Contract v2 tool faces and task poses.

The Panda collision meshes, URDF offsets and Face construction are imported
read-only from the frozen multitask snapshot, so v1 and v2 share identical hand
geometry. Tool faces are the union of the same-named face on BOTH fingers.
"""
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SNAPSHOT = os.environ.get(
    "TASKGEO_SNAPSHOT",
    str(Path(__file__).resolve().parents[2] / "multitask_fullscale_20261011_v1" / "snapshot"))
sys.dont_write_bytecode = True  # never write __pycache__ into the frozen snapshot
if SNAPSHOT not in sys.path:
    sys.path.insert(0, SNAPSHOT)
from multitask.geometry import _face, hand_geometry, hull_edge_margin, triangle_normals, unit  # noqa: E402,F401
from multitask.source_api import load_collision_source  # noqa: E402,F401

JAW = .002
UP = np.array([0., 0., 1.])
# (local face-normal axis, cosine cut), applied to both fingers; same cuts as v1.
FAMILIES = {"front": (np.array([0., 0., 1.]), .55),
            "side_minus_y": (np.array([0., -1., 0.]), .9)}
CONTRACTS = {
    "A_press_side": dict(task="press", family="side_minus_y", pose="press_side", variants=(0., 90., 180., 270.)),
    "B_press_down": dict(task="press", family="front", pose="press_down", variants=(0., 90.)),
    "C_push_4roll": dict(task="push", family="front", pose="push", variants=(0., 90., 180., 270.)),
    "D_push_roll0": dict(task="push", family="front", pose="push", variants=(0.,)),
}


@dataclass(frozen=True)
class Tool:
    family: str
    jaw: float
    meshes: dict      # component -> (vertices, faces) in TCP-local metres
    tool_mask: dict   # component -> bool per triangle (True = tool face)
    face: object      # union Face used for contact-patch geometry


@lru_cache(maxsize=8)
def tool(family, jaw=JAW):
    geometry = hand_geometry(round(float(jaw), 8))
    axis, cut = FAMILIES[family]
    masks, selected = {}, []
    for component, (v, f) in geometry.items():
        mask = np.zeros(len(f), bool)
        if component != "palm":
            normals, _ = triangle_normals(v[f])
            mask = normals @ axis > cut
        masks[component] = mask
        selected.append(v[f][mask])
    face = _face("union_" + family, "both_fingers", np.concatenate(selected), axis)
    return Tool(family, float(jaw), geometry, masks, face)


def rotation(pose, variant_deg, direction=None):
    """Right-handed TCP frame (x closing, y pad width, z approach) in world."""
    a = np.deg2rad(float(variant_deg))
    c, s = np.cos(a), np.sin(a)
    if pose == "push":
        d = unit([direction[0], direction[1], 0.])
        base = np.column_stack((np.cross(UP, d), UP, d))   # roll 0: pad width vertical
        return base @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    x = np.array([c, s, 0.])
    if pose == "press_down":                                  # fingertips point down
        return np.column_stack((x, np.array([s, -c, 0.]), -UP))
    if pose == "press_side":                                  # v1: hand horizontal, side face down
        return np.column_stack((x, UP, np.cross(x, UP)))
    raise ValueError(pose)


@dataclass
class Query:
    contract: str
    task: str
    variant: float
    tool: Tool
    rotation: np.ndarray
    tcp: np.ndarray
    direction: np.ndarray
    table_z: float
    mu: float = .4
    approach_m: float = .05
    overshoot_m: float = .010   # contact-triggered motion may continue past the nominal site

    def to_local(self, points, tcp=None):
        return (np.asarray(points) - (self.tcp if tcp is None else tcp)) @ self.rotation

    def as_dict(self):
        return dict(contract=self.contract, task=self.task, variant_deg=float(self.variant),
                    tool_family=self.tool.family, jaw_span=self.tool.jaw, tcp=self.tcp.tolist(),
                    rotation=self.rotation.tolist(), direction=self.direction.tolist(),
                    table_z=float(self.table_z), mu=float(self.mu), approach_m=float(self.approach_m),
                    overshoot_m=float(self.overshoot_m))


def make_query(contract, site, variant, table_z, push_direction=None, **kwargs):
    """Place the union tool-face centre at the nominated surface site."""
    spec = CONTRACTS[contract]
    t = tool(spec["family"])
    R = rotation(spec["pose"], variant, push_direction)
    d = R @ t.face.normal
    tcp = np.asarray(site, float) - R @ t.face.center
    return Query(contract, spec["task"], float(variant), t, R, tcp, d, float(table_z), **kwargs)

"""Real two-finger front face, projected union cells and the old support kernel."""
from dataclasses import dataclass
from functools import lru_cache
import importlib
import os
from pathlib import Path
import sys
import numpy as np

from .reference import TASK, source_settings
from .pgi_geometry import JAW_M, build_tool, load_config

CELL_M = .0005
CONTACT_TOLERANCE_M = .0003
AREA_MIN_M2 = 4e-6
TOOL_BORDER_M = .0015
MU = .4
COMPONENTS = ("left_finger", "right_finger")


@lru_cache(maxsize=1)
def load_tip_geometry():
    contract_parent = TASK / "contract_v2_20261012"
    snapshot = TASK / "multitask_fullscale_20261011_v1" / "snapshot"
    os.environ.setdefault("TASKGEO_SNAPSHOT", str(snapshot))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(contract_parent))
    tools = importlib.import_module("contract_v2.tools")
    if Path(tools.__file__).resolve() != (contract_parent / "contract_v2" / "tools.py").resolve():
        raise RuntimeError("contract_v2.tools import collision")
    return TipGeometry(build_tool(tools, load_config()), tools.load_collision_source())


@dataclass
class TipGeometry:
    tool: object
    collision_source: object

    @property
    def component_names(self):
        return COMPONENTS

    @property
    def contact_point(self):
        # The analytic pole is at the leading plane, never buried at the
        # area-weighted centre of the curved front triangulation.
        centre = np.asarray(self.tool.face.center, float).copy()
        centre[2] = self.tool.face.triangles[..., 2].max()
        return centre

    def window_bounds(self, scale=1.6):
        vertices = np.concatenate([self.tool.meshes[name][0] for name in COMPONENTS])
        lo, hi = vertices.min(0), vertices.max(0)
        lo = lo.copy(); lo[2] -= .05
        centre = (lo + hi) / 2
        half = (hi - lo) * float(scale) / 2
        return centre - half, centre + half

    def query12(self, config=None):
        """Same frozen field order/units, independent of generator imports."""
        cfg = source_settings()[0]["config"] if config is None else config
        g, p = cfg["gripper"], cfg["physics"]
        return np.array([JAW_M, g["min_gap_mm"] / 1000, g["max_gap_mm"] / 1000,
                         g["pad_width_mm"] / 1000, g["pad_depth_mm"] / 1000,
                         g["finger_thickness_mm"] / 1000, g["finger_length_mm"] / 1000,
                         g["approach_distance_mm"] / 1000, g["pad_width_mm"] / 4000,
                         p["friction_coefficient"], p["normal_force_per_finger_N"], 2.], np.float32)

    def front_projection(self, xy):
        """Actual projected triangles; holes between fingers remain holes."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        height = np.full(len(xy), np.nan)
        components = np.zeros((len(xy), 2), bool)
        for j, name in enumerate(COMPONENTS):
            vertices, faces = self.tool.meshes[name]
            triangles = vertices[faces][self.tool.tool_mask[name]]
            for tri in triangles:
                a, b, c = tri[:, :2]
                ab, ac = b - a, c - a
                den = ab[0] * ac[1] - ab[1] * ac[0]
                if abs(den) < 1e-14:
                    continue
                delta = xy - a
                u = (delta[:, 0] * ac[1] - delta[:, 1] * ac[0]) / den
                v = (ab[0] * delta[:, 1] - ab[1] * delta[:, 0]) / den
                good = (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12)
                z = tri[0, 2] + u * (tri[1, 2] - tri[0, 2]) + v * (tri[2, 2] - tri[0, 2])
                components[:, j] |= good
                height[good] = np.fmax(height[good], z[good])
        return height, components

    def front_grid(self, cell_m=CELL_M):
        xy = self.tool.face.triangles[..., :2].reshape(-1, 2)
        lo, hi = xy.min(0), xy.max(0)
        shape = np.maximum(1, np.ceil((hi - lo) / cell_m).astype(int))
        # Fixed 0.5 mm cells; no full rectangle or convex hull is counted.
        axes = [lo[j] + (np.arange(shape[j]) + .5) * cell_m for j in range(2)]
        full = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
        z, owners = self.front_projection(full)
        mask = owners.any(1)
        return {"xy": full[mask], "front_z": z[mask], "components": owners[mask],
                "cell_m": float(cell_m), "cell_area_m2": float(cell_m ** 2),
                "shape": tuple(int(x) for x in shape), "flat_indices": np.flatnonzero(mask),
                "lo": lo, "grid_shape": shape}

    def contact_distance(self, points, stop_m=0.):
        points = np.asarray(points, float).reshape(-1, 3)
        distance = np.full((len(points), 2), np.inf)
        for j, name in enumerate(COMPONENTS):
            vertices, faces = self.tool.meshes[name]
            tri = vertices[faces][self.tool.tool_mask[name]] + np.array([0., 0., stop_m])
            vertices = tri.reshape(-1, 3)
            face = np.arange(len(vertices)).reshape(-1, 3)
            distance[:, j] = self.collision_source.surface_distance(points, vertices, face)
        return distance

    def contact_membership(self, points, border=TOOL_BORDER_M, stop_m=0.):
        return self.contact_distance(points, stop_m) <= border

    def finger_surface_samples(self):
        # Same contract_v2.sweep.hand_points algorithm and 1 mm edge spacing,
        # applied to this PGI Tool, never a global cached Panda tool.
        cached = getattr(self, "_finger_samples", None)
        if cached is not None:
            return cached
        out = []
        tri = self.tool.face.triangles.reshape(-1, 3)
        faces = np.arange(len(tri)).reshape(-1, 3)
        for component in COMPONENTS:
            v, f = self.tool.meshes[component]
            mask = self.tool.tool_mask[component]
            points, flags = [], []
            for i, triangle in enumerate(f):
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    p, q = v[triangle[a]], v[triangle[b]]
                    n = max(1, int(np.ceil(np.linalg.norm(q - p) / .001)))
                    s = np.linspace(0., 1., n + 1)[:, None]
                    points.append(p + s * (q - p))
                    flags.append(np.full(n + 1, bool(mask[i])))
            points, flags = np.concatenate(points), np.concatenate(flags)
            unique, inverse = np.unique(np.round(points, 7), axis=0, return_inverse=True)
            flag = np.zeros(len(unique), bool)
            np.logical_or.at(flag, inverse.ravel(), flags)
            flag |= self.collision_source.surface_distance(unique, tri, faces) <= TOOL_BORDER_M
            out.append((component, unique, flag))
        self._finger_samples = tuple(out)
        return self._finger_samples

    def heightmap_points(self, points, weights=None, cell_m=CELL_M):
        """One first material hit per real front cell, retaining ordered evidence."""
        grid = self.front_grid(cell_m)
        points = np.asarray(points, float).reshape(-1, 3)
        weights = np.ones(len(points)) if weights is None else np.asarray(weights, float).reshape(len(points))
        front_z, owners = self.front_projection(points[:, :2])
        good = owners.any(1) & np.isfinite(weights) & (weights > 0)
        ij = np.floor((points[:, :2] - grid["lo"]) / cell_m).astype(int)
        good &= (ij >= 0).all(1) & (ij < grid["grid_shape"]).all(1)
        key = ij[:, 0] * grid["grid_shape"][1] + ij[:, 1]
        lookup = {int(k): j for j, k in enumerate(grid["flat_indices"])}
        n = len(grid["xy"])
        h = np.full(n, np.nan)
        x, y = grid["xy"].T.copy()
        fz = grid["front_z"].copy()
        confidence = np.zeros(n)
        order = np.lexsort((points[:, 2] - np.nan_to_num(front_z), key))
        used = set()
        for i in order:
            k = int(key[i])
            if not good[i] or k not in lookup or k in used:
                continue
            used.add(k)
            j = lookup[k]
            h[j], x[j], y[j], fz[j], confidence[j] = (-points[i, 2], points[i, 0],
                                                       points[i, 1], front_z[i], weights[i])
        return {"side": -1, "h": h, "y": x, "z": y, "front_z": fz,
                "cell_yz_m": (cell_m, cell_m), "cell_m": cell_m,
                "source": "points", "saturated": False, "cell_weight": confidence}


def support_from_heightmap(hm, gm, crit):
    """Frozen area rule on relative gaps; fit normals on the object's surface.

    A curved tool's own height must not become the object's predicted slope.
    Both field and point adapters use this one function.
    """
    surface_z = -np.asarray(hm["h"])
    gap = surface_z - np.asarray(hm["front_z"])
    relative = dict(hm, h=-gap)
    result = gm.pad_support_from_heightmap(relative, crit, delta_m=CONTACT_TOLERANCE_M)
    if result["empty"]:
        result["contact_gap_m"] = None
        return result
    minimum = float(np.nanmin(gap))
    supported = np.isfinite(gap) & (gap <= minimum + CONTACT_TOLERANCE_M)
    angle, normal, line = gm._support_plane_angle(
        np.asarray(hm["y"])[supported], np.asarray(hm["z"])[supported],
        -surface_z[supported], -1, min(hm["cell_yz_m"]))
    # Frozen coordinates (closing, pad-y, pad-z) -> (tip-z, tip-x, tip-y).
    result.update(normal_angle_deg=float(angle), normal=[normal[1], normal[2], normal[0]],
                  line_contact=bool(line), contact_gap_m=minimum)
    return result

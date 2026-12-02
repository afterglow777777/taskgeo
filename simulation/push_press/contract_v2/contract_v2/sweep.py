"""Linear approach sweep of the real Panda meshes against a complete object mesh.

First contact under pure translation happens at a vertex-face or edge-edge
pair. We cast (i) rays from hand vertices and hand-edge samples (spacing
<= 1 mm) along d against the object mesh, and (ii) rays from dense object
surface samples (spacing ~1.2 mm) along -d against the hand meshes, plus the
exact table plane. Missed contacts are therefore bounded by the sample
spacings; this is recorded as the sweep scope, not claimed as continuous CCD.
"""
from functools import lru_cache

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from .tools import tool

HAND_EDGE_SPACING_M = .001
EXTRA_SEARCH_M = .002   # non-tool events are searched 2 mm past the tool window
# A hand contact within 1.5 mm of a tool-face triangle is the rounded border of the
# same fingertip, not a forbidden part: the physical reviewer's
# compatible_triangle_contact uses the same 1.5 mm distance tolerance.
TOOL_BORDER_M = .0015


def _tool_distance(t, local_points):
    from .tools import load_collision_source
    tri = t.face.triangles.reshape(-1, 3)
    return load_collision_source().surface_distance(local_points, tri, np.arange(len(tri)).reshape(-1, 3))


class ObjectScene:
    """Complete object mesh in world metres resting on the plane z = table_z."""

    def __init__(self, vertices, faces, table_z, com, support_xy, name="",
                 spacing=.0012, min_points=16000, max_points=80000, seed=0):
        mesh = trimesh.Trimesh(np.asarray(vertices, float), np.asarray(faces, np.int64), process=False)
        if mesh.is_watertight and mesh.volume < 0:
            mesh.invert()
        self.mesh = mesh
        self.name = name
        self.watertight = bool(mesh.is_watertight)
        self.embree = "embree" in type(mesh.ray).__module__
        count = int(np.clip(mesh.area / spacing**2, min_points, max_points))
        points, face_index = trimesh.sample.sample_surface(mesh, count, seed=seed)
        self.points = np.asarray(points, float)
        self.normals = np.asarray(mesh.face_normals[face_index], float)
        self.table_z = float(table_z)
        self.com = np.asarray(com, float)
        self.support_xy = np.unique(np.asarray(support_xy, float).reshape(-1, 2), axis=0)
        self.bounds = mesh.bounds
        self.support_hull = None
        if len(self.support_xy) >= 3 and np.linalg.matrix_rank(self.support_xy - self.support_xy.mean(0)) == 2:
            self.support_hull = ConvexHull(self.support_xy)
        # Fraction of outward normals pointing away from the COM, a winding sanity check.
        self.normal_outward_fraction = float(np.mean(np.sum((self.points - self.com) * self.normals, 1) > 0))


@lru_cache(maxsize=8)
def hand_points(family, jaw):
    """Hand vertices + edge samples per component, flagged True if on a tool triangle."""
    t = tool(family, jaw)
    out = []
    for component, (v, f) in t.meshes.items():
        mask = t.tool_mask[component]
        pts, flags = [], []
        for i, tri in enumerate(f):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                p, q = v[tri[a]], v[tri[b]]
                n = max(1, int(np.ceil(np.linalg.norm(q - p) / HAND_EDGE_SPACING_M)))
                s = np.linspace(0., 1., n + 1)[:, None]
                pts.append(p + s * (q - p))
                flags.append(np.full(n + 1, bool(mask[i])))
        P, F = np.concatenate(pts), np.concatenate(flags)
        unique, inverse = np.unique(np.round(P, 7), axis=0, return_inverse=True)
        flag = np.zeros(len(unique), bool)
        np.logical_or.at(flag, inverse.ravel(), F)   # a shared edge of a tool face is tool
        if component != "palm":
            flag |= _tool_distance(t, unique) <= TOOL_BORDER_M
        out.append((component, unique, flag))
    return tuple(out)


@lru_cache(maxsize=8)
def hand_scenes(family, jaw):
    t = tool(family, jaw)
    return {c: trimesh.Trimesh(v, f, process=False) for c, (v, f) in t.meshes.items()}


def _segment_box_overlap(start, end, lo, hi):
    a, b = np.minimum(start, end), np.maximum(start, end)
    return np.all(b >= lo, axis=1) & np.all(a <= hi, axis=1)


def sweep(query, scene):
    """Return the first tool, non-tool hand and table events along the approach."""
    t = query.tool
    R, d = query.rotation, query.direction
    start = query.tcp - d * query.approach_m
    window = query.approach_m + query.overshoot_m
    reach = window + EXTRA_SEARCH_M
    events = []   # (distance, component, is_tool, source)

    lo, hi = scene.bounds[0] - 1e-3, scene.bounds[1] + 1e-3
    for component, P, flag in hand_points(t.family, t.jaw):
        W = P @ R.T + start
        keep = _segment_box_overlap(W, W + reach * d, lo, hi)
        if not keep.any():
            continue
        Wk, Fk = W[keep], flag[keep]
        if scene.watertight:
            inside = scene.mesh.contains(Wk)
            for is_tool in (True, False):
                if np.any(inside & (Fk == is_tool)):
                    events.append((0., component, is_tool, "initial_hand_point_inside_object"))
        locations, ray_index, _ = scene.mesh.ray.intersects_location(
            Wk, np.repeat(d[None], len(Wk), 0), multiple_hits=False)
        if len(ray_index):
            dist = np.einsum("ij,j->i", locations - Wk[ray_index], d)
            ok = (dist >= -1e-9) & (dist <= reach)
            for is_tool in (True, False):
                sel = ok & (Fk[ray_index] == is_tool)
                if sel.any():
                    events.append((float(max(dist[sel].min(), 0.)), component, is_tool, "hand_ray"))

    local = (scene.points - start) @ R
    relative = -(R.T @ d)
    for component, hand_mesh in hand_scenes(t.family, t.jaw).items():
        hlo, hhi = hand_mesh.bounds[0] - 1e-3, hand_mesh.bounds[1] + 1e-3
        keep = _segment_box_overlap(local, local + reach * relative, hlo, hhi)
        if not keep.any():
            continue
        Lk = local[keep]
        inside = hand_mesh.contains(Lk)
        if inside.any():
            events.append((0., component, False, "initial_object_point_inside_hand"))
        locations, ray_index, tri_index = hand_mesh.ray.intersects_location(
            Lk, np.repeat(relative[None], len(Lk), 0), multiple_hits=False)
        if len(ray_index):
            dist = np.einsum("ij,j->i", locations - Lk[ray_index], relative)
            ok = (dist >= -1e-9) & (dist <= reach)
            on_tool = t.tool_mask[component][tri_index].copy()
            if component != "palm" and len(ray_index):
                on_tool |= _tool_distance(t, locations) <= TOOL_BORDER_M
            for is_tool in (True, False):
                sel = ok & (on_tool == is_tool)
                if sel.any():
                    events.append((float(max(dist[sel].min(), 0.)), component, is_tool, "object_ray"))

    table = []
    for component, (v, _) in t.meshes.items():
        z = (v @ R.T + start)[:, 2].min()
        if z < query.table_z - 1e-9:
            table.append((0., component))
        elif d[2] < -1e-12:
            dist = (z - query.table_z) / (-d[2])
            if dist <= reach:
                table.append((float(dist), component))

    tool_events = [e for e in events if e[2] and e[0] <= window]
    hand_other = [e for e in events if not e[2]]
    first_tool = min(tool_events, default=None)
    first_other = min(hand_other, default=None)
    first_table = min(table, default=None)
    return dict(s_tool=None if first_tool is None else first_tool[0],
                tool_component=None if first_tool is None else first_tool[1],
                s_nontool=None if first_other is None else first_other[0],
                nontool_component=None if first_other is None else first_other[1],
                nontool_source=None if first_other is None else first_other[3],
                s_table=None if first_table is None else first_table[0],
                table_component=None if first_table is None else first_table[1],
                search_m=reach, tool_window_m=window,
                scope=f"tool=tool triangles or <= {TOOL_BORDER_M*1e3:.1f}mm border; hand vertices+edges<= {HAND_EDGE_SPACING_M*1e3:.1f}mm vs mesh, object samples vs hand mesh, exact plane;"
                      f" containment={'checked' if scene.watertight else 'object_not_watertight'}")

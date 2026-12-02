"""Observed-point intrusion into GIGA's open Panda hand during approach.

This is a conservative diagnostic for the *observed* part of a scene, not a
free-space certificate: occluded geometry is unknown and depth surfaces have
finite sampling/noise.  The meshes and joint offsets match GIGA's hand.urdf;
the approach uses the same 50 mm TCP offset and 2 mm simulation steps.

The target object may legitimately touch a finger during approach.  Only an
intrusion at the initial pregrasp pose is eligible for a hard veto here.
"""
from functools import lru_cache
import os
from pathlib import Path

import numpy as np


MESH_DIR = Path(os.environ.get("TASKGEO_PANDA_MESH_DIR", str(Path(__file__).resolve().parent / "panda_collision")))
TCP_BODY_Z_M = .022
BASE_INERTIAL_Z_M = .04
PREGRASP_M = .05
OPEN_FINGER_JOINT_M = .04
FINGER_JOINT_Z_M = .0584


def _read_obj(path):
    vertices, faces = [], []
    with path.open() as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                face = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
                if len(face) != 3:
                    raise ValueError(f"Expected triangulated Panda collision mesh: {path}")
                faces.append(face)
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _assert_closed(vertices, faces, name):
    # finger.obj has separate vertex indices per triangle: weld by position.
    _, welded = np.unique(np.round(vertices, 8), axis=0, return_inverse=True)
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                    faces[:, [2, 0]]), axis=0), axis=1)
    welded_edges = np.sort(welded[edges], axis=1)
    _, counts = np.unique(welded_edges, axis=0, return_counts=True)
    if not np.all(counts == 2):
        raise ValueError(f"Panda {name} mesh is not closed after vertex welding")


@lru_cache(maxsize=1)
def open_hand_meshes():
    hand_v, hand_f = _read_obj(MESH_DIR / "hand.obj")
    finger_v, finger_f = _read_obj(MESH_DIR / "finger.obj")
    _assert_closed(hand_v, hand_f, "hand")
    _assert_closed(finger_v, finger_f, "finger")
    left = finger_v + np.array([0., OPEN_FINGER_JOINT_M, FINGER_JOINT_Z_M])
    # The right-finger URDF collision origin is rotated 180 degrees about z.
    right = finger_v * np.array([-1., -1., 1.])
    right += np.array([0., -OPEN_FINGER_JOINT_M, FINGER_JOINT_Z_M])
    return {"palm": (hand_v, hand_f), "left_finger": (left, finger_f),
            "right_finger": (right, finger_f)}


def points_inside_mesh(points, vertices, faces):
    """Ray parity along +x after a body-frame AABB filter (closed triangle mesh)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    inside = np.zeros(len(points), dtype=bool)
    if not len(points):
        return inside
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    candidates = np.flatnonzero(np.all((points >= low) & (points <= high), axis=1))
    if not len(candidates):
        return inside
    q = points[candidates].copy()
    # Avoid rays exactly on a projected triangle edge.  This perturbation is
    # three orders smaller than sensor resolution and deterministic.
    q[:, 1] += 1e-9
    q[:, 2] += 7e-10
    crossings = np.zeros(len(q), dtype=np.int16)
    for tri in vertices[faces]:
        yz = tri[:, 1:3]
        possible = np.flatnonzero(np.all((q[:, 1:3] >= yz.min(axis=0)) &
                                         (q[:, 1:3] <= yz.max(axis=0)), axis=1))
        if not len(possible):
            continue
        a, b = yz[1] - yz[0], yz[2] - yz[0]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) < 1e-14:
            continue
        d = q[possible, 1:3] - yz[0]
        u = (d[:, 0] * b[1] - d[:, 1] * b[0]) / det
        v = (a[0] * d[:, 1] - a[1] * d[:, 0]) / det
        hit = (u >= 0.) & (v >= 0.) & (u + v <= 1.)
        x_hit = tri[0, 0] + u * (tri[1, 0] - tri[0, 0]) + v * (tri[2, 0] - tri[0, 0])
        crossings[possible] += (hit & (x_hit > q[possible, 0])).astype(np.int16)
    inside[candidates] = crossings % 2 == 1
    return inside


def surface_distance(points, vertices, faces):
    """Exact Euclidean point-to-triangle distance for a small diagnostic set."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    best = np.full(len(points), np.inf)
    if not len(points):
        return best
    for a, b, c in vertices[faces]:
        ab, ac = b - a, c - a
        n = np.cross(ab, ac)
        n2 = np.dot(n, n)
        if n2 < 1e-20:
            continue
        ap = points - a
        height = ap @ n / n2
        projected = points - height[:, None] * n
        rel = projected - a
        d00, d01, d11 = ab @ ab, ab @ ac, ac @ ac
        d20, d21 = rel @ ab, rel @ ac
        den = d00 * d11 - d01 * d01
        u = (d11 * d20 - d01 * d21) / den
        v = (d00 * d21 - d01 * d20) / den
        on_face = (u >= 0.) & (v >= 0.) & (u + v <= 1.)
        best = np.minimum(best, np.where(on_face, np.abs(height) * np.sqrt(n2), np.inf))
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            t = np.clip((points - start) @ edge / (edge @ edge), 0., 1.)
            distance = np.linalg.norm(points - (start + t[:, None] * edge), axis=1)
            best = np.minimum(best, distance)
    return best


def _pose_arrays(grasp):
    if isinstance(grasp, dict):
        pose = grasp.get("grasp", grasp)["pose"]
        tcp = np.asarray(pose["translation"], dtype=np.float64).reshape(3)
        rot = np.asarray(pose["rotation"], dtype=np.float64).reshape(3, 3)
    else:
        tcp = np.asarray(grasp.pose.translation, dtype=np.float64).reshape(3)
        rot = np.asarray(grasp.pose.rotation.as_matrix(), dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(tcp)) or not np.all(np.isfinite(rot)):
        raise ValueError("Non-finite grasp pose")
    if abs(np.linalg.det(rot) - 1.) > 1e-3 or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-3):
        raise ValueError("Grasp rotation is not a proper orthonormal matrix")
    return tcp, rot


def check_pregrasp(grasp, observed_world, table_z=.05,
                   initial_veto_points=3, penetration_floor_m=.002,
                   veto_table=False):
    """Fast pregrasp veto candidate using full observed scene and exact meshes.

    Accepts a VGN ``Grasp`` or a saved planning ``grasp``/item dictionary.
    ``reject`` is a conservative *observed* collision warning; a false result
    does not certify occluded or unobserved free space.  Only the open hand at
    the 50 mm pregrasp is checked, so intended target contact during approach
    cannot create an early false veto.  Table-plane clearance is diagnostic by
    default because a replayed direct physical success has a large negative
    analytic clearance; enable ``veto_table`` only after that is reconciled.
    """
    tcp, rot = _pose_arrays(grasp)
    observed = np.asarray(observed_world, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(observed)):
        raise ValueError("Non-finite observed points")
    mesh_origin = tcp - rot @ np.array([0., 0., TCP_BODY_Z_M +
                                               BASE_INERTIAL_Z_M + PREGRASP_M])
    local = (observed - mesh_origin) @ rot
    counts, deep_counts, max_depths, clearances = {}, {}, {}, {}
    for name, (vertices, faces) in open_hand_meshes().items():
        inside = points_inside_mesh(local, vertices, faces)
        depths = surface_distance(local[inside], vertices, faces) if np.any(inside) else np.empty(0)
        counts[name] = int(np.count_nonzero(inside))
        deep_counts[name] = int(np.count_nonzero(depths > penetration_floor_m))
        max_depths[name] = float(np.max(depths)) if len(depths) else 0.
        clearances[name] = float(np.min((vertices @ rot.T)[:, 2] + mesh_origin[2] - table_z))
    deep_total = sum(deep_counts.values())
    min_clearance = min(clearances.values())
    reasons = []
    if deep_total >= initial_veto_points:
        reasons.append("observed_mesh_penetration")
    table_risk = min_clearance < -penetration_floor_m
    if veto_table and table_risk:
        reasons.append("table_plane_penetration")
    return {"reject": bool(reasons), "reasons": reasons,
            "observed_points": int(len(observed)), "intrusion_points": counts,
            "deep_intrusion_points": deep_counts, "max_depth_m": max_depths,
            "penetration_floor_m": float(penetration_floor_m),
            "table_clearance_m": clearances, "min_table_clearance_m": min_clearance,
            "table_risk_diagnostic": bool(table_risk),
            "unobserved_space": "unknown"}


def inspect_approach(grasp, observed_world, table_z=.05, step_m=.002,
                     initial_veto_points=3, penetration_floor_m=.002,
                     veto_table=False):
    """Check the open hand against observed points and an exact table plane.

    ``grasp`` is a saved planning item with ``grasp.pose`` or its grasp dict.
    Intrusion counts come from closed URDF triangle meshes, not sampled mesh
    surface proximity.  Unknown space, moving objects, and sensor uncertainty
    are not certified by these counts.
    """
    tcp, rot = _pose_arrays(grasp)
    observed = np.asarray(observed_world, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(rot)):
        raise ValueError("Non-finite observed points or grasp pose")
    if step_m <= 0 or step_m > PREGRASP_M:
        raise ValueError("step_m must be in (0, 0.05] metres")
    meshes = open_hand_meshes()
    # GIGA Gripper.reset/set_pose places the PyBullet *base COM* at
    # TCP - 22 mm.  hand.urdf has a +40 mm base inertial origin, and
    # getCollisionShapeData reports hand.obj at COM-local z=-40 mm.
    # Finger world link frames inherit the same base-link displacement.
    body_target = tcp - rot @ np.array([0., 0., TCP_BODY_Z_M + BASE_INERTIAL_Z_M])
    local_target = (observed - body_target) @ rot
    offsets = np.linspace(-PREGRASP_M, 0., int(np.ceil(PREGRASP_M / step_m)) + 1)
    rows = []
    for progress in offsets:
        local = local_target.copy()
        local[:, 2] -= progress
        counts, clearance = {}, {}
        for name, (vertices, faces) in meshes.items():
            counts[name] = int(np.count_nonzero(points_inside_mesh(local, vertices, faces)))
            clearance[name] = float(np.min((vertices @ rot.T)[:, 2] + body_target[2]
                                           + progress * rot[2, 2] - table_z))
        rows.append({"remaining_m": float(-progress), "intrusion_points": counts,
                     "table_clearance_m": clearance})
    initial = rows[0]
    initial_count = sum(initial["intrusion_points"].values())
    initial_table = min(initial["table_clearance_m"].values())
    initial_local = local_target.copy()
    initial_local[:, 2] += PREGRASP_M
    depths = []
    for vertices, faces in meshes.values():
        interior = points_inside_mesh(initial_local, vertices, faces)
        if np.any(interior):
            depths.append(surface_distance(initial_local[interior], vertices, faces))
    depths = np.concatenate(depths) if depths else np.empty(0)
    deep_count = int(np.count_nonzero(depths > penetration_floor_m))
    return {"status": "observed_geometry_only", "observed_points": int(len(observed)),
            "mesh_source": "GIGA Panda hand.urdf collision OBJ, open width 0.08 m",
            "approach_m": PREGRASP_M, "step_m": float(step_m),
            "initial_intrusion_points": int(initial_count),
            "initial_intrusion_depth_m": {
                "max": float(np.max(depths)) if len(depths) else 0.,
                "median": float(np.median(depths)) if len(depths) else 0.,
                "count_over_floor": deep_count,
                "floor_m": float(penetration_floor_m)},
            "initial_table_clearance_m": float(initial_table),
            "initial_risk": bool(deep_count >= initial_veto_points or
                                 (veto_table and initial_table < -penetration_floor_m)),
            "table_risk_diagnostic": bool(initial_table < -penetration_floor_m),
            "unobserved_space": "unknown",
            "sampled_sweep": rows}

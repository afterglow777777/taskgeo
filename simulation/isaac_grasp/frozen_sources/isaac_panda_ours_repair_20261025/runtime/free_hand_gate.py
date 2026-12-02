"""CPU Cartesian safety gate for the free Panda contact frame.

The candidate is a world PGI contact-patch pose.  This module does not solve
IK, move an Isaac body, or attach an object in physics.  Convex hulls are a
conservative envelope of the prepared collision OBJ and measured Panda mesh.
Motion safety is sampled every 5 mm; an executor must recheck live poses and
audit actual PhysX contacts while moving.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from benchmark_object_sets_20261024.compat.whole_scene_execution_guard import (  # noqa: E402
    ConvexBody, convex_overlap, load_obj_vertices,
)

MAX_OPENING_M = 0.079842
APPROACH_M = 0.07
LIFT_M = 0.12
SAMPLE_M = 0.005
NEAR_CONTACT_LAST_WAYPOINTS = 10
COLLISION_MARGIN_M = 0.003
TABLE_CLEARANCE_M = 0.002
WORKSPACE_X_M = (0.36, 0.66)
WORKSPACE_Y_M = (-0.15, 0.15)
# Old Demo Q_PARK through the audited +27-mm Elfin/Panda mount, expressed in
# the measured PGI contact frame.  This is the *position* reference only;
# free-hand orientation remains the model candidate orientation throughout.
PARK_PGI_POSITION_ROOT_M = np.array((0.0898459921533372,
                                     0.5209200908122361,
                                     0.0740933313794072))


def _pose(value, name):
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.allclose(pose[3], (0, 0, 0, 1), atol=1e-10):
        raise ValueError(f"{name} has invalid homogeneous row")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or \
            abs(np.linalg.det(rotation) - 1) > 1e-8:
        raise ValueError(f"{name} must have a proper rigid rotation")
    return pose


def _translated(pose, displacement):
    result = pose.copy()
    result[:3, 3] += displacement
    return result


def _scene(scene_objects):
    if not isinstance(scene_objects, dict) or not scene_objects:
        raise ValueError("scene_objects must map runtime names to five live collision objects")
    parsed = {}
    for name, item in scene_objects.items():
        if not isinstance(name, str) or not name or not isinstance(item, dict):
            raise ValueError("scene object needs a runtime name and mapping")
        pose = _pose(item["T_root_object"], f"{name} pose")
        if ("collision_path" in item) == ("collision_vertices" in item):
            raise ValueError(f"{name} needs exactly one collision mesh source")
        vertices = (load_obj_vertices(item["collision_path"])
                    if "collision_path" in item else item["collision_vertices"])
        body = ConvexBody.from_vertices(vertices)
        parsed[name] = (body, pose)
    return parsed


class FreeHandGate:
    """Reusable mesh gate; refresh object poses before each physical segment."""

    def __init__(self, scene_objects, geometry, table_z=-0.0155):
        self.objects = _scene(scene_objects)
        self.geometry = geometry
        self.table_z = float(table_z)
        if not np.isfinite(self.table_z):
            raise ValueError("table_z must be finite")
        if not hasattr(geometry, "pgi_grasp_to_hand_pose") or not hasattr(geometry, "collision_meshes_at_opening"):
            raise TypeError("geometry must be the measured PandaContactFrame")
        self._mesh_cache = {}

    def refresh_poses(self, poses):
        """Use live object transforms without rebuilding the prepared hulls."""
        if set(poses) != set(self.objects):
            raise ValueError("live poses must contain exactly the same runtime objects")
        self.objects = {name: (body, _pose(poses[name], f"{name} pose"))
                        for name, (body, _old) in self.objects.items()}

    def _hand_bodies(self, opening_m, closing=False):
        key = (float(opening_m), bool(closing))
        if key not in self._mesh_cache:
            opened = self.geometry.collision_meshes_at_opening(opening_m)
            if set(opened) != {"hand", "left", "right"}:
                raise ValueError("measured Panda collision meshes must contain hand, left, right")
            if closing:
                closed = self.geometry.collision_meshes_at_opening(0.0)
                vertices = {part: np.vstack((opened[part][0], closed[part][0]))
                            for part in opened}
            else:
                vertices = {part: opened[part][0] for part in opened}
            self._mesh_cache[key] = {part: ConvexBody.from_vertices(v)
                                     for part, v in vertices.items()}
        return self._mesh_cache[key]

    def _held_anchor(self, contact_pose, target):
        hand = self.geometry.pgi_grasp_to_hand_pose(_pose(contact_pose, "contact pose"))
        obj = self.objects[target][1]
        return np.linalg.inv(hand) @ obj

    def check_pose(self, tcp_pose, opening_m, *, phase, target, held_anchor=None):
        """Check hand/table/all objects at one PGI TCP pose.  No object is moved."""
        tcp = _pose(tcp_pose, "PGI TCP pose")
        if target not in self.objects:
            raise ValueError("target is absent from live scene")
        if phase not in {"pre", "approach", "near_contact", "contact", "close", "lift", "carry", "place", "retreat"}:
            raise ValueError("unknown Cartesian motion phase")
        opening = float(opening_m)
        if not np.isfinite(opening) or not 0 <= opening <= MAX_OPENING_M:
            raise ValueError("opening outside measured Panda range")
        hand = self.geometry.pgi_grasp_to_hand_pose(tcp)
        closing = phase in {"close", "lift", "carry", "place", "retreat"}
        bodies = self._hand_bodies(opening, closing)
        world = {part: body.at(hand[:3, :3], hand[:3, 3])
                 for part, body in bodies.items()}
        held = None
        if held_anchor is not None:
            held_pose = hand @ _pose(held_anchor, "held anchor")
            held = self.objects[target][0].at(held_pose[:3, :3], held_pose[:3, 3])
        for part, hand_hull in world.items():
            if hand_hull.aabb_min[2] < self.table_z + TABLE_CLEARANCE_M:
                return {"allowed": False, "reason": "table_clearance", "phase": phase,
                        "component": part, "obstacle": "table"}
            for name, (body, object_pose) in self.objects.items():
                if name == target and part in {"left", "right"} and phase in {
                        "near_contact", "contact", "close", "lift", "carry", "place", "retreat"}:
                    continue
                obstacle = held if name == target and held is not None else \
                    body.at(object_pose[:3, :3], object_pose[:3, 3])
                overlap, detail = convex_overlap(hand_hull, obstacle, COLLISION_MARGIN_M)
                if overlap:
                    return {"allowed": False, "reason": detail, "phase": phase,
                            "component": part, "obstacle": name}
        if held is not None:
            for name, (body, object_pose) in self.objects.items():
                if name == target:
                    continue
                obstacle = body.at(object_pose[:3, :3], object_pose[:3, 3])
                overlap, detail = convex_overlap(held, obstacle, COLLISION_MARGIN_M)
                if overlap:
                    return {"allowed": False, "reason": detail, "phase": phase,
                            "component": "held_target", "obstacle": name}
        return {"allowed": True, "reason": "clear", "phase": phase}

    def check_segment(self, start, end, opening_m, *, phase, target, held_anchor=None):
        """Sample a constant-orientation Cartesian line, including both ends."""
        a, b = _pose(start, "segment start"), _pose(end, "segment end")
        if not np.allclose(a[:3, :3], b[:3, :3], atol=1e-6):
            raise ValueError("free-hand segment must keep candidate orientation")
        length = float(np.linalg.norm(b[:3, 3] - a[:3, 3]))
        count = max(1, int(np.ceil(length / SAMPLE_M)))
        for i in range(count + 1):
            tcp = a.copy()
            tcp[:3, 3] = a[:3, 3] + (b[:3, 3] - a[:3, 3]) * (i / count)
            if i == count:
                tcp[:3, 3] = b[:3, 3]
            # Match the current Demo's final ten slow-insertion waypoints.
            # The prepose (i=0) is never an intentional-contact waypoint.
            sample_phase = ("near_contact" if phase == "approach" and
                            i >= max(1, count - NEAR_CONTACT_LAST_WAYPOINTS + 1)
                            else phase)
            verdict = self.check_pose(tcp, opening_m, phase=sample_phase,
                                      target=target, held_anchor=held_anchor)
            if not verdict["allowed"]:
                return {**verdict, "sample_index": i, "sample_count": count + 1}
        return {"allowed": True, "reason": "clear", "phase": phase,
                "sample_count": count + 1}

    def plan_candidate(self, T_root_pgi, width_m):
        try:
            contact = _pose(T_root_pgi, "candidate PGI TCP")
        except ValueError as error:
            return {"allowed": False, "reason": "invalid_pose", "detail": str(error)}
        width = float(width_m)
        if not np.isfinite(width) or not 0 < width <= MAX_OPENING_M:
            return {"allowed": False, "reason": "invalid_width"}
        self.geometry.opening_to_joint(width)
        point = contact[:3, 3]
        if not (WORKSPACE_X_M[0] <= point[0] <= WORKSPACE_X_M[1] and
                WORKSPACE_Y_M[0] <= point[1] <= WORKSPACE_Y_M[1]):
            return {"allowed": False, "reason": "outside_workspace"}
        target = min(self.objects, key=lambda name: np.linalg.norm(
            self.objects[name][1][:3, 3] - point))
        pre = _translated(contact, -contact[:3, 2] * APPROACH_M)
        lift = _translated(contact, np.array((0., 0., LIFT_M)))
        place = contact.copy()
        place[:3, 3] = PARK_PGI_POSITION_ROOT_M
        # The retreat follows a failed grasp from contact back to pre.  A
        # successful attempt carries from lift to place, then releases there.
        retreat = pre.copy()
        paths = {"pre": pre, "contact": contact.copy(), "lift": lift,
                 "retreat": retreat, "place": place}
        open_gap = min(MAX_OPENING_M, width + .015)
        anchor = self._held_anchor(contact, target)
        checks = (
            lambda: self.check_segment(pre, contact, open_gap, phase="approach", target=target),
            lambda: self.check_pose(contact, open_gap, phase="close", target=target),
            lambda: self.check_segment(contact, lift, open_gap, phase="lift", target=target,
                                       held_anchor=anchor),
            lambda: self.check_segment(lift, place, open_gap, phase="carry", target=target,
                                       held_anchor=anchor),
        )
        for check in checks:
            verdict = check()
            if not verdict["allowed"]:
                return {**verdict, "target": target, "transforms": paths,
                        "open_gap_m": open_gap}
        approach_waypoints = max(1, int(np.ceil(APPROACH_M / SAMPLE_M)))
        contact_waypoints = min(NEAR_CONTACT_LAST_WAYPOINTS, approach_waypoints)
        return {"allowed": True, "reason": "clear", "target": target,
                "transforms": paths, "open_gap_m": open_gap,
                "held_anchor_hand_from_object": anchor,
                "sample_step_m": SAMPLE_M,
                "collision_margin_m": COLLISION_MARGIN_M,
                "semantic_metadata": {
                    "nearcontact_last_waypoints": NEAR_CONTACT_LAST_WAYPOINTS,
                    "contact_waypoint_count": contact_waypoints,
                    "step_count": 2 * contact_waypoints,
                }}


def plan_candidate(T_root_pgi, width_m, scene_objects, geometry, table_z=-0.0155):
    """One-shot candidate plan; use FreeHandGate to reuse meshes/live poses."""
    return FreeHandGate(scene_objects, geometry, table_z).plan_candidate(T_root_pgi, width_m)

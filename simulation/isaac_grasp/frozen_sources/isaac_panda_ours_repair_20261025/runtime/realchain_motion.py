"""CPU-only intent plan for a free Panda hand following the physical contact frame.

The caller supplies observed world points and a target mask from the same
observation. No object mesh, snapshot label, Isaac state, or pose correction is
used. A returned plan is a geometric intent, not an execution success claim.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

_COMPAT = Path(__file__).resolve().parents[2] / "legacy_isaac_reproduction_20261023" / "compat"
if str(_COMPAT) not in sys.path:
    sys.path.insert(0, str(_COMPAT))
from panda_hand import PandaContactFrame  # noqa: E402

SAMPLE_M = 0.005
APPROACH_M = 0.07
LIFT_M = 0.12
TABLE_CLEARANCE_M = 0.002
HOVER_ABOVE_OBSERVATION_M = 0.05
OPEN_EXTRA_M = 0.015
PAD_CONTACT_DEPTH_M = 0.001
_NUMERIC_M = 1e-7
RELEASE_XY_M = (0.0898459921533372, 0.5209200908122361)
WORKSPACE_X_M = (.36, .66)
WORKSPACE_Y_M = (-.15, .15)


def _pose(value):
    pose = np.asarray(value, dtype=np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose[3], (0, 0, 0, 1), atol=1e-9)):
        raise ValueError("contact pose must be a finite homogeneous 4x4 matrix")
    rotation = pose[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or
            not np.isclose(np.linalg.det(rotation), 1, atol=1e-8)):
        raise ValueError("contact pose rotation must be rigid")
    return pose.copy()


def _translated(pose, delta):
    result = pose.copy()
    result[:3, 3] += delta
    return result


def _waypoints(start, end):
    distance = float(np.linalg.norm(end[:3, 3] - start[:3, 3]))
    count = max(1, int(np.ceil(distance / SAMPLE_M)))
    for index in range(count + 1):
        pose = start.copy()
        pose[:3, 3] += (end[:3, 3] - start[:3, 3]) * (index / count)
        yield index, count, pose


def _hulls(geometry, opening):
    meshes = geometry.collision_meshes_at_opening(opening)
    return {part: (vertices, ConvexHull(np.unique(vertices, axis=0)).equations)
            for part, (vertices, _faces) in meshes.items()}


def _pad_allowance(geometry, hand_points, opening, part, indices, target_mask):
    """Only shallow target points on the measured distal inner pad may touch."""
    q = geometry.opening_to_joint(opening)
    if part == "left":
        local = hand_points[indices] - (0.0, q, geometry.finger_joint_z_m)
    else:
        local = (hand_points[indices] - (0.0, -q, geometry.finger_joint_z_m)) @ np.diag((-1., -1., 1.))
    bounds = geometry.inner_patch_bounds_finger_m
    inner_y = float(geometry.inner_patch_centroid_finger_m[1])
    depth = local[:, 1] - inner_y
    projected = local[:, (0, 2)]
    on_patch = np.zeros(len(local), dtype=bool)
    for face_id in geometry.inner_patch_faces:
        triangle = geometry.finger_vertices[geometry.finger_faces[face_id]][:, (0, 2)]
        a, b, c = triangle
        v0, v1 = b - a, c - a
        denominator = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(denominator) <= 1e-15:
            raise RuntimeError("measured Panda inner-pad triangle is degenerate")
        delta = projected - a
        u = (delta[:, 0] * v1[1] - delta[:, 1] * v1[0]) / denominator
        v = (v0[0] * delta[:, 1] - v0[1] * delta[:, 0]) / denominator
        on_patch |= (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    return (target_mask[indices] & on_patch & (depth >= -_NUMERIC_M) &
            (depth <= PAD_CONTACT_DEPTH_M) &
            (local[:, 0] >= bounds[0, 0] - _NUMERIC_M) &
            (local[:, 0] <= bounds[1, 0] + _NUMERIC_M) &
            (local[:, 2] >= bounds[0, 2] - _NUMERIC_M) &
            (local[:, 2] <= bounds[1, 2] + _NUMERIC_M))


def _check_pose(pose, points, target_mask, geometry, opening, table_z,
                hulls, *, phase, allow_pad_contact=False, ignore_target=False):
    hand = geometry.pgi_grasp_to_hand_pose(pose)
    hand_points = (points - hand[:3, 3]) @ hand[:3, :3]
    lowest = float("inf")
    penetrating = {}
    allowed_pad_points = 0
    for part, (vertices, equations) in hulls.items():
        world_z = (vertices @ hand[:3, :3].T + hand[:3, 3])[:, 2]
        lowest = min(lowest, float(world_z.min()))
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        in_box = np.all((hand_points >= lo - _NUMERIC_M) &
                        (hand_points <= hi + _NUMERIC_M), axis=1)
        if ignore_target:
            in_box &= ~target_mask
        indices = np.flatnonzero(in_box)
        if not len(indices):
            continue
        local = hand_points[indices]
        inside = np.all(local @ equations[:, :3].T + equations[:, 3] <= -_NUMERIC_M,
                        axis=1)
        hits = indices[inside]
        if allow_pad_contact and part in ("left", "right") and len(hits):
            allowed = _pad_allowance(geometry, hand_points, opening, part,
                                     hits, target_mask)
            allowed_pad_points += int(allowed.sum())
            hits = hits[~allowed]
        if len(hits):
            penetrating[part] = int(len(hits))
    clearance = lowest - table_z
    reason = ("table_clearance" if clearance < TABLE_CLEARANCE_M - _NUMERIC_M else
              "observed_cloud_penetration" if penetrating else "clear")
    return dict(phase=phase, reason=reason, allowed=reason == "clear",
                minimum_table_clearance_m=clearance,
                penetrating_points_by_body=penetrating,
                allowed_target_pad_points=allowed_pad_points)


def plan_realchain_motion(contact_tcp, width_m, points_world_m, target_mask,
                          geometry: PandaContactFrame, physical_table_z_m: float,
                          *, release_xy_m=RELEASE_XY_M):
    """Return a checked hover-to-release intent with the original contact pose.

    `contact_tcp` is the world-frame PGI pose (closing axis +x, approach +z).
    `target_mask` must label the same observed points, never ground-truth mesh
    points. The caller may reset the hand only at `hover`. Every subsequent
    waypoint is an actual motion target. Recheck live contacts and clearances
    during execution; the static cloud cannot certify closing or grasp hold.
    """
    if not isinstance(geometry, PandaContactFrame):
        raise TypeError("geometry must be an asset-verified PandaContactFrame")
    contact = _pose(contact_tcp)
    points = np.asarray(points_world_m, dtype=np.float64)
    mask = np.asarray(target_mask)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or
            not np.isfinite(points).all()):
        raise ValueError("observed points must be a nonempty finite Nx3 cloud")
    if mask.shape != (len(points),) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("target_mask must mark observed target points")
    table_z = float(physical_table_z_m)
    if not np.isfinite(table_z):
        raise ValueError("physical table height must be finite")
    release_xy = np.asarray(release_xy_m, dtype=np.float64)
    if release_xy.shape != (2,) or not np.isfinite(release_xy).all():
        raise ValueError("release XY must be finite length 2")
    if .3 < release_xy[0] < .7 and abs(release_xy[1]) < .25:
        raise ValueError("release must be outside the benchmark workspace")
    width = float(width_m)
    if not np.isfinite(width) or width <= 0 or width > geometry.max_effective_opening_m:
        return dict(allowed=False, reason="invalid_panda_width",
                    original_contact_tcp=contact, segments=[])
    if not (WORKSPACE_X_M[0] <= contact[0, 3] <= WORKSPACE_X_M[1] and
            WORKSPACE_Y_M[0] <= contact[1, 3] <= WORKSPACE_Y_M[1]):
        return dict(allowed=False, reason="contact_outside_workspace",
                    original_contact_tcp=contact, segments=[])
    opening = min(geometry.max_effective_opening_m, width + OPEN_EXTRA_M)
    # The native contact location, orientation and XY are never modified.
    contact_clearance = min(geometry.lowest_collision_point_world(contact, gap) - table_z
                            for gap in (opening, 0.0))
    if contact_clearance < TABLE_CLEARANCE_M - _NUMERIC_M:
        return dict(allowed=False, reason="contact_table_clearance",
                    original_contact_tcp=contact,
                    minimum_contact_table_clearance_m=contact_clearance,
                    required_table_clearance_m=TABLE_CLEARANCE_M,
                    observed_points_count=len(points),
                    observed_target_points_count=int(mask.sum()), segments=[])
    pre = _translated(contact, -APPROACH_M * contact[:3, 2])
    lift = _translated(contact, np.array((0., 0., LIFT_M)))
    observed_top = float(points[:, 2].max())
    hover = _translated(pre, np.array((0., 0., max(
        .05, observed_top + HOVER_ABOVE_OBSERVATION_M + .001 -
        geometry.lowest_collision_point_world(pre, opening)))))
    carry_raise = _translated(lift, np.array((0., 0., max(
        0., observed_top + HOVER_ABOVE_OBSERVATION_M + .001 -
        geometry.lowest_collision_point_world(lift, opening)))))
    carry = carry_raise.copy()
    carry[:2, 3] = release_xy
    poses = dict(hover=hover, pre=pre, contact=contact, lift=lift,
                 carry_raise=carry_raise, carry=carry, release=carry.copy())
    hulls = _hulls(geometry, opening)
    # Target geometry is expected to move during closure. Neighbour geometry
    # must remain clear throughout the finger sweep, not only at open/pregrasp.
    neighbour_points = points[~mask]
    neighbour_mask = np.zeros(len(neighbour_points), dtype=bool)
    closing_samples = max(2, int(np.ceil(opening / .002)) + 1)
    for gap in np.linspace(opening, 0., closing_samples):
        verdict = _check_pose(contact, neighbour_points, neighbour_mask, geometry,
                              float(gap), table_z, _hulls(geometry, float(gap)),
                              phase="closing_neighbour_sweep")
        if not verdict["allowed"]:
            return dict(allowed=False, reason="closing_neighbour_collision",
                        original_contact_tcp=contact, open_gap_m=opening,
                        rejected_gap_m=float(gap), failure=verdict, segments=[])
    segments = []
    for name, start, end in (("hover_to_pre", hover, pre),
                             ("pre_to_contact", pre, contact),
                             ("contact_to_lift", contact, lift),
                             ("lift_to_carry_height", lift, carry_raise),
                             ("carry_to_release", carry_raise, carry)):
        samples = 0
        minimum = float("inf")
        targets = []
        for index, count, pose in _waypoints(start, end):
            verdict = _check_pose(
                pose, points, mask, geometry, opening, table_z, hulls,
                phase=name, allow_pad_contact=name == "pre_to_contact" and index == count,
                ignore_target=name not in ("hover_to_pre", "pre_to_contact"))
            samples += 1
            minimum = min(minimum, verdict["minimum_table_clearance_m"])
            if not verdict["allowed"]:
                segment = dict(name=name, checked_samples=samples,
                               intended_samples=count + 1,
                               minimum_table_clearance_m=minimum,
                               failed_sample_index=index, failure=verdict,
                               motion_targets=targets)
                segments.append(segment)
                return dict(allowed=False, reason=verdict["reason"],
                            original_contact_tcp=contact, open_gap_m=opening,
                            poses=poses, segments=segments,
                            observed_top_z_m=observed_top,
                            observed_points_count=len(points),
                            observed_target_points_count=int(mask.sum()),
                            required_table_clearance_m=TABLE_CLEARANCE_M)
            if index:
                targets.append(pose)
        segments.append(dict(name=name, checked_samples=samples,
                             intended_samples=count + 1,
                             minimum_table_clearance_m=minimum, allowed=True,
                             motion_targets=targets))
    return dict(allowed=True, reason="observed_open_hand_path_clear",
                original_contact_tcp=contact, open_gap_m=opening,
                close_goal_gap_m=0.0, reset_pose=hover, poses=poses,
                segments=segments,
                observed_top_z_m=observed_top,
                observed_points_count=len(points),
                observed_target_points_count=int(mask.sum()),
                hover_minimum_z_m=geometry.lowest_collision_point_world(hover, opening),
                minimum_contact_table_clearance_m=contact_clearance,
                closing_neighbour_samples=closing_samples,
                required_table_clearance_m=TABLE_CLEARANCE_M,
                execution_limits=("target segmentation is observed, not ground truth",
                                  "closing, held-object motion and actual contacts require PhysX checks"))

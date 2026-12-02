# -*- coding: utf-8 -*-
"""Gripper-parameterised geometric checks shared by the Panda and custom paths."""
import numpy as np

from . import _frozen

_frozen.setup()


def occlusion_batch(grasps, full, device='cuda', gripper=None):
    """Port of inference_acceleration_20261005/gpu_windows.occlusion_batch.

    Identical arithmetic; two changes only: explicit int64 index arrays (numpy's
    default int is 32-bit on Windows, which torch's scatter rejects) and the
    finger sample grid's gripper is a parameter (None = the frozen default
    GraspNet box, as in the frozen planner).
    """
    import torch
    from graspnet_bench.visibility import (build_visibility_index, finger_sample_points_local,
                                           DEFAULT_ANGLE_THRESH_RAD, DEFAULT_MARGIN_M)
    tree, ranges = build_visibility_index(full)
    if tree.n == 0:
        return [0.] * len(grasps)
    if not len(grasps):
        return []
    points, owner = [], []
    for i, g in enumerate(grasps):
        X = finger_sample_points_local(g.width, g.depth, gripper)
        points.append(X @ g.R.T + g.tcp)
        owner.append(np.full(len(X), i, np.int64))
    X = np.concatenate(points)
    q_range = np.linalg.norm(X, axis=1)
    valid = q_range > 1e-9
    q_dir = np.zeros_like(X)
    q_dir[valid] = X[valid] / q_range[valid, None]
    neighbours = tree.query_ball_point(q_dir, 2 * np.sin(DEFAULT_ANGLE_THRESH_RAD / 2))
    lengths = np.asarray([len(x) for x in neighbours], np.int64)
    if not lengths.sum():
        return [0.] * len(grasps)
    with torch.no_grad():
        ids = torch.as_tensor(np.repeat(np.arange(len(X), dtype=np.int64), lengths), device=device)
        nbr = torch.as_tensor(np.concatenate([np.asarray(x, np.int64) for x in neighbours if len(x)]),
                              device=device)
        rr = torch.as_tensor(ranges, dtype=torch.float64, device=device)
        nearest = torch.full((len(X),), float('inf'), dtype=torch.float64, device=device)
        nearest.scatter_reduce_(0, ids, rr[nbr], reduce='amin', include_self=True)
        occluded = nearest < torch.as_tensor(q_range - DEFAULT_MARGIN_M, device=device)
        occluded &= torch.as_tensor(valid, device=device)
        ids = torch.as_tensor(np.concatenate(owner), device=device)
        counts = torch.zeros(len(grasps), dtype=torch.float64, device=device)
        counts.index_add_(0, ids, occluded.double())
        return (counts / torch.tensor([len(p) for p in points], dtype=torch.float64,
                                      device=device)).cpu().tolist()


def check_pregrasp_meshes(grasp, observed_world, meshes, origin_offset_m, table_z=.05,
                          initial_veto_points=3, penetration_floor_m=.002, veto_table=False):
    """panda_collision_check.check_pregrasp with the hand meshes as parameters.

    ``meshes``: {name: (vertices, faces)} in a frame whose z axis is the
    approach and in which the TCP sits at z = ``origin_offset_m`` once the
    hand is retracted to the pregrasp pose (Panda: open_hand_meshes(), 0.112 m;
    box meshes in the TCP frame: offset = approach distance).  Same ray-parity
    inside test, exact surface distances and veto rule (frozen functions).
    """
    import panda_collision_check as pcc
    tcp, rot = pcc._pose_arrays(grasp)
    observed = np.asarray(observed_world, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(observed)):
        raise ValueError("Non-finite observed points")
    mesh_origin = tcp - rot @ np.array([0., 0., origin_offset_m])
    local = (observed - mesh_origin) @ rot
    counts, deep_counts, max_depths, clearances = {}, {}, {}, {}
    for name, (vertices, faces) in meshes.items():
        inside = pcc.points_inside_mesh(local, vertices, faces)
        depths = pcc.surface_distance(local[inside], vertices, faces) if np.any(inside) else np.empty(0)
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
            "table_risk_diagnostic": bool(table_risk), "unobserved_space": "unknown"}

"""Feed a common planner response through the frozen Elfin/Panda candidate gates."""

from __future__ import annotations

from collections import Counter
from time import perf_counter

import numpy as np


class ObservedGeometryInputError(ValueError):
    """The captured geometry is malformed; this is not a planner no-candidate result."""


def valid_observed_points(points_world, depth_m):
    """Drop invalid depth pixels without changing an all-valid captured cloud."""
    depth = np.asarray(depth_m)
    points = np.asarray(points_world, dtype=np.float64)
    if depth.ndim != 2 or not np.isfinite(depth).all() or (depth < 0).any():
        raise ObservedGeometryInputError("captured depth is not finite nonnegative HxW")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ObservedGeometryInputError("unprojected world cloud is not Nx3")
    valid = (depth > 0).reshape(-1)
    count = int(valid.sum())
    if count == 0:
        raise ObservedGeometryInputError("captured depth has no valid pixels")
    if len(points) == depth.size:
        points = points[valid]
    elif len(points) != count:
        raise ObservedGeometryInputError("unprojected cloud and valid depth mask disagree")
    if not np.isfinite(points).all():
        raise ObservedGeometryInputError("valid-depth world cloud contains nonfinite points")
    return points


def estimate_observed_table_z(points_world, legacy_estimate):
    """Keep the native estimate; extend only its observed-ROI histogram domain."""
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or \
            not np.isfinite(points).all():
        raise ObservedGeometryInputError("table estimate requires a nonempty finite Nx3 cloud")
    native_z = float(legacy_estimate(points))
    if np.isfinite(native_z):
        return native_z, dict(old_nan=False, finite_points=len(points),
                              fallback_bounds_m=None, table_z_m=native_z)
    # Preserve the native ROI, 0.5-mm bins, modal bin and 2-mm median support.
    # Only the histogram's fixed vertical range failed on this noisy capture.
    roi = points[(points[:, 0] > .30) & (points[:, 0] < .70) &
                 (np.abs(points[:, 1]) < .25), 2]
    if len(roi) == 0:
        raise ObservedGeometryInputError("observed table ROI has no finite points")
    width = .0005
    low_bin = int(np.floor(float(roi.min()) / width))
    high_bin = int(np.floor(float(roi.max()) / width)) + 1
    edges = (low_bin + np.arange(high_bin - low_bin + 1)) * width
    hist, _ = np.histogram(roi, bins=edges)
    peak = float(edges[int(np.argmax(hist))] + width / 2)
    support = roi[np.abs(roi - peak) < .002]
    if len(support) == 0:
        raise ObservedGeometryInputError("expanded observed table histogram has no modal support")
    table_z = float(np.median(support))
    if not np.isfinite(table_z):
        raise ObservedGeometryInputError("expanded observed table estimate is nonfinite")
    return table_z, dict(old_nan=bool(np.isnan(native_z)),
                         old_estimate_nonfinite=True,
                         finite_points=len(points), roi_finite_points=len(roi),
                         fallback_bounds_m=[float(edges[0]), float(edges[-1])],
                         modal_bin_center_m=peak, modal_support_points=len(support),
                         table_z_m=table_z)


def summarize_candidate_gates(response, tried):
    """Account for every native response candidate without conflating gate stages."""
    upstream = response.get("candidate_filter_counts") or {}
    retained = len(response["candidates"])
    counts = Counter(row["status"] for row in tried)
    reasons = Counter(row.get("reason", "unknown") for row in tried
                      if row["status"] == "ik_or_path_veto")
    path_stages = Counter(row["decision"].get("stage", "unknown") for row in tried
                          if row["status"] == "full_scene_path_veto")
    path_reasons = Counter(row["decision"].get("guard", {}).get("reason", "unknown")
                           for row in tried if row["status"] == "full_scene_path_veto")
    examined = len(tried)
    return dict(native_input=int(upstream.get("input", retained)),
                width_over_max_opening=int(upstream.get("over_max_opening", 0)),
                retained=retained, examined=examined,
                unexamined=retained - examined,
                cloud_filter_disabled=True,
                ik_no_solution=reasons["ik"],
                path_kinematic_or_table=sum(v for k, v in reasons.items() if k != "ik"),
                path_full_scene=counts["full_scene_path_veto"],
                chosen=counts["chosen"],
                ik_or_path_reason_counts=dict(sorted(reasons.items())),
                full_scene_stage_counts=dict(sorted(path_stages.items())),
                full_scene_reason_counts=dict(sorted(path_reasons.items())),
                measured_gate_seconds={key: round(sum(float(row.get(key, 0)) for row in tried), 6)
                                       for key in ("cloud_s", "ik_s", "preflight_s")})


def choose_executable(response, points_world, table_z, q_now, *, kin, hand_hits,
                      max_open, max_candidates=60, preflight=None):
    """Return old-Demo grasp tuple or None; malformed RPC responses raise.

    ``hand_hits`` is accepted for older callers but intentionally not called:
    visible-cloud overlap cannot distinguish intended target contact. IK and
    the full-mesh execution guard use root-frame poses.
    """
    if not isinstance(response, dict) or response.get("ok") is not True or \
            response.get("frame") != "panda_contact_patch_v1" or \
            not isinstance(response.get("candidates"), list):
        raise ValueError("planner response is not a successful contact-patch RPC")
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ObservedGeometryInputError("invalid observed world point cloud")
    if not np.isfinite(table_z):
        raise ObservedGeometryInputError("invalid observed table height")
    path_planner = kin.GraspPathPlanner(float(table_z))
    tried = []
    for rank, item in enumerate(response["candidates"][:max_candidates]):
        R = np.asarray(item["R"], dtype=np.float64)
        t = np.asarray(item["t"], dtype=np.float64)
        width, score = float(item["width"]), float(item["score"])
        if R.shape != (3, 3) or t.shape != (3,) or not np.isfinite(R).all() or \
                not np.isfinite(t).all() or not np.isfinite([width, score]).all() or \
                not 0 < width <= max_open:
            raise ValueError(f"malformed planner candidate {rank}")
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        local_T = T.copy()
        local_T[2, 3] -= table_z
        gap_open = min(max_open, width + .015)
        pose_receipt = dict(t_root_m=t.tolist(), R_root=R.tolist(), width_m=width,
                            score=score)
        # The observed cloud includes intended target contact and depth noise.
        # No extra cloud veto or expensive diagnostic sweep is applied here;
        # prepared-mesh path and online contact guards own execution safety.
        cloud_s = 0.0
        started = perf_counter()
        gp = path_planner.plan(R, t, q_now, gap_open_m=gap_open)
        ik_s = perf_counter() - started
        if gp is None:
            tried.append(dict(rank=rank, status="ik_or_path_veto",
                              reason=str(getattr(path_planner, "fail", "unknown")),
                              cloud_s=cloud_s, ik_s=ik_s, **pose_receipt))
            continue
        row = dict(rank=rank, score=score, width=width, T=local_T)
        if preflight is not None:
            started = perf_counter()
            decision = preflight((T, row, gp, None))
            preflight_s = perf_counter() - started
            if not isinstance(decision, dict) or type(decision.get("allowed")) is not bool:
                raise ValueError("full-scene preflight returned a malformed decision")
            if not decision["allowed"]:
                tried.append(dict(rank=rank, status="full_scene_path_veto",
                                  decision=decision, cloud_s=cloud_s, ik_s=ik_s,
                                  preflight_s=preflight_s, **pose_receipt))
                continue
        else:
            preflight_s = 0.0
        tried.append(dict(rank=rank, status="chosen", cloud_s=cloud_s,
                          ik_s=ik_s, preflight_s=preflight_s,
                          **pose_receipt))
        return (T, row, gp, None), tried
    return None, tried

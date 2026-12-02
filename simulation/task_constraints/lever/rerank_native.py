"""Fail-closed, CPU-side extraction/capacity for one frozen Panda native call.

This module does not run the model or Isaac.  Its callers must first obtain the
unchanged NativePandaModel.plan result and the public hand/IK gate results.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "snapshot"
LOCKS = {
    "compact_patch_planner": "ef1a7223a707d5e7b9c47d2e29ce165aff5e3f3ae4968e3aedc96b44a0ed7665",
    "panda_contact": "48ac7362cc0ad4ad33a5a05062ff278cb2a015c9308bc7b58de61d1df2e2a616",
    "prob_patch": "13be4edd00831d4a5fbfba83160127c5681abaed84fa263a1d6c86188be6d1f8",
    "rich_contact": "4ad66a0687f0f19920cc99c795c073f86d7aa9d16f7dc5e3255fdeda4a7bd069",
    "candidate_geometry": "998e96fc8b1e55da80b55e9eab04f4adbd291746c19177700d5faa0ffb8c54f9",
    "general_contacts": "92bec05204651d0f90322706340929d109271f60122ed0966d76de766845140a",
    "general_load": "f3ae097618d3fb691188961b731d33b0f2e0783bece0baa007207b8e2fd2ecdc",
}
MAX_OPEN_M = .0798421091
PANDA_FINGER_COLLISION_SHA256 = "c05dee2e2770ac3d45a097cec4a9d758e279ebdb7dc550eb249571c4690a6476"


def _locked(name):
    """Use the native modules already loaded by the source-locked planner."""
    if name in ("candidate_geometry", "general_contacts", "general_load"):
        expected = (SNAPSHOT / (name + ".py")).resolve()
        if str(SNAPSHOT) not in sys.path:
            sys.path.insert(0, str(SNAPSHOT))
        module = __import__(name)
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError(f"{name} is not the isolated runtime snapshot")
    else:
        module = sys.modules.get(name)
        if module is None or not getattr(module, "__file__", None):
            raise RuntimeError(f"Native module {name} is not loaded")
    if sha256(Path(module.__file__).read_bytes()).hexdigest() != LOCKS[name]:
        raise RuntimeError(f"Source lock changed: {name}")
    if name == "panda_contact":
        mesh = Path(module.__file__).resolve().parent / "panda_collision" / "finger.obj"
        if not mesh.is_file() or sha256(mesh.read_bytes()).hexdigest() != PANDA_FINGER_COLLISION_SHA256:
            raise RuntimeError("Native Panda pad-mask finger mesh differs from execution collision mesh")
    return module


def _pose(value, name):
    T = np.asarray(value, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-6)):
        raise ValueError(f"{name} is not a finite rigid pose")
    return T


def extract_full_predictions(planner, ranked_candidates, origin_root):
    """Extract same-call rich fields; no score, proposal or model recomputation.

    The adapter's T_world_grasp field is actually local to `origin_root`.
    Returned canonical/contact poses and full arrays are in robot-root metres.
    """
    cpp = _locked("compact_patch_planner")
    _locked("panda_contact")
    _locked("prob_patch")
    _locked("rich_contact")
    origin = np.asarray(origin_root, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_root must be a finite XYZ robot-root offset")
    analysis = getattr(planner, "analysis_grasps", None)
    rows = getattr(planner, "last_rows", None)
    scores = getattr(planner, "primary_scores", None)
    if not (isinstance(analysis, list) and isinstance(rows, list)
            and isinstance(scores, list) and len(analysis) == len(rows) == len(scores)):
        raise RuntimeError("Same-call native analysis_grasps/last_rows/primary_scores missing")
    order = planner._order(scores)
    sign = np.asarray(cpp.generator_frame_sign(planner.scorer.cfg), dtype=float)
    if sign.shape not in ((), (3,)) or not np.isfinite(sign).all():
        raise RuntimeError("Invalid frozen canonical generator-frame sign")
    shift = np.array([.15 - origin[0], .15 - origin[1], .05 - origin[2]])
    seen_ids, seen_ranks, out = set(), set(), []
    for item in ranked_candidates:
        rank, proposal_id = item["model_rank"], item["proposal_id"]
        if (type(rank) is not int or rank < 1 or rank > len(order)
                or type(proposal_id) is not int or proposal_id in seen_ids or rank in seen_ranks):
            raise ValueError("Duplicate or invalid native proposal identity/rank")
        seen_ids.add(proposal_id)
        seen_ranks.add(rank)
        index = order[rank - 1]
        score = scores[index]
        if (not score.valid or float(score.score).hex() != float(item["score"]).hex()):
            raise RuntimeError("Native score/rank cache differs from adapter export")
        row = rows[index]
        if "res" not in row or "pred" not in row:
            raise RuntimeError(f"Native rank {rank} lacks rich same-call prediction row")
        pred = row["pred"]
        full = {
            "full_raw_local": np.asarray(row["raw"], float),
            "full_corrected_local": np.asarray(pred["observed_points"], float) * sign,
            "full_keep_prob": np.asarray(pred["keep_prob"], float),
            "full_normals_local": np.asarray(pred["normal"], float) * sign,
            "full_contact_weight": np.asarray(pred["contact_weight"], float),
        }
        count = len(full["full_raw_local"])
        if (count == 0 or full["full_raw_local"].shape != (count, 3)
                or full["full_corrected_local"].shape != (count, 3)
                or full["full_keep_prob"].shape != (count,)
                or full["full_normals_local"].shape != (count, 3)
                or full["full_contact_weight"].shape != (count, 2)
                or any(not np.isfinite(value).all() for value in full.values())):
            raise RuntimeError(f"Native rank {rank} has missing/misaligned rich fields")
        selected = full["full_keep_prob"] >= planner.scorer.keep_thresh
        if not np.array_equal(full["full_corrected_local"][selected], np.asarray(row["corrected"])):
            raise RuntimeError("Full corrected points disagree with native scored selection")
        T_native = _pose(item["native_vgn_pose_workspace"], "native_vgn_pose_workspace")
        if item.get("native_vgn_pose_frame") != "contact-centred C, not legacy nominal N":
            raise RuntimeError("Native proposal is not in the measured Panda contact-centre frame C")
        canonical = cpp.sim_frames.sim_to_ours(T_native[:3, :3], T_native[:3, 3], item["width_m"])
        T_canonical = np.eye(4)
        T_canonical[:3, :3] = canonical.R
        T_canonical[:3, 3] = canonical.tcp - shift
        T_contact = _pose(item["T_world_grasp"], "adapter contact pose").copy()
        T_contact[:3, 3] += origin
        if not np.allclose(T_canonical, T_contact, atol=1e-8, rtol=0):
            raise RuntimeError("Native canonical C and executed Panda contact C disagree")
        capture = row["res"].get("panda_capture_radius")
        if capture is None or not np.isfinite(capture) or capture <= 0:
            raise RuntimeError("Native Panda capture radius is unavailable")
        out.append({"rank": rank, "proposal_id": proposal_id, "score": float(score.score),
                    "width_m": float(item["width_m"]), "T_root_canonical": T_canonical,
                    "T_root_contact": T_contact, "capture_radius_m": float(capture),
                    "full": {name: value.copy() for name, value in full.items()}})
    if [item["rank"] for item in out] != sorted(seen_ranks):
        raise RuntimeError("Adapter ranked_candidates are not in native rank order")
    return out


def _material_parameters(receipt):
    """Use frozen analytic query budget; never read measured execution force."""
    if not isinstance(receipt, dict) or receipt.get("status") != "validated":
        return None
    if receipt.get("normal_budget_query_provenance") != "frozen_native_query_20N_per_finger_not_measured_actuator_force":
        return None
    if receipt.get("friction_source") != "composed_physx":
        return None
    try:
        budget = float(receipt["normal_budget_query_N"])
        mu = float(receipt["effective_mu"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (budget == 40.0 and np.isfinite(mu) and mu >= 0):
        return None
    return budget, mu


def task_wrench(task, object_pose):
    """Reference wrench W=[F, tau] about the object COM in world coordinates.

    Point-force task: W = [F, (p - C) x F].  Pure-torque task (declares
    ``torque_axis_com_frame``): W = [0, tau_req * R_obj @ axis], force zero,
    so rho >= 1 <=> predicted torque capacity >= tau_req.
    """
    if "torque_axis_com_frame" in task:
        axis = np.asarray(task["torque_axis_com_frame"], float)
        force = np.asarray(task.get("force_world_N", [0., 0., 0.]), float)
        try:
            required = float(task["required_torque_Nm"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Pure-torque task needs required_torque_Nm") from exc
        if (axis.shape != (3,) or not np.isfinite(axis).all()
                or not np.isclose(np.linalg.norm(axis), 1., atol=1e-9, rtol=0)):
            raise ValueError("Torque axis must be a finite unit COM-frame vector")
        if force.shape != (3,) or not np.isfinite(force).all() or np.any(force):
            raise ValueError("Pure-torque task must declare zero force")
        if not np.isfinite(required) or required <= 0:
            raise ValueError("Required torque must be positive and finite")
        return np.r_[np.zeros(3), required * (object_pose[:3, :3] @ axis)], required
    if "load_point_com_frame_m" not in task or "force_world_N" not in task:
        raise ValueError("Task needs ID, COM-frame point, world force and mass")
    point_local = np.asarray(task["load_point_com_frame_m"], float)
    if point_local.shape != (3,) or not np.isfinite(point_local).all():
        raise ValueError("Invalid task material point")
    F = np.asarray(task["force_world_N"], float)
    if F.shape != (3,) or not np.isfinite(F).all() or not np.any(F):
        raise ValueError("Task force must be a finite nonzero world vector")
    C = object_pose[:3, 3]
    point = C + object_pose[:3, :3] @ point_local
    return np.r_[F, np.cross(point - C, F)], None


def evaluate_tasks(model_planner, ranked_candidates, origin_root, T_world_root,
                   T_world_object, tasks, material_receipt, public_gate, geometry,
                   patch_sink=None):
    """Return load-filtered B for each task, or explicit not_evaluated.

    If ``patch_sink`` is a dict, the predicted patch arrays of every reachable
    row are stored as ``patch_sink[(task_id, proposal_id)]`` (audit only).

    `public_gate` needs all width-eligible first 60 native rows with exact
    `reachable` booleans, exact `visible_centroid_xy_root`, and actual `A_rank`.
    Filtering invokes runtime/selection.py's public score-band/centroid rule.
    """
    frozen = extract_full_predictions(model_planner, ranked_candidates, origin_root)
    world_root = _pose(T_world_root, "T_world_root")
    object_pose = _pose(T_world_object, "T_world_object")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a nonempty frozen list")
    model_top = frozen[0]["proposal_id"] if frozen else None
    by_rank = {item["rank"]: item for item in frozen}
    expected = [x["rank"] for x in frozen if x["width_m"] <= MAX_OPEN_M][:60]
    gate_rows = public_gate.get("rows", []) if isinstance(public_gate, dict) else []
    actual = [r.get("rank") for r in gate_rows]
    gate_complete = (actual == expected and
                     all(type(r.get("reachable")) is bool for r in gate_rows))
    a_rank = public_gate.get("A_rank") if isinstance(public_gate, dict) else None
    centroid = np.asarray(public_gate.get("visible_centroid_xy_root", []), float)
    if centroid.shape != (2,) or not np.isfinite(centroid).all():
        gate_complete = False
    if a_rank is None and any(r["reachable"] for r in gate_rows):
        gate_complete = False
    if a_rank is not None and (a_rank not in by_rank or
                               not any(r["rank"] == a_rank and r["reachable"] for r in gate_rows)):
        gate_complete = False
    try:
        score_band = float(public_gate["score_band"])
    except (KeyError, TypeError, ValueError):
        gate_complete = False
        score_band = None
    if score_band is not None and (not np.isfinite(score_band) or score_band < 0):
        gate_complete = False
    from selection import select_public
    import selection
    if Path(selection.__file__).resolve() != (HERE / "selection.py").resolve():
        raise RuntimeError("Public selection helper is not the isolated runtime version")
    gates = []
    if gate_complete:
        for source in gate_rows:
            item = by_rank[source["rank"]]
            gates.append({"proposal_id": item["proposal_id"], "score": item["score"],
                          "reachable": source["reachable"],
                          "com_offset_m": float(np.linalg.norm(
                              item["T_root_contact"][:2, 3] - centroid))})
        check_A = select_public(gates, gates[0]["score"] if gates else 0.,
                                score_band=score_band)
        claimed_A = by_rank[a_rank]["proposal_id"] if a_rank is not None else None
        if check_A["selected_proposal_id"] != claimed_A:
            gate_complete = False
    material = _material_parameters(material_receipt)
    reason = ("public_gate_incomplete" if not gate_complete else
              "physx_material_or_frozen_query_budget_missing" if material is None else None)
    if reason:
        return {task["id"]: {"status": "not_evaluated", "reason": reason,
                              "model_top_proposal_id": model_top,
                              "public_A_proposal_id": by_rank[a_rank]["proposal_id"] if a_rank in by_rank else None,
                              "B_proposal_id": None} for task in tasks}
    _locked("candidate_geometry")
    contacts = _locked("general_contacts")
    load = _locked("general_load")
    budget, mu = material
    rows_by_rank = {r["rank"]: r for r in gate_rows}
    answers = {}
    from panda_contact_origin import panda_contact_origin
    with panda_contact_origin(geometry):
        for task in tasks:
            if "id" not in task or "mass_kg" not in task:
                raise ValueError("Task needs ID, COM-frame point, world force and mass")
            mass = float(task["mass_kg"])
            if not np.isfinite(mass) or mass <= 0:
                raise ValueError("Task mass must be positive and finite")
            C = object_pose[:3, 3]
            pivot_task = "pivot_axis_world" in task
            if pivot_task:
                import pivot_load
                if Path(pivot_load.__file__).resolve() != (HERE / "pivot_load.py").resolve():
                    raise RuntimeError("Pivot LP is not the isolated runtime version")
                axis = np.asarray(task["pivot_axis_world"], float)
                pivot_world = object_pose[:3, :3] @ np.asarray(task["pivot_point_com_frame_m"], float) + C
                required_torque = float(task["required_torque_Nm"])
                threshold = float(task["safety_factor_B"]) * required_torque
                per_jaw = float(task["per_jaw_normal_N"])
                if not np.isclose(per_jaw * 2, budget):
                    raise RuntimeError("Per-jaw normal force must equal half the frozen query budget")
                g_moment = pivot_load.gravity_moment(C, mass, pivot_world, axis)
                W = np.r_[np.zeros(3), required_torque * axis]
            else:
                W, required_torque = task_wrench(task, object_pose)
            F = W[:3]
            G = np.r_[[0., 0., -mass * 9.81], [0., 0., 0.]]
            records = []
            for item in frozen:
                rank = item["rank"]
                if rank not in rows_by_rank or not rows_by_rank[rank]["reachable"]:
                    continue
                canonical = world_root @ item["T_root_canonical"]
                grasp = world_root @ item["T_root_contact"]
                arrays = {"0_" + name: value for name, value in item["full"].items()}
                candidate = {"index": 0, "T_world_canonical": canonical,
                             "T_world_grasp": grasp, "capture_radius_m": item["capture_radius_m"]}
                patch = contacts.contact_patch(candidate, arrays, np.empty((0, 3)),
                                               {"T_world_stop": grasp},
                                               {"patch_representatives_per_jaw": 12,
                                                "frozen_keep_thresh": model_planner.scorer.keep_thresh})
                bilateral = patch["diagnostics"]["both_jaws_with_patches"]
                if patch_sink is not None:
                    patch_sink[(task["id"], item["proposal_id"])] = {
                        key: np.asarray(patch[key]) for key in ("points_world", "normals_world", "jaw_ids")
                        if key in patch}
                lp_detail = None
                if pivot_task:
                    solved = pivot_load.solve_pivot_capacity(
                        patch["points_world"], patch["normals_world"], patch["jaw_ids"], pivot_world, axis,
                        g_moment, required_torque, mu, per_jaw_normal_N=per_jaw, cone_edges=8)
                    rho = solved["rho"]
                    status = solved["lp_status"] if bilateral else "missing_bilateral_patch"
                    feasible = bool(bilateral and status == "optimal" and rho is not None
                                    and np.isfinite(rho) and rho * required_torque >= threshold)
                    lp_detail = {k: v for k, v in solved.items() if k not in ("rho",)}
                elif bilateral:
                    solved = load.solve_capacity(patch["points_world"], patch["normals_world"],
                                                 patch["jaw_ids"], G, W, budget, mu, 0., 0., C,
                                                 cone_edges=8)
                    rho = float(solved["rho"])
                    feasible = bool(solved["gravity_feasible"] and solved["lp_status"] == "optimal"
                                    and np.isfinite(rho) and rho >= 1.)
                    status = solved["lp_status"]
                else:
                    rho, feasible, status = None, False, "missing_bilateral_patch"
                contact_root = item["T_root_contact"][:3, 3]
                offset = float(np.linalg.norm(contact_root[:2] - centroid))
                record = {"rank": rank, "proposal_id": item["proposal_id"],
                          "score": item["score"], "rho": rho, "load_feasible": feasible,
                          "gravity_status": status, "visible_centroid_offset_m": offset,
                          "patch_diagnostics": patch["diagnostics"]}
                if pivot_task:
                    record["pivot_lp"] = lp_detail
                    record["B_threshold_Nm"] = threshold
                if required_torque is not None:
                    record["bilateral"] = bool(bilateral)
                    record["predicted_torque_capacity_Nm"] = (
                        rho * required_torque if rho is not None and np.isfinite(rho) else None)
                records.append(record)
            feasible_ids = {r["proposal_id"] for r in records if r["load_feasible"]}
            choice = select_public(gates, gates[0]["score"] if gates else 0.,
                                   score_band=score_band, feasible_proposals=feasible_ids)
            B_id = choice["selected_proposal_id"]
            answers[task["id"]] = {
                "status": "evaluated" if B_id is not None else "infeasible_fallback_A",
                "model_top_proposal_id": model_top,
                "public_A_proposal_id": by_rank[a_rank]["proposal_id"] if a_rank is not None else None,
                "B_proposal_id": B_id,
                "selected_proposal_id": B_id if B_id is not None else
                                        by_rank[a_rank]["proposal_id"] if a_rank is not None else None,
                "required_multiplier": 1., "unit_force_world_N": F.tolist(),
                "required_torque_Nm": required_torque,
                "pivot": ({"axis_world": axis.tolist(), "point_world": pivot_world.tolist(),
                           "gravity_moment_Nm": g_moment, "B_threshold_Nm": threshold,
                           "LP_model": "pivot_axis_moment_only_fixed_per_jaw_normal"} if pivot_task else None),
                "selection_rule_role": ("public band+centroid choice recorded for reference only; "
                                        "prereg A/B applied offline" if required_torque is not None else None),
                "unit_torque_about_com_world_Nm": W[3:].tolist(),
                "LP_model": "conditional_static_point_contact_gamma_spin_roll_zero",
                "normal_budget_query_N": budget,
                "normal_budget_query_provenance": material_receipt["normal_budget_query_provenance"],
                "selection_rule": choice["rule"],
                "selection_visited_proposal_ids": choice["visited_proposal_ids"],
                "rows": records,
            }
    return answers

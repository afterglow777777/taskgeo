"""Preserve the public score-band/visible-centroid selection after task filtering."""
from __future__ import annotations

from copy import deepcopy
import math


def rank_capacity_without_required_force(frozen_answers):
    """Rank cached load capacities by point/direction, with no required force.

    A frozen LP solves G + rho*W_reference. Converting rho to newtons removes
    the arbitrary reference-vector scale; the force magnitude is an output.
    Native scores, gravity feasibility and public execution gates stay frozen.
    """
    answers=deepcopy(frozen_answers)
    for answer in answers.values():
        if answer["status"]=="not_evaluated":raise ValueError("Cannot rank absent load analysis")
        force=answer["unit_force_world_N"]
        scale=math.sqrt(sum(float(v)**2 for v in force))
        if not math.isfinite(scale) or scale<=0:raise ValueError("Invalid frozen reference force")
        ranked=[]
        for row in answer["rows"]:
            rho=row.pop("rho")
            row["reference_load_multiplier"]=rho
            row["previous_feasibility_label_ignored"]=row.pop("load_feasible")
            capacity=(float(rho)*scale if rho is not None and row["gravity_status"]=="optimal"
                      and math.isfinite(float(rho)) and float(rho)>=0 else None)
            row["predicted_max_extra_force_N"]=capacity
            if capacity is not None:ranked.append(row)
        ranked.sort(key=lambda r:(-r["predicted_max_extra_force_N"],-r["score"],r["rank"]))
        if not ranked:raise ValueError("No candidate has an evaluable load capacity")
        selected=ranked[0]["proposal_id"]
        answer.pop("required_multiplier",None)
        answer.update(status="ranked_capacity",B_proposal_id=selected,selected_proposal_id=selected,
            selection_rule="maximum predicted extra force along the requested load point/direction; no required force",
            required_external_force_N=None,absolute_force_threshold_applied=False,
            ranking_force_direction_world=[float(v)/scale for v in force],
            reference_force_norm_N=scale,reference_force_role="LP unit conversion only; not a task requirement",
            selection_visited_proposal_ids=[r["proposal_id"] for r in ranked],
            ranking_proposal_ids=[r["proposal_id"] for r in ranked])
    return answers


def is_capacity_ranked(answers):
    """Return true only for a nonempty answer set explicitly marked ranked."""
    return (isinstance(answers, dict) and bool(answers)
            and all(isinstance(answer, dict) and answer.get("status") == "ranked_capacity"
                    for answer in answers.values()))


def prepare_capacity_ranking(frozen_answers):
    """Keep the original LP answers and return a separate capacity-ranked copy."""
    if is_capacity_ranked(frozen_answers):
        raise ValueError("Capacity answers cannot be converted twice")
    original = deepcopy(frozen_answers)
    return original, rank_capacity_without_required_force(frozen_answers)


def prepare_capacity_replay(source_answers):
    """Reuse already-ranked answers verbatim; otherwise convert frozen LP answers once."""
    if is_capacity_ranked(source_answers):
        return deepcopy(source_answers), False
    _, ranked = prepare_capacity_ranking(source_answers)
    return ranked, True


def select_public(gates, top_score, score_band=.15, feasible_proposals=None):
    """Rows must retain the native order, including rejected execution rows.

    This reproduces Demo.observe_and_plan's break and tie logic. It is not
    simply the smallest native rank, and filtering does not rewrite scores.
    """
    best = None
    allowed = None if feasible_proposals is None else set(feasible_proposals)
    visited = []
    for row in gates:
        if best is not None and row["score"] < top_score - score_band:
            break
        visited.append(row["proposal_id"])
        if not row["reachable"] or (allowed is not None and row["proposal_id"] not in allowed):
            continue
        if best is None or (row["score"] >= top_score - score_band and row["com_offset_m"] < best["com_offset_m"]):
            best = row
    return {"selected_proposal_id": None if best is None else best["proposal_id"],
            "visited_proposal_ids": visited,
            "rule": "public score band then visible centroid offset, unchanged native row order"}


def unique_attempts(tasks, public_A, task_selection):
    """Reuse one execution if A and B are the same under the same task."""
    records = []
    for task in tasks:
        task_id = task["id"]
        selected = task_selection.get(task_id)
        if public_A is not None:
            records.append(dict(task_id=task_id, proposal_id=public_A,
                                roles=["Original", "Task-selected"] if selected == public_A else ["Original"]))
        if selected is not None and selected != public_A:
            records.append(dict(task_id=task_id, proposal_id=selected, roles=["Task-selected"]))
    return records


def schedule_from_answers(tasks,public_A,answers,*,execution_requested):
    """Fail closed on absent analysis; a fallback receives only Original role."""
    statuses={task["id"]:answers[task["id"]]["status"] for task in tasks}
    if any(value not in ("evaluated","ranked_capacity","not_evaluated","infeasible_fallback_A") for value in statuses.values()):
        raise ValueError("Unknown task-analysis status")
    if execution_requested and "not_evaluated" in statuses.values():
        raise ValueError("Task analysis is incomplete; baseline execution is not a load comparison")
    B={key:answers[key].get("B_proposal_id") if status in ("evaluated","ranked_capacity") else None for key,status in statuses.items()}
    return unique_attempts(tasks,public_A,B)

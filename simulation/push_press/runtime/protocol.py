"""D5 constants and frozen press protocol; no outcome-selected values."""
import numpy as np
from parsers.frozen import OLD_STAGE, load_path, physical_contacts

PUSH_PROTOCOL = dict(target_displacement_m=.030, forward_tolerance_m=.005,
    lateral_tolerance_m=.005, maximum_push_stroke_m=.060,
    ideal_tracking=True, allow_rotation=True, allow_partial_contact=True,
    approach_m=.05, approach_speed_m_s=.02, trigger_travel_m=.06,
    push_speed_m_s=.015, backoff_m=.005, hold_s=.5,
    trigger_rule="half_sliding_friction", trigger_fraction=.5, support_mu=.4,
    physical_mu=.4, jaw_span=.002)


def press_protocol_for(mass):
    ref = load_path("_paradigm_frozen_press_protocol", OLD_STAGE / "press_evaluation_sdk001/protocol.py")
    return ref.press_protocol_for(mass)


def validate_push_job(job):
    if job.get("task") != "push" or job.get("push_protocol") != PUSH_PROTOCOL:
        raise ValueError("push must use the prewritten D5 protocol")
    for key in ("physical_mu", "jaw_span", "approach_m", "approach_speed_m_s", "trigger_travel_m",
                "push_speed_m_s", "backoff_m", "hold_s", "trigger_fraction", "support_mu"):
        if not np.isclose(job[key], PUSH_PROTOCOL[key], rtol=0, atol=1e-12):
            raise ValueError("push execution constant changed: " + key)
    if job.get("trigger_rule") != "half_sliding_friction":
        raise ValueError("D5 mass-scaled contact trigger required")


GOAL_LATERAL_M = .010   # 1/3 of the 30 mm target distance (FetchPush-style goal radius ratio)
UPRIGHT_TILT_DEG = 30.


def assess_push(rows, initial_pose, direction, com_local, early_stop, trigger_N):
    """Task success from the final state (2026-10-15, user): the object ends 25-35 mm
    along the given direction, within 10 mm laterally, upright, without a violation
    and supported. Rotation is free. The frozen strict v2 result is kept as
    strict_success for reporting."""
    reference = physical_contacts()
    result = reference.assess_push(rows, initial_pose, direction, com_local, early_stop, trigger_N)
    strict = dict(result["checks"]); strict.pop("rotation", None)
    result["strict_checks"] = strict
    result["strict_success"] = bool(early_stop is None and result["hold_ticks"] and all(strict.values()))
    if rows:
        d = np.asarray(direction, float)
        p0 = reference.com(initial_pose, com_local)
        disp = reference.com(rows[-1]["object_pose"], com_local) - p0
        forward = float(disp @ d)
        lateral = float(np.linalg.norm(disp[:2] - forward * d[:2]))
        R0 = np.asarray(initial_pose)[:3, :3]; R1 = np.asarray(rows[-1]["object_pose"])[:3, :3]
        tilt = float(np.degrees(np.arccos(np.clip(R0[:, 2] @ R1[:, 2], -1., 1.))))
        result.update(final_forward_m=forward, final_lateral_m=lateral, final_tilt_deg=tilt)
        result["checks"] = dict(no_violation=result["first_violation"] is None,
                                supported=strict.get("supported", True),
                                forward_final=.025 <= forward <= .035,
                                lateral_final=lateral <= GOAL_LATERAL_M,
                                upright_final=tilt <= UPRIGHT_TILT_DEG)
    result["success"] = bool(early_stop is None and result["hold_ticks"] and result.get("checks") and all(result["checks"].values()))
    # Do not classify a free yaw, or a small allowed tilt, as a failure.
    if result["success"]:
        mode = None
    elif early_stop:
        violation = result["first_violation"]
        mode = early_stop + ":" + violation["kind"] if early_stop in ("violation", "dock_contact") and violation else early_stop
    elif result["first_violation"]:
        mode = "violation:" + result["first_violation"]["kind"]
    elif not result["checks"].get("upright_final", True):
        mode = "toppled"
    elif not result["checks"].get("lateral_final", True):
        mode = "lateral"
    elif not result["checks"].get("forward_final", True):
        mode = "under_pushed" if result.get("final_forward_m", 0) < .025 else "over_pushed"
    elif not result["checks"].get("supported", True):
        mode = "lost_support"
    else:
        mode = "unknown"
    result.update(failure_mode=mode, success_protocol="paradigm_push_goal_final_state_v2",
                  rotation_is_success_gate=False, ideal_simulation_COM_tracking=True)
    return result


def push_stop_reason(initial_com, actual_com, direction, hand_stroke_m):
    """Same ideal tracking stop for truth/TG/direct; no yaw or COM-line check."""
    progress = float((np.asarray(actual_com)-np.asarray(initial_com)) @ np.asarray(direction))
    if progress >= PUSH_PROTOCOL["target_displacement_m"]:
        return "target_reached"
    if hand_stroke_m >= PUSH_PROTOCOL["maximum_push_stroke_m"] - 1e-12:
        return "stroke_limit"
    return None

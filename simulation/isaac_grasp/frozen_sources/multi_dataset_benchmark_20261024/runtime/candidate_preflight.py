"""Dry-run the frozen Demo's complete motion branches before choosing a grasp.

The live execution guard still checks every physics step. This preflight only
filters candidates using the five prepared meshes and current object poses;
it never moves the robot or substitutes a visible point cloud for geometry.
"""

import numpy as np


def _q(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=np.float64).reshape(-1)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError("candidate path joint vector must be finite 6D")
    return result


def preflight_candidate(demo, names, grasp, installation, max_open):
    """Return a conservative path decision for both success and failure branches."""
    if not names or grasp is None or len(grasp) != 4:
        raise ValueError("candidate preflight needs the native grasp tuple and five names")
    T, row, gp, _cluster = grasp
    center = np.asarray(T, dtype=np.float64)[:3, 3]
    poses = demo.rand.poses(names)
    if set(poses) != set(names):
        raise ValueError("full-scene live pose coverage incomplete")
    target = min(poses, key=lambda name: np.linalg.norm(np.asarray(poses[name][0]) - center))
    gap = min(float(max_open), float(row["width"]) + .015)
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("candidate opening invalid")
    gate = installation.guard
    q_start = _q(demo.ctl.q_now())
    q_pre = _q(gp.q_pre_high)
    descend = [_q(q) for q in gp.descend]
    lift = [_q(q) for q in gp.lift]
    q_grasp = descend[-1] if descend else q_pre
    q_lift = lift[-1] if lift else q_grasp
    q_park = _q(demo.q_park)
    contact_waypoint_count = min(10, len(descend))
    stages = []

    def check(stage, decision):
        stages.append(stage)
        if not isinstance(decision, dict) or type(decision.get("allowed")) is not bool:
            raise ValueError("execution guard returned malformed path decision")
        if not decision["allowed"]:
            return dict(allowed=False, stage=stage, target=target,
                        contact_waypoint_count=contact_waypoint_count, guard=decision)
        return None

    def follow(stage, start, path, phase, opening):
        if not path:
            return None
        return check(stage, gate.check_follow(start, path, phase=phase,
                                              gap_open_m=opening, target=target))

    veto = check("open", gate.check_closure(q_start, installation._gap_now(), gap,
                                             phase="transfer", target=target))
    if veto:
        return veto
    veto = check("transfer", gate.check_move(q_start, q_pre, phase="transfer",
                                               gap_open_m=gap, target=target))
    if veto:
        return veto
    near = max(0, len(descend) - 10)
    first = descend[:near]
    second = descend[near:]
    veto = follow("approach_high", q_pre, first, "approach", gap)
    if veto:
        return veto
    q_mid = first[-1] if first else q_pre
    # The native Demo executes these final ten waypoints as its slow insertion.
    # Only target/finger contact is exempt; all other geometry remains checked.
    veto = follow("contact", q_mid, second, "contact", gap)
    if veto:
        return veto
    veto = check("close", gate.check_closure(q_grasp, gap, 0.0,
                                               phase="close", target=target))
    if veto:
        return veto
    veto = follow("lift", q_grasp, lift, "lift", 0.0)
    if veto:
        return veto
    # A successful lift carries the target to park. A failed lift releases it,
    # retraces the approach, and returns the empty hand to park.
    veto = check("carry", gate.check_move(q_lift, q_park, phase="carry",
                                            gap_open_m=0.0, target=target,
                                            attachment_anchor_q=q_grasp))
    if veto:
        return veto
    veto = check("release_after_success", gate.check_closure(q_park, 0.0, max_open,
                                                                phase="release", target=target))
    if veto:
        return veto
    veto = check("release_after_failure", gate.check_closure(q_lift, 0.0, max_open,
                                                                phase="release", target=target))
    if veto:
        return veto
    retreat = list(reversed(lift)) + list(reversed(descend))
    veto = follow("retreat_after_failure", q_lift, retreat, "retreat", max_open)
    if veto:
        return veto
    q_return = retreat[-1] if retreat else q_lift
    veto = check("return_after_failure", gate.check_move(q_return, q_park,
                         phase="return", gap_open_m=max_open, target=target))
    if veto:
        return veto
    return dict(allowed=True, target=target, contact_waypoint_count=contact_waypoint_count,
                stages=stages)

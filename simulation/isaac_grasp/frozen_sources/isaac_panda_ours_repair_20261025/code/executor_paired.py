"""v2 executor: E1 (position-controlled straight-line execution, abort rules) and E2
(ground-truth target identification, success = the actually held object leaves the workspace).

Motion is identical to v1 realchain_executor (kinematic palm, 5 mm straight segments,
40-step finger close ramp + 15 hold steps, lift, carry, release).  What changed:

E1 abort rules (protocol v2.1), evaluated every 10 ms physics step:
  (a) |sum of contact forces on hand + both fingers from all objects| > 20 N, approach
      phases only (hover, hover_to_pre, pre_to_contact).  This is the net external
      force a wrist F/T or libfranka's external-wrench estimate would see.  PhysX
      reports normal contact forces.  See step_verdict for why close/lift/carry are
      judged by outcome only (v2.0 applied (a) in all phases).
  (b) contact (actual PhysX contact) with any non-target object during approach or closing.
  (c) hand/finger collision mesh closer than 2 mm to the table, every phase.
  Contact with the target never aborts.

E2: target = object with most collision-mesh samples between the pads at the commanded
pose (target_v2).  After lifting, every object is tested with the unchanged v1 held test
(rise > 5 cm, bilateral finger contact in >= 80 of the last 100 steps, < 10 cm from TCP);
held objects are carried; an attempt succeeds if at least one held object ends outside
the workspace with bilateral contact maintained during carry.  Cleared objects are the
actually held ones.
"""
from __future__ import annotations

from collections import deque
from hashlib import sha256
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from contact_audit import AUDIT_POLICY, _contact_buffers, classify_contact
from common_v2 import (FORCE_LIMIT_N, HELD_BILATERAL_STEPS, HELD_RISE_M, HELD_TCP_DISTANCE_M,
                       MIN_TABLE_CLEARANCE_M, TABLE_Z_M, WORKSPACE_ABS_Y, WORKSPACE_X, json_default)
import target_v2

PHYSICS_DT_S = 0.01
APPROACH_PHASES = ("hover", "hover_to_pre", "pre_to_contact")
CLOSE_PHASES = ("close",)
METRIC = "v2_held_object_carried_out_of_workspace"


class ContactStopReached(Exception):
    """Successful termination of approach, never a successful grasp label."""


def contact_stop_action(phase, contacts, clearance, target):
    if not contacts:
        return None
    touched = sorted({c["object"] for c in contacts})
    if phase in ("hover", "hover_to_pre"):
        raise PhysicalExecutionFailure("unexpected_early_contact", dict(phase=phase, objects=touched))
    if phase != "pre_to_contact":
        return None
    if len(touched) != 1:
        raise PhysicalExecutionFailure("multiple_objects_first_contact", dict(objects=touched))
    if target is None or touched[0] != target:
        raise PhysicalExecutionFailure("nontarget_contact", dict(objects=touched, target=target, phase=phase))
    verdict = step_verdict(phase, contacts, clearance, target)
    if verdict is not None:
        raise PhysicalExecutionFailure(verdict[0], verdict[1])
    return "stop"


class PhysicalExecutionFailure(RuntimeError):
    def __init__(self, kind, detail):
        super().__init__(f"{kind}:{detail}")
        self.kind, self.detail = kind, detail


def net_contact_force(contacts) -> float:
    if not contacts:
        return 0.0
    return float(np.linalg.norm(np.sum([np.asarray(c["force_world_N"], float) for c in contacts], axis=0)))


def step_verdict(phase, contacts, clearance_m, target):
    """E1 decision for one physics step (protocol v2.1). Returns None or (kind, detail).

    ``contacts``: rows with keys body, object, force_world_N (actual contacts only).

    (a) The 20 N net-force abort applies only while approaching (hover, hover_to_pre,
        pre_to_contact).  The libfranka default collision threshold models unexpected
        collisions while the arm moves; the real oneclick executor descends without
        stopping, then closes and lifts, and the outcome decides.  Squeeze and wedge
        reactions during close/lift/carry are intended interaction, and a kinematic
        (infinitely stiff) hand builds sustained wedge forces there that a compliant
        real robot would relieve.  close/lift/carry are therefore judged by outcome only;
        peak net force per phase is still logged as a diagnostic.
    (b) Non-target contact during approach and closing fails.
    (c) Hand/finger table clearance < 2 mm fails in every phase.
    """
    if phase in APPROACH_PHASES:
        force = net_contact_force(contacts)
        if force > FORCE_LIMIT_N:
            return "force_limit", dict(net_force_n=force, phase=phase)
    if phase in APPROACH_PHASES or phase in CLOSE_PHASES:
        bad = sorted({(c["body"], c["object"]) for c in contacts if c["object"] != target})
        if bad:
            return "nontarget_contact", dict(pairs=bad, target=target, phase=phase)
    if clearance_m < MIN_TABLE_CLEARANCE_M - 1e-5:
        return "table_clearance", dict(clearance_m=float(clearance_m), phase=phase)
    return None


def inside_workspace(pose) -> bool:
    x, y = float(pose[0, 3]), float(pose[1, 3])
    return WORKSPACE_X[0] < x < WORKSPACE_X[1] and abs(y) < WORKSPACE_ABS_Y


def held_objects(names, before, after, tcp, bilateral):
    return [n for n in names if (after[n][2, 3] - before[n][2, 3] > HELD_RISE_M and
                                 bilateral[n] >= HELD_BILATERAL_STEPS and
                                 np.linalg.norm(after[n][:3, 3] - tcp[:3, 3]) < HELD_TCP_DISTANCE_M)]


def _write(path, value):
    Path(path).write_text(json.dumps(value, default=json_default, indent=2) + "\n", encoding="utf-8")


class ExecutorV2:
    def __init__(self, world, out, record_video=False, *, contact_stop=False,
                 observed_points=None, observed_target_mask=None):
        self.contact_stop = bool(contact_stop)
        self.observed_points = observed_points
        self.observed_target_mask = observed_target_mask
        if self.contact_stop and (observed_points is None or observed_target_mask is None):
            raise ValueError("contact-stop execution requires the frozen observed cloud and mask")
        self.world = world
        self.out = Path(out)
        self.record_video = bool(record_video)
        self.samples = {}
        for item in world.bank["objects"]:
            self.samples[item["runtime_name"]] = target_v2.object_samples(item["resolved_asset_dir"])

    def execute(self, T_world_contact, width_m, plan, attempt_index) -> dict:
        world = self.world
        names = tuple(world.names)
        if not plan.get("allowed", False):
            raise ValueError("execution requires an allowed common-gate motion plan")
        T = np.asarray(T_world_contact, dtype=np.float64)
        requested_contact = T.copy()
        if T.shape != (4, 4) or not np.allclose(T, np.asarray(plan["original_contact_tcp"]), atol=1e-9, rtol=0):
            raise ValueError("execution contact pose differs from the checked plan")
        if not np.isfinite(width_m) or not 0 < width_m <= world.geometry.max_effective_opening_m:
            raise ValueError("candidate width is outside Panda limits")
        opening = float(plan["open_gap_m"])
        poses = {k: np.asarray(v, dtype=np.float64) for k, v in plan["poses"].items()}
        for key in ("hover", "pre", "contact", "lift", "carry_raise", "carry", "release"):
            if key not in poses or poses[key].shape != (4, 4) or not np.isfinite(poses[key]).all():
                raise ValueError("motion plan lacks a finite pose: " + key)
        if not np.allclose(poses["contact"], T, atol=1e-9, rtol=0):
            raise ValueError("motion plan changed the contact pose")

        attempt_dir = self.out / f"attempt_{attempt_index:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(__file__, attempt_dir / "executor_v2.py")
        before = world.poses()
        command_target_info = target_v2.identify(T, opening, self.samples, before, world.geometry)
        target_pose = T
        if self.contact_stop and plan.get("predicted_first_contact") is not None:
            target_pose = np.asarray(plan["predicted_first_contact"]["pose"], float)
        target_info = target_v2.identify(target_pose, opening, self.samples, before, world.geometry)
        target = target_info["target"]
        _write(attempt_dir / "source_identity.json", dict(
            executor_v2_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), audit_policy=AUDIT_POLICY,
            table_z_m=TABLE_Z_M, force_limit_n=FORCE_LIMIT_N, min_table_clearance_m=MIN_TABLE_CLEARANCE_M))
        _write(attempt_dir / "input.json", dict(attempt_index=attempt_index, target=target_info,
                                               world_from_contact=T, width_m=width_m, plan=plan,
                                               initial_poses=before))
        recent = deque(maxlen=100)
        frames = []
        state = dict(physics_step=0, control_step=0, phase="hover", max_force=0.0,
                     max_force_phase=None, min_clearance=np.inf)
        phase_force = {}

        def frame():
            state["control_step"] += 1
            if not self.record_video or state["control_step"] % 2:
                return
            from PIL import Image, ImageDraw
            camera = world.video_cam
            camera._is_outdated[:] = True
            camera.update(dt=0., force_recompute=True)
            image = Image.fromarray(camera.data.output["rgb"][0, ..., :3].cpu().numpy().copy())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 30), fill="white")
            draw.text((8, 8), f"v2 attempt {attempt_index} | {state['phase']} | target {target}", fill="black")
            frames.append(np.asarray(image))

        with gzip.open(attempt_dir / "physics_trace.jsonl.gz", "wt", encoding="utf-8") as trace, \
                gzip.open(attempt_dir / "contacts.jsonl.gz", "wt", encoding="utf-8") as contact_log:
            def audit():
                nonlocal target
                state["physics_step"] += 1
                phase = state["phase"]
                contacts = []
                for body, sensor in world.contact_views.items():
                    buffers = _contact_buffers(sensor)
                    for index, name in enumerate(names):
                        row = classify_contact(body, name, phase, target, buffers, index)
                        if row is not None and row["classification"] == "contact":
                            contacts.append(row)
                force = net_contact_force(contacts)
                if force > state["max_force"]:
                    state["max_force"], state["max_force_phase"] = force, phase
                phase_force[phase] = max(phase_force.get(phase, 0.0), force)
                gap = max(0., min(world.geometry.max_effective_opening_m, world.measured_gap()))
                clearance = world.geometry.lowest_collision_point_world(world.measured_tcp_pose(), gap) - TABLE_Z_M
                state["min_clearance"] = min(state["min_clearance"], clearance)
                trace.write(json.dumps(dict(step=state["physics_step"], phase=phase,
                    hand_links=world.external_hand_poses(), objects=world.poses(), gap_m=world.measured_gap(),
                    net_contact_force_n=force, clearance_m=clearance,
                    contacts=[{k: c[k] for k in ("body", "object", "force_world_N", "pair_contact_count")}
                              for c in contacts]), default=json_default) + "\n")
                if contacts:
                    contact_log.write(json.dumps(dict(step=state["physics_step"], phase=phase, contacts=contacts),
                                                 default=json_default) + "\n")
                recent.append(contacts)
                if contacts and "first_observed_contact" not in state:
                    state["first_observed_contact"] = dict(step=state["physics_step"], phase=phase,
                        tcp=world.measured_tcp_pose(), contacts=contacts, net_force_n=force, clearance_m=clearance)
                action = contact_stop_action(phase, contacts, clearance, target) if self.contact_stop else None
                if action == "stop":
                    state["first_contact"] = dict(step=state["physics_step"], target=target,
                        tcp=world.measured_tcp_pose(), bodies=sorted({c["body"] for c in contacts}),
                        net_force_n=force, clearance_m=clearance)
                    raise ContactStopReached()
                verdict = step_verdict(phase, contacts, clearance, target)
                if verdict is not None:
                    raise PhysicalExecutionFailure(verdict[0], dict(verdict[1], step=state["physics_step"]))

            def step(n, tcp):
                world.step(n, world.geometry.pgi_grasp_to_hand_pose(tcp), on_control_step=frame, on_physics_step=audit)

            def segment(goal, label):
                state["phase"] = label
                start = world.measured_tcp_pose()
                count = max(1, int(np.ceil(np.linalg.norm(goal[:3, 3] - start[:3, 3]) / .005)))
                for k in range(1, count + 1):
                    pose = goal.copy()
                    pose[:3, 3] = start[:3, 3] + k / count * (goal[:3, 3] - start[:3, 3])
                    step(1, pose)

            def bilateral(object_names):
                return {n: sum({"left", "right"}.issubset({c["body"] for c in cs if c["object"] == n})
                               for cs in recent) for n in object_names}

            base = dict(attempt_index=attempt_index, physics_executed=True, target=target,
                        target_counts=target_info["counts"], initial_poses=before,
                        artifact_dir=str(attempt_dir), audit_policy=AUDIT_POLICY,
                        candidate_pose_changed=False, metric_definition=METRIC)
            try:
                world.reset_hand_pose(poses["hover"], opening)
                step(8, poses["hover"])
                _write(attempt_dir / "hover_readback.json", dict(command=poses["hover"],
                       actual=world.measured_tcp_pose(), objects=world.poses()))
                segment(poses["pre"], "hover_to_pre")
                try:
                    segment(poses["contact"], "pre_to_contact")
                except ContactStopReached:
                    pass
                if self.contact_stop:
                    from contact_stop_motion import check_after_stop
                    T = world.measured_tcp_pose().copy()
                    # Cancel the unexecuted target suffix before any further simulation step.
                    world.target_hand(world.geometry.pgi_grasp_to_hand_pose(T))
                    post = check_after_stop(T, width_m, self.observed_points,
                        self.observed_target_mask, world.geometry, TABLE_Z_M)
                    _write(attempt_dir / "actual_stop_gate.json", post)
                    if not post["allowed"]:
                        raise PhysicalExecutionFailure("post_stop_" + post["reason"], post)
                    poses.update(post["poses"])
                    actual_stop_target_info = target_v2.identify(T, opening, self.samples, world.poses(), world.geometry)
                    _write(attempt_dir / "stop_readback.json", dict(requested=requested_contact,
                        actual=T, first_contact=state.get("first_contact"), target=target,
                        commanded_pose_target=command_target_info, predicted_stop_target=target_info,
                        actual_stop_target=actual_stop_target_info,
                        endpoint_distance_m=float(np.linalg.norm(T[:3,3]-requested_contact[:3,3]))))
                _write(attempt_dir / "contact_readback.json", dict(command=T, actual=world.measured_tcp_pose(),
                       objects=world.poses(), gap=world.measured_gap()))
                state["closure_started"] = True
                state["phase"] = "close"
                q = world.geometry.opening_to_joint(min(world.measured_gap(), world.geometry.max_effective_opening_m))
                floor = float(np.nextafter(np.float32(world.geometry.opening_to_joint(0)), np.float32(np.inf)))
                for _ in range(40):
                    q = max(floor, q - .03 * .05)
                    world.set_finger_target(q)
                    step(1, T)
                step(15, T)
                close_bilateral = bilateral(names)
                _write(attempt_dir / "close_readback.json", dict(actual=world.measured_tcp_pose(),
                       objects=world.poses(), gap=world.measured_gap(), bilateral_close_steps=close_bilateral))
                segment(poses["lift"], "lift")
                step(20, poses["lift"])
                after_lift = world.poses()
                tcp = world.measured_tcp_pose()
                lift_bilateral = bilateral(names)
                held = held_objects(names, before, after_lift, tcp, lift_bilateral)
                result = dict(base, lift_success=bool(held), held_objects=held,
                              bilateral_close_steps=close_bilateral, bilateral_lift_steps=lift_bilateral,
                              object_rise_m={n: float(after_lift[n][2, 3] - before[n][2, 3]) for n in names},
                              after_lift_poses=after_lift, after_lift_tcp=tcp, gap_after=world.measured_gap())
                carry_bilateral = {}
                if held:
                    segment(poses["carry_raise"], "carry")
                    segment(poses["carry"], "carry")
                    step(20, poses["carry"])
                    carry_bilateral = bilateral(held)
                    state["phase"] = "release"
                    world.set_gap(world.geometry.max_effective_opening_m)
                    step(38, poses["release"])
                state["phase"] = "finished"
                final = world.poses()
                cleared = [h for h in held if carry_bilateral.get(h, 0) >= HELD_BILATERAL_STEPS
                           and not inside_workspace(final[h])]
                result.update(carry_bilateral_steps=carry_bilateral, after_release_poses=final,
                              cleared_objects=cleared, success=bool(cleared), grasp_success=bool(held),
                              target_was_held=target in held if target else False)
                if cleared:
                    result["failure_reason"] = None
                elif not held:
                    slipped = any(v >= HELD_BILATERAL_STEPS for v in close_bilateral.values())
                    result["failure_reason"] = "lift_failed"
                    result["failure_subtype"] = "slip_after_bilateral_close" if slipped else "no_bilateral_grasp"
                elif any(carry_bilateral.get(h, 0) < HELD_BILATERAL_STEPS for h in held):
                    result["failure_reason"] = "carry_lost"
                else:
                    result["failure_reason"] = "release_inside_workspace"
                result["failure_category"] = result["failure_reason"]
            except PhysicalExecutionFailure as exc:
                state["abort_tcp"] = world.measured_tcp_pose().copy()
                stopped = world.poses()
                result = dict(base, success=False, grasp_success=False, lift_success=False, held_objects=[],
                              cleared_objects=[], failure_reason=exc.kind, failure_category=exc.kind,
                              failure_detail=exc.detail, failed_phase=state["phase"],
                              stopped_physics_step=state["physics_step"], stopped_poses=stopped)
            except Exception as exc:
                _write(attempt_dir / "FAILED.json", dict(phase=state["phase"], physics_step=state["physics_step"],
                       error_type=type(exc).__name__, error=str(exc)))
                raise
            finally:
                trace.flush()
                contact_log.flush()
                if self.record_video and frames:
                    import imageio
                    imageio.mimsave(attempt_dir / "attempt.mp4", frames, fps=10, codec="libx264", quality=8)
        world.park_hand()
        world.step(20)
        result.update(execution_arm="after" if self.contact_stop else "before",
                      requested_contact_tcp=requested_contact,
                      actual_close_tcp=T if state.get("closure_started") else None,
                      closure_started=bool(state.get("closure_started")), abort_tcp=state.get("abort_tcp"),
                      first_observed_contact=state.get("first_observed_contact"),
                      accepted_contact_stop=state.get("first_contact"),
                      commanded_pose_target=command_target_info, execution_target=target_info,
                      first_contact=state.get("first_contact"),
                      after_park_settle_poses=world.poses(), park_settle_control_steps=20,
                      max_net_contact_force_n=state["max_force"], max_force_phase=state["max_force_phase"],
                      max_net_force_by_phase_n=phase_force,
                      min_table_clearance_m=float(state["min_clearance"]),
                      protocol_rule=("contact stop; measured-stop closure; unchanged v2.1 force/table/hold thresholds"
                                     if self.contact_stop else "v2.1: original endpoint execution"),
                      finger_max_force_n=getattr(world, "finger_force_receipt", None))
        _write(attempt_dir / "result.json", result)
        return result

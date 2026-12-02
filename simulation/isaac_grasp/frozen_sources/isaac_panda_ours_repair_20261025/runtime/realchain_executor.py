"""One audited physical Panda grasp on a live five-object Isaac scene.

The caller supplies a contact-centred pose and an allowed realchain motion
plan. Objects are never reset or attached. Only an initial safe hover pose
and the off-workspace parked hand use a pose reset.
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


TABLE_Z_M = -0.015499949455
MIN_TABLE_CLEARANCE_M = 0.002
PHYSICS_DT_S = 0.01


class PhysicalExecutionFailure(RuntimeError):
    """Observed collision or clearance failure counted as a grasp failure."""


def _serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write(path, value):
    Path(path).write_text(json.dumps(value, default=_serial, indent=2) + "\n",
                          encoding="utf-8")


class RealchainExecutor:
    """Execute one immutable candidate and retain full 100 Hz physical evidence.

    ``out`` is a scene output folder; an invocation writes ``attempt_XX``.
    Forbidden live contact or table penetration stops motion immediately and
    counts as a physical failure. Only hand state is parked between attempts.
    """

    def __init__(self, world, out, record_video=False):
        self.world = world
        self.out = Path(out)
        self.record_video = bool(record_video)

    def execute(self, T_world_contact, width_m, plan, attempt_index,
                planned_target) -> dict:
        world = self.world
        names = tuple(world.names)
        if planned_target not in names:
            raise ValueError("planned target is not in the live object bank")
        if type(attempt_index) is not int or attempt_index < 0:
            raise ValueError("attempt_index must be a nonnegative integer")
        if not plan.get("allowed", False):
            raise ValueError("execution requires an allowed observed-cloud motion plan")
        T = np.asarray(T_world_contact, dtype=np.float64)
        if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(
                T, np.asarray(plan["original_contact_tcp"]), atol=1e-9, rtol=0):
            raise ValueError("execution contact pose differs from the checked plan")
        if not np.isfinite(width_m) or not 0 < width_m <= world.geometry.max_effective_opening_m:
            raise ValueError("candidate width is outside Panda limits")
        opening = float(plan["open_gap_m"])
        if not width_m <= opening <= world.geometry.max_effective_opening_m:
            raise ValueError("plan opening is inconsistent with candidate width")
        poses = {key: np.asarray(value, dtype=np.float64) for key, value in plan["poses"].items()}
        for key in ("hover", "pre", "contact", "lift", "carry_raise", "carry", "release"):
            if key not in poses or poses[key].shape != (4, 4) or not np.isfinite(poses[key]).all():
                raise ValueError("motion plan lacks a finite pose: " + key)
        if not np.allclose(poses["contact"], T, atol=1e-9, rtol=0):
            raise ValueError("motion plan changed the contact pose")
        if world.geometry.lowest_collision_point_world(T, opening) - TABLE_Z_M < MIN_TABLE_CLEARANCE_M - 1e-5:
            raise ValueError("candidate violates physical table clearance")

        attempt_dir = self.out / f"attempt_{attempt_index:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(__file__, attempt_dir / "realchain_executor.py")
        _write(attempt_dir / "source_identity.json", {
            "realchain_executor_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "audit_policy": AUDIT_POLICY,
            "table_z_m": TABLE_Z_M,
        })
        before = world.poses()
        _write(attempt_dir / "input.json", dict(attempt_index=attempt_index,
            planned_target=planned_target, world_from_contact=T, width_m=width_m,
            plan=plan, initial_poses=before))
        recent = deque(maxlen=100)
        frames = []
        physics_step = 0
        control_step = 0
        phase = "hover"

        def frame():
            nonlocal control_step
            control_step += 1
            if not self.record_video or control_step % 2:
                return
            from PIL import Image, ImageDraw
            camera = world.video_cam
            camera._is_outdated[:] = True
            camera.update(dt=0., force_recompute=True)
            image = Image.fromarray(camera.data.output["rgb"][0, ..., :3].cpu().numpy().copy())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 30), fill="white")
            draw.text((8, 8), f"realchain attempt {attempt_index} | {phase}", fill="black")
            frames.append(np.asarray(image))

        with gzip.open(attempt_dir / "physics_trace.jsonl.gz", "wt", encoding="utf-8") as trace, \
                gzip.open(attempt_dir / "contacts.jsonl.gz", "wt", encoding="utf-8") as contact_log:
            def audit():
                nonlocal physics_step
                physics_step += 1
                contacts = []
                for body, sensor in world.contact_views.items():
                    buffers = _contact_buffers(sensor)
                    for index, name in enumerate(names):
                        row = classify_contact(body, name, phase, planned_target, buffers, index)
                        if row is not None and row["classification"] == "contact":
                            contacts.append(row)
                record = dict(step=physics_step, time_s=physics_step * PHYSICS_DT_S,
                    phase=phase, hand_links=world.external_hand_poses(),
                    objects=world.poses(), gap_m=world.measured_gap(), contacts=contacts)
                trace.write(json.dumps(record, default=_serial) + "\n")
                if contacts:
                    contact_log.write(json.dumps(dict(step=physics_step, phase=phase,
                        contacts=contacts), default=_serial) + "\n")
                recent.append(contacts)
                gap = max(0., min(world.geometry.max_effective_opening_m, world.measured_gap()))
                clearance = world.geometry.lowest_collision_point_world(
                    world.measured_tcp_pose(), gap) - TABLE_Z_M
                if clearance < MIN_TABLE_CLEARANCE_M - 1e-5:
                    raise PhysicalExecutionFailure(
                        f"physical_table_clearance:{clearance:.6f}m:step_{physics_step}")
                if any(c["body"] == "hand" for c in contacts):
                    raise PhysicalExecutionFailure(f"physical_palm_object_contact:step_{physics_step}")
                if any(c["object"] != planned_target for c in contacts):
                    raise PhysicalExecutionFailure(f"physical_finger_nontarget_contact:step_{physics_step}")
                at_contact = np.linalg.norm(world.measured_tcp_pose()[:3, 3] - T[:3, 3]) <= .001
                if (phase in ("hover", "hover_to_pre") or
                        phase == "pre_to_contact" and not at_contact) and contacts:
                    raise PhysicalExecutionFailure(f"physical_early_contact:step_{physics_step}")

            def step(n, tcp):
                world.step(n, world.geometry.pgi_grasp_to_hand_pose(tcp),
                           on_control_step=frame, on_physics_step=audit)

            def segment(target, label):
                nonlocal phase
                phase = label
                start = world.measured_tcp_pose()
                count = max(1, int(np.ceil(np.linalg.norm(target[:3, 3] - start[:3, 3]) / .005)))
                for index in range(1, count + 1):
                    pose = target.copy()
                    pose[:3, 3] = start[:3, 3] + index / count * (target[:3, 3] - start[:3, 3])
                    step(1, pose)

            try:
                world.reset_hand_pose(poses["hover"], opening)
                step(8, poses["hover"])
                _write(attempt_dir / "hover_readback.json", dict(command=poses["hover"],
                    actual=world.measured_tcp_pose(), objects=world.poses()))
                segment(poses["pre"], "hover_to_pre")
                segment(poses["contact"], "pre_to_contact")
                _write(attempt_dir / "contact_readback.json", dict(command=T,
                    actual=world.measured_tcp_pose(), objects=world.poses(), gap=world.measured_gap()))
                phase = "close"
                q = world.geometry.opening_to_joint(min(world.measured_gap(), world.geometry.max_effective_opening_m))
                floor = float(np.nextafter(np.float32(world.geometry.opening_to_joint(0)), np.float32(np.inf)))
                for _ in range(40):
                    q = max(floor, q - .03 * .05)
                    world.set_finger_target(q)
                    step(1, T)
                step(15, T)
                _write(attempt_dir / "close_readback.json", dict(actual=world.measured_tcp_pose(),
                    objects=world.poses(), gap=world.measured_gap()))
                segment(poses["lift"], "lift")
                step(20, poses["lift"])
                after_lift = world.poses()
                tcp = world.measured_tcp_pose()
                bilateral_lift = {name: sum({"left", "right"}.issubset(
                    {c["body"] for c in cs if c["object"] == name}) for cs in recent) for name in names}
                rise = {name: float(after_lift[name][2, 3] - before[name][2, 3]) for name in names}
                held = planned_target if (rise[planned_target] > .05 and
                    bilateral_lift[planned_target] >= 80 and
                    np.linalg.norm(after_lift[planned_target][:3, 3] - tcp[:3, 3]) < .1) else None
                result = dict(attempt_index=attempt_index, physics_executed=True,
                    planned_target=planned_target, lift_success=held is not None,
                    held_objects=[held] if held is not None else [],
                    bilateral_lift_steps=bilateral_lift, object_rise_m=rise,
                    initial_poses=before, after_lift_poses=after_lift,
                    after_lift_tcp=tcp, gap_after=world.measured_gap(),
                    candidate_pose_changed=False, prepose_teleport=False,
                    artifact_dir=str(attempt_dir), audit_policy=AUDIT_POLICY)
                if held is not None:
                    segment(poses["carry_raise"], "carry")
                    segment(poses["carry"], "carry")
                    step(20, poses["carry"])
                    result["carry_bilateral_steps"] = {held: sum({"left", "right"}.issubset(
                        {c["body"] for c in cs if c["object"] == held}) for cs in recent)}
                    phase = "release"
                    world.set_gap(world.geometry.max_effective_opening_m)
                    step(38, poses["release"])
                phase = "finished"
                final = world.poses()
                result["after_release_poses"] = final
                result["grasp_success"] = held is not None
                result["cleared_objects"] = ([held] if held is not None and
                    result["carry_bilateral_steps"][held] >= 80 and
                    not (.3 < final[held][0, 3] < .7 and abs(final[held][1, 3]) < .25)
                    else [])
                result["success"] = planned_target in result["cleared_objects"]
                result["failure_reason"] = (None if result["success"] else
                    "lift_failed" if held is None else
                    "carry_bilateral_lost" if result["carry_bilateral_steps"][held] < 80 else
                    "release_inside_workspace_xy")
                result["metric_definition"] = "lift_hold_then_carry_hold_then_outside_workspace_xy_v1"
                world.park_hand()
                world.step(20)
                result["after_park_settle_poses"] = world.poses()
                result["park_settle_control_steps"] = 20
                _write(attempt_dir / "result.json", result)
                return result
            except PhysicalExecutionFailure as exc:
                stopped = world.poses()
                world.park_hand()
                world.step(20)
                result = dict(attempt_index=attempt_index, physics_executed=True,
                    planned_target=planned_target, success=False, grasp_success=False,
                    lift_success=False, held_objects=[], cleared_objects=[],
                    failure_reason=str(exc), failed_phase=phase,
                    stopped_physics_step=physics_step, initial_poses=before,
                    stopped_poses=stopped, after_park_settle_poses=world.poses(),
                    park_settle_control_steps=20, artifact_dir=str(attempt_dir),
                    audit_policy=AUDIT_POLICY, candidate_pose_changed=False,
                    prepose_teleport=False,
                    metric_definition="lift_hold_then_carry_hold_then_outside_workspace_xy_v1")
                _write(attempt_dir / "result.json", result)
                return result
            except Exception as exc:
                _write(attempt_dir / "FAILED.json", dict(phase=phase, physics_step=physics_step,
                    error_type=type(exc).__name__, error=str(exc)))
                raise
            finally:
                trace.flush()
                contact_log.flush()
                if self.record_video and frames:
                    import imageio
                    imageio.mimsave(attempt_dir / "attempt.mp4", frames, fps=10,
                                    codec="libx264", quality=8)

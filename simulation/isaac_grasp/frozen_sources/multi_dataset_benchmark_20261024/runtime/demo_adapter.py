"""Source-executed old Demo adaptation; no frozen source file is edited.

Call install() after the native Elfin/Panda runner has constructed its namespace
and before Demo(). A process can consume a bounded shard, closing each env
before installing the next five-object scene.
"""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_bridge import (ObservedGeometryInputError, choose_executable,
                              estimate_observed_table_z, summarize_candidate_gates,
                              valid_observed_points)
from candidate_preflight import preflight_candidate
from protocol import EpisodeState, apply_dex_noise, observation_digest, stream_seed
from prepared_scene_replay import (STATE_ATOL, TABLE_Z, WORKSPACE_X, WORKSPACE_Y,
                                   _arr, _like, install_prepared_pool, load_snapshot,
                                   restore_snapshot, snapshot_runtime)


class EpisodeInvalidError(RuntimeError):
    pass


class ContactAuditError(RuntimeError):
    pass


def _write_once(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _trace(label):
    if os.environ.get("BENCH_TRACE_LIFECYCLE") == "1":
        print("[BENCH_LIFECYCLE] " + label, flush=True)


def _robot_initial(demo, path, mode):
    path = Path(path)
    if mode not in ("create", "replay"):
        raise ValueError("robot state mode must be create or replay")
    _obj, names, q, dq = snapshot_runtime(demo, list(demo.rand.objects))
    if mode == "create":
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_once(path, dict(schema="paired_panda_robot_initial_v1",
                               joint_names=names, q=q.tolist(), dq=dq.tolist()))
        return dict(mode=mode, max_position_error=0.0, max_velocity_error=0.0)
    expected = json.loads(path.read_text(encoding="utf-8"))
    if expected.get("schema") != "paired_panda_robot_initial_v1" or expected.get("joint_names") != names:
        raise RuntimeError("robot initial joint identity differs from bank")
    goal_q = _arr(expected.get("q"), len(names), "bank robot q")
    goal_dq = _arr(expected.get("dq"), len(names), "bank robot dq")
    robot = demo.u.scene["robot"]
    robot.write_joint_state_to_sim(_like(goal_q[None], robot.data.joint_pos),
                                   _like(goal_dq[None], robot.data.joint_vel))
    demo.ctl.q = _like(goal_q[None, demo.ctl.arm_ids], robot.data.joint_pos)
    demo.ctl.f = _like(goal_q[None, demo.ctl.fingers], robot.data.joint_pos)
    _obj, actual_names, actual_q, actual_dq = snapshot_runtime(demo, list(demo.rand.objects))
    q_err = float(np.max(np.abs(actual_q - goal_q)))
    dq_err = float(np.max(np.abs(actual_dq - goal_dq)))
    if actual_names != names or q_err > STATE_ATOL["joint_position"] or dq_err > STATE_ATOL["joint_velocity"]:
        raise RuntimeError("robot bank state readback exceeded tolerance")
    return dict(mode=mode, max_position_error=q_err, max_velocity_error=dq_err)


def _active_names(demo, names):
    # The initial bank is constrained to the 30-cm cube, but clearing follows
    # the original Demo's larger reachable-table predicate. A push across the
    # bank edge must not silently count as a cleared object.
    return list(demo.reachable_objects(names))


def install(namespace, *, snapshot_path, output_dir, robot_initial_path,
            robot_initial_mode, method, base_seed, planner_factory=None,
            contact_audit_factory=None, max_attempts=20, first_observation_path=None,
            first_observation_mode="create"):
    """Install paired scene/observation/stop/execution hooks before Demo().

    contact_audit_factory(demo) must return a live PhysX callback:
    poll(demo, phase, target, names) -> {available: bool,
    forbidden_contacts: list, raw_contact_count: int}. Missing contact evidence
    fails closed before an episode can be labelled valid.
    """
    if contact_audit_factory is None or not callable(contact_audit_factory):
        raise ValueError("live PhysX contact_audit factory is required")
    if method not in ("ours", "vgn", "graspnet", "graspgen", "equigiga",
                      "contact_graspnet", "economicgrasp", "icgnet"):
        raise ValueError("unknown benchmark method")
    if method != "ours" and not callable(planner_factory):
        raise ValueError("baseline planner factory required")
    if first_observation_mode not in ("create", "replay"):
        raise ValueError("first observation mode must be create or replay")
    bank = load_snapshot(snapshot_path)
    asset_dirs = install_prepared_pool(namespace, bank)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if method != "ours":
        namespace["TaskGeoModel"] = lambda _model_dir, _device: None
    args = namespace["args"]
    args.scenes, args.objects, args.max_attempts = 1, 5, int(max_attempts)
    args.clutter = bank["layout"] == "pile"
    args.depth_noise_mm = 0.0  # original 0.8-mm*z^2 path must never run
    args.output_dir = str(out)
    namespace["CLUSTER_REGION"] = (WORKSPACE_X, WORKSPACE_Y)
    from camera60 import install as install_camera60
    camera_receipt = install_camera60(namespace, pitch_deg=60.0)
    from install_execution_guard import install_execution_guard, ExecutionCollisionVeto

    demo_class = namespace["Demo"]
    old_init = demo_class.__init__
    old_observe_and_plan = demo_class.observe_and_plan
    old_capture = namespace["capture"]
    old_estimate_table_z = namespace["estimate_table_z"]
    context = dict(demo=None, attempt=None, observation_index=0, guard=None,
                   contact_audit_calls=0, raw_contact_count=0)
    scene_id = f"{bank['dataset']}/{bank['layout']}/{int(bank['scene_index']):03d}"
    first_path = Path(first_observation_path) if first_observation_path else None

    def estimate_table_z(points):
        height, receipt = estimate_observed_table_z(points, old_estimate_table_z)
        context["table_estimate"] = receipt
        return height

    namespace["estimate_table_z"] = estimate_table_z

    def init(self):
        _trace(scene_id + " Demo.__init__ begin")
        old_init(self)
        _trace(scene_id + " Demo.__init__ old source returned")
        context["demo"] = self
        if method != "ours":
            self.planner_client = planner_factory(self)
        contact_audit = contact_audit_factory(self)
        if not callable(contact_audit):
            raise ContactAuditError("contact audit factory did not return a callback")
        self._paired_robot_readback = _robot_initial(self, robot_initial_path, robot_initial_mode)
        guard = install_execution_guard(
            self, namespace["arm_gate"], namespace["geometry"], asset_dirs,
            out / "execution_guard.jsonl", table_z=TABLE_Z)
        context["guard"] = guard
        self._benchmark_guard = guard
        guarded_step = self.ctl.step

        def audited_step(n=1):
            for _ in range(n):
                guarded_step(1)
                try:
                    audit = contact_audit(self, guard.phase, guard.target,
                                          [item["runtime_name"] for item in bank["objects"]])
                    if not isinstance(audit, dict) or audit.get("available") is not True or \
                            not isinstance(audit.get("forbidden_contacts"), list):
                        raise ContactAuditError("PhysX contact report absent or malformed")
                    context["contact_audit_calls"] += 1
                    context["raw_contact_count"] += int(audit.get("raw_contact_count", 0))
                    if audit.get("contacts") or audit.get("proximity_contacts"):
                        with (out / "live_contacts.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(dict(scene_id=scene_id, attempt=context["attempt"],
                                                         phase=guard.phase, target=guard.target,
                                                         contacts=audit.get("contacts", []),
                                                         proximity_contacts=audit.get("proximity_contacts", []),
                                                         audit_policy=audit.get("audit_policy",
                                                                                "finite_contact_position_legacy")),
                                                    allow_nan=False) + "\n")
                    if audit["forbidden_contacts"]:
                        raise ContactAuditError("forbidden PhysX contact: " +
                                                json.dumps(audit["forbidden_contacts"][:5]))
                except Exception as exc:
                    with (out / "contact_audit_errors.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(dict(scene_id=scene_id, phase=guard.phase,
                                                     target=guard.target, error_type=type(exc).__name__,
                                                     error=str(exc))) + "\n")
                    raise ContactAuditError(str(exc)) from exc
        self.ctl.step = audited_step

    def new_scene(self, k):
        if k != 0 or context["demo"] is not self:
            raise RuntimeError("one sealed scene per Demo environment required")
        names, errors = restore_snapshot(self, bank)
        context["observation_index"] = 0
        context["restore_errors"] = errors
        return names

    def capture(env, camera, noise_mm, rng):
        if noise_mm != 0 or context["demo"] is None or context["attempt"] is None:
            raise RuntimeError("capture outside paired attempt or legacy depth noise still enabled")
        context["table_estimate"] = None
        _clean_pts, rgb, clean_depth, K, (R, eye) = old_capture(env, camera, 0.0, rng)
        index = context["observation_index"]
        noisy, noise_receipt = apply_dex_noise(clean_depth, base_seed=base_seed,
                                               scene_id=scene_id, observation_index=index)
        import torch
        K_t = torch.as_tensor(K, dtype=torch.float32, device=context["demo"].u.device)
        z_t = torch.as_tensor(noisy, dtype=torch.float32, device=context["demo"].u.device)
        cam_points = namespace["create_pointcloud_from_depth"](K_t, z_t)
        points = cam_points.cpu().numpy().astype(np.float64) @ np.asarray(R).T + np.asarray(eye)
        points = valid_observed_points(points, noisy)
        digest = observation_digest(noisy, rgb, K, R, eye)
        if index == 0 and first_path is not None:
            tensor_path = first_path.with_suffix(".npz")
            if first_observation_mode == "create":
                first_path.parent.mkdir(parents=True, exist_ok=True)
                if first_path.exists():
                    raise FileExistsError("first-observation JSON already exists")
                with tensor_path.open("xb") as stream:
                    np.savez_compressed(stream, depth_m=noisy, rgb_uint8=rgb,
                                        K=K, R=R, eye=eye, points_world_m=points)
                _write_once(first_path, dict(schema="paired_first_observation_v1",
                                             scene_id=scene_id, digest=digest,
                                             noise_seed=noise_receipt["seed"],
                                             tensor_npz_path=str(tensor_path),
                                             tensor_npz_sha256=_file_sha256(tensor_path)))
            else:
                reference = json.loads(first_path.read_text(encoding="utf-8"))
                if (reference.get("schema") != "paired_first_observation_v1" or
                        reference.get("scene_id") != scene_id or
                        reference.get("digest") != digest or
                        reference.get("noise_seed") != noise_receipt["seed"] or
                        reference.get("tensor_npz_path") != str(tensor_path) or
                        reference.get("tensor_npz_sha256") != _file_sha256(tensor_path)):
                    raise RuntimeError("first RGB/depth/camera observation differs across methods")
        with (out / "observation_receipts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(scene_id=scene_id, method=method, attempt=context["attempt"],
                                         digest=digest, noise=noise_receipt)) + "\n")
        context["observation_index"] += 1
        context["last_observation"] = dict(points=points, rgb=rgb, depth=noisy,
                                           K=K, R=R, eye=eye, noise=noise_receipt)
        return points, rgb, noisy, K, (R, eye)

    def baseline_observe_and_plan(self, names, tag, collect=0, keep_raw=False):
        if collect or keep_raw:
            raise ValueError("collect/keep_raw are unavailable in paired baseline mode")
        started = perf_counter()
        self.ctl.step(2)
        points, rgb, depth, K, (R, eye) = capture(self.env, self.camera, 0.0, self.rng)
        capture_s = perf_counter() - started
        table_z = namespace["estimate_table_z"](points)
        namespace["arm_gate"].set_observed_scene(points, table_z)
        from contract import Observation, SCHEMA
        camera_T = np.eye(4)
        camera_T[:3, :3], camera_T[:3, 3] = R, eye
        model_T = np.eye(4)
        model_T[:3, 3] = [WORKSPACE_X[0], WORKSPACE_Y[0], TABLE_Z - .05]
        observation = Observation.from_message(dict(
            schema=SCHEMA, request_id=f"{scene_id}:{method}:{tag}", scene_id=scene_id,
            observation_index=context["observation_index"] - 1,
            seed=stream_seed(base_seed, scene_id, context["observation_index"] - 1,
                             "method", method), rgb_uint8=rgb,
            depth_m=depth.astype(np.float32),
            points_world_m=points.astype(np.float32), K=K,
            world_from_camera=camera_T, world_from_model=model_T))
        started = perf_counter()
        response = self.planner_client.infer(observation, method)
        inference_s = perf_counter() - started
        if response.get("method") != method or response.get("request_id") != observation.request_id:
            raise ValueError("planner response identity differs from request")
        started = perf_counter()
        grasp, tried = choose_executable(
            response, points, table_z, self.ctl.q_now(), kin=namespace["kin"],
            hand_hits=namespace["hand_hits"], max_open=namespace["MAX_OPEN"],
            preflight=lambda candidate: preflight_candidate(
                self, names, candidate, self._benchmark_guard, namespace["MAX_OPEN"]))
        gates_s = perf_counter() - started
        info = dict(table_z=table_z, n_points=len(points), n_candidates=len(response["candidates"]),
                    table_estimation=context["table_estimate"],
                    n_eligible=sum(row["status"] == "chosen" for row in tried),
                    candidate_filter_counts=response.get("candidate_filter_counts"),
                    candidate_gate_summary=summarize_candidate_gates(response, tried),
                    stage_elapsed_s=dict(capture=round(capture_s, 6),
                                         inference=round(inference_s, 6), gates=round(gates_s, 6)),
                    planner_identity_sha256=response.get("identity_sha256"),
                    observation_identity=observation.input_identity())
        return dict(info=info, tried=tried, grasp=grasp)

    def ours_observe_and_plan(self, names, tag, collect=0, keep_raw=False):
        if collect or keep_raw:
            raise ValueError("nested collect/keep_raw unavailable in paired mode")
        self._paired_preflight_log = []
        started = perf_counter()
        plan = old_observe_and_plan(self, names, tag)
        plan.setdefault("info", {})["execution_cloud_filter_disabled"] = True
        plan["info"]["table_estimation"] = context["table_estimate"]
        preflight_s = sum(x["elapsed_s"] for x in self._paired_preflight_log)
        plan["full_scene_preflight"] = self._paired_preflight_log
        plan.setdefault("info", {})["stage_elapsed_s"] = dict(
            native_plan=round(perf_counter() - started - preflight_s, 6),
            full_scene_preflight=round(preflight_s, 6))
        return plan

    def ours_preflight_candidate(self, names, candidate):
        return preflight_candidate(self, names, candidate,
                                   self._benchmark_guard, namespace["MAX_OPEN"])

    def run_scene(self, k):
        names = self.new_scene(k)
        state = EpisodeState(scene_id, method, max_attempts=max_attempts)
        episode = dict(schema="paired_panda_episode_v1", scene_id=scene_id,
                       snapshot_sha256=bank["snapshot_file_sha256"], method=method,
                       objects=names, robot_initial_readback=self._paired_robot_readback,
                       restore_errors=context["restore_errors"], attempts=[], method_seeds=[])
        if method == "ours":
            episode["planner_identity"] = getattr(self.model, "identity", None)
        else:
            episode["planner_identity_sha256"] = self.planner_client.identity_sha256

        def persist():
            episode.update(stop_reason=state.stop_reason, invalid_reason=state.invalid_reason,
                           valid=state.valid, objects_left_on_table=len(_active_names(self, names)),
                           contact_audit_calls=context["contact_audit_calls"],
                           raw_contact_count=context["raw_contact_count"])
            (out / "paired_episode.json").write_text(json.dumps(episode, indent=2,
                                                        default=float) + "\n", encoding="utf-8")

        for attempt in range(max_attempts):
            remaining_before = len(_active_names(self, names))
            if remaining_before == 0:
                state.stop_reason = "cleared"
                break
            tag = f"scene0_a{attempt}"
            context["attempt"] = attempt
            method_seed = stream_seed(base_seed, scene_id, attempt, "method", method)
            self.rng = np.random.default_rng(method_seed)
            np.random.seed(method_seed)
            import torch
            torch.manual_seed(method_seed)
            episode["method_seeds"].append(method_seed)
            try:
                plan = self.observe_and_plan(names, tag)
            except Exception as exc:
                outcome = ("interface_error" if isinstance(exc, ObservedGeometryInputError)
                           else "model_error")
                state.record(outcome, remaining=remaining_before,
                             detail=dict(error_type=type(exc).__name__, error=str(exc),
                                         table_estimation=context.get("table_estimate")))
                episode["attempts"] = state.attempts
                persist()
                raise EpisodeInvalidError("model/interface error during observe_and_plan") from exc
            if not isinstance(plan, dict) or "grasp" not in plan:
                state.record("interface_error", remaining=remaining_before,
                             detail="planner result lacks grasp field")
                episode["attempts"] = state.attempts
                persist()
                raise EpisodeInvalidError("planner result malformed")
            if plan["grasp"] is None:
                state.record("no_candidate", remaining=remaining_before,
                             detail=dict(planning=plan.get("info"),
                                         candidate_gates=plan.get("tried"),
                                         full_scene_preflight=plan.get("full_scene_preflight")))
                context["attempt"] = None
                break
            try:
                result = self.execute(names, plan, tag)
                if args.clutter:
                    self.settle(names, 150)
            except Exception as exc:
                status = ("safety_veto" if isinstance(exc, ExecutionCollisionVeto) else
                          "contact_audit_error" if isinstance(exc, ContactAuditError) else
                          "interface_error")
                state.record(status, remaining=len(_active_names(self, names)),
                             detail=dict(error_type=type(exc).__name__, error=str(exc)))
                episode["attempts"] = state.attempts
                persist()
                raise EpisodeInvalidError(status + " during execution") from exc
            if not isinstance(result, dict) or type(result.get("success")) is not bool:
                state.record("interface_error", remaining=len(_active_names(self, names)),
                             detail="execution result lacks bool success")
                episode["attempts"] = state.attempts
                persist()
                raise EpisodeInvalidError("execution result malformed")
            state.record("physical_success" if result["success"] else "physical_failure",
                         remaining=len(_active_names(self, names)),
                         detail=dict(planning=plan.get("info"), execution=result,
                                     candidate_gates=plan.get("tried"),
                                     full_scene_preflight=plan.get("full_scene_preflight")))
            context["attempt"] = None
            if state.stop_reason:
                break
        if state.stop_reason is None:
            state.invalid_reason = "safety_budget_exhausted"
            state.stop_reason = "invalid_halt"
        episode["attempts"] = state.attempts
        persist()
        return episode

    demo_class.__init__ = init
    demo_class.new_scene = new_scene
    demo_class.run_scene = run_scene
    if method != "ours":
        demo_class.observe_and_plan = baseline_observe_and_plan
    else:
        demo_class.observe_and_plan = ours_observe_and_plan
        demo_class._paired_preflight_candidate = ours_preflight_candidate
    namespace["capture"] = capture
    def close_current():
        current = context.get("demo")
        if current is not None:
            _trace(scene_id + " env.close begin")
            current.env.close()
            _trace(scene_id + " env.close returned")
            context["demo"] = None
            context["guard"] = None

    def capture_first_for_smoke(demo):
        if context.get("demo") is not demo:
            raise RuntimeError("startup smoke demo does not match installed scene")
        names = demo.new_scene(0)
        context["attempt"] = 0
        try:
            demo.ctl.step(2)
            points, rgb, depth, K, _camera = capture(demo.env, demo.camera, 0.0, demo.rng)
            return dict(scene_id=scene_id, names=names, n_points=int(len(points)),
                        depth_valid_pixels=int((depth > 0).sum()),
                        first_observation_digest=observation_digest(depth, rgb, K,
                            context["last_observation"]["R"], context["last_observation"]["eye"]),
                        snapshot_sha256=bank["snapshot_file_sha256"],
                        status="startup_snapshot_camera_only_no_model_or_grasp")
        finally:
            context["attempt"] = None

    def configure_next(*, snapshot_path, output_dir, robot_initial_mode_next,
                       first_observation_path_next=None,
                       first_observation_mode_next="create", record_video=False):
        nonlocal bank, asset_dirs, out, scene_id, first_path, robot_initial_mode, first_observation_mode
        if context.get("demo") is not None:
            raise RuntimeError("close_current() before loading another five-object scene")
        _trace("next snapshot load begin " + str(snapshot_path))
        new_bank = load_snapshot(snapshot_path)
        _trace("next snapshot load returned")
        new_out = Path(output_dir)
        if new_out.exists():
            raise FileExistsError("episode output directory already exists: " + str(new_out))
        if robot_initial_mode_next not in ("create", "replay") or \
                first_observation_mode_next not in ("create", "replay"):
            raise ValueError("invalid replay mode")
        new_assets = install_prepared_pool(namespace, new_bank, replace=True)
        _trace("next asset pool installed")
        new_out.mkdir(parents=True)
        _trace("next output directory created")
        bank, asset_dirs, out = new_bank, new_assets, new_out
        scene_id = f"{bank['dataset']}/{bank['layout']}/{int(bank['scene_index']):03d}"
        first_path = Path(first_observation_path_next) if first_observation_path_next else None
        robot_initial_mode = robot_initial_mode_next
        first_observation_mode = first_observation_mode_next
        args.clutter = bank["layout"] == "pile"
        args.output_dir = str(out)
        args.video = bool(record_video)
        context.update(demo=None, attempt=None, observation_index=0, guard=None,
                       contact_audit_calls=0, raw_contact_count=0)
        return dict(scene_id=scene_id, snapshot_sha256=bank["snapshot_file_sha256"])

    receipt = dict(schema="paired_panda_runtime_install_v1", scene_id=scene_id,
                snapshot_sha256=bank["snapshot_file_sha256"], method=method,
                camera=camera_receipt, dex_reference="GIGA official apply_dex_noise",
                old_depth_noise_disabled=True, direct_prepared_assets=True,
                full_scene_guard_required=True, live_contact_audit_required=True)
    receipt["close_current"] = close_current
    receipt["configure_next"] = configure_next
    receipt["capture_first_for_smoke"] = capture_first_for_smoke
    return receipt

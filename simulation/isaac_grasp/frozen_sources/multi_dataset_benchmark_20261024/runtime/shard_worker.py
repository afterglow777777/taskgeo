"""One Isaac application, one method, a bounded shard of sealed five-object scenes.

Run in the isolated Isaac environment. Model workers are separate RPC processes.
The original Demo and robot assets remain byte-for-byte untouched.
"""

from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import traceback


BASE = Path(f"{_ARTIFACT_ROOT}/legacy_isaac_reproduction_20261023")
REPO = BASE / "runtime/RobotManipulationSuite-main"
COMPAT = BASE / "compat"
SOURCE = REPO / "scripts/taskgeo_grasp_demo.py"
BENCH = Path(__file__).resolve().parents[1]
DEMO_SHA256 = "b984032c4c014f1ca8b85cb703e6ca81c4b3059c9ff4656a441b664266b5a68d"
KIN_SHA256 = "21e14d5b27476acc377af23786b72d8f64f983e76900dceb1c7c4aa1d58b0bbf"
OVERLAY_SHA256 = "f554af34b001158a427b47c6e4f3ef476299f4dc603229c874b6f43317353722"


def completed_episode_artifacts(path, require_video):
    """A shutdown timeout may exit cleanly only after metrics and videos exist."""
    path = Path(path)
    try:
        episode = json.loads((path / "paired_episode.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if episode.get("schema") != "paired_panda_episode_v1" or episode.get("valid") is not True or\
            episode.get("stop_reason") not in ("cleared", "no_candidate",
                                               "two_consecutive_physical_failures"):
        return False
    attempts = episode.get("attempts")
    if not isinstance(attempts, list):
        return False
    if require_video:
        for attempt in attempts:
            if not isinstance(attempt, dict):
                return False
            if attempt.get("outcome") in ("physical_success", "physical_failure"):
                if type(attempt.get("index")) is not int or attempt["index"] < 0:
                    return False
                video = path / f"scene0_a{attempt['index']}.mp4"
                if not video.is_file() or video.stat().st_size == 0:
                    return False
    return True


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError("frozen Demo call site changed: " + before[:100])
    return source.replace(before, after)


def discover_snapshots(root, scene_list):
    if scene_list:
        paths = [Path(line.strip()) for line in Path(scene_list).read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        paths = [p if p.is_absolute() else (Path(scene_list).parent / p) for p in paths]
    else:
        paths = []
        for path in root.rglob("*.json"):
            try:
                header = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if header.get("schema") == "scene_bank_snapshot_v1":
                paths.append(path)
    index = []
    for path in paths:
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("schema") != "scene_bank_snapshot_v1":
            raise ValueError("scene list contains non-snapshot JSON: " + str(path))
        key = (str(item["dataset"]), str(item["layout"]), int(item["scene_index"]))
        index.append((key, path.resolve()))
    if len({key for key, _ in index}) != len(index):
        raise ValueError("duplicate dataset/layout/scene_index in scene bank")
    return sorted(index)


def parse_args():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--method", required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--scene-list", type=Path)
    parser.add_argument("--shard-id", default="default")
    parser.add_argument("--expected-bank-count", type=int, default=800)
    parser.add_argument("--base-seed", type=int, default=20261024)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--planner-port", type=int)
    parser.add_argument("--planner-authkey-file", type=Path)
    parser.add_argument("--video-scene0", action="store_true")
    parser.add_argument("--video-all-scenes", action="store_true",
                        help="Record every selected scene in this shard; intended for bounded diagnostics")
    parser.add_argument("--startup-smoke-only", action="store_true",
                        help="Restore, audit and capture each scene once; no planner or grasp result")
    parser.add_argument("--trace-lifecycle", action="store_true")
    parser.add_argument("--shutdown-timeout-sec", type=int, default=120)
    selected, isaac_args = parser.parse_known_args()
    if selected.method not in ("ours", "vgn", "graspnet", "graspgen", "equigiga",
                               "contact_graspnet", "economicgrasp", "icgnet"):
        parser.error("unsupported method")
    if selected.method == "ours" and selected.model_dir is None:
        parser.error("Ours requires --model-dir")
    if selected.method != "ours" and (selected.planner_port is None or selected.planner_authkey_file is None):
        parser.error("external methods require --planner-port and --planner-authkey-file")
    if selected.start < 0 or selected.stop is not None and selected.stop <= selected.start:
        parser.error("invalid shard [start,stop)")
    if selected.expected_bank_count < 1 or selected.max_attempts < 2:
        parser.error("invalid bank count or attempt budget")
    if selected.shutdown_timeout_sec < 10:
        parser.error("--shutdown-timeout-sec must be at least 10")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", selected.shard_id):
        parser.error("--shard-id must be a 1-64 character safe slug")
    if "--enable_cameras" in isaac_args:
        parser.error("software-camera runtime must not enable RTX cameras")
    if "--headless" not in isaac_args:
        isaac_args.append("--headless")
    return selected, isaac_args


def native_namespace(options, isaac_args, first_output):
    if sha(SOURCE) != DEMO_SHA256 or sha(REPO / "scripts/elfin_kinematics.py") != KIN_SHA256:
        raise RuntimeError("frozen Demo or Elfin kinematics SHA differs")
    overlay = COMPAT / "generated/elfin_panda_ideal001.usda"
    if sha(overlay) != OVERLAY_SHA256:
        raise RuntimeError("frozen Elfin/Panda overlay SHA differs")
    existing_guard = BENCH.parent / "benchmark_object_sets_20261024"
    sys.path[:0] = [str(BENCH / "runtime/vendor"), str(BENCH / "runtime"), str(BENCH / "planners"),
                    str(existing_guard / "compat"), str(existing_guard / "ops"),
                    str(COMPAT), str(BASE / "compatdeps"), str(REPO / "scripts"),
                    str(REPO / "source/BasicRobotTasks")]
    os.chdir(REPO)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("YCB_MIRROR", str(BASE / "runtime/ycb_mirror"))
    if (BASE / "official_assets/ASSET_CACHE_RECEIPT.json").is_file():
        os.environ.setdefault("ISAAC_ASSET_ROOT", str(BASE / "official_assets"))
    sys.argv = [str(SOURCE), "--model_dir", str(options.model_dir or BENCH),
                "--output_dir", str(first_output), "--scenes", "1", "--objects", "5",
                "--hand", "cad", "--depth_noise_mm", "0", *isaac_args]
    raw = SOURCE.read_text(encoding="utf-8").replace("\r\n", "\n")
    replacements = [
        ("from isaaclab.sensors import CameraCfg",
         "from software_camera_panda import CameraCfg, bind_scene"),
        ('cfg.scene.robot.spawn.usd_path = str(gripper_pads.ensure_proxy_usd(ROBOT_DIR) if args.hand == "proxy" else gripper_pads.ensure_pad_usd(ROBOT_DIR))  # flat 20x30x5 mm pads, mu = 0.4',
         "cfg = configure_elfin_panda_cfg(cfg, overlay, mount, geometry)\n"
         "    cfg = configure_contact_audit_cfg(cfg)"),
        ('return gym.make(TASK, cfg=cfg, render_mode="rgb_array")',
         'env = gym.make(TASK, cfg=cfg, render_mode=None)\n'
         "    bind_scene(env.unwrapped.scene, {**{ycb_scene.slot_name(n): s['color'] for n, s in ycb_scene.POOL.items()}, 'Robot': (0.25, 0.32, 0.42)})\n"
         "    return env"),
        ("clusters = find_clusters(pts, table_z)",
         "arm_gate.set_observed_scene(pts, table_z)\n        clusters = find_clusters(pts, table_z)"),
        ("gp = path_planner.plan(Tr[:3, :3], Tr[:3, 3], q_now)",
         "gp = path_planner.plan(Tr[:3, :3], Tr[:3, 3], q_now, gap_open_m=gap_open)\n"
         "                if gp is not None:\n"
         "                    preflight_started = time.perf_counter()\n"
         "                    decision = self._paired_preflight_candidate(names, (Tr, row, gp, cl))\n"
         "                    self._paired_preflight_log.append(dict(cluster=ci, rank=row['rank'],\n"
         "                        decision=decision, elapsed_s=round(time.perf_counter() - preflight_started, 6)))\n"
         "                    if not decision['allowed']:\n"
         "                        gp = None\n"
         "                        path_planner.fail = 'full_scene_preflight_' + decision['stage']"),
        ("gap_before = GAP_AT_ZERO - 2 * PAD_T + 2 * float(c.robot.data.joint_pos[0, c.f1[0]])",
         "gap_before = c.measured_gap()"),
        ("gap_after = GAP_AT_ZERO - 2 * PAD_T + 2 * float(c.robot.data.joint_pos[0, c.f1[0]])",
         "gap_after = c.measured_gap()"),
    ]
    for before, after in replacements:
        raw = replace_once(raw, before, after)
    old_close = '''        if args.hand == "proxy":  # constant squeeze force as in the model package
            c.grip(args.grip_force)
            c.step(55)
        else:
            for _ in range(40):  # close at 3 cm/s
                c.f = torch.clamp(c.f - 0.03 * DT_ENV, min=-0.035)
                c.step()
            c.step(15)'''
    new_close = '''        zero_gap_joint = torch.as_tensor(geometry.opening_to_joint(0.0),
                                         dtype=c.f.dtype, device=c.f.device)
        zero_gap_joint = torch.nextafter(zero_gap_joint, torch.full_like(zero_gap_joint, float("inf")))
        for _ in range(40):  # Panda twin-finger position close
            c.f = torch.clamp(c.f - 0.03 * DT_ENV, min=zero_gap_joint)
            c.step()
        c.step(15)'''
    raw = replace_once(raw, old_close, new_close)
    raw = replace_once(raw, '''                if hits >= 4:
                    n_hand += 1
                    rec["candidates"].append(dict(rank=row["rank"], score=row["score"], width_m=row["width"], reachable=False,
                                                  fail="hand_collision", hand_points=hits))
                    continue''', '''                if hits >= 4:
                    n_hand += 1  # observed-cloud overlap diagnostic, not an execution veto''')
    raw = replace_once(raw,
        'hits = hand_hits(P, row["T"], gap_open, row["width"])',
        'hits = 0  # common execution cloud filter disabled; model.plan remains untouched')
    namespace = {"__name__": "paired_panda_demo", "__file__": str(SOURCE)}
    exec(compile(raw, str(SOURCE), "exec"), namespace)

    from contact_audit import configure_contact_audit_cfg
    from elfin_panda_cfg import configure_elfin_panda_cfg
    from elfin_panda_collision import ElfinPandaArmTableGate
    from elfin_panda_controller import make_panda_controller_class
    from elfin_panda_kin import make_panda_kinematics
    from elfin_panda_mount import ElfinPandaMount
    from elfin_panda_usd import verify_overlay_mount_clearance
    from panda_hand import PandaContactFrame
    from elfin_panda_model import NativePandaModel

    panda_dir = COMPAT / "assets/panda_urdf"
    geometry = PandaContactFrame.from_assets(panda_dir / "hand.urdf",
        panda_dir / "meshes/collision/hand.obj", panda_dir / "meshes/collision/finger.obj")
    mount = ElfinPandaMount.ideal_rigid_mount(COMPAT / "ELFIN_OLD_USD_AUDIT.json", geometry,
                                              COMPAT / "ELFIN_FLANGE_LOCAL_SWEEP.json")
    mount.require_nonpenetrating_design()
    verify_overlay_mount_clearance(overlay, mount)
    arm_gate = ElfinPandaArmTableGate(REPO / "assets/robots/elfin3pro-gripper.usd",
                                      REPO / "scripts/elfin_kinematics.py", mount, geometry,
                                      observed_cloud_veto=False)
    kin = make_panda_kinematics(REPO / "scripts/elfin_kinematics.py", mount, geometry, arm_gate)
    model_cache = []

    def native_model(model_dir, device):
        if not model_cache:
            model_cache.append(NativePandaModel(model_dir, device, geometry,
                                                table_crop=namespace["args"].table_crop))
        return model_cache[0]

    namespace.update(configure_elfin_panda_cfg=configure_elfin_panda_cfg,
                     configure_contact_audit_cfg=configure_contact_audit_cfg,
                     overlay=overlay, geometry=geometry, mount=mount, arm_gate=arm_gate, kin=kin,
                     Controller=make_panda_controller_class(namespace["Controller"], mount, geometry),
                     TaskGeoModel=native_model,
                     hand_hits=lambda points, pose, gap, width:
                         geometry.observed_collision_count(points, pose, gap, width),
                     MAX_OPEN=geometry.max_effective_opening_m)
    if os.environ.get("BENCH_TRACE_LIFECYCLE") == "1":
        make_env = namespace["make_env"]
        def traced_make_env():
            print("[BENCH_LIFECYCLE] make_env begin", flush=True)
            env = make_env()
            print("[BENCH_LIFECYCLE] make_env returned", flush=True)
            return env
        namespace["make_env"] = traced_make_env
    return namespace, hashlib.sha256(raw.encode()).hexdigest()


def main():
    options, isaac_args = parse_args()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    if options.trace_lifecycle:
        os.environ["BENCH_TRACE_LIFECYCLE"] = "1"
    index = discover_snapshots(options.bank_root, options.scene_list)
    if len(index) != options.expected_bank_count:
        raise RuntimeError(f"scene bank has {len(index)} snapshots, expected {options.expected_bank_count}")
    selected = index[options.start:options.stop]
    if not selected:
        raise RuntimeError("empty shard")
    if options.output_root.exists() and not options.output_root.is_dir():
        raise ValueError("output root is not a directory")
    options.output_root.mkdir(parents=True, exist_ok=True)
    first_key, first_snapshot = selected[0]

    def episode_dir(key):
        dataset, layout, scene_index = key
        branch = "startup_smoke" if options.startup_smoke_only else "episodes"
        return options.output_root / branch / options.method / dataset / layout / f"{scene_index:03d}"

    def observation_ref(key):
        dataset, layout, scene_index = key
        return options.output_root / "shared_observations" / dataset / layout / f"{scene_index:03d}.json"

    def wants_video(key):
        return bool(options.video_all_scenes or (options.video_scene0 and key[2] == 0))

    for key, _ in selected:
        if episode_dir(key).exists():
            raise FileExistsError("refusing to overwrite episode: " + str(episode_dir(key)))
    namespace = None
    handle = None
    shard_log = []
    shutdown_timer = None
    shutdown_finished = threading.Event()
    shard_path = (options.output_root / f"SHARD_{options.method}_{options.shard_id}_"
                  f"{options.start:04d}_{options.stop or len(index):04d}.json")
    halt_path = options.output_root / f"HALT_{options.method}_{options.shard_id}_{options.start:04d}.json"

    def shard_receipt(*, complete, watchdog_fired=False):
        return dict(schema="paired_panda_startup_smoke_shard_v1" if options.startup_smoke_only else
                    "paired_panda_shard_v1", method=options.method, episodes=shard_log,
                    complete=complete, shutdown_watchdog_fired=watchdog_fired)

    try:
        namespace, patched_sha = native_namespace(options, isaac_args, episode_dir(first_key))
        import contact_audit as contact_audit_module
        install_contact_audit = contact_audit_module.install_contact_audit
        from demo_adapter import install
        from rpc import planner_factory
        import torch
        authkey = (options.planner_authkey_file.read_bytes()
                   if options.planner_authkey_file else None)
        def client_factory(demo):
            return planner_factory(demo, options.method,
                                   address=("127.0.0.1", options.planner_port), authkey=authkey)
        robot_path = options.output_root / "ROBOT_INITIAL_STATE.json"
        first_ref = observation_ref(first_key)
        handle = install(namespace, snapshot_path=first_snapshot,
                         output_dir=episode_dir(first_key), robot_initial_path=robot_path,
                         robot_initial_mode="replay" if robot_path.exists() else "create",
                         method=options.method, base_seed=options.base_seed,
                         planner_factory=client_factory if options.method != "ours" else None,
                         contact_audit_factory=install_contact_audit,
                         max_attempts=options.max_attempts, first_observation_path=first_ref,
                         first_observation_mode="replay" if first_ref.exists() else "create")
        install_receipt = {k: v for k, v in handle.items() if not callable(v)}
        install_receipt.update(patched_source_sha256=patched_sha, demo_source_sha256=DEMO_SHA256,
                               method=options.method, shard_start=options.start,
                               shard_stop=options.stop, bank_count=len(index),
                               target_contact_policy="slow_insertion_target_finger_contact_v2",
                               execution_preflight_policy="grasp_anchor_preserved_across_lift_carry_v4",
                               finger_feedback_policy="measured_joint_swept_envelope_v8",
                               execution_step_policy="joint_finger_swept_path_single_anchor_v10",
                               contact_audit_policy=getattr(contact_audit_module, "AUDIT_POLICY",
                                                            "finite_contact_position_legacy"),
                               contact_audit_source_sha256=sha(Path(contact_audit_module.__file__)),
                               runtime_source_sha256=sha(Path(__file__)),
                               demo_adapter_source_sha256=sha(Path(__file__).with_name("demo_adapter.py")),
                               candidate_bridge_source_sha256=sha(Path(__file__).with_name("candidate_bridge.py")),
                               candidate_preflight_source_sha256=sha(Path(__file__).with_name("candidate_preflight.py")),
                               execution_guard_source_sha256=sha(Path(
                                   f"{_ARTIFACT_ROOT}/benchmark_object_sets_20261024/compat/install_execution_guard.py")),
                               whole_scene_guard_source_sha256=sha(Path(
                                   f"{_ARTIFACT_ROOT}/benchmark_object_sets_20261024/compat/whole_scene_execution_guard.py")))
        if options.method == "ours":
            install_receipt["ours_selection_version"] = "original_native_score_band_and_cluster_exit_v5"
        (episode_dir(first_key) / "runtime_install.json").write_text(
            json.dumps(install_receipt, indent=2, default=str) + "\n", encoding="utf-8")
        for ordinal, (key, snapshot) in enumerate(selected):
            if ordinal:
                ref = observation_ref(key)
                binding = handle["configure_next"](snapshot_path=snapshot, output_dir=episode_dir(key),
                    robot_initial_mode_next="replay",
                    first_observation_path_next=ref,
                    first_observation_mode_next="replay" if ref.exists() else "create",
                    record_video=wants_video(key))
                (episode_dir(key) / "runtime_install.json").write_text(
                    json.dumps({**install_receipt, **binding}, indent=2, default=str) + "\n",
                    encoding="utf-8")
                from isaaclab.sim.utils.stage import create_new_stage
                create_new_stage()
            else:
                namespace["args"].video = wants_video(key)
            result = None
            try:
                if ordinal:
                    from isaaclab.sim import SimulationContext as _LifecycleSC
                    _original_stop_callback = _LifecycleSC._app_control_on_stop_handle_fn
                    _LifecycleSC._app_control_on_stop_handle_fn = lambda self, event: None
                try:
                    demo = namespace["Demo"]()
                finally:
                    if ordinal:
                        _LifecycleSC._app_control_on_stop_handle_fn = _original_stop_callback
                with torch.inference_mode():
                    if options.startup_smoke_only:
                        result = handle["capture_first_for_smoke"](demo)
                        (episode_dir(key) / "startup_smoke.json").write_text(
                            json.dumps(result, indent=2) + "\n", encoding="utf-8")
                        shard_log.append(dict(key=key, startup_smoke_path=str(
                            episode_dir(key) / "startup_smoke.json"), status=result["status"]))
                    else:
                        result = demo.run_scene(0)
                        shard_log.append(dict(key=key, episode_path=str(episode_dir(key) / "paired_episode.json"),
                                              valid=result["valid"], stop_reason=result["stop_reason"]))
                        if not result["valid"]:
                            raise RuntimeError("invalid episode; shard halted")
            finally:
                artifacts_missing = False
                if (ordinal == len(selected) - 1 and not options.startup_smoke_only and
                        result is not None and result.get("valid") is True):
                    final_episode = episode_dir(key)
                    needs_video = wants_video(key)
                    artifacts_missing = not completed_episode_artifacts(final_episode, needs_video)

                    if not artifacts_missing:
                        def shutdown_timeout():
                            if shutdown_finished.is_set():
                                return
                            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                            sys.stderr.flush()
                            if halt_path.exists() or not completed_episode_artifacts(final_episode, needs_video):
                                os._exit(2)
                            shard_path.write_text(json.dumps(shard_receipt(complete=True,
                                watchdog_fired=True), indent=2) + "\n", encoding="utf-8")
                            os._exit(0)

                        shutdown_timer = threading.Timer(options.shutdown_timeout_sec, shutdown_timeout)
                        shutdown_timer.daemon = True
                        shutdown_timer.start()
                handle["close_current"]()
                if artifacts_missing:
                    raise RuntimeError("completed episode metrics/video missing before shutdown")
            shard_path.write_text(json.dumps(shard_receipt(complete=False), indent=2) + "\n", encoding="utf-8")
        shard_path.write_text(json.dumps(shard_receipt(complete=True), indent=2) + "\n", encoding="utf-8")
    except BaseException as exc:
        halt_path.write_text(
            json.dumps(dict(error_type=type(exc).__name__, error=str(exc), episodes=shard_log,
                            traceback=traceback.format_exc()), indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        if handle is not None:
            try:
                handle["close_current"]()
            except Exception:
                traceback.print_exc()
        if namespace is not None and namespace.get("app") is not None:
            namespace["app"].close()
        shutdown_finished.set()
        if shutdown_timer is not None:
            shutdown_timer.cancel()


if __name__ == "__main__":
    main()

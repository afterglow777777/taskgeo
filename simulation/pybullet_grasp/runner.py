"""Frozen predictors on one NeuGraspNet physics and observation protocol.

Infrastructure exceptions abort the run. Restart replays committed trials in an
unfinished round and verifies their scene hashes and physical outcomes.
"""
import argparse
import hashlib
import json
import os
import random
import time
from multiprocessing.connection import Client
from pathlib import Path
from types import SimpleNamespace

import numpy as np

AUTHKEY = os.environ.get("TASKGEO_PYBULLET_RUNNER_AUTH", "").encode()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(str(temp), str(path))


def append_json(path, value):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    if not path.exists():
        return []
    # A crash may leave only the last record without its terminating newline.
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        end = data.rfind(b"\n") + 1
        with path.open("r+b") as f:
            f.truncate(end)
        data = data[:end]
    return [json.loads(line) for line in data.splitlines()]


def scene_snapshot(sim):
    p = sim.world.p
    rows = []
    for index in range(p.getNumBodies()):
        uid = p.getBodyUniqueId(index)
        pos, quat = p.getBasePositionAndOrientation(uid)
        info = p.getBodyInfo(uid)
        rows.append({"uid": uid, "name": [x.decode(errors="replace") for x in info],
                     "position": np.round(pos, 8).tolist(),
                     "quaternion": np.round(quat, 8).tolist(),
                     "visual": repr(p.getVisualShapeData(uid))})
    return rows


def acquire_observation(sim):
    """One camera render/noise application, dual 64/40 TSDF, shared 120 cloud.

Copied single-view official formulas, including its crop and four-voxel
truncation. Fix the downloaded source's undefined sideview `origin` locally.
"""
    import open3d as o3d
    from neugraspnet.src.utils.perception import TSDFVolume, camera_on_sphere
    from neugraspnet.src.utils.transform import Rotation, Transform
    from neugraspnet.src.utils.misc import apply_noise
    if sim.sideview:
        origin = Transform(Rotation.identity(), np.r_[sim.size / 2, sim.size / 2, sim.size / 3])
        theta, phi = np.pi / 3, -np.pi / 2
    else:
        origin = Transform(Rotation.identity(), np.r_[sim.size / 2, sim.size / 2, 0])
        theta, phi = np.pi / 6, 0
    extrinsic = camera_on_sphere(origin, 2 * sim.size, theta, phi)
    depth = apply_noise(sim.camera.render(extrinsic)[1], sim.add_noise)
    volumes = [TSDFVolume(sim.size, r) for r in (64, 40, 120)]
    for volume in volumes:
        volume.integrate(depth, sim.camera.intrinsic, extrinsic)
    cloud = volumes[2].get_cloud().crop(o3d.geometry.AxisAlignedBoundingBox(sim.lower, sim.upper))
    return volumes[0], volumes[1], cloud, {
        "depth_sha256": hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest(),
        "camera_extrinsic": extrinsic.as_matrix().tolist(), "depth_views": 1,
        "camera_intrinsic": np.asarray(sim.camera.intrinsic.K).tolist(),
        "depth_shape": list(depth.shape), "camera_radius_m": 2 * sim.size,
        "camera_polar_angle_from_vertical_deg": float(np.rad2deg(theta)),
        "camera_azimuth_deg": float(np.rad2deg(phi)),
        "camera_target_m": origin.translation.tolist(),
        "cloud_points": len(cloud.points)}


class RemotePlanner:
    def __init__(self, port, authkey=AUTHKEY, needs_grid40=False):
        self.port, self.authkey = port, authkey
        self.needs_grid40 = needs_grid40
        self.metadata = self.request({"cmd": "ping"})
        if not self.metadata.get("ok"):
            raise RuntimeError("Planner ping failed")

    def request(self, message):
        conn = Client(("localhost", self.port), authkey=self.authkey)
        try:
            conn.send(message)
            answer = conn.recv()
        finally:
            conn.close()
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def plan(self, sim, tsdf, grid40, pc, seed, observation):
        payload = {"cmd": "plan", "pts": np.asarray(pc.points),
                   "size": sim.size, "seed": int(seed),
                   "camera_extrinsic": observation["camera_extrinsic"]}
        if self.needs_grid40:
            payload["grid40"] = grid40.get_grid()
        answer = self.request(payload)
        return answer["grasps"], float(answer["t_plan"])


def grasp_dict(grasp, score):
    return {"R": grasp.pose.rotation.as_matrix().tolist(),
            "t": grasp.pose.translation.tolist(), "width": float(grasp.width),
            "score": float(score)}


def restore_grasp(row):
    from neugraspnet.src.utils.grasp import Grasp
    from neugraspnet.src.utils.transform import Rotation, Transform
    return Grasp(Transform(Rotation.from_matrix(np.asarray(row["R"])),
                           np.asarray(row["t"])), row["width"])


def stats(values):
    return {"n": len(values), "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "p90": float(np.percentile(values, 90)) if values else None}


def summarize(trials, rounds):
    executed = [t for t in trials if t["executed"]]
    successes = sum(t["success"] for t in executed)
    initial = sum(r["initial_objects"] for r in rounds)
    return {"completed_rounds": len(rounds), "trials": len(trials),
            "executed_grasps": len(executed), "successes": successes,
            "initial_objects": initial,
            "GSR": successes / len(executed) if executed else 0.0,
            "DR": successes / initial if initial else 0.0,
            "plan_only_s": stats([t["plan_only_s"] for t in trials]),
            "perception_plus_plan_s": stats([t["perception_plus_plan_s"] for t in trials]),
            "no_grasp_trials": sum(not t["executed"] for t in trials)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=("ours", "graspgen", "vgn", "neugraspnet", "graspnet"), required=True)
    p.add_argument("--scene", choices=("egad", "pile", "packed"), required=True)
    p.add_argument("--object-set", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--objects", type=int, default=5)
    p.add_argument("--port", type=int)
    p.add_argument("--authkey", default=None)
    p.add_argument("--neu-config", type=Path, help="exact frozen detector constructor kwargs JSON")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--no-warmup", action="store_true")
    a = p.parse_args()
    if a.rounds < 1 or a.objects < 1:
        p.error("rounds and objects must be positive")
    if a.method != "neugraspnet" and not a.port:
        p.error("remote methods require --port")
    import torch
    from neugraspnet.src.simulation.simulation import ClutterRemovalSim
    from neugraspnet.src.utils.grasp import Label
    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    kwargs = None
    if a.method == "neugraspnet":
        kwargs = json.loads(a.neu_config.read_text()) if a.neu_config else {
            "model_path": os.environ.get("TASKGEO_NEU_CHECKPOINT", "data/networks/neugraspnet_pile_efficient.pt"),
            "model_type": "neu_grasp_pn_deeper_efficient", "best": False,
            "qual_th": 0.5, "force_detection": False, "seen_pc_only": False,
            "out_th": 0.1, "resolution": 64, "visualize": False,
            "max_grasp_queries_at_once": 40}
    object_set = a.object_set or ("egad" if a.scene == "egad" else a.scene + "/test")
    config = {"method": a.method, "scene": a.scene, "object_set": object_set,
              "seeds": a.seeds, "rounds": a.rounds, "objects": a.objects,
              "clutter_layout": "pile" if a.scene == "egad" else a.scene,
              "view_name": "fixed_oblique_top" if a.scene == "egad" else "fixed_side",
              "depth_views": 1, "camera_radius_m": 0.6,
              "camera_polar_angle_from_vertical_deg": 30 if a.scene == "egad" else 60,
              "camera_azimuth_deg": 0 if a.scene == "egad" else -90,
              "camera_target_m": [0.15, 0.15, 0.0 if a.scene == "egad" else 0.1],
              "table_rendered": True, "physics": "PyBullet NeuGraspNet ClutterRemovalSim Panda",
              "stop_rule": "no candidate or two consecutive executed failures",
              "sideview": a.scene != "egad", "noise": False if a.scene == "egad" else "dex",
              "resolution": 64, "vgn_resolution": 40, "neu_kwargs": kwargs,
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "warmup_enabled": not a.no_warmup, "ranking": "native returned order, first grasp"}
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise RuntimeError("Run manifest changed; use an independent output directory")
    atomic_json(manifest, config)
    start = time.perf_counter()
    if a.method == "neugraspnet":
        from neugraspnet.src.experiments.detection_implicit import NeuGraspImplicit
        detector = NeuGraspImplicit(**kwargs)
        remote = None
    else:
        authkey = a.authkey or (os.environ.get("TASKGEO_PYBULLET_GRASPGEN_AUTH", "") if a.method == "graspgen" else AUTHKEY.decode())
        remote = RemotePlanner(a.port, authkey.encode(), needs_grid40=a.method == "vgn")
        detector = None
    sync()
    atomic_json(a.out / "load.json", {"client_model_load_or_connect_s": time.perf_counter() - start,
                                      "server_metadata": remote.metadata if remote else None})
    sim = ClutterRemovalSim(a.scene, object_set, gui=False, seed=1,
                            sideview=a.scene != "egad", add_noise=config["noise"])
    # Stable asset ordering prevents filesystem enumeration from changing paired scenes.
    for name in ("object_urdfs", "obj_egads"):
        if hasattr(sim, name):
            setattr(sim, name, sorted(getattr(sim, name), key=str))
    def plan(seed):
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        sync()
        full_start = time.perf_counter()
        tsdf, grid40, pc, observation = acquire_observation(sim)
        sync()
        perception_s = time.perf_counter() - full_start
        plan_start = time.perf_counter()
        if pc.is_empty():
            grasps, internal = [], 0.0
        elif detector is not None:
            gs, scores, unseen, internal = detector(SimpleNamespace(tsdf=tsdf, pc=pc), sim=sim, seed=seed)
            grasps = [grasp_dict(g, s) for g, s in zip(gs, scores)]
        else:
            grasps, internal = remote.plan(sim, tsdf, grid40, pc, seed, observation)
        selected = grasps[0] if len(grasps) else None
        sync()
        return selected, {"plan_only_s": time.perf_counter() - plan_start,
                          "perception_plus_plan_s": time.perf_counter() - full_start,
                          "perception_s": perception_s, "native_plan_s": float(internal),
                          "n_grasps": len(grasps), **observation}
    warmup_path = a.out / "warmup.json"
    model_warmed = False
    if not a.no_warmup:
        sim.rng = np.random.RandomState(2147483000)
        sim.reset(a.objects)
        selected, timing = plan(2147483000)
        model_warmed = timing["cloud_points"] > 0
        # Record every restart's dedicated discarded warmup; never enter metric rows.
        append_json(a.out / "warmups.jsonl", {"discarded": True, "seed": 2147483000,
                                                "scene_hash": digest(scene_snapshot(sim)), **timing})
        atomic_json(warmup_path, {"discarded": True, "model_called": model_warmed, **timing})
    trials_path, rounds_path = a.out / "trials.jsonl", a.out / "rounds.jsonl"
    trials, rounds = read_jsonl(trials_path), read_jsonl(rounds_path)
    completed = {(r["seed"], r["round"]) for r in rounds}
    first_formal_call = True
    first_formal_model_call = True
    for seed in a.seeds:
        for round_index in range(a.rounds):
            if (seed, round_index) in completed:
                continue
            round_seed = int(np.random.SeedSequence([seed, round_index]).generate_state(1)[0])
            sim.rng = np.random.RandomState(round_seed)
            np.random.seed(round_seed)
            sim.reset(a.objects)
            initial = sim.num_objects
            initial_snapshot = scene_snapshot(sim)
            initial_hash = digest(initial_snapshot)
            failures, attempt = 0, 0
            old = {t["attempt"]: t for t in trials if t["seed"] == seed and t["round"] == round_index}
            reason = "cleared"
            while sim.num_objects > 0 and failures < 2:
                pre_hash = digest(scene_snapshot(sim))
                if attempt in old:
                    row = old[attempt]
                    if pre_hash != row["pre_scene_hash"] or initial_hash != row["initial_scene_hash"]:
                        raise RuntimeError("Resume scene hash mismatch")
                    selected = row["selected_grasp"]
                else:
                    call_seed = int(np.random.SeedSequence([seed, round_index, attempt, 99]).generate_state(1)[0])
                    selected, timing = plan(call_seed)
                    row = {"seed": seed, "round": round_index, "round_seed": round_seed,
                           "attempt": attempt, "initial_objects": initial,
                           "initial_scene_hash": initial_hash, "pre_scene_hash": pre_hash,
                           "selected_grasp": selected, "executed": selected is not None,
                           "first_formal_call_in_process": first_formal_call,
                           "first_formal_model_call_in_process": first_formal_model_call and timing["cloud_points"] > 0,
                           "cold_first_formal_call": first_formal_model_call and not model_warmed and timing["cloud_points"] > 0,
                           "dedicated_warmup_model_called": model_warmed, **timing}
                    first_formal_call = False
                    if timing["cloud_points"] > 0:
                        first_formal_model_call = False
                if selected is None:
                    success = False
                    reason = "empty_cloud" if row["cloud_points"] == 0 else "no_grasp"
                else:
                    label, opening = sim.execute_grasp(restore_grasp(selected), allow_contact=True)
                    success = bool(label == Label.SUCCESS)
                    failures = 0 if success else failures + 1
                    if attempt not in old:
                        row["opening_m"] = float(opening)
                if attempt in old:
                    if success != row["success"] or sim.num_objects != row["objects_after"]:
                        raise RuntimeError("Resume physical outcome mismatch")
                else:
                    row.update(success=success, objects_after=sim.num_objects,
                               post_scene_hash=digest(scene_snapshot(sim)))
                    append_json(trials_path, row)
                    trials.append(row)
                attempt += 1
                atomic_json(a.out / "progress.json", {"status": "running", "seed": seed,
                            "round": round_index, "attempt": attempt,
                            "completed_rounds": len(rounds)})
                if selected is None:
                    break
            if failures >= 2:
                reason = "two_consecutive_failures"
            round_row = {"seed": seed, "round": round_index, "round_seed": round_seed,
                         "initial_objects": initial, "remaining_objects": sim.num_objects,
                         "initial_scene_hash": initial_hash, "initial_scene": initial_snapshot,
                         "trials": attempt, "termination": reason}
            append_json(rounds_path, round_row)
            rounds.append(round_row)
            atomic_json(a.out / "summary.json", summarize(trials, rounds))
    atomic_json(a.out / "progress.json", {"status": "complete", "completed_rounds": len(rounds)})
    atomic_json(a.out / "summary.json", summarize(trials, rounds))


if __name__ == "__main__":
    main()

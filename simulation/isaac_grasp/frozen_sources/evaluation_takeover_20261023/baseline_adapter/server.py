"""Frozen single-view native baseline planner service (no physical execution)."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True


HERE = Path(__file__).resolve().parent
TAKEOVER = HERE.parent
EXPECTED = TAKEOVER / "EXPECTED_BASELINE_WEIGHTS.json"
IPC_PROTOCOL = Path(f"{_ARTIFACT_ROOT}/taskgeo_r_mainline_20261005_01a101bd/formal/ipc_protocol.py")
IPC_PROTOCOL_SHA256 = "c6e40608a3eeb71f7e35f427afa98bcdc69408f92446620071f0df70b0018e14"
SOURCE_ROOTS = {
    "vgn": TAKEOVER / "baseline_sources/runtime/giga/GIGA/src",
    "neugraspnet": TAKEOVER / "baseline_sources/runtime/neugraspnet_protocol_20260930",
    "graspnet": TAKEOVER / "build_sources/graspnet001",
    "graspgen": TAKEOVER / "baseline_sources/runtime/baselines/GraspGen",
}
SOURCE_FILE_SHA256 = {
    "vgn": {"vgn/detection.py": "881c41654d1a99db9718f2221841f1b3dcd09fce63fe383e6ed8e5c84b4f2c46",
            "vgn/networks.py": "6fc3e2a2f28cc66e51f3bd4d742a3c176cdc48b07a2c53a60c7cd02dba0337a6"},
    "neugraspnet": {
        "neugraspnet/src/experiments/detection_implicit.py": "adbb8a4301e8b2e12156d1e6bd3c0ef02cff26a3f29ebcf38386dfb3b1a3e6d4",
        "neugraspnet/src/experiments/scene_renderer.py": "7c19e3a62da346063831100d5b92204dcf86fb88478e303d074031a474968bec",
        "neugraspnet/src/experiments/grasp_renderer.py": "a3cd2d87882b24b204cf73f95fae5777a75f0236db78e96b72b48af6e0bf6001",
        "neugraspnet/src/utils/perception.py": "f1bdce27d52657b03098bc2c83eb67a1fd414389e079bf6badbd22e48d881c28"},
    "graspnet": {"models/graspnet.py": "ac6ea39544380dc8cd9c48ec66134c713cbe6ec6efd3de0e604d51f2b8d46799",
                 "utils/collision_detector.py": "c8776ae298e2fa1972e94989074c7227467f37803c02217e950eefb0bae74bc8",
                 "api_source/graspnetAPI/grasp.py": "344ad4b8b9216abdfee6ff810ae37fe21890cd185760ea10c0361a7a0a19d4d1"},
    "graspgen": {"grasp_gen/grasp_server.py": "386ef2b50af7c882d20379e8b40a50f8789b02f2249e02034cbaeb0b7ab3f8b6",
                 "grasp_gen/utils/point_cloud_utils.py": "4f9096a2ec3d46bc51b6111d6b068ff5242b5ddac5784793edbc087501f9543d"},
}
WEIGHT_KEYS = {
    "vgn": ("vgn_checkpoint",),
    "neugraspnet": ("neu_checkpoint",),
    "graspnet": ("graspnet_checkpoint",),
    "graspgen": ("graspgen_config", "graspgen_generator", "graspgen_discriminator"),
}
NEU_CONFIG = {
    "model_type": "neu_grasp_pn_deeper_efficient", "best": False,
    "qual_th": 0.5, "force_detection": False, "seen_pc_only": False,
    "out_th": 0.1, "resolution": 64, "visualize": False,
    "max_grasp_queries_at_once": 40,
}
VGN_CONFIG = {"model_type": "vgn", "best": True, "force_detection": True,
              "qual_th": 0.9, "out_th": 0.1, "grid_resolution": 40}
CROP_LOWER = np.array([0.02, 0.02, 0.055])
HISTORICAL_SIZE = 6 * 0.05
CROP_UPPER = np.array([HISTORICAL_SIZE - 0.02, HISTORICAL_SIZE - 0.02, HISTORICAL_SIZE])
NEU_DATA_ROOT = TAKEOVER / "baseline_supplement/runtime/neugraspnet_protocol_20260930/neugraspnet"
NEU_RENDER_CONFIG_SHA256 = "c1698aa156c97d6eb064600706d1d70ef42394af7646d75c6a1c25a6e57928a2"
NG_PERCEPTION_SHA256 = "f1bdce27d52657b03098bc2c83eb67a1fd414389e079bf6badbd22e48d881c28"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def array_identity(array):
    value = np.asarray(array)
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}


def payload_sha256(raw_arrays, size, seed, request_id):
    return json_sha256({"raw_arrays": raw_arrays, "size": float(size),
                        "seed": int(seed), "request_id": request_id})


def verify_weights(method, checkpoint):
    """All exact historical files are checked before any model constructor."""
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))["files"]
    checkpoint = Path(checkpoint).resolve(strict=True)
    paths = {}
    for key in WEIGHT_KEYS[method]:
        record = expected[key]
        path = checkpoint if key in ("vgn_checkpoint", "neu_checkpoint", "graspnet_checkpoint", "graspgen_config")\
            else checkpoint.parent / Path(record["path"]).name
        if not path.is_file():
            raise FileNotFoundError(f"required {key} missing: {path}")
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"{key} size differs from historical expected bytes")
        actual = file_sha256(path)
        if actual != record["sha256"]:
            raise ValueError(f"{key} SHA256 differs from historical expected digest")
        paths[key] = {"path": str(path), "bytes": record["bytes"], "sha256": actual}
    return paths


def protocol_authkey():
    if file_sha256(IPC_PROTOCOL) != IPC_PROTOCOL_SHA256:
        raise ValueError("frozen IPC protocol SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("frozen_ipc_protocol", IPC_PROTOCOL)
    if spec is None or spec.loader is None:
        raise FileNotFoundError("frozen IPC protocol is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    key = module.AUTHKEY
    if not isinstance(key, bytes) or not key:
        raise TypeError("frozen IPC protocol AUTHKEY is not nonempty bytes")
    return key


def request_data(request):
    expected = {"cmd", "depth", "points", "K", "camera_extrinsic", "size", "seed", "request_id"}
    if not isinstance(request, dict) or set(request) != expected or request.get("cmd") != "plan":
        raise ValueError("plan request keys must be exactly cmd, depth, points, K, camera_extrinsic, size, seed, request_id")
    depth = np.asarray(request["depth"])
    if depth.dtype != np.float32 or depth.shape != (480, 640) or not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("depth must be finite nonnegative float32 (480,640) metres")
    points = np.asarray(request["points"])
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype not in (np.float32, np.float64)\
            or not np.isfinite(points).all():
        raise ValueError("points must be finite Nx3 float32/float64 world metres")
    intrinsic = np.asarray(request["K"], dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()\
            or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0\
            or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-8)\
            or not np.isclose(intrinsic[0, 1], 0, atol=1e-8)\
            or not np.isclose(intrinsic[1, 0], 0, atol=1e-8):
        raise ValueError("K must be finite calibrated (3,3) pinhole intrinsics")
    from legacy_graspnet import check_extrinsic
    extrinsic = check_extrinsic(request["camera_extrinsic"])
    size = float(request["size"])
    if size != HISTORICAL_SIZE:
        raise ValueError("frozen workspace size must equal historical 6 * 0.05 m float value")
    seed = request["seed"]
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be a uint32 integer")
    request_id = request["request_id"]
    if not isinstance(request_id, str) or not request_id or len(request_id) > 200:
        raise ValueError("request_id must be a nonempty short string")
    hashes = {name: array_identity(request[name]) for name in ("depth", "points", "K", "camera_extrinsic")}
    return SimpleNamespace(depth=depth, points=points, K=intrinsic, extrinsic=extrinsic,
                           size=size, seed=int(seed), request_id=request_id, raw_hashes=hashes)


def seed_native(seed, torch):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(torch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class SingleViewGeometryCamera:
    """Satisfy an unused legacy depth slot without exposing another view."""

    def __init__(self, frozen_depth):
        self.frozen_depth = frozen_depth
        self.render_calls = 0

    def render(self, extrinsic):
        if not hasattr(extrinsic, "as_matrix"):
            raise TypeError("NeuGraspNet requested an invalid virtual camera pose")
        self.render_calls += 1
        return None, self.frozen_depth


class SingleViewGeometrySim:
    def __init__(self, frozen_depth):
        self.camera = SingleViewGeometryCamera(frozen_depth)
        self.gripper = SimpleNamespace(max_opening_width=0.08, finger_depth=0.05)

    def __getattr__(self, name):
        raise RuntimeError(f"NeuGraspNet requested unavailable physics/GT interface: {name}")


class NativePlanner:
    def __init__(self, args):
        self.method = args.method
        self.weights = verify_weights(args.method, args.checkpoint)
        self.source_root = Path(args.source_root).resolve(strict=True)
        build_root = (TAKEOVER / "build_sources").resolve(strict=True)
        if build_root not in self.source_root.parents:
            raise ValueError("--source-root must be an independent build_sources copy")
        self.output = Path(args.out).resolve()
        if self.output != HERE and HERE not in self.output.parents:
            raise ValueError("--out must remain inside baseline_adapter")
        self.output.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / "requests.jsonl"
        self.source_hashes = {}
        for name, expected_sha in SOURCE_FILE_SHA256[self.method].items():
            path = self.source_root / name
            if not path.is_file():
                raise FileNotFoundError(f"source identity file missing: {path}")
            actual_sha = file_sha256(path)
            if actual_sha != expected_sha:
                raise ValueError(f"frozen source SHA256 mismatch: {name}")
            self.source_hashes[name] = actual_sha
        sys.path.insert(0, str(SOURCE_ROOTS["neugraspnet"]))
        sys.path.insert(0, str(self.source_root))
        from neugraspnet.src.utils import perception
        if file_sha256(perception.__file__) != NG_PERCEPTION_SHA256:
            raise ValueError("frozen NeuGraspNet TSDFVolume source SHA256 mismatch")
        import torch
        self.torch = torch
        seed_native(0, torch)
        self.model = None
        self.model_load_s = None
        self.api_root = None
        if self.method == "neugraspnet":
            config_path = NEU_DATA_ROOT / "data/grasp_cloud_setup_efficient.json"
            if not config_path.is_file() or file_sha256(config_path) != NEU_RENDER_CONFIG_SHA256:
                raise FileNotFoundError("frozen NeuGraspNet neural render configuration missing or changed")
            os.chdir(NEU_DATA_ROOT)
        elif self.method == "graspgen":
            # The frozen YAML has a relative pretrained-encoder filename that
            # is skipped in the historical server's non-checkpoint CWD branch.
            # Do not permit that filename to resolve to any unverified file.
            relative_pretrain = Path(self.weights["graspgen_generator"]["path"]).name
            if (HERE / relative_pretrain).exists():
                raise RuntimeError("unverified relative GraspGen pretrain path in adapter CWD")
            os.chdir(HERE)
        if self.method == "graspnet":
            from legacy_graspnet import GraspNetPlanner
            baseline_root = self.source_root
            self.api_root = self.source_root / "api_source"
            if not baseline_root.is_dir() or not self.api_root.is_dir():
                raise FileNotFoundError("GraspNet isolated source copies missing")
            started = time.perf_counter()
            self.model = GraspNetPlanner(args.checkpoint, baseline_root, self.api_root, "cuda:0")
            self.model_load_s = time.perf_counter() - started
        elif self.method == "vgn":
            from vgn.detection import VGN
            started = time.perf_counter()
            self.model = VGN(args.checkpoint, "vgn", best=True, force_detection=True,
                             qual_th=0.9, out_th=0.1)
            sync(torch)
            self.model_load_s = time.perf_counter() - started
        elif self.method == "neugraspnet":
            from neugraspnet.src.experiments.detection_implicit import NeuGraspImplicit
            started = time.perf_counter()
            self.model = NeuGraspImplicit(model_path=args.checkpoint, **NEU_CONFIG)
            sync(torch)
            self.model_load_s = time.perf_counter() - started
        else:
            from legacy_graspgen import GraspGenServer
            started = time.perf_counter()
            self.model = GraspGenServer(str(args.checkpoint))
            sync(torch)
            self.model_load_s = time.perf_counter() - started
        self.identity = self._identity()
        self.identity["identity_sha256"] = json_sha256(self.identity)

    def _identity(self):
        extraction = json.loads((HERE / "extraction_receipt.json").read_text(encoding="utf-8"))
        sources = dict(self.source_hashes)
        if self.method == "neugraspnet":
            sources["data/grasp_cloud_setup_efficient.json"] = NEU_RENDER_CONFIG_SHA256
        relevant = "graspnet" if self.method == "graspnet" else self.method
        return {"method": self.method, "checkpoint": self.weights,
                "source_root": str(self.source_root), "python_executable": sys.executable,
                "torch_version": self.torch.__version__, "numpy_version": np.__version__,
                "model_load_seed": 0,
                "graspgen_collision_surface": array_identity(self.model.gripper_surface_points) if self.method == "graspgen" else None,
                "model_load_s": self.model_load_s, "source_files_sha256": sources,
                "workspace_size_value": HISTORICAL_SIZE,
                "workspace_size_float_hex": HISTORICAL_SIZE.hex(),
                "perception_source_sha256": NG_PERCEPTION_SHA256,
                "ipc_protocol_sha256": IPC_PROTOCOL_SHA256,
                "legacy_extraction": extraction.get(relevant),
                "graspgen_convention": extraction.get("gripper_convention") if self.method == "graspgen" else None,
                "graspgen_isaac_calibration_sha256": file_sha256(HERE / "calibrated_isaac_mapping.py") if self.method == "graspgen" else None,
                "graspgen_full_mesh_alignment_sha256": file_sha256(HERE / "full_mesh_alignment.json") if self.method == "graspgen" else None,
                "adapter_sha256": file_sha256(__file__),
                "config": (NEU_CONFIG if self.method == "neugraspnet" else VGN_CONFIG if self.method == "vgn"
                           else self.model.metadata["config"] if self.method == "graspnet" else {
                               "wrapper": "frozen DBSCAN + full-scene collision + GraspGen-to-VGN TCP",
                               "fixed_source": extraction["graspgen"]["source"],
                               "isaac_mapping": "calibrated post-map only: preserve raw GG base pose; local yaw +90 degrees; base-to-sim-TCP +0.062 m",
                               "historical_mapping": "local yaw -90 degrees; base-to-output +0.10527314 m; physically misaligned with Panda mesh"}),
                "input_frame": "[0,0.3]^3 world metres; camera_extrinsic workspace->camera",
                "output_frame": "world Panda simulator TCP",
                "adaptation": {"depth_views": 1, "tsdf_source": "frozen NeuGraspNet TSDFVolume",
                               "workspace_size_expression": "6 * 0.05 metres (exact binary float); literal 0.3 changes TSDF120 point bytes",
                               "cloud_gate": "exact float64 shape/order/bytes SHA256; all native methods consume original request points",
                               "neugraspnet_virtual_views": "six virtual extrinsics neural-rendered from same single-view TSDF; extra depth slots return frozen input depth and are unused; no extra scene/GT observations",
                               "crop_lower_m": CROP_LOWER.tolist(), "crop_upper_m": CROP_UPPER.tolist()}}

    def _perception(self, data):
        import open3d as o3d
        from neugraspnet.src.utils.perception import CameraIntrinsic, TSDFVolume
        from neugraspnet.src.utils.transform import Transform
        intrinsic = CameraIntrinsic(640, 480, data.K[0, 0], data.K[1, 1], data.K[0, 2], data.K[1, 2])
        extrinsic = Transform.from_matrix(data.extrinsic)
        resolutions = (64, 120) if self.method == "neugraspnet" else (40, 120) if self.method == "vgn" else (120,)
        volumes = {}
        sync(self.torch)
        started = time.perf_counter()
        for resolution in resolutions:
            volume = TSDFVolume(data.size, resolution)
            volume.integrate(data.depth, intrinsic, extrinsic)
            volumes[resolution] = volume
        pc = volumes[120].get_cloud().crop(o3d.geometry.AxisAlignedBoundingBox(CROP_LOWER, CROP_UPPER))
        sync(self.torch)
        return volumes, pc, time.perf_counter() - started

    def plan(self, request):
        data = request_data(request)
        seed_native(data.seed, self.torch)
        volumes, pc, perception_s = self._perception(data)
        points = np.asarray(pc.points)
        reconstructed = array_identity(points)
        provided = array_identity(data.points)
        # Strict historical frontend: every predictor receives the same 120-grid cropped cloud.
        # The old SIZE expression is 6 * 0.05, not the distinct float literal 0.3.
        # With that exact value, frozen bank cloud bytes reproduce exactly.
        if provided != reconstructed:
            raise ValueError("provided cloud bytes differ from frozen TSDF120 cropped cloud")
        cloud_gate = {"provided": provided, "reconstructed": reconstructed,
                      "exact_sha256": True,
                      "native_points": "provided_request_array"}
        if len(points) == 0:
            grasps, native_s, diagnostics = [], 0.0, {"empty_cloud": True}
        elif self.method == "graspnet":
            native = self.model.plan({"seed": data.seed, "size": data.size,
                                      "pts": points, "camera_extrinsic": data.extrinsic})
            grasps, native_s, diagnostics = native["grasps"], float(native["t_plan"]), native["diagnostics"]
        elif self.method == "graspgen":
            from legacy_graspgen import grasp_to_dict
            from calibrated_isaac_mapping import legacy_vgn_pose_to_panda_sim_tcp
            sync(self.torch)
            native_start = time.perf_counter()
            poses, scores, internal_s = self.model.plan(points)
            sync(self.torch)
            native_s = time.perf_counter() - native_start
            calibrated_poses = legacy_vgn_pose_to_panda_sim_tcp(poses) if len(poses) else []
            grasps = [grasp_to_dict(pose, score) for pose, score in zip(calibrated_poses, scores)]
            diagnostics = {"input_points": len(points), "wrapper_internal_s": float(internal_s),
                           "frame_mapping": "historical wrapper output post-mapped to identical Panda collision assembly; base->sim TCP +0.062 m, local yaw +90 degrees",
                           "legacy_poses": array_identity(np.asarray(poses)),
                           "calibrated_poses": array_identity(np.asarray(calibrated_poses)),
                           "calibration_helper_sha256": file_sha256(HERE / "calibrated_isaac_mapping.py"),
                           "base_to_sim_tcp_m": 0.062, "calibrated_local_yaw_deg": 90}
        elif self.method == "vgn":
            from legacy_vgn import GridVolume
            import open3d as o3d
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points)
            sync(self.torch)
            native_start = time.perf_counter()
            gs, scores, internal_s = self.model(SimpleNamespace(tsdf=GridVolume(volumes[40].get_grid(), data.size), pc=cloud))
            sync(self.torch)
            native_s = time.perf_counter() - native_start
            grasps = [{"R": g.pose.rotation.as_matrix().tolist(), "t": g.pose.translation.tolist(),
                       "width": float(g.width), "score": float(score)} for g, score in zip(gs, scores)]
            diagnostics = {"input_points": len(points), "detector_internal_s": float(internal_s)}
        else:
            import open3d as o3d
            sim = SingleViewGeometrySim(data.depth)
            native_pc = o3d.geometry.PointCloud()
            native_pc.points = o3d.utility.Vector3dVector(data.points)
            sync(self.torch)
            native_start = time.perf_counter()
            gs, scores, unseen, internal_s = self.model(SimpleNamespace(tsdf=volumes[64], pc=native_pc),
                                                          sim=sim, seed=data.seed)
            sync(self.torch)
            native_s = time.perf_counter() - native_start
            if sim.camera.render_calls != 6:
                raise RuntimeError("NeuGraspNet virtual camera call count changed from frozen six")
            grasps = [{"R": g.pose.rotation.as_matrix().tolist(), "t": g.pose.translation.tolist(),
                       "width": float(g.width), "score": float(score)} for g, score in zip(gs, scores)]
            diagnostics = {"input_points": len(points), "virtual_camera_calls": sim.camera.render_calls,
                           "detector_internal_s": float(internal_s), "unseen_flags_count": len(unseen)}
        diagnostics["cloud_gate"] = cloud_gate
        answer = {"ok": True, "method": self.method, "request_id": data.request_id,
                  "grasps": grasps, "native_plan_s": float(native_s),
                  "baseline_perception_s": float(perception_s), "metadata": diagnostics,
                  "request_raw_array_hashes": data.raw_hashes,
                  "request_payload_sha256": payload_sha256(data.raw_hashes, data.size, data.seed, data.request_id),
                  "identity_sha256": self.identity["identity_sha256"]}
        answer["response_sha256"] = json_sha256(answer)
        record = {"request_id": data.request_id, "method": self.method,
                  "seed": data.seed, "size": data.size, "raw_arrays": data.raw_hashes,
                  "request_payload_sha256": answer["request_payload_sha256"],
                  "cloud_gate": cloud_gate, "response_sha256": answer["response_sha256"],
                  "native_plan_s": answer["native_plan_s"], "baseline_perception_s": answer["baseline_perception_s"]}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=tuple(SOURCE_ROOTS), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="GraspGen uses its YAML in the same directory as both checkpoints")
    parser.add_argument("--source-root", type=Path, required=True,
                        help="explicit isolated build source root for the selected method")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    planner = NativePlanner(args)
    with Listener(("localhost", args.port), authkey=protocol_authkey()) as listener:
        ready = {"ready": True, "port": args.port, "identity_sha256": planner.identity["identity_sha256"],
                 "identity": planner.identity}
        temp = planner.output / "ready.json.tmp"
        temp.write_text(json.dumps(ready, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, planner.output / "ready.json")
        while True:
            connection = listener.accept()
            try:
                request = connection.recv()
                if isinstance(request, dict) and request.get("cmd") == "ping":
                    connection.send({"ok": True, **planner.identity})
                elif isinstance(request, dict) and request.get("cmd") == "plan":
                    connection.send(planner.plan(request))
                else:
                    raise ValueError("supported commands are ping and plan")
            except EOFError:
                pass
            except Exception:
                error = traceback.format_exc()
                try:
                    connection.send({"error": error})
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                connection.close()


if __name__ == "__main__":
    main()

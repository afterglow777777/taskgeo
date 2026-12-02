"""Authenticated RPC adapter for the two frozen EquiGIGA layout checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from contract import (SCHEMA, array_identity, camera_from_model,
                     model_pose_to_world, simulator_tcp_to_contact_patch)
from rpc import serve_worker

MODEL_SIZE = 6 * 0.05
RESOLUTION = 40


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _layout(scene_id: str) -> str:
    parts = scene_id.lower().replace("\\", "/").split("/")
    layouts = {p for p in parts if p in ("pile", "packed")}
    if len(layouts) != 1:
        raise ValueError(f"scene_id must identify exactly one EquiGIGA layout: {scene_id!r}")
    return layouts.pop()


def _camera_intrinsic(K: np.ndarray):
    # EquiGIGA's TSDFVolume.integrate reads these named fields, then constructs
    # its own Open3D PinholeCameraIntrinsic internally.
    return SimpleNamespace(width=640, height=480, fx=float(K[0, 0]),
                           fy=float(K[1, 1]), cx=float(K[0, 2]),
                           cy=float(K[1, 2]))


def _volume_grid(tsdf) -> np.ndarray:
    # Open3D 0.19 ExtractVoxelGrid writes an unordered_map from an OpenMP loop.
    # Read the dense TSDF instead, with the identical native selection and color
    # mapping. UniformTSDFVolume's default origin is zero, covering [0,size]^3.
    values = np.asarray(tsdf._volume.extract_volume_tsdf())
    if values.shape != (RESOLUTION ** 3, 2):
        raise ValueError("unexpected Open3D TSDF layout")
    distance, weight = values[:, 0], values[:, 1]
    cutoff = float(np.float32(0.98))
    selected = (weight != 0.) & (distance < cutoff) & (distance >= -cutoff)
    grid = np.zeros(RESOLUTION ** 3, dtype=np.float32)
    grid[selected] = (distance[selected] + 1.) * 0.5
    return grid.reshape(1, RESOLUTION, RESOLUTION, RESOLUTION)


def _build_handler(planners: dict[str, object], layout_identity: dict[str, dict],
                   Transform, Rotation, TSDFVolume):
    def infer(observation):
        if observation.world_from_model is None:
            raise ValueError("explicit world_from_model transform is required")
        layout = _layout(observation.scene_id)
        planner = planners[layout]
        # This is the frozen EquiGIGA single-view Open3D TSDF path: original depth,
        # calibrated pinhole K, and the camera-to-volume extrinsic; no cloud fitting.
        camera_model = camera_from_model(observation.world_from_camera,
                                         observation.world_from_model)
        tsdf = TSDFVolume(MODEL_SIZE, RESOLUTION)
        intrinsic = _camera_intrinsic(observation.K)
        tic = time.perf_counter()
        tsdf.integrate(observation.depth_m, intrinsic, Transform.from_matrix(camera_model))
        tsdf_s = time.perf_counter() - tic
        cache = {}
        def get_grid_once():
            if "grid" not in cache:
                cache["grid"] = _volume_grid(tsdf)
            return cache["grid"]
        tsdf.get_grid = get_grid_once
        tic = time.perf_counter()
        tsdf_grid = tsdf.get_grid()
        tsdf_grid_s = time.perf_counter() - tic
        if not np.isfinite(tsdf_grid).all():
            raise ValueError("EquiGIGA TSDF contains non-finite values")

        # The official planner permutes candidates with NumPy when best=False.
        # Bind that existing ordering to the protocol seed without changing its policy.
        np.random.seed(observation.seed % (2**32))
        state = SimpleNamespace(tsdf=tsdf, pc=None)
        tic = time.perf_counter()
        grasps, scores, native_plan_s = planner(state)
        total_native_s = time.perf_counter() - tic
        if len(grasps) != len(scores):
            raise RuntimeError("EquiGIGA returned mismatched grasp and score counts")
        candidates = []
        for i, (grasp, score) in enumerate(zip(grasps, scores)):
            R_model_tcp = grasp.pose.rotation.as_matrix()
            t_model_tcp = np.asarray(grasp.pose.translation, dtype=np.float64)
            R_root_tcp, t_root_tcp = model_pose_to_world(
                R_model_tcp, t_model_tcp, observation.world_from_model)
            R_root_patch, t_root_patch = simulator_tcp_to_contact_patch(
                R_root_tcp, t_root_tcp)
            candidates.append({"R": R_root_patch, "t": t_root_patch,
                               "width": float(grasp.width), "score": float(score)})
        metadata = {
            "native_method": "equigiga",
            "layout": layout,
            "selected_checkpoint": layout_identity[layout],
            "native_model_load_s": getattr(planner, "_codex_load_s", None),
            "tsdf_single_view_s": tsdf_s,
            "native_plan_s": float(native_plan_s),
            "native_call_wall_s": total_native_s,
            "tsdf_grid_s": tsdf_grid_s,
            "native_candidate_count": len(candidates),
            "tsdf_grid": array_identity(tsdf_grid),
            "tsdf_origin_m": [0., 0., 0.],
            "tsdf_extraction": "dense native TSDF with identical ExtractVoxelGrid mask/color",
            "capture_cloud_identity": observation.input_identity()["points_world_m"],
            "rgb_transmitted": True,
            "rgb_consumed_by_native_method": False,
            "native_frame": "EquiGIGA VGNImplicit Panda simulated TCP; source simulation.py T_body_tcp",
            "candidate_seed": observation.seed,
        }
        return candidates, metadata
    return infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--authkey-file", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--pile-checkpoint", required=True, type=Path)
    parser.add_argument("--packed-checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    key = args.authkey_file.read_bytes()
    if len(key) < 16:
        raise ValueError("authkey file must contain at least 16 bytes")
    args.source_root = args.source_root.resolve(strict=True)
    args.pile_checkpoint = args.pile_checkpoint.resolve(strict=True)
    args.packed_checkpoint = args.packed_checkpoint.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source_root))

    import torch
    import open3d as o3d
    from model.grasp_planner import VGNImplicit
    from utils.perception import TSDFVolume
    from utils.transform import Transform, Rotation

    if not torch.cuda.is_available():
        raise RuntimeError("EquiGIGA worker requires CUDA; refusing an implicit CPU fallback")
    checkpoints = {"pile": args.pile_checkpoint, "packed": args.packed_checkpoint}
    planners, layout_identity = {}, {}
    for layout, checkpoint in checkpoints.items():
        tic = time.perf_counter()
        planner = VGNImplicit(str(checkpoint), "equi_giga", best=False,
                              force_detection=False, qual_th=0.1,
                              out_th=0.1, visualize=False, resolution=RESOLUTION)
        planner._codex_load_s = time.perf_counter() - tic
        planner.net.eval()
        planners[layout] = planner
        layout_identity[layout] = {"path": str(checkpoint), "bytes": checkpoint.stat().st_size,
                                   "sha256": _sha256(checkpoint)}
    source_files = [args.source_root / "model/grasp_planner.py",
                    args.source_root / "utils/perception.py",
                    args.source_root / "experiment/simulation.py"]
    identity = {
        "method": "equigiga", "source_root": str(args.source_root),
        "source_sha256": {str(p): _sha256(p) for p in source_files},
        "checkpoints_by_layout": layout_identity,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "workspace_size_m": MODEL_SIZE, "resolution": RESOLUTION,
        "planner_defaults": {"best": False, "force_detection": False,
                             "qual_th": 0.1, "out_th": 0.1},
        "rpc_schema": SCHEMA, "rpc_frame": "panda_contact_patch_v1",
        "rgb_transmitted": True, "rgb_used_by_native_method": False,
        "candidate_frame_bridge": "official simulated Panda TCP to measured contact patch",
        "worker_sha256": _sha256(Path(__file__)),
        "tsdf_origin_m": [0., 0., 0.],
        "tsdf_grid_extraction": "native dense TSDF, exact native voxel mask and color mapping",
    }
    handler = _build_handler(planners, layout_identity, Transform, Rotation, TSDFVolume)
    serve_worker("equigiga", ("127.0.0.1", args.port), key, handler, identity,
                 error_log=str(args.out / "rpc_errors.log"))


if __name__ == "__main__":
    main()

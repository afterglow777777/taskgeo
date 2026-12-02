"""Authenticated RPC adapter for the frozen ICG-Net checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from contract import (MAX_CONTACT_OPENING_M, SCHEMA, array_identity,
                      camera_from_model, world_to_model_points)
from rpc import serve_worker

MODEL_SIZE = 6 * 0.05
ICG_NATIVE_TO_PATCH_Z_M = 0.045
PGI_FROM_PANDA = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]], dtype=np.float64)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _remap_official_state_dict(state_dict: dict) -> dict:
    """Apply exactly the prefix migrations in ICG-Net's official loader."""
    replacements = (
        ("model.", ""),
        ("backbone.", "feature_volume.sparse_feature_extractor."),
        ("dense_extractor.", "feature_volume.dense_extractor."),
        ("dense_graps_interpolations", "grasp_feature_interpolator.dense_interpolations"),
        ("point_interpolation_grasp", "grasp_feature_interpolator.point_interpolations"),
        ("grasp_out_mlp", "grasp_feature_interpolator.out_mlp"),
        ("dense_occ_interpolations", "occupancy_feature_interpolator.dense_interpolations"),
        ("point_interpolation_occ", "occupancy_feature_interpolator.point_interpolations"),
        ("occ_out_mlp", "occupancy_feature_interpolator.out_mlp"),
    )
    result = dict(state_dict)
    for old, new in replacements:
        changed = {}
        for key in list(result):
            if key.startswith(old):
                new_key = new + key[len(old):]
                if new_key in result or new_key in changed:
                    raise RuntimeError(f"checkpoint key remap collision: {key} -> {new_key}")
                changed[new_key] = result.pop(key)
        result.update(changed)
    return result


def native_pose_to_contact_patch(R_model_native, t_model_native, world_from_model):
    """Map ICG's documented gripper-origin pose to the shared Panda patch frame.

    ICG's decoder places its origin 45 mm behind the centered finger-contact
    plane. The Panda and ICG hand axes share the y-width and +z-finger directions;
    this mapping uses that source geometry and the calibrated Panda patch axes.
    It is not the generic simulator-TCP offset.
    """
    Rm = np.asarray(R_model_native, dtype=np.float64)
    tm = np.asarray(t_model_native, dtype=np.float64)
    Twm = np.asarray(world_from_model, dtype=np.float64)
    if Rm.shape != (3, 3) or tm.shape != (3,) or Twm.shape != (4, 4):
        raise ValueError("invalid ICG pose or world_from_model shape")
    if not np.isfinite(Rm).all() or not np.isfinite(tm).all() or not np.isfinite(Twm).all():
        raise ValueError("ICG pose must be finite")
    Rroot_raw = Twm[:3, :3] @ Rm
    singular_values = np.linalg.svd(Rroot_raw, compute_uv=False)
    if not np.isfinite(singular_values).all() or singular_values[-1] <= 1e-8:
        raise ValueError("ICG rotation matrix is degenerate")
    # The official ICG visualizer consumes these matrices through
    # scipy.spatial.transform.Rotation.from_matrix(...).as_quat(); use the same
    # projection semantics instead of rejecting its finite non-orthogonal output.
    from scipy.spatial.transform import Rotation
    Rroot = Rotation.from_matrix(Rroot_raw).as_matrix()
    residual = float(np.linalg.norm(Rroot_raw - Rroot, ord="fro"))
    troot = Twm[:3, :3] @ tm + Twm[:3, 3]
    Rpatch = Rroot @ PGI_FROM_PANDA.T
    tpatch = troot + Rroot @ np.array([0., 0., ICG_NATIVE_TO_PATCH_Z_M])
    return Rpatch, tpatch, residual


def _set_request_seed(seed: int, torch) -> None:
    seed = int(seed) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def _camera_position_in_model(world_from_camera, world_from_model) -> np.ndarray:
    """Return camera origin in model coordinates (not model origin in camera)."""
    return np.linalg.inv(camera_from_model(world_from_camera, world_from_model))[:3, 3]


def _execution_width(width: float) -> tuple[float, bool]:
    """Map only ICG's exact float32 nominal full-open command to this Panda hand."""
    value = float(width)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("ICG width must be finite and positive")
    if np.float32(value) == np.float32(0.08):
        return MAX_CONTACT_OPENING_M, True
    return value, False


def _load_model(source_root: Path, config_path: Path, checkpoint_path: Path, torch):
    if _sha256(checkpoint_path) != "84c7147ace19ff9ad5ee81217dedf22318e1acd743558ccc3c39e8763ae38ffb":
        raise ValueError("ICG checkpoint bytes differ from the pinned historical artifact")
    sys.path.insert(0, str(source_root))
    from omegaconf import OmegaConf
    from icg_net import get_model

    cfg = OmegaConf.load(str(config_path))
    # Build the official model/factory settings without invoking its permissive
    # checkpoint helper, then load the same official state dict with strict=True.
    cfg.general.checkpoint = None
    model = get_model(cfg, device="cuda")
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise TypeError("ICG checkpoint does not contain a state_dict")
    state = _remap_official_state_dict(payload["state_dict"])
    shared = model.model.interpolation_fn
    if (model.model.grasp_feature_interpolator.sparse_interpolator is not shared or
            model.model.occupancy_feature_interpolator.sparse_interpolator is not shared):
        raise RuntimeError("ICG shared interpolation module aliases no longer match the audited source")
    alias_receipt = {"unique_parameter_count": 0, "recovered_alias_count": 0,
                     "aliases": [], "loader": "strict_true_after_expanding_checkpoint_shared_module_aliases"}
    for name, parameter in shared.named_parameters():
        if not name.startswith("pointnet."):
            continue
        source_key = f"interpolation_fn.{name}"
        if source_key not in state:
            raise RuntimeError(f"pinned ICG checkpoint lacks trained shared parameter {source_key}")
        source_tensor = state[source_key]
        if tuple(source_tensor.shape) != tuple(parameter.shape):
            raise RuntimeError(f"ICG shared parameter shape mismatch for {source_key}")
        alias_receipt["unique_parameter_count"] += 1
        for owner in ("grasp_feature_interpolator", "occupancy_feature_interpolator"):
            alias_key = f"{owner}.sparse_interpolator.{name}"
            if alias_key in state:
                if tuple(state[alias_key].shape) != tuple(source_tensor.shape) or not torch.equal(state[alias_key], source_tensor):
                    raise RuntimeError(f"checkpoint contains conflicting shared ICG alias {alias_key}")
            else:
                state[alias_key] = source_tensor
                alias_receipt["recovered_alias_count"] += 1
            alias_receipt["aliases"].append({"source_key": source_key, "alias_key": alias_key,
                                               "shape": list(source_tensor.shape),
                                               "tensor_sha256": hashlib.sha256(
                                                   source_tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes()
                                               ).hexdigest()})
    if alias_receipt["unique_parameter_count"] != 9 or alias_receipt["recovered_alias_count"] != 18:
        raise RuntimeError("ICG shared PointNet alias mapping differs from the audited 9-to-18 layout")
    inference_state_keys = set(model.model.state_dict())
    ignored_training_only = sorted(set(state) - inference_state_keys)
    if ignored_training_only != ["criterion.empty_weight"]:
        raise RuntimeError(f"unexpected ICG checkpoint keys outside inference model: {ignored_training_only}")
    for key in ignored_training_only:
        state.pop(key)
    missing_inference = sorted(inference_state_keys - set(state))
    if missing_inference:
        raise RuntimeError(f"ICG inference checkpoint is incomplete after alias completion: {missing_inference}")
    alias_receipt["ignored_training_only_checkpoint_keys"] = ignored_training_only
    incompat = model.model.load_state_dict(state, strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError("strict ICG checkpoint load returned incompatible keys")
    for item in alias_receipt["aliases"]:
        loaded = model.model.state_dict()[item["alias_key"]].detach().cpu().contiguous()
        source = model.model.state_dict()[item["source_key"]].detach().cpu().contiguous()
        if not torch.equal(loaded, source):
            raise RuntimeError(f"strict ICG alias value mismatch after load: {item['alias_key']}")
    model.eval()
    return model, len(state), alias_receipt


def _build_handler(model, torch, o3d, load_s: float, capture_native_output=None):
    def infer(observation):
        if observation.world_from_model is None:
            raise ValueError("explicit world_from_model transform is required")
        tic = time.perf_counter()
        world_from_model = observation.world_from_model
        model_points = world_to_model_points(observation.points_world_m, world_from_model)
        if not len(model_points):
            raise ValueError("ICG-Net requires nonempty observed point cloud")
        camera_model = camera_from_model(observation.world_from_camera, world_from_model)
        camera_model_position = _camera_position_in_model(observation.world_from_camera,
                                                          world_from_model)

        # Match the official scripts/show.py point preparation: estimate and
        # orient normals, 1 mm voxelization, radius-outlier removal, then 3 mm
        # grasp-point voxelization. The encoder still receives the full cloud.
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(model_points)
        cloud.estimate_normals()
        cloud.orient_normals_towards_camera_location(camera_model_position)
        down = cloud.voxel_down_sample(voxel_size=0.001)
        down, _ = down.remove_radius_outlier(nb_points=15, radius=0.005)
        down = down.voxel_down_sample(voxel_size=0.003)
        if len(down.points) < 2:
            raise ValueError("ICG-Net grasp cloud has fewer than two points after official filtering")
        coords = torch.from_numpy(np.asarray(cloud.points).astype(np.float32, copy=True)).cuda()
        normals = torch.from_numpy(np.asarray(cloud.normals).astype(np.float32, copy=True)).cuda()
        grasp_pts_np = np.asarray(down.points).astype(np.float32, copy=True)
        grasp_normals_np = np.asarray(down.normals).astype(np.float32, copy=True)
        grasp_pts = torch.from_numpy(grasp_pts_np).cuda()
        grasp_normals = torch.from_numpy(grasp_normals_np).cuda()

        _set_request_seed(observation.seed, torch)
        call_start = time.perf_counter()
        with torch.no_grad():
            prediction = model(
                coords, normals=normals, grasp_pts=grasp_pts,
                grasp_normals=grasp_normals, return_meshes=False,
                return_scene_grasps=True, camera_pos=camera_model_position,
            )
            if capture_native_output is not None:
                capture_native_output(prediction)
            torch.cuda.synchronize()
        native_call_s = time.perf_counter() - call_start
        scene_grasps = prediction.scene_grasp_poses
        if scene_grasps is None:
            raise RuntimeError("ICG-Net omitted scene_grasp_poses")
        if isinstance(scene_grasps, (list, tuple)) and len(scene_grasps) == 0:
            # The source returns [] when no affordance survives its native
            # filtering. This is a valid model result; exceptions and malformed
            # nonempty structures still fail loudly.
            scene_grasps = None
            arrays = [np.empty((0, 3, 3), dtype=np.float32),
                      np.empty((0, 3), dtype=np.float32),
                      np.empty((0,), dtype=np.float32),
                      np.empty((0,), dtype=np.float32),
                      np.empty((0,), dtype=np.int64)]
        else:
            if not isinstance(scene_grasps, (list, tuple)) or len(scene_grasps) != 5:
                raise RuntimeError("ICG-Net returned malformed scene_grasp_poses")
            arrays = [x.detach().cpu().numpy() for x in scene_grasps]
        if scene_grasps is not None:
            rotations, translations, scores, widths, instance_ids = arrays
            n = len(scores)
            if not all(len(x) == n for x in arrays):
                raise RuntimeError("ICG-Net returned mismatched grasp arrays")
        else:
            rotations, translations, scores, widths, instance_ids = arrays
        n = len(scores)
        candidates = []
        residuals = []
        full_open_command_count = 0
        for i in range(n):
            Rpatch, tpatch, residual = native_pose_to_contact_patch(
                rotations[i], translations[i], world_from_model)
            residuals.append(residual)
            execution_width, is_full_open = _execution_width(widths[i])
            full_open_command_count += int(is_full_open)
            candidates.append({"R": Rpatch, "t": tpatch,
                               "width": execution_width, "score": float(scores[i])})
        return candidates, {
            "native_method": "icgnet",
            "native_model_load_s": load_s,
            "native_call_wall_s": native_call_s,
            "preprocess_wall_s": call_start - tic,
            "native_candidate_count": n,
            "native_frame": "ICGNet source gripper origin; +45 mm local-z to centered Panda contact patch",
            "native_to_patch_rotation_projection_max_frobenius_residual": max(residuals, default=0.0),
            "native_width_semantics": "ICG predicted width*11.5 plus slack, clipped by source at nominal 0.08 m; exact float32 nominal full-open command maps to measured Panda aperture",
            "native_width_min_m": float(np.min(widths)) if n else None,
            "native_width_max_m": float(np.max(widths)) if n else None,
            "nominal_full_open_command_count": full_open_command_count,
            "nominal_full_open_command_mapped_to_panda_aperture_m": MAX_CONTACT_OPENING_M,
            "native_instance_ids": [int(x) for x in instance_ids],
            "encoder_point_count": int(len(model_points)),
            "grasp_point_count": int(len(grasp_pts_np)),
            "grasp_normals_identity": array_identity(grasp_normals_np),
            "rgb_transmitted": True,
            "rgb_consumed_by_native_method": False,
            "candidate_seed": observation.seed,
        }
    return infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--authkey-file", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    key = args.authkey_file.read_bytes()
    if len(key) < 16:
        raise ValueError("authkey file must contain at least 16 bytes")
    args.source_root = args.source_root.resolve(strict=True)
    args.config = args.config.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    import open3d as o3d
    if not torch.cuda.is_available():
        raise RuntimeError("ICG-Net requires CUDA; refusing implicit CPU fallback")
    load_start = time.perf_counter()
    model, loaded_tensor_count, alias_receipt = _load_model(args.source_root, args.config, args.checkpoint, torch)
    load_s = time.perf_counter() - load_start
    source_relpaths = (
        "icg_net/icg_net.py", "icg_net/model/icgnet.py", "icg_net/utils/grasps.py",
        "icg_net/utils/checkpoint.py", "icg_net/typing/types.py", "scripts/show.py",
        "data_collection/src/vgn/simulation.py",
    )
    source_hashes = {str(args.source_root / rel): _sha256(args.source_root / rel)
                     for rel in source_relpaths}
    identity = {
        "method": "icgnet", "source_root": str(args.source_root),
        "source_sha256": source_hashes,
        "config": {"path": str(args.config), "sha256": _sha256(args.config)},
        "checkpoint": {"path": str(args.checkpoint), "bytes": args.checkpoint.stat().st_size,
                       "sha256": _sha256(args.checkpoint), "strict_tensor_count": loaded_tensor_count,
                       "shared_pointnet_alias_completion": alias_receipt},
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0), "model_workspace_size_m": MODEL_SIZE,
        "rpc_schema": SCHEMA, "rpc_frame": "panda_contact_patch_v1",
        "factory": "official get_model(config, device='cuda') inference defaults",
        "native_frame_bridge": "source gripper origin to centered contact patch by +45 mm local z",
        "rgb_transmitted": True, "rgb_used_by_native_method": False,
        "worker_sha256": _sha256(Path(__file__)),
    }
    serve_worker("icgnet", ("127.0.0.1", args.port), key,
                 _build_handler(model, torch, o3d, load_s), identity,
                 error_log=str(args.out / "rpc_errors.log"))


if __name__ == "__main__":
    main()

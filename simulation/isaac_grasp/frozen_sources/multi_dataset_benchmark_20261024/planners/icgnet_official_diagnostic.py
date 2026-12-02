"""Diagnostic-only ICG-Net forward under the official permissive checkpoint loader.

This is not a production worker and must not be registered or used for scores.
It records the initialized missing tensors and compares one fixed input against
the same loaded model with only those tensors zeroed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from contract import Observation, SCHEMA, camera_from_model, world_to_model_points
from icgnet_worker import (_camera_position_in_model, _remap_official_state_dict,
                           _set_request_seed)

EXPECTED_CHECKPOINT_SHA = "84c7147ace19ff9ad5ee81217dedf22318e1acd743558ccc3c39e8763ae38ffb"
INIT_SEED = 731091


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_identity(tensor, torch):
    raw = tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(raw).hexdigest()}


def capture_tensor_tree(value, torch):
    if torch.is_tensor(value):
        return [value.detach().float().cpu().numpy().copy()]
    if isinstance(value, (tuple, list)):
        out = []
        for item in value:
            out.extend(capture_tensor_tree(item, torch))
        return out
    if isinstance(value, dict):
        out = []
        for key in sorted(value):
            out.extend(capture_tensor_tree(value[key], torch))
        return out
    return []


def candidate_arrays(candidates):
    n = len(candidates)
    return {
        "R": np.stack([np.asarray(c["R"], dtype=np.float64) for c in candidates]) if n else np.empty((0, 3, 3)),
        "t": np.stack([np.asarray(c["t"], dtype=np.float64) for c in candidates]) if n else np.empty((0, 3)),
        "width": np.asarray([c["width"] for c in candidates], dtype=np.float64),
        "score": np.asarray([c["score"] for c in candidates], dtype=np.float64),
    }


def compare_arrays(a, b):
    result = {"same_shape": {k: list(a[k].shape) == list(b[k].shape) for k in a}}
    result["max_abs_delta"] = {}
    for key in a:
        if a[key].shape != b[key].shape or a[key].size == 0:
            result["max_abs_delta"][key] = None
        elif np.isfinite(a[key]).all() and np.isfinite(b[key]).all():
            result["max_abs_delta"][key] = float(np.max(np.abs(a[key] - b[key])))
        else:
            result["max_abs_delta"][key] = None
    result["exact_equal"] = all(result["same_shape"].values()) and all(
        np.array_equal(a[k], b[k], equal_nan=True) for k in a)
    return result


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input-npz", type=Path, required=True)
    p.add_argument("--input-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for name in ("source_root", "config", "checkpoint", "input_npz", "input_json"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt_path = args.out / "OFFICIAL_LOADER_DIAGNOSTIC.json"
    receipt = {
        "status": "started", "method": "icgnet",
        "classification": "diagnostic_only_not_formal_or_score_eligible",
        "official_loader_semantics": "get_model(config, device='cuda') and official missing-key fill; no source/model math changes",
        "checkpoint": {"path": str(args.checkpoint), "bytes": args.checkpoint.stat().st_size,
                       "sha256": sha256_file(args.checkpoint),
                       "expected_sha256": EXPECTED_CHECKPOINT_SHA},
        "input": {"npz_path": str(args.input_npz), "npz_sha256": sha256_file(args.input_npz),
                  "metadata_path": str(args.input_json), "metadata_sha256": sha256_file(args.input_json)},
        "initialization_seed": INIT_SEED,
    }
    try:
        if receipt["checkpoint"]["sha256"] != EXPECTED_CHECKPOINT_SHA:
            raise ValueError("checkpoint bytes do not match the pinned official artifact")
        import torch
        import open3d as o3d
        from omegaconf import OmegaConf
        if str(args.source_root) not in sys.path:
            sys.path.insert(0, str(args.source_root))
        from icg_net import get_model

        if not torch.cuda.is_available():
            raise RuntimeError("diagnostic requires CUDA; refusing CPU fallback")
        args.source_root = args.source_root.resolve(strict=True)
        # Match official get_model(config) behavior. PyTorch 2.8's default
        # weights_only=True rejects this trusted, hash-pinned Lightning file;
        # temporarily restore the official loader's historical full-load behavior.
        cfg = OmegaConf.load(str(args.config))
        cfg.general.checkpoint = str(args.checkpoint)
        random.seed(INIT_SEED)
        np.random.seed(INIT_SEED)
        torch.manual_seed(INIT_SEED)
        torch.cuda.manual_seed_all(INIT_SEED)
        original_torch_load = torch.load

        def trusted_hash_pinned_load(*load_args, **load_kwargs):
            load_kwargs.setdefault("weights_only", False)
            return original_torch_load(*load_args, **load_kwargs)

        torch.load = trusted_hash_pinned_load
        load_start = time.perf_counter()
        try:
            model = get_model(cfg, device="cuda")
        finally:
            torch.load = original_torch_load
        torch.cuda.synchronize()
        load_s = time.perf_counter() - load_start

        # Compare actual official checkpoint tensors to the loaded official model.
        payload = original_torch_load(str(args.checkpoint), map_location="cpu", weights_only=False)
        checkpoint_state = _remap_official_state_dict(payload["state_dict"])
        model_state = model.model.state_dict()
        missing = sorted(set(model_state) - set(checkpoint_state))
        unexpected = sorted(set(checkpoint_state) - set(model_state))
        shape_mismatch = [
            {"name": key, "checkpoint_shape": list(checkpoint_state[key].shape),
             "model_shape": list(model_state[key].shape)}
            for key in sorted(set(model_state) & set(checkpoint_state))
            if tuple(model_state[key].shape) != tuple(checkpoint_state[key].shape)
        ]
        missing_state = {key: tensor_identity(model_state[key], torch) for key in missing}
        all_state = {key: tensor_identity(value, torch) for key, value in sorted(model_state.items())}
        source_relpaths = (
            "icg_net/icg_net.py", "icg_net/model/icgnet.py", "icg_net/model/interpolation/interpolator.py",
            "icg_net/utils/grasps.py", "icg_net/utils/checkpoint.py", "icg_net/typing/types.py",
            "scripts/show.py",
        )
        source_hashes = {rel: sha256_file(args.source_root / rel) for rel in source_relpaths}
        bundle_manifest = args.checkpoint.parent.parent / "bundle_manifest.json"
        receipt.update({
            "model": {"source_root": str(args.source_root), "source_sha256": source_hashes,
                      "source_bundle_manifest_sha256": sha256_file(bundle_manifest) if bundle_manifest.is_file() else None,
                      "config_sha256": sha256_file(args.config),
                      "torch": torch.__version__, "cuda": torch.version.cuda,
                      "gpu": torch.cuda.get_device_name(0), "official_load_wall_s": load_s},
            "state_audit": {"model_state_tensor_count": len(model_state),
                            "checkpoint_state_tensor_count": len(checkpoint_state),
                            "missing_keys": missing, "missing_count": len(missing),
                            "unexpected_keys": unexpected, "shape_mismatch": shape_mismatch,
                            "missing_initialized_tensor_identities": missing_state,
                            "all_loaded_model_state_tensor_identities": all_state,
                            "checkpoint_contains_missing_keys": not bool(missing)},
        })
        if shape_mismatch:
            raise RuntimeError("official loader accepted shape mismatches; diagnostic refuses to continue")

        with np.load(args.input_npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        details = json.loads(args.input_json.read_text(encoding="utf-8"))
        Twc = np.eye(4, dtype=np.float64)
        Twc[:3, :3] = arrays["R"]
        Twc[:3, 3] = arrays["eye"]
        Twm = np.eye(4, dtype=np.float64)
        Twm[:3, 3] = [0.36, -0.15, -0.0655]
        obs = Observation.from_message({
            "schema": SCHEMA, "request_id": "icgnet-official-loader-diagnostic-egad-packed-000",
            "scene_id": details["scene_id"], "observation_index": 0,
            "seed": int(details["noise_seed"]), "rgb_uint8": arrays["rgb_uint8"],
            "depth_m": arrays["depth_m"], "points_world_m": arrays["points_world_m"],
            "K": arrays["K"], "world_from_camera": Twc, "world_from_model": Twm,
        })
        model_points = world_to_model_points(obs.points_world_m, obs.world_from_model)
        camera_model = camera_from_model(obs.world_from_camera, obs.world_from_model)
        camera_position_model = _camera_position_in_model(obs.world_from_camera,
                                                          obs.world_from_model)
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(model_points)
        cloud.estimate_normals()
        cloud.orient_normals_towards_camera_location(camera_position_model)
        down = cloud.voxel_down_sample(voxel_size=0.001)
        down, _ = down.remove_radius_outlier(nb_points=15, radius=0.005)
        down = down.voxel_down_sample(voxel_size=0.003)
        if len(down.points) < 2:
            raise ValueError("diagnostic input has fewer than two points after official filtering")
        coords = torch.from_numpy(np.asarray(cloud.points).astype(np.float32, copy=True)).cuda()
        normals = torch.from_numpy(np.asarray(cloud.normals).astype(np.float32, copy=True)).cuda()
        grasp_pts = torch.from_numpy(np.asarray(down.points).astype(np.float32, copy=True)).cuda()
        grasp_normals = torch.from_numpy(np.asarray(down.normals).astype(np.float32, copy=True)).cuda()
        captures = {"grasp_feature_interpolator": [], "occupancy_feature_interpolator": []}
        handles = []
        for name in captures:
            module = getattr(model.model, name)
            handles.append(module.register_forward_hook(
                lambda _mod, _inputs, output, key=name: captures[key].extend(capture_tensor_tree(output, torch))))

        def forward_variant(tag):
            for values in captures.values():
                values.clear()
            _set_request_seed(obs.seed, torch)
            start = time.perf_counter()
            with torch.no_grad():
                prediction = model(
                    coords, normals=normals, grasp_pts=grasp_pts,
                    grasp_normals=grasp_normals, return_meshes=False,
                    return_scene_grasps=True, camera_pos=camera_position_model,
                )
            torch.cuda.synchronize()
            raw_grasps = prediction.scene_grasp_poses
            if raw_grasps is None:
                raise RuntimeError("official ICG-Net omitted scene_grasp_poses")
            if not isinstance(raw_grasps, (tuple, list)) or len(raw_grasps) != 5:
                raise RuntimeError("official ICG-Net returned malformed five-tensor scene_grasp_poses")
            rotations, translations, scores, widths, instance_ids = [
                value.detach().cpu().numpy() for value in raw_grasps
            ]
            if not (len(rotations) == len(translations) == len(scores) == len(widths) == len(instance_ids)):
                raise RuntimeError("official ICG-Net returned mismatched scene-grasp tensor lengths")
            np.savez_compressed(args.out / f"{tag}_native_output_tensors.npz",
                                R=rotations, t=translations, score=scores,
                                width=widths, instance_id=instance_ids)
            candidates = [{
                "R": np.asarray(rotations[i], dtype=np.float64),
                "t": np.asarray(translations[i], dtype=np.float64),
                "width": float(widths[i]), "score": float(scores[i]),
            } for i in range(len(scores))]
            arrays_out = candidate_arrays(candidates)
            rot_residuals = [float(np.linalg.norm(r.T @ r - np.eye(3), ord="fro"))
                              for r in arrays_out["R"]]
            dets = [float(np.linalg.det(r)) for r in arrays_out["R"]]
            latents = {name: [
                {"shape": list(a.shape), "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                 "finite": bool(np.isfinite(a).all()),
                 "mean": float(np.mean(a)) if a.size and np.isfinite(a).all() else None,
                 "max_abs": float(np.max(np.abs(a))) if a.size and np.isfinite(a).all() else None}
                for a in values
            ] for name, values in captures.items()}
            np.savez_compressed(args.out / f"{tag}_candidates.npz", **arrays_out)
            return {"candidates": arrays_out, "candidate_count": len(candidates),
                    "metadata": {"output_kind": "raw ICG ModelPredOut.scene_grasp_poses",
                                 "native_rotation_orthogonality_residual_max": max(rot_residuals, default=0.0),
                                 "native_rotation_determinant_min": min(dets, default=None),
                                 "encoder_point_count": int(len(model_points)),
                                 "grasp_point_count": int(len(grasp_pts))},
                    "wall_s": time.perf_counter() - start,
                    "latent_arrays": {k: [np.array(a, copy=True) for a in v] for k, v in captures.items()},
                    "latent_receipt": latents}

        official = forward_variant("official_initialized_missing")
        for handle in handles:
            handle.remove()

        # The official ICGNet passes one shared PointNet module as
        # `interpolation_fn` and aliases it under both FeatureInterpolators.
        # state_dict() exposes both aliases, while named_parameters() deduplicates
        # them and keeps only `interpolation_fn.*` names.
        shared = model.model.interpolation_fn
        pointnet_params = {name: value for name, value in shared.named_parameters()
                           if name.startswith("pointnet.")}
        expected_aliases = {
            f"{owner}.sparse_interpolator.{name}"
            for owner in ("grasp_feature_interpolator", "occupancy_feature_interpolator")
            for name in pointnet_params
        }
        receipt["state_audit"]["missing_shared_pointnet_unique_parameter_count"] = len(pointnet_params)
        receipt["state_audit"]["missing_shared_pointnet_alias_keys"] = sorted(expected_aliases)
        receipt["state_audit"]["missing_state_keys_not_shared_pointnet_aliases"] = sorted(set(missing) - expected_aliases)
        receipt["state_audit"]["shared_pointnet_parameter_identities"] = {
            name: tensor_identity(value, torch) for name, value in sorted(pointnet_params.items())
        }
        if set(missing) != expected_aliases or len(pointnet_params) != 9:
            raise RuntimeError("missing-key set does not exactly match the tied shared PointNet parameters")
        with torch.no_grad():
            for value in pointnet_params.values():
                value.zero_()
        zeroed = forward_variant("missing_params_zeroed_diagnostic_only")
        latent_comparison = {}
        for name in official["latent_arrays"]:
            aa, bb = official["latent_arrays"][name], zeroed["latent_arrays"][name]
            latent_comparison[name] = {
                "same_tensor_count": len(aa) == len(bb),
                "max_abs_delta_per_tensor": [
                    float(np.max(np.abs(x - y))) if x.shape == y.shape and x.size else None
                    for x, y in zip(aa, bb)
                ],
                "same_shapes": [list(x.shape) == list(y.shape) for x, y in zip(aa, bb)],
                "exact_equal": len(aa) == len(bb) and all(np.array_equal(x, y) for x, y in zip(aa, bb)),
            }
        receipt.update({
            "status": "diagnostic_forward_completed",
            "input": {**receipt["input"], "scene_id": details["scene_id"],
                      "snapshot_digest": details.get("digest"),
                      "array_identities": obs.input_identity()},
            "official_initialized_missing_variant": {
                "candidate_count": official["candidate_count"], "wall_s": official["wall_s"],
                "candidate_filter_metadata": official["metadata"],
                "latent_outputs": official["latent_receipt"],
            },
            "missing_params_zeroed_diagnostic_variant": {
                "candidate_count": zeroed["candidate_count"], "wall_s": zeroed["wall_s"],
                "candidate_filter_metadata": zeroed["metadata"],
                "latent_outputs": zeroed["latent_receipt"],
            },
            "sensitivity_comparison": {
                "candidate_arrays": compare_arrays(official["candidates"], zeroed["candidates"]),
                "interpolator_outputs": latent_comparison,
                "interpretation": "Diagnostic perturbation changes only official-loader missing parameters; no formal use.",
            },
        })
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"status": receipt["status"],
                          "missing_count": receipt["state_audit"]["missing_count"],
                          "candidate_counts": [official["candidate_count"], zeroed["candidate_count"]],
                          "receipt": str(receipt_path)}, allow_nan=False))
        return 0
    except Exception:
        receipt["status"] = "failed"
        receipt["traceback"] = traceback.format_exc()
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())

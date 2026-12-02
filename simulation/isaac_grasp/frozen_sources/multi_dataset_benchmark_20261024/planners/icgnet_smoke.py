"""Single shared-observation native ICG-Net forward; no physics or RPC server."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from contract import Observation, SCHEMA, validate_candidates
from icgnet_worker import _build_handler, _load_model


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
    receipt_path = args.out / "receipt.json"
    receipt = {
        "status": "started",
        "method": "icgnet",
        "input": {"npz_path": str(args.input_npz), "npz_sha256": sha256(args.input_npz),
                  "metadata_path": str(args.input_json), "metadata_sha256": sha256(args.input_json)},
        "checkpoint": {"path": str(args.checkpoint), "bytes": args.checkpoint.stat().st_size,
                       "sha256": sha256(args.checkpoint)},
        "scope": "single native model forward; no RPC, collision, physics, or grasp-success claim",
    }
    try:
        import torch
        import open3d as o3d
        if not torch.cuda.is_available():
            raise RuntimeError("native forward requires CUDA; refusing CPU fallback")
        t0 = time.perf_counter()
        model, tensor_count, alias_receipt = _load_model(args.source_root, args.config, args.checkpoint, torch)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        memory_before = {"allocated_bytes": int(torch.cuda.memory_allocated()),
                         "reserved_bytes": int(torch.cuda.memory_reserved())}
        torch.cuda.reset_peak_memory_stats()
        raw_output = {}

        def save_native_output(output):
            poses = output.scene_grasp_poses
            if poses is None:
                raise RuntimeError("ICG-Net omitted native scene_grasp_poses")
            if not isinstance(poses, (tuple, list)) or len(poses) != 5:
                raise RuntimeError("ICG-Net returned malformed native scene_grasp_poses")
            names = ("R", "t", "score", "width", "instance_id")
            arrays = {name: value.detach().cpu().numpy() for name, value in zip(names, poses)}
            np.savez_compressed(args.out / "native_output_tensors.npz", **arrays)
            raw_output.update({name: {"shape": list(value.shape),
                                      "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
                               for name, value in arrays.items()})

        with np.load(args.input_npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        details = json.loads(args.input_json.read_text(encoding="utf-8"))
        Twc = np.eye(4, dtype=np.float64)
        Twc[:3, :3] = arrays["R"]
        Twc[:3, 3] = arrays["eye"]
        Twm = np.eye(4, dtype=np.float64)
        Twm[:3, 3] = [0.36, -0.15, -0.0655]
        obs = Observation.from_message({
            "schema": SCHEMA,
            "request_id": "icgnet-smoke-egad-packed-000",
            "scene_id": details["scene_id"],
            "observation_index": 0,
            "seed": int(details["noise_seed"]),
            "rgb_uint8": arrays["rgb_uint8"],
            "depth_m": arrays["depth_m"],
            "points_world_m": arrays["points_world_m"],
            "K": arrays["K"],
            "world_from_camera": Twc,
            "world_from_model": Twm,
        })
        handler = _build_handler(model, torch, o3d, load_s,
                                 capture_native_output=save_native_output)
        t0 = time.perf_counter()
        candidates, metadata = handler(obs)
        torch.cuda.synchronize()
        memory_peak = {"allocated_bytes": int(torch.cuda.max_memory_allocated()),
                       "reserved_bytes": int(torch.cuda.max_memory_reserved())}
        wall_s = time.perf_counter() - t0
        validated = validate_candidates("icgnet", obs.request_id, candidates)
        source_files = (
            "icg_net/icg_net.py", "icg_net/model/icgnet.py", "icg_net/utils/grasps.py",
            "icg_net/utils/checkpoint.py", "icg_net/typing/types.py", "scripts/show.py",
            "data_collection/src/vgn/simulation.py",
        )
        receipt.update({
            "status": "native_forward_completed",
            "input": {**receipt["input"], "scene_id": details["scene_id"],
                      "snapshot_digest": details.get("digest"),
                      "tensor_npz_sha256": details.get("tensor_npz_sha256"),
                      "array_identities": obs.input_identity()},
            "checkpoint": {**receipt["checkpoint"], "strict_load": True,
                            "loaded_tensor_count": tensor_count,
                            "shared_pointnet_alias_completion": alias_receipt},
            "model": {"name": "ICGNet", "source_root": str(args.source_root),
                      "source_sha256": {rel: sha256(args.source_root / rel) for rel in source_files},
                      "config_sha256": sha256(args.config), "torch": torch.__version__,
                      "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
            "timing_s": {"strict_model_load": load_s, "native_pipeline_wall": wall_s,
                         "native_call_wall": metadata["native_call_wall_s"],
                         "preprocess_wall": metadata["preprocess_wall_s"]},
            "cuda_memory": {"before_inference": memory_before,
                            "peak_after_reset": memory_peak},
            "candidate_count": len(validated["candidates"]),
            "candidate_filter_counts": validated["candidate_filter_counts"],
            "rotation_projection": validated["rotation_projection"],
            "metadata": metadata,
            "raw_native_output_arrays": raw_output,
            "first_candidate": validated["candidates"][0] if validated["candidates"] else None,
        })
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"status": receipt["status"], "candidate_count": receipt["candidate_count"],
                          "receipt": str(receipt_path)}, allow_nan=False))
        return 0
    except Exception:
        receipt["status"] = "failed"
        receipt["traceback"] = traceback.format_exc()
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())

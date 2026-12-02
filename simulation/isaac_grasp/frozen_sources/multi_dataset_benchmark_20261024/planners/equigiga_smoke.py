"""One-frame native EquiGIGA forward against the shared captured observation."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from contract import Observation, SCHEMA, validate_candidates
from equigiga_worker import _build_handler


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-npz", type=Path, required=True)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.source_root, args.checkpoint = args.source_root.resolve(strict=True), args.checkpoint.resolve(strict=True)
    args.input_npz, args.input_json = args.input_npz.resolve(strict=True), args.input_json.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)

    import sys
    import torch
    sys.path.insert(0, str(args.source_root))
    from model.grasp_planner import VGNImplicit
    from utils.perception import TSDFVolume
    from utils.transform import Transform, Rotation

    if not torch.cuda.is_available():
        raise RuntimeError("native smoke requires CUDA; no implicit CPU fallback")
    source_files = [args.source_root / "model/grasp_planner.py",
                    args.source_root / "utils/perception.py",
                    args.source_root / "experiment/simulation.py"]
    tic = time.perf_counter()
    planner = VGNImplicit(str(args.checkpoint), "equi_giga", best=False,
                          force_detection=False, qual_th=0.1,
                          out_th=0.1, visualize=False, resolution=40)
    load_s = time.perf_counter() - tic
    planner._codex_load_s = load_s
    planner.net.eval()
    with np.load(args.input_npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    details = json.loads(args.input_json.read_text(encoding="utf-8"))
    Twc = np.eye(4, dtype=np.float64)
    Twc[:3, :3] = arrays["R"]
    Twc[:3, 3] = arrays["eye"]
    Twm = np.eye(4, dtype=np.float64)
    Twm[:3, 3] = [.36, -.15, -.0655]
    obs = Observation.from_message({
        "schema": SCHEMA, "request_id": "equigiga-smoke-packed-000",
        "scene_id": details["scene_id"], "observation_index": 0,
        "seed": int(details["noise_seed"]), "rgb_uint8": arrays["rgb_uint8"],
        "depth_m": arrays["depth_m"], "points_world_m": arrays["points_world_m"],
        "K": arrays["K"], "world_from_camera": Twc, "world_from_model": Twm})
    identity = {"packed": {"path": str(args.checkpoint), "bytes": args.checkpoint.stat().st_size,
                           "sha256": sha256(args.checkpoint)}}
    handler = _build_handler({"packed": planner}, identity, Transform, Rotation, TSDFVolume)
    tic = time.perf_counter()
    candidates, metadata = handler(obs)
    wall_s = time.perf_counter() - tic
    validated = validate_candidates("equigiga", obs.request_id, candidates)
    receipt = {
        "status": "native_forward_completed",
        "input": {"npz_path": str(args.input_npz), "npz_sha256": sha256(args.input_npz),
                  "metadata_path": str(args.input_json), "scene_id": details["scene_id"],
                  "digest": details["digest"], "tensor_npz_sha256": details["tensor_npz_sha256"],
                  "array_identities": obs.input_identity()},
        "model": {"name": "EquiGIGA", "layout": "packed", **identity["packed"],
                  "source_files": {str(p): sha256(p) for p in source_files},
                  "torch": torch.__version__, "cuda": torch.version.cuda,
                  "gpu": torch.cuda.get_device_name(0), "strict_state_dict_load": True},
        "timing_s": {"model_load": load_s, "native_pipeline_wall": wall_s,
                     "tsdf_single_view": metadata["tsdf_single_view_s"],
                     "tsdf_grid_extract": metadata["tsdf_grid_s"],
                     "native_plan_reported": metadata["native_plan_s"]},
        "candidate_count": len(validated["candidates"]),
        "candidate_filter_counts": validated["candidate_filter_counts"],
        "rotation_projection": validated["rotation_projection"],
        "metadata": metadata,
        "first_candidate": validated["candidates"][0] if validated["candidates"] else None,
        "scope": "one native forward only; no collision, robot motion, grasp, or success claim",
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "candidate_count": len(validated["candidates"]),
                      "wall_s": wall_s, "receipt": str(args.out / "receipt.json")}, allow_nan=False))


if __name__ == "__main__":
    main()

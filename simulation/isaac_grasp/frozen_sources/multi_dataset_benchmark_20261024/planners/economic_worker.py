"""Native EconomicGrasp inference behind the shared Panda planner RPC v2.

The official model and checkpoint are loaded unmodified.  Its released test.py
depends on GraspNet scene files and object segmentation; here the observed
depth-derived cloud is cropped by the public 0.30 m model workspace and sampled
with the official 20,000-point rule.  No GT mask, object pose or mesh is used.
"""

from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from contract import (SCHEMA, array_identity, simulator_tcp_to_contact_patch,
                     world_to_model_points)
from rpc import serve_worker


ROOT = Path(f"{_ARTIFACT_ROOT}/benchmark_object_sets_20261024/models/economicgrasp")
SOURCE = ROOT / "build_sources/economic_001"
CHECKPOINT = ROOT / "economicgrasp_realsense.tar"
LEGACY_CONVERTER = Path(f"{_ARTIFACT_ROOT}/evaluation_takeover_20261023/baseline_adapter/legacy_graspnet.py")
EXPECTED_CHECKPOINT_SHA = "33c99bf43d599bd259c53c090badd83771ca34b8bebdb4a27a9a45a80df32223"
EXPECTED_CHECKPOINT_BYTES = 189277946
EXPECTED_CONVERTER_SHA = "dfe9883582bcebfd0d974f8b988fc1d3e157e8dbb52bc702c8d2974123894aec"
NUM_POINTS = 20000
VOXEL_SIZE_M = 0.005
MODEL_SIZE_M = 0.30


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _select_camera_points(observation) -> tuple[np.ndarray, dict]:
    """Use measured cloud and public model volume; preserve official sample count."""
    if observation.world_from_model is None:
        raise ValueError("EconomicGrasp requires explicit public world_from_model")
    model = world_to_model_points(observation.points_world_m,
                                  observation.world_from_model)
    keep = np.all((model >= 0) & (model <= MODEL_SIZE_M), axis=1)
    observed = np.asarray(observation.points_world_m, dtype=np.float64)[keep]
    if len(observed) == 0:
        raise ValueError("no observed points in EconomicGrasp public workspace")
    Twc = observation.world_from_camera
    camera = (observed - Twc[:3, 3]) @ Twc[:3, :3]
    camera = np.ascontiguousarray(camera, dtype=np.float32)
    rng = np.random.default_rng(observation.seed)
    if len(camera) >= NUM_POINTS:
        indices = rng.choice(len(camera), NUM_POINTS, replace=False)
    else:
        indices = np.concatenate((np.arange(len(camera)),
                                  rng.choice(len(camera), NUM_POINTS - len(camera),
                                             replace=True)))
    sampled = np.ascontiguousarray(camera[indices], dtype=np.float32)
    return sampled, {"observed_points": len(observation.points_world_m),
                     "public_workspace_points": len(camera),
                     "sampled_points": len(sampled),
                     "camera_points": array_identity(sampled),
                     "workspace_rule": "world_from_model inverse, each coordinate in [0,0.30] m",
                     "sample_seed": observation.seed}


def _decoded_to_contact_patch(decoded: np.ndarray, observation, graspnet_to_sim):
    """Compose the audited GraspNet camera->Panda TCP and TCP->patch transforms."""
    if decoded.ndim != 2 or decoded.shape[1] != 17 or not np.isfinite(decoded).all():
        raise ValueError("EconomicGrasp pred_decode must yield finite (N,17) GraspNet rows")
    order = np.argsort(-decoded[:, 0], kind="stable")
    world_to_camera = np.linalg.inv(observation.world_from_camera)
    candidates = []
    zero_width = 0
    for index in order:
        row = decoded[index]
        width = float(row[1])
        if width <= 0:
            zero_width += 1
            continue
        R_tcp, t_tcp = graspnet_to_sim(row[4:13].reshape(3, 3), row[13:16],
                                      float(row[3]), world_to_camera)
        R_patch, t_patch = simulator_tcp_to_contact_patch(R_tcp, t_tcp)
        candidates.append({"R": R_patch, "t": t_patch,
                           "width": width, "score": float(row[0])})
    return candidates, {"decoded_count": len(decoded),
                        "nonpositive_width": zero_width,
                        "positive_width": len(candidates),
                        "native_order": "stable descending decoded composite score",
                        "native_grasp_frame": "GraspNet camera approach/closing/pad; source depth is tip offset",
                        "frame_bridge": "SHA-locked legacy_graspnet.graspnet_to_sim then simulator_tcp_to_contact_patch"}


def _load_model():
    if CHECKPOINT.stat().st_size != EXPECTED_CHECKPOINT_BYTES or _sha256(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA:
        raise ValueError("EconomicGrasp RealSense checkpoint identity mismatch")
    if _sha256(LEGACY_CONVERTER) != EXPECTED_CONVERTER_SHA:
        raise ValueError("audited GraspNet-to-Panda frame converter identity mismatch")
    if not (SOURCE / "SOURCE_RECEIPT.json").is_file():
        raise FileNotFoundError("EconomicGrasp official source receipt missing")
    for path in (SOURCE, SOURCE / "libs/pointnet2", SOURCE / "libs/knn",
                 SOURCE / "libs/MinkowskiEngine", LEGACY_CONVERTER.parent):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # The official utils.arguments module parses required GraspNet dataset CLI
    # fields at import time.  Bind only these unused fields while importing.
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], "--dataset_root", str(SOURCE),
                    "--camera", "realsense"]
        import torch
        from models.economicgrasp import economicgrasp, pred_decode
        from utils.arguments import cfgs
    finally:
        sys.argv = original_argv
    from legacy_graspnet import graspnet_to_sim
    if not torch.cuda.is_available():
        raise RuntimeError("EconomicGrasp native worker requires CUDA")
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    net = economicgrasp(seed_feat_dim=512, is_training=False)
    state = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "model_state_dict" not in state:
        raise ValueError("official checkpoint lacks model_state_dict")
    net.load_state_dict(state["model_state_dict"], strict=True)
    net.cuda().eval()
    load_s = time.perf_counter() - t0
    if (cfgs.num_point, cfgs.m_point, cfgs.num_view, cfgs.num_angle,
            cfgs.num_depth, cfgs.voxel_size, cfgs.graspness_threshold,
            cfgs.grasp_max_width) != (20000, 1024, 300, 12, 4, .005, .1, .1):
        raise ValueError("official EconomicGrasp inference defaults differ")
    return torch, net, pred_decode, graspnet_to_sim, load_s


def _handler(torch, net, pred_decode, graspnet_to_sim, model_load_s):
    def infer(observation):
        sampled, prep = _select_camera_points(observation)
        batch = {"point_clouds": torch.from_numpy(sampled).unsqueeze(0).cuda(),
                 "coordinates_for_voxel": torch.from_numpy(sampled / VOXEL_SIZE_M).unsqueeze(0).cuda()}
        tic = time.perf_counter()
        with torch.no_grad():
            output = net(batch)
            decoded = pred_decode(output)
        torch.cuda.synchronize()
        native_s = time.perf_counter() - tic
        if len(decoded) != 1:
            raise ValueError("EconomicGrasp native batch output count differs")
        rows = decoded[0].detach().cpu().numpy()
        candidates, frame_diag = _decoded_to_contact_patch(rows, observation,
                                                            graspnet_to_sim)
        metadata = {"native_method": "economicgrasp", "model_load_s": model_load_s,
                    "native_forward_s": native_s, "native_candidate_count": len(candidates),
                    "source_preprocess": prep, "native_decode": frame_diag,
                    "observation_identity": observation.input_identity(),
                    "rgb_transmitted": True, "rgb_consumed_by_native_method": False,
                    "depth_used_via_observed_cloud": True,
                    "native_collision_threshold": 0.0}
        return candidates, metadata
    return infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--authkey-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be 1..65535")
    key = args.authkey_file.read_bytes()
    if len(key) < 16:
        raise ValueError("authkey file must have at least 16 bytes")
    args.out.mkdir(parents=True, exist_ok=True)
    torch, net, pred_decode, graspnet_to_sim, load_s = _load_model()
    identity = {
        "method": "economicgrasp", "rpc_schema": SCHEMA,
        "rpc_frame": "panda_contact_patch_v1", "source_root": str(SOURCE),
        "source_receipt_sha256": _sha256(SOURCE / "SOURCE_RECEIPT.json"),
        "source_sha256": {name: _sha256(SOURCE / name) for name in (
            "models/economicgrasp.py", "models/backbone.py",
            "models/modules_economicgrasp.py", "utils/arguments.py",
            "utils/label_generation.py", "utils/loss_utils.py",
            "libs/MinkowskiEngine/src/3rdparty/concurrent_unordered_map.cuh",
            "libs/MinkowskiEngine/src/coordinate_map_gpu.cu")},
        "checkpoint": {"path": str(CHECKPOINT), "bytes": EXPECTED_CHECKPOINT_BYTES,
                       "sha256": EXPECTED_CHECKPOINT_SHA},
        "frame_converter": {"path": str(LEGACY_CONVERTER),
                            "sha256": EXPECTED_CONVERTER_SHA},
        "worker_sha256": _sha256(Path(__file__).resolve()),
        "rpc_contract_sha256": _sha256(HERE / "contract.py"),
        "rpc_transport_sha256": _sha256(HERE / "rpc.py"),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "model_load_s": load_s,
        "input_preprocess": "depth-derived world cloud, public 0.30m model volume crop, 20k camera point sample, 5mm voxel",
        "native_defaults": {"num_point": NUM_POINTS, "m_point": 1024,
                            "voxel_size_m": VOXEL_SIZE_M, "graspness_threshold": .1,
                            "grasp_max_width_m": .1, "collision_thresh": 0.0},
    }
    serve_worker("economicgrasp", ("127.0.0.1", args.port), key,
                 _handler(torch, net, pred_decode, graspnet_to_sim, load_s),
                 identity, error_log=str(args.out / "rpc_errors.log"))


if __name__ == "__main__":
    main()

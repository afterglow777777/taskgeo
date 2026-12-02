"""v2 RPC bridge for the already audited VGN, GraspNet and GraspGen adapters.

The native prediction code remains in the frozen evaluation_takeover bundle;
this module only maps the common observation into that API and maps its Panda
simulator-TCP candidates into the common contact-patch frame.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from contract import (SCHEMA, camera_from_model, model_pose_to_world,
                     array_identity, simulator_tcp_to_contact_patch,
                     world_to_model_points, MAX_CONTACT_OPENING_M)
from rpc import serve_worker

SUPPORTED = ("vgn", "graspnet", "graspgen")
MODEL_SIZE = 6 * 0.05


def _execution_width(method, width):
    if method != "graspgen":
        return float(width)
    # The frozen GraspGen adapter emits WIDTH_DEFAULT_M, not a width prediction.
    # Translate its nominal fully-open command to this same hand's measured
    # inner-patch aperture. Never clip predicted widths from another method.
    if not np.isclose(float(width), 0.08, rtol=0., atol=1e-9):
        raise ValueError("GraspGen fixed full-open width contract changed")
    return MAX_CONTACT_OPENING_M


def _load_native_server(path: Path):
    path = path.resolve(strict=True)
    if path.name != "server.py" or not (path.parent / "legacy_vgn.py").is_file():
        raise ValueError("native adapter must be the frozen baseline_adapter/server.py bundle")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("frozen_baseline_server", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen native adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepare_and_plan(native_server, planner, observation):
    """Use the frozen TSDF120 crop as this adapter's native cloud input.

    The captured pinhole cloud remains bound in the RPC observation, but the
    old adapter explicitly requires a byte-identical Open3D TSDF120 crop.  We
    compute that existing preprocessing once and reuse it inside the unchanged
    NativePlanner.plan call, avoiding both a false raw-cloud assertion and a
    second TSDF reconstruction.
    """
    if observation.world_from_model is None:
        raise ValueError("explicit root_from_model transform is required")
    raw_points_model = world_to_model_points(observation.points_world_m,
                                             observation.world_from_model)
    camera_model = camera_from_model(observation.world_from_camera,
                                     observation.world_from_model)
    request = {
        "cmd": "plan", "depth": observation.depth_m,
        "points": raw_points_model, "K": observation.K,
        "camera_extrinsic": camera_model, "size": MODEL_SIZE,
        "seed": observation.seed, "request_id": observation.request_id,
    }
    data = native_server.request_data(request)
    original_perception = planner._perception
    volumes, pc, perception_s = original_perception(data)
    native_points = np.asarray(pc.points)
    if native_points.ndim != 2 or native_points.shape[1] != 3 or not np.isfinite(native_points).all():
        raise ValueError("frozen TSDF120 preprocessing returned invalid point cloud")
    native_request = dict(request, points=native_points)
    planner._perception = lambda _data: (volumes, pc, perception_s)
    try:
        native = planner.plan(native_request)
    finally:
        planner._perception = original_perception
    prep_identity = array_identity(native_points)
    raw_identity = array_identity(raw_points_model)
    return native, prep_identity, raw_identity


def _candidate_handler(native_server, planner, method):
    def infer(observation):
        native, tsdf_identity, model_raw_identity = _prepare_and_plan(
            native_server, planner, observation)
        if not isinstance(native, dict) or native.get("ok") is not True:
            raise RuntimeError("frozen native planner returned an invalid response")
        candidates = []
        for index, row in enumerate(native.get("grasps", [])):
            if not isinstance(row, dict) or set(row) != {"R", "t", "width", "score"}:
                raise ValueError(f"native candidate {index} has malformed fields")
            R_root_tcp, t_root_tcp = model_pose_to_world(row["R"], row["t"],
                                                        observation.world_from_model)
            R_root_patch, t_root_patch = simulator_tcp_to_contact_patch(R_root_tcp,
                                                                        t_root_tcp)
            candidates.append({"R": R_root_patch, "t": t_root_patch,
                               "width": _execution_width(method, row["width"]),
                               "score": row["score"]})
        metadata = {
            "native_method": method,
            "model_load_s": planner.model_load_s,
            "native_plan_s": native.get("native_plan_s"),
            "baseline_perception_s": native.get("baseline_perception_s"),
            "native_diagnostics": native.get("metadata", {}),
            "native_candidate_count": len(candidates),
            "capture_cloud_model_frame": model_raw_identity,
            "native_tsdf120_cloud": tsdf_identity,
            "observation_rgb_sha256": observation.input_identity()["rgb_uint8"]["sha256"],
            "rgb_consumed_by_native_method": False,
            "native_frame": "frozen_adapter Panda simulator TCP, converted by frozen bridge",
            "width_semantics": ("fixed nominal full-open 0.08 mapped to measured full-open aperture"
                                if method == "graspgen" else "native predicted metric opening"),
        }
        return candidates, metadata
    return infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=SUPPORTED)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--authkey-file", required=True, type=Path)
    parser.add_argument("--legacy-adapter", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    authkey = args.authkey_file.read_bytes()
    if not authkey or len(authkey) < 16:
        raise ValueError("authkey file must contain at least 16 bytes")
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.source_root = args.source_root.resolve(strict=True)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    native_server = _load_native_server(args.legacy_adapter)
    native_args = SimpleNamespace(method=args.method, checkpoint=args.checkpoint,
                                  source_root=args.source_root, out=args.out)
    planner = native_server.NativePlanner(native_args)
    identity = dict(planner.identity)
    identity.update(rpc_schema=SCHEMA, workspace_size_value=MODEL_SIZE,
                    rpc_frame="panda_contact_patch_v1",
                    rgb_transmitted=True, rgb_used_by_native_method=False,
                    v2_adapter_sha256=_file_sha256(Path(__file__).resolve()),
                    rpc_contract_sha256=_file_sha256(HERE / "contract.py"),
                    rpc_transport_sha256=_file_sha256(HERE / "rpc.py"))
    serve_worker(args.method, ("127.0.0.1", args.port), authkey,
                 _candidate_handler(native_server, planner, args.method), identity,
                 error_log=str(args.out / "rpc_errors.log"))


if __name__ == "__main__":
    main()

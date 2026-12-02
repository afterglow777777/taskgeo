"""One EGAD packed003 FreePanda world startup/readback; no model or grasp."""

from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")
os.environ.setdefault("ISAAC_ASSET_ROOT", f"{_ARTIFACT_ROOT}/legacy_isaac_reproduction_20261023/official_assets")
os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/nvidia_icd.json")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--snapshot", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.enable_cameras:
    parser.error("RTX cameras are disabled for this software-camera probe")
args.out.mkdir(parents=True, exist_ok=False)
app = AppLauncher(args).app

import numpy as np
sys.path[:0] = [f"{_ARTIFACT_ROOT}/legacy_isaac_reproduction_20261023/compatdeps",
                f"{_ARTIFACT_ROOT}/multi_dataset_benchmark_20261024/runtime",
                f"{_ARTIFACT_ROOT}/legacy_isaac_reproduction_20261023/compat"]
from free_hand_world import FreeHandWorld, PHYSICS_DT, CONTROL_DECIMATION
from contact_audit import _contact_buffers


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if (args.snapshot.parent.parent.name != "egad" or
            args.snapshot.parent.name != "packed" or
            args.snapshot.name != "scene_003.json"):
        raise ValueError("this bounded probe accepts only EGAD packed scene_003")
    world = FreeHandWorld(args.snapshot, software_camera=True, device="cuda:0")
    if [x["object_id"] for x in world.bank["objects"]] != ["C5", "G6", "A2", "E5", "E6"]:
        raise RuntimeError("EGAD packed003 asset composition changed")
    opened = world.measured_gap()
    contact_shapes = {}
    for label, sensor in world.contact_views.items():
        buffers = _contact_buffers(sensor)
        contact_shapes[label] = [list(np.asarray(x).shape) for x in buffers]
    world.step(2)  # Same two physics-control steps preceding the old first capture.
    depth = world.camera.data.output["distance_to_image_plane"][0, ..., 0].detach().cpu().numpy()
    rgb = world.camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
    K = world.camera.data.intrinsic_matrices[0].detach().cpu().numpy()
    if depth.shape != (480, 640) or rgb.shape != (480, 640, 3):
        raise RuntimeError("FreePanda capture shape changed")
    np.save(args.out / "first_raw_depth.npy", depth)
    np.save(args.out / "first_rgb.npy", rgb)
    np.save(args.out / "K.npy", K)
    world.set_gap(0.03)
    world.step(10)  # Parked hand only; dynamic fingers move via the 20 N joint drive.
    closed = world.measured_gap()
    if not (0 <= closed < opened - 0.001):
        raise RuntimeError(f"Panda finger readback did not close: {opened}, {closed}")
    post_contacts = {label: int(_contact_buffers(sensor)[4].sum())
                     for label, sensor in world.contact_views.items()}
    receipt = {
        "schema": "free_hand_world_startup_probe_v1", "status": "passed",
        "scope": "EGAD_packed003_only_no_model_no_grasp",
        "snapshot_path": str(args.snapshot), "snapshot_sha256": sha(args.snapshot),
        "world_source_sha256": sha(Path(__file__).with_name("free_hand_world.py")),
        "world_restore": world.restore_receipt,
        "object_ids": [x["object_id"] for x in world.bank["objects"]],
        "object_poses_after_first_capture_world": {name: T.tolist()
                                                    for name, T in world.poses().items()},
        "physics_dt_s": PHYSICS_DT, "control_decimation": CONTROL_DECIMATION,
        "finger_opening_initial_m": opened, "finger_opening_after_target_m": closed,
        "contact_buffer_shapes": contact_shapes,
        "contact_point_counts_after_parked_finger_motion": post_contacts,
        "depth_shape": list(depth.shape), "depth_valid_pixels": int(np.isfinite(depth).sum()),
        "rgb_shape": list(rgb.shape), "K": K.tolist(),
        "first_raw_depth_npy_sha256": sha(args.out / "first_raw_depth.npy"),
        "first_rgb_npy_sha256": sha(args.out / "first_rgb.npy"),
    }
    (args.out / "RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
    print(json.dumps({"status": "passed", "receipt": str(args.out / "RECEIPT.json"),
                      "finger_initial_m": opened, "finger_after_m": closed}))


try:
    main()
except BaseException:
    (args.out / "FAILURE.json").write_text(json.dumps({
        "schema": "free_hand_world_startup_probe_failure_v1",
        "traceback": traceback.format_exc()}, indent=2))
    raise
finally:
    app.close()

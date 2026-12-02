"""CPU-only one-candidate GraspGen/Neu-Panda physical frame audit."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from gripper_convention import graspgen_pose_to_vgn_tcp


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
GG_ROOT = WORKSPACE / "evaluation_takeover_20261023/baseline_sources/runtime/baselines/GraspGen"
FINGER_STL = WORKSPACE / "evaluation_takeover_20261023/graspgen_assets/runtime/baselines/GraspGen/assets/panda_gripper/finger.stl"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binary_stl_zmax(path):
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + count * 50:
        raise ValueError("not the expected binary STL")
    return max(struct.unpack_from("<f", data, 84 + i * 50 + 12 + j * 12 + 8)[0]
               for i in range(count) for j in range(3))


def main():
    zmax = binary_stl_zmax(FINGER_STL)
    angle = np.deg2rad(35.0)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    base = np.array([0.14, 0.16, 0.10])
    raw = np.eye(4)
    raw[:3, :3] = rotation
    raw[:3, 3] = base
    legacy = graspgen_pose_to_vgn_tcp(raw)
    approach = rotation[:, 2]
    if not np.allclose(legacy[:3, 2], approach):
        raise AssertionError("GraspGen/VGN approach axes differ")
    # Official GraspGen geometry: finger.stl is translated +0.0584 m in
    # config/grippers/franka_panda.py. Neu-Panda hand sets body COM +0.04 m
    # and T_body_tcp +0.022 m; its finger mesh/tip offset matches this STL.
    native_mesh_tip = base + (0.0584 + zmax) * approach
    legacy_simulated_tip = legacy[:3, 3] + 0.050249 * approach
    base_preserving_sim_tcp = base + (0.04 + 0.022) * approach
    corrected_simulated_tip = base_preserving_sim_tcp + 0.050249 * approach
    official_tool_tcp = base + 0.10527314 * approach
    result = {
        "fixture": "one GraspGen base pose tilted 35 degrees; CPU geometry only",
        "source_sha256": {
            "gripper_config_python": sha(GG_ROOT / "config/grippers/franka_panda.py"),
            "gripper_config_yaml": sha(GG_ROOT / "config/grippers/franka_panda.yaml"),
            "robot": sha(GG_ROOT / "grasp_gen/robot.py"),
            "finger_stl": sha(FINGER_STL),
            "legacy_mapper": sha(HERE / "gripper_convention.py"),
        },
        "finger_stl_zmax_m": zmax,
        "native_mesh_front_from_GG_base_m": 0.0584 + zmax,
        "official_tool_tcp_from_GG_base_m": 0.10527314,
        "sim_TCP_from_GG_base_for_base_pose_preservation_m": 0.062,
        "native_mesh_tip_world_m": native_mesh_tip.tolist(),
        "legacy_simulated_tip_world_m": legacy_simulated_tip.tolist(),
        "base_preserving_simulated_tip_world_m": corrected_simulated_tip.tolist(),
        "official_tool_TCP_world_m": official_tool_tcp.tolist(),
        "legacy_vs_native_mesh_tip_error_m": float(np.linalg.norm(legacy_simulated_tip - native_mesh_tip)),
        "base_preserving_vs_native_mesh_tip_error_m": float(np.linalg.norm(corrected_simulated_tip - native_mesh_tip)),
        "official_tool_TCP_vs_native_mesh_tip_error_m": float(np.linalg.norm(official_tool_tcp - native_mesh_tip)),
        "legacy_mapper_changed": False,
    }
    (HERE / "gg_frame_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in result if k.endswith("error_m")}, sort_keys=True))


if __name__ == "__main__":
    main()

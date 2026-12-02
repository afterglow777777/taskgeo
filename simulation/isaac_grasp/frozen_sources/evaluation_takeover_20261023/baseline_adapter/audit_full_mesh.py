"""Compare the actual new-server Panda collision assembly with GraspGen STL."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from calibrated_isaac_mapping import legacy_vgn_pose_to_panda_sim_tcp
from gripper_convention import graspgen_pose_to_vgn_tcp


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets_for_audit"
EXPECTED_SHA = {
    "hand.urdf": "db6bbaac1cc9b47a2b3395064d094283a42d725274933acc6b6fa0f01de3b519",
    "hand.obj": "a216bedc742a736f2c6cab010c6014475fe5f7b5ed53e371509adf885df618a2",
    "finger.obj": "c05dee2e2770ac3d45a097cec4a9d758e279ebdb7dc550eb249571c4690a6476",
    "hand.stl": "65983ed489e673599d05b048dda3c883a0bd59823caed149b1d561525f30f52a",
    "finger.stl": "b69c173da7c8986281307b51f6181a8d0827c8727eaf87f6a959fa3098567ee2",
}


def stl_vertices(path):
    data = path.read_bytes()
    triangles = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * triangles:
        raise ValueError("unexpected STL format")
    return np.array([struct.unpack_from("<fff", data, 84 + i * 50 + 12 + j * 12)
                     for i in range(triangles) for j in range(3)], dtype=np.float64)


def obj_vertices(path):
    return np.array([[float(x) for x in line.split()[1:4]]
                     for line in path.read_text(encoding="utf-8").splitlines()
                     if line.startswith("v ")], dtype=np.float64)


def rz(degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def measure(reference, candidate):
    ref = np.unique(reference.round(9), axis=0)
    cand = np.unique(candidate.round(9), axis=0)
    d1 = cKDTree(ref).query(cand, workers=1)[0]
    d2 = cKDTree(cand).query(ref, workers=1)[0]
    return {"reference_vertices": len(ref), "candidate_vertices": len(cand),
            "bidirectional_max_m": float(max(d1.max(), d2.max())),
            "bidirectional_mean_m": float((d1.mean() + d2.mean()) / 2),
            "candidate_to_reference_max_m": float(d1.max()),
            "reference_to_candidate_max_m": float(d2.max())}


def main():
    actual_sha = {name: hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() for name in EXPECTED_SHA}
    if actual_sha != EXPECTED_SHA:
        raise AssertionError("downloaded mesh SHA does not match the new server")
    gg_hand = stl_vertices(ASSETS / "hand.stl")
    gg_finger = stl_vertices(ASSETS / "finger.stl")
    gg_left = gg_finger @ rz(180).T + [0.04, 0, 0.0584]
    gg_right = gg_finger + [-0.04, 0, 0.0584]
    neu_hand = obj_vertices(ASSETS / "hand.obj")
    neu_finger = obj_vertices(ASSETS / "finger.obj")
    neu_left = neu_finger + [0, 0.04, 0.0584]
    neu_right = neu_finger @ rz(180).T + [0, -0.04, 0.0584]
    neu_all = np.vstack([neu_hand, neu_left, neu_right])
    result = {"asset_sha256": actual_sha, "assembly_basis": {
        "GraspGen": "franka_panda.py: left Rz(180)+[.04,0,.0584]; right [-.04,0,.0584]",
        "Neu": "hand.urdf: left [0,.04,.0584]; right Rz(180)+[0,-.04,.0584]",
        "comparison": "both base-link frames at origin; fixed yaw only, no fitted translation/rotation/scale",
        "yaw_direction": "GG_mesh_to_Neu_mesh rotates GG vertices; mapper_local_yaw rotates Neu vertices into GG base frame and is its inverse"},
        "GG_mesh_to_Neu_mesh_yaws": {}, "mapper_local_yaws": {}}
    for yaw in (-90, 90):
        rot = rz(yaw)
        result["GG_mesh_to_Neu_mesh_yaws"][str(yaw)] = {
            "full": measure(neu_all, np.vstack([gg_hand, gg_left, gg_right]) @ rot.T),
            "hand": measure(neu_hand, gg_hand @ rot.T),
            "fingers_unlabelled": measure(np.vstack([neu_left, neu_right]),
                                          np.vstack([gg_left, gg_right]) @ rot.T),
        }
        result["mapper_local_yaws"][str(yaw)] = {
            "full": measure(np.vstack([gg_hand, gg_left, gg_right]), neu_all @ rot.T),
            "hand": measure(gg_hand, neu_hand @ rot.T),
            "fingers_unlabelled": measure(np.vstack([gg_left, gg_right]),
                                          np.vstack([neu_left, neu_right]) @ rot.T),
        }
    # A full world-space candidate tests both the chosen local yaw and TCP
    # translation, beyond a tip-only or identity-orientation check.
    rot_raw = rz(17) @ np.array([[np.cos(np.deg2rad(35)), 0, np.sin(np.deg2rad(35))],
                                [0, 1, 0],
                                [-np.sin(np.deg2rad(35)), 0, np.cos(np.deg2rad(35))]])
    raw_pose = np.eye(4)
    raw_pose[:3, :3] = rot_raw
    raw_pose[:3, 3] = [0.14, 0.16, 0.10]
    legacy_pose = graspgen_pose_to_vgn_tcp(raw_pose)
    calibrated_pose = legacy_vgn_pose_to_panda_sim_tcp(legacy_pose)
    gg_world = np.vstack([gg_hand, gg_left, gg_right]) @ rot_raw.T + raw_pose[:3, 3]
    calibrated_base = calibrated_pose[:3, 3] - 0.062 * calibrated_pose[:3, 2]
    calibrated_neu_world = neu_all @ calibrated_pose[:3, :3].T + calibrated_base
    legacy_base = legacy_pose[:3, 3] - 0.062 * legacy_pose[:3, 2]
    legacy_neu_world = neu_all @ legacy_pose[:3, :3].T + legacy_base
    result["tilted_world_candidate"] = {
        "raw_GG_base_pose": raw_pose.tolist(), "legacy_sim_TCP_pose": legacy_pose.tolist(),
        "calibrated_sim_TCP_pose": calibrated_pose.tolist(),
        "calibrated_full_mesh": measure(gg_world, calibrated_neu_world),
        "legacy_full_mesh": measure(gg_world, legacy_neu_world),
        "basis": "compare full GraspGen official mesh in raw base pose with actual Panda collision mesh at resulting simulator base pose, no fitting",
    }
    (HERE / "full_mesh_alignment.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mapper_local_yaws": {
        yaw: {part: metric["bidirectional_max_m"] for part, metric in data.items()}
        for yaw, data in result["mapper_local_yaws"].items()},
        "tilted_calibrated_full_mesh_max_m": result["tilted_world_candidate"]["calibrated_full_mesh"]["bidirectional_max_m"],
        "tilted_legacy_full_mesh_max_m": result["tilted_world_candidate"]["legacy_full_mesh"]["bidirectional_max_m"]}, sort_keys=True))


if __name__ == "__main__":
    main()

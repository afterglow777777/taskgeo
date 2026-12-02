# Extracted without changing native calculation nodes. See extraction_receipt.json.
import argparse

import hashlib

import random

import sys

import time

import traceback

from multiprocessing.connection import Listener

from pathlib import Path

import numpy as np

NUM_POINTS = 20000

MAX_PANDA_WIDTH = 0.08

PANDA_TIP_FROM_SIM_TCP_M = 0.0584 - 0.04 - 0.022 + 0.053849

CONFIG = {
    "input_feature_dim": 0, "num_view": 300, "num_angle": 12, "num_depth": 4,
    "cylinder_radius": 0.05, "hmin": -0.02,
    "hmax_list": [0.01, 0.02, 0.03, 0.04], "is_training": False,
}

def check_rotation(rotation):
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("rotation must be a finite (3,3) matrix")
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)):
        raise ValueError("rotation must be orthonormal with determinant +1")
    return rotation

def check_extrinsic(world_to_camera):
    transform = np.asarray(world_to_camera, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("camera_extrinsic must be a finite (4,4) world-to-camera matrix")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("camera_extrinsic must have homogeneous last row [0,0,0,1]")
    check_rotation(transform[:3, :3])
    return transform

def points_to_camera(points_world, world_to_camera):
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("pts must be a finite (N,3) world point cloud in metres")
    transform = check_extrinsic(world_to_camera)
    return points @ transform[:3, :3].T + transform[:3, 3]

def sample_official(points_camera, rng):
    """Use the official demo's 20k sample, retaining all points when scarce."""
    if len(points_camera) == 0:
        raise ValueError("cannot sample an empty cloud")
    if len(points_camera) >= NUM_POINTS:
        indices = rng.choice(len(points_camera), NUM_POINTS, replace=False)
    else:
        indices = np.concatenate([
            np.arange(len(points_camera)),
            rng.choice(len(points_camera), NUM_POINTS - len(points_camera), replace=True),
        ])
    return np.asarray(points_camera[indices], dtype=np.float32)

def panda_width_mask(widths):
    widths = np.asarray(widths)
    return np.isfinite(widths) & (widths > 0) & (widths <= MAX_PANDA_WIDTH)

def graspnet_to_sim(rotation_camera, translation_camera, depth, world_to_camera):
    """Official GN camera pose -> VGN world pose, preserving closing/approach.

    GN columns are (approach, closing, pad); its physical fingertip plane is
    translation + depth * approach (official API geometry and collider).
    Panda tips extend 0.050249 m past the simulator TCP. Subtract that offset
    to align physical fingertip planes. (-pad, closing, approach) is proper.
    """
    rotation_camera = check_rotation(rotation_camera)
    translation_camera = np.asarray(translation_camera, dtype=np.float64)
    depth = float(depth)
    if (translation_camera.shape != (3,) or not np.isfinite(translation_camera).all()
            or not np.isfinite(depth) or depth < 0):
        raise ValueError("translation must be finite (3,) and depth nonnegative")
    transform = check_extrinsic(world_to_camera)
    camera_to_world_rotation = transform[:3, :3].T
    rotation_world = camera_to_world_rotation @ rotation_camera
    origin_world = camera_to_world_rotation @ (translation_camera - transform[:3, 3])
    tcp_world = origin_world + (depth - PANDA_TIP_FROM_SIM_TCP_M) * rotation_world[:, 0]
    rotation_sim = np.column_stack([
        -rotation_world[:, 2], rotation_world[:, 1], rotation_world[:, 0],
    ])
    check_rotation(rotation_sim)
    return rotation_sim, tcp_world

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

class GraspNetPlanner:
    def __init__(self, checkpoint, baseline_root, api_root, device):
        started = time.perf_counter()
        baseline_root = Path(baseline_root).resolve()
        if not (baseline_root / "models" / "graspnet.py").is_file():
            raise FileNotFoundError("official baseline models/graspnet.py not found")
        for path in (api_root, baseline_root, baseline_root / "pointnet2",
                     baseline_root / "utils", baseline_root / "models"):
            sys.path.insert(0, str(path))
        import torch
        from graspnet import GraspNet, pred_decode
        from graspnetAPI import GraspGroup
        from collision_detector import ModelFreeCollisionDetector

        self.torch, self.pred_decode = torch, pred_decode
        self.GraspGroup, self.collision_detector = GraspGroup, ModelFreeCollisionDetector
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; check the isolated baseline environment")
        torch.set_num_threads(2)
        self.net = GraspNet(**CONFIG).to(self.device)
        checkpoint = Path(checkpoint).resolve()
        state = torch.load(str(checkpoint), map_location=self.device)
        self.net.load_state_dict(state["model_state_dict"], strict=True)
        self.net.eval()
        self.sync()
        self.load_s = time.perf_counter() - started
        self.metadata = {
            "ok": True, "method": "graspnet", "model_load_s": self.load_s,
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_epoch": int(state["epoch"]) if "epoch" in state else None,
            "baseline_root": str(baseline_root), "device": str(self.device),
            "adapter_sha256": sha256_file(__file__),
            "config": {**CONFIG, "num_point": NUM_POINTS, "collision_thresh": 0.01,
                       "voxel_size": 0.01, "approach_dist": 0.05,
                       "panda_width_filter": "0 < native width <= 0.08 m; never clipped",
                       "postprocess": "official collision, hardware width, native NMS, score sort",
                       "input_frame": "world metres; actual world_to_camera extrinsic",
                       "output_frame": "world VGN/Panda: [-GN.pad, GN.closing, GN.approach]",
                       "output_origin": "GN.translation + (GN.depth - 0.050249 m) * GN.approach (sim TCP; physical tip planes aligned)",
                       "panda_tip_from_sim_tcp_m": PANDA_TIP_FROM_SIM_TCP_M,
                       "geometry_basis": {"hand_base_COM_z_m": 0.04,
                                          "finger_joint_z_m": 0.0584,
                                          "sim_T_body_tcp_z_m": 0.022,
                                          "finger_collision_mesh_zmax_m": 0.053849,
                                          "finger_mesh_sha256": "c05dee2e2770ac3d45a097cec4a9d758e279ebdb7dc550eb249571c4690a6476",
                                          "source_files": ["sources/panda_hand.urdf", "sources/panda_finger_collision.obj",
                                                           "sources/neu_simulation_latest.py", "sources/neu_btsim.py",
                                                           "sources/graspnet_api_utils.py"],
                                          "alignment": "GN x=depth endpoint equals Panda maximum collision-mesh z in world; COM reset accounted for"},
                       "ranking": "native score descending; all surviving grasps"},
        }

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def plan(self, request):
        seed = int(request["seed"])
        random.seed(seed)
        np.random.seed(seed)
        self.torch.manual_seed(seed)
        if self.device.type == "cuda":
            self.torch.cuda.manual_seed_all(seed)
        self.sync()
        started = time.perf_counter()
        size = float(request["size"])
        if not np.isfinite(size) or size <= 0:
            raise ValueError("size must be positive and finite (metres)")
        transform = check_extrinsic(request["camera_extrinsic"])
        cloud = points_to_camera(request["pts"], transform)
        counts = {"input_points": len(cloud), "decoded": 0, "after_collision": 0,
                  "after_width": 0, "after_nms": 0}
        result = []
        if len(cloud):
            sampled = sample_official(cloud, np.random)
            tensor = self.torch.from_numpy(sampled[None]).to(self.device)
            with self.torch.no_grad():
                endpoints = self.net({"point_clouds": tensor})
                decoded = self.pred_decode(endpoints)[0].detach().cpu().numpy()
            if decoded.ndim != 2 or decoded.shape[1] != 17 or not np.isfinite(decoded).all():
                raise ValueError("official decoder returned invalid or nonfinite grasp rows")
            group = self.GraspGroup(decoded)
            counts["decoded"] = len(group)
            if len(group):
                detector = self.collision_detector(cloud, voxel_size=0.01)
                collision = detector.detect(group, approach_dist=0.05, collision_thresh=0.01)
                group = group[~collision]
                counts["after_collision"] = len(group)
                group = group[panda_width_mask(group.widths)]
                counts["after_width"] = len(group)
                if len(group):
                    group = group.nms()
                    group.sort_by_score()
                counts["after_nms"] = len(group)
                for grasp in group:
                    rotation, tcp = graspnet_to_sim(
                        grasp.rotation_matrix, grasp.translation, grasp.depth, transform)
                    result.append({"R": rotation.tolist(), "t": tcp.tolist(),
                                   "width": float(grasp.width), "score": float(grasp.score)})
        self.sync()
        return {"grasps": result, "t_plan": time.perf_counter() - started,
                "model_load_s": self.load_s, "diagnostics": counts}


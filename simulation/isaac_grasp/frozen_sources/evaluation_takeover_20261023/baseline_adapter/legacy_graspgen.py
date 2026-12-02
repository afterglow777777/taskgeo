# Extracted without changing native calculation nodes. See extraction_receipt.json.
import argparse

import sys

import time

import traceback

from multiprocessing.connection import Listener

from pathlib import Path

import numpy as np

from gripper_convention import graspgen_pose_to_vgn_tcp, WIDTH_DEFAULT_M  # noqa: E402

TABLE_HEIGHT_M = 0.05          # vgn.simulation.Gripper.finger_depth (table z)

TABLE_MARGIN_M = 0.005         # matches ClutterRemovalSim.place_table's own margin

DBSCAN_EPS_M = 0.012

DBSCAN_MIN_SAMPLES = 20

MIN_CLUSTER_POINTS = 40

GRASP_TOPK_PER_CLUSTER = 40

GRASP_MIN_GRASPS = 20

GRASP_MAX_TRIES = 3

COLLISION_THRESHOLD_M = 0.02   # NVIDIA demo_scene_pc.py default

NUM_COLLISION_SAMPLES = 2000   # NVIDIA demo_scene_pc.py default

MAX_SCENE_POINTS = 8192        # NVIDIA demo_scene_pc.py default

RETURN_TOPK = 50

def cluster_points(pts: np.ndarray):
    """DBSCAN Euclidean clustering; falls back to a single cluster (the
    whole cloud) if DBSCAN finds no core points, which happens for small
    single-object point sets below DBSCAN_MIN_SAMPLES density."""
    from sklearn.cluster import DBSCAN

    if len(pts) < MIN_CLUSTER_POINTS:
        return []
    labels = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(pts)
    clusters = []
    for lbl in sorted(set(labels)):
        if lbl == -1:
            continue
        idx = np.where(labels == lbl)[0]
        if len(idx) >= MIN_CLUSTER_POINTS:
            clusters.append(idx)
    if not clusters:
        # DBSCAN found nothing (e.g. one small, sparse object) -> treat the
        # whole (already table-filtered) cloud as one object.
        clusters = [np.arange(len(pts))]
    return clusters

class GraspGenServer:
    def __init__(self, gripper_config: str):
        from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
        from grasp_gen.robot import get_gripper_info
        import trimesh

        self._cfg = load_grasp_cfg(gripper_config)
        print(f"[graspgen_server] loading sampler (gripper={self._cfg.data.gripper_name})...", flush=True)
        self.sampler = GraspGenSampler(self._cfg)
        self.GraspGenSampler = GraspGenSampler

        gripper_info = get_gripper_info(self._cfg.data.gripper_name)
        self.gripper_collision_mesh = gripper_info.collision_mesh
        sampled, _ = trimesh.sample.sample_surface(
            self.gripper_collision_mesh, NUM_COLLISION_SAMPLES
        )
        self.gripper_surface_points = np.asarray(sampled, dtype=np.float32)
        print("[graspgen_server] ready.", flush=True)

    def plan(self, pts_world: np.ndarray):
        import torch
        from grasp_gen.utils.point_cloud_utils import filter_colliding_grasps_fast

        t0 = time.time()
        z = pts_world[:, 2]
        keep = z > (TABLE_HEIGHT_M + TABLE_MARGIN_M)
        pts = pts_world[keep].astype(np.float32)

        all_grasps_vgn, all_scores = [], []
        clusters = cluster_points(pts)
        for idx in clusters:
            obj_pc = pts[idx]
            if len(obj_pc) < MIN_CLUSTER_POINTS:
                continue
            grasps_gg, conf = self.GraspGenSampler.run_inference(
                obj_pc,
                self.sampler,
                grasp_threshold=-1.0,
                num_grasps=200,
                topk_num_grasps=GRASP_TOPK_PER_CLUSTER,
                min_grasps=GRASP_MIN_GRASPS,
                max_tries=GRASP_MAX_TRIES,
                remove_outliers=True,
            )
            if len(grasps_gg) == 0:
                continue

            scene_mask = np.ones(len(pts), dtype=bool)
            scene_mask[idx] = False
            scene_pc_excl = pts[scene_mask]
            if len(scene_pc_excl) > MAX_SCENE_POINTS:
                sel = np.random.choice(len(scene_pc_excl), MAX_SCENE_POINTS, replace=False)
                scene_pc_excl = scene_pc_excl[sel]

            grasps_gg_np = grasps_gg.cpu().numpy().astype(np.float32)
            conf_np = conf.cpu().numpy().astype(np.float32)

            cf_mask = filter_colliding_grasps_fast(
                scene_pc=scene_pc_excl,
                grasp_poses=grasps_gg_np,
                gripper_surface_points=self.gripper_surface_points,
                collision_threshold=COLLISION_THRESHOLD_M,
            )
            survivors = grasps_gg_np[cf_mask]
            survivor_conf = conf_np[cf_mask]
            if len(survivors) == 0:
                continue

            vgn_poses = graspgen_pose_to_vgn_tcp(survivors)
            all_grasps_vgn.append(vgn_poses)
            all_scores.append(survivor_conf)

        dt = time.time() - t0
        if not all_grasps_vgn:
            return [], [], dt

        vgn_poses = np.concatenate(all_grasps_vgn, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        order = np.argsort(-scores)[:RETURN_TOPK]
        return vgn_poses[order], scores[order], dt

def grasp_to_dict(T_vgn, score):
    return {
        "R": T_vgn[:3, :3].tolist(),
        "t": T_vgn[:3, 3].tolist(),
        "width": WIDTH_DEFAULT_M,
        "score": float(score),
    }


"""Native Contact-GraspNet inference, mapped from its hand base to measured pads."""
from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

B = Path(__file__).resolve().parents[2]
R = Path(f'{_ARTIFACT_ROOT}/benchmark_object_sets_20261024/models/contact_graspnet')
sys.path.insert(0, str(B/'planners'))
from rpc import serve_worker


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def native_pose_to_patch(poses, world_from_camera):
    """Preserve native hand-base pose; x closes and z approaches in both frames."""
    transforms = np.asarray(poses, dtype=np.float64)
    if transforms.size == 0:
        return np.empty((0, 4, 4))
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
        raise ValueError('native Contact grasps must be Nx4x4')
    world = np.asarray(world_from_camera, dtype=np.float64)[None] @ transforms
    world[:, :3, 3] += 0.1057795150233522 * world[:, :3, 2]
    return world


class NativeContact:
    def __init__(self):
        source = R/'compat_source'
        sys.path[:0] = [str(source/'contact_graspnet'), str(source)]
        import tensorflow.compat.v1 as tf
        tf.disable_eager_execution()
        tf.set_random_seed(20261024)
        import config_utils
        import contact_graspnet
        from contact_grasp_estimator import GraspEstimator
        self.checkpoint = R/'scene_test_2048_bs3_hor_sigma_001'
        self.config = config_utils.load_config(str(self.checkpoint), batch_size=1, arg_configs=[])
        depth = inspect.signature(contact_graspnet.build_6d_grasp).parameters['gripper_depth'].default
        if abs(depth - 0.1034) > 1e-12:
            raise RuntimeError('native Contact hand-base convention changed')
        self.detector = GraspEstimator(self.config)
        self.detector.build_network()
        settings = tf.ConfigProto(allow_soft_placement=True, intra_op_parallelism_threads=2,
                                  inter_op_parallelism_threads=2)
        settings.gpu_options.allow_growth = True
        self.session = tf.Session(config=settings)
        self.detector.load_weights(self.session, tf.train.Saver(save_relative_paths=True),
                                   str(self.checkpoint), mode='test')
        if not tf.config.list_physical_devices('GPU'):
            raise RuntimeError('native Contact GPU unavailable')
        self.calls = 0
        self.identity = dict(source_commit='721706067cc7f7889c32afe7b4f7955eb90bd866',
            source_root=str(source), tensorflow=tf.__version__, checkpoint_files={
                p.name: sha(p) for p in sorted(self.checkpoint.iterdir()) if p.is_file()},
            compatibility_manifest=json.loads((R/'setup/contact_compat_patch_manifest.json').read_text()),
            input_policy='full observed point cloud, camera coordinates; no ground-truth segments',
            native_frame='x closing; y cross(approach,closing); z approach; Panda hand base origin',
            mapping='R_patch=R_native; t_patch=t_native+0.1057795150233522*R_native[:,2]',
            source_gripper_depth_m=depth,
            checkpoint_center_to_tip_m=self.config['TEST'].get('center_to_tip', 0),
            forward_passes=1, native_forward_completed=False)

    def __call__(self, observation):
        started = time.perf_counter()
        random.seed(observation.seed)
        np.random.seed(observation.seed)
        Twc = observation.world_from_camera
        points = np.asarray(observation.points_world_m, dtype=np.float64)
        camera_points = (points - Twc[:3, 3]) @ Twc[:3, :3]
        if not np.isfinite(camera_points).all():
            raise ValueError('common cloud contains nonfinite camera points')
        # The common pinhole frontend retains zero-depth pixels at the camera
        # origin. Native scene inference, like TSDF integration, skips them.
        camera_points = camera_points[camera_points[:, 2] > 1e-6]
        if len(camera_points) == 0:
            return [], dict(reason='empty_common_observation', input_point_count=0)
        G, S, C, W = self.detector.predict_scene_grasps(self.session,
            camera_points.astype(np.float32), pc_segments={}, local_regions=False,
            filter_grasps=False, forward_passes=1)
        poses = native_pose_to_patch(G[-1], Twc)
        scores, widths = np.asarray(S[-1]).reshape(-1), np.asarray(W[-1]).reshape(-1)
        if len(poses) != len(scores) or len(poses) != len(widths):
            raise ValueError('native Contact pose/score/width counts differ')
        order = np.argsort(-scores, kind='stable')
        candidates = [dict(R=poses[i, :3, :3].tolist(), t=poses[i, :3, 3].tolist(),
                           width=float(widths[i]), score=float(scores[i])) for i in order]
        self.calls += 1
        metadata = dict(input_point_count=len(points), native_candidates=len(candidates),
                        positive_depth_point_count=len(camera_points),
                        inference_s=time.perf_counter()-started, native_forward_completed=True,
                        common_rgb_used=False, returned_width='native predicted offset plus native extra_opening')
        receipt = B/'reports/contact_native_forward_latest.json'
        receipt.parent.mkdir(exist_ok=True)
        receipt.write_text(json.dumps(dict(request_id=observation.request_id, seed=observation.seed,
                                          calls=self.calls, **metadata), indent=2)+'\n')
        return candidates, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--authkey-file', type=Path, required=True)
    args = parser.parse_args()
    model = NativeContact()
    print('CONTACT_CHECKPOINT_LOADED', flush=True)
    serve_worker('contact_graspnet', ('127.0.0.1', args.port), args.authkey_file.read_bytes(),
                 model, model.identity, error_log=str(B/'reports/contact_inference_errors.log'))


if __name__ == '__main__':
    main()

"""Single synchronized RGB-D observation on the unchanged realchain physics timeline.

The sensor protocol changes only temporal depth/RGB aggregation: no model,
candidate, motion, execution, object, or camera-intrinsic code is replaced.
Physics still advances the same 100 x 10 ms steps as median30, then one RGB and
one depth frame are captured together at t=1.0 s. This makes single-vs-median30
a controlled sensor A/B rather than a different settling-time experiment.
"""
from __future__ import annotations

import numpy as np

PROTOCOL = "isaac_panda_normal30_single_400hz_v1"
N_FRAMES = 1
CAMERA_HZ = 1
PHYSICS_STEPS = 400


def capture_single(world, camera, rotation_world_camera, camera_position_world):
    dt = float(world.sim.get_physics_dt())
    if not np.isclose(dt, .0025, atol=1e-10):
        raise ValueError("single capture requires the declared 400 Hz physics")
    first_pose = world.poses()
    for _ in range(PHYSICS_STEPS):
        world.scene.write_data_to_sim()
        world.sim.step(render=False)
        world.scene.update(dt)
    camera._is_outdated[:] = True
    camera.update(dt=0., force_recompute=True)
    depth = camera.data.output["distance_to_image_plane"][0, ..., 0].detach().cpu().numpy().copy()
    depth = np.asarray(depth, dtype=np.float32)
    depth = np.where(np.isfinite(depth) & (depth > 0.) & (depth <= 2.4), depth, 0.).astype(np.float32)
    rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy().copy()
    K = camera.data.intrinsic_matrices[0].detach().cpu().numpy().copy()
    R = np.asarray(rotation_world_camera, dtype=float)
    eye = np.asarray(camera_position_world, dtype=float)
    if R.shape != (3, 3) or eye.shape != (3,) or not np.allclose(R.T @ R, np.eye(3), atol=1e-6):
        raise ValueError("camera pose must be a rigid optical-to-world transform")
    final_pose = world.poses()
    displacement = {n: float(np.linalg.norm(final_pose[n][:3, 3] - first_pose[n][:3, 3]))
                    for n in first_pose}
    valid = depth > 0
    return dict(
        depth_m=depth,
        raw_depth_frames_m=depth[None, ...],
        valid_frame_count=valid.astype(np.int32),
        rgb_uint8=rgb,
        K=K,
        R=R,
        eye=eye,
        frame_time_s=np.asarray([PHYSICS_STEPS * dt], dtype=np.float64),
        receipt=dict(
            protocol=PROTOCOL,
            n_frames=N_FRAMES,
            camera_hz=CAMERA_HZ,
            physics_dt_s=dt,
            physics_steps=PHYSICS_STEPS,
            capture_time_s=PHYSICS_STEPS * dt,
            rgb_depth_synchronized=True,
            temporal_aggregation="none",
            min_valid_frames=1,
            synthetic_noise="none",
            source="USD visual mesh axial raycast depth",
            object_displacement_during_capture_m=displacement,
            real_sensor_noise_reproduced=False,
            median30_physics_timeline_preserved=True,
        ),
    )

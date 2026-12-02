"""Common 30-frame median observation; no model-specific preprocessing or DEX."""
from __future__ import annotations

import warnings
import numpy as np

PROTOCOL = 'isaac_panda_view60_median30_v1'
N_FRAMES = 30
CAMERA_HZ = 30


def median_depth(frames_m):
    frames = np.asarray(frames_m, dtype=np.float32)
    if frames.ndim != 3 or frames.shape[0] != N_FRAMES:
        raise ValueError('exactly 30 HxW depth frames required')
    valid = np.isfinite(frames) & (frames > 0.) & (frames <= 2.4)
    values = np.where(valid, frames, np.nan)
    count = valid.sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        median = np.nanmedian(values, axis=0)
    result = np.where(count >= 15, median, 0.).astype(np.float32)
    return result, count


def capture_median30(world, camera, rotation_world_camera, camera_position_world):
    """Acquire 30 actual software-camera frames over 1 s of 100 Hz physics.

    Alternating 3/3/4 physics steps approximates a 30 Hz camera without changing
    the physics timestep. No object transforms are frozen or overwritten.
    Raycast depth has no synthetic sensor noise; this is not a RealSense noise
    simulation. The same median/missing-pixel rule as real oneclick is used.
    """
    dt=float(world.sim.get_physics_dt())
    if not np.isclose(dt,.01,atol=1e-10):
        raise ValueError('capture schedule requires the declared 100 Hz physics')
    frames=[];times=[];previous=0
    first_pose=world.poses()
    for index in range(N_FRAMES):
        stop=int(np.floor((index+1)/(CAMERA_HZ*dt)+1e-8))
        for _ in range(stop-previous):
            world.scene.write_data_to_sim();world.sim.step(render=False);world.scene.update(dt)
        previous=stop
        camera._is_outdated[:]=True;camera.update(dt=0.,force_recompute=True)
        frames.append(camera.data.output['distance_to_image_plane'][0,...,0].detach().cpu().numpy().copy())
        times.append(stop*dt)
    stack=np.stack(frames);depth,count=median_depth(stack)
    rgb=camera.data.output['rgb'][0,...,:3].detach().cpu().numpy().copy()
    K=camera.data.intrinsic_matrices[0].detach().cpu().numpy().copy()
    R=np.asarray(rotation_world_camera,dtype=float);eye=np.asarray(camera_position_world,dtype=float)
    if R.shape!=(3,3) or eye.shape!=(3,) or not np.allclose(R.T@R,np.eye(3),atol=1e-6):
        raise ValueError('camera pose must be a rigid optical-to-world transform')
    final_pose=world.poses()
    displacement={n:float(np.linalg.norm(final_pose[n][:3,3]-first_pose[n][:3,3])) for n in first_pose}
    return dict(depth_m=depth,raw_depth_frames_m=stack,valid_frame_count=count,
        rgb_uint8=rgb,K=K,R=R,eye=eye,frame_time_s=np.asarray(times),
        receipt=dict(protocol=PROTOCOL,n_frames=N_FRAMES,camera_hz=CAMERA_HZ,
                     physics_dt_s=dt,min_valid_frames=15,synthetic_noise='none',
                     source='USD visual mesh axial raycast depth',
                     object_displacement_during_capture_m=displacement,
                     real_sensor_noise_reproduced=False))

"""Nine-method clearing evaluation using the unchanged accepted Panda executor."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import traceback
from functools import partial

R = Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
Q = R / 'benchmark20'
sys.path.insert(0, str(R / 'v2'))
from common_v2 import install_paths, write_json, TABLE_Z_M, VISUAL_TABLE_Z_M
install_paths()
sys.path[:0] = [str(Q / 'code'), str(R / 'code')]
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument('--job', required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--port', type=int, required=True)
a = p.parse_args()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


plan = json.loads((Q / 'evidence/plan.json').read_text())
job = next(x for x in plan['jobs'] if x['id'] == a.job)
assert sha(job['snapshot']) == job['snapshot_sha256']
lock = json.loads((Q / 'evidence/source_lock.json').read_text())
assert sha(Q / 'evidence/source_lock.json') == plan['source_lock_sha256'], 'source-lock anchor changed'
assert lock, 'empty source lock'
assert all(sha(k) == v for k, v in lock.items()), 'source changed after queue freeze'
a.output.mkdir(parents=True, exist_ok=False)
app = AppLauncher(headless=True, device='cpu').app
world = None
try:
    import numpy as np
    import torch
    import cv2
    torch.set_num_threads(1)
    import free_hand_world
    free_hand_world.PHYSICS_DT = .0025
    free_hand_world.CONTROL_DECIMATION = 20
    free_hand_world.SimulationCfg = partial(free_hand_world.SimulationCfg, enable_scene_query_support=True)
    delta = free_hand_world.CAM_EYE - free_hand_world.CAM_TARGET
    angle = float(np.rad2deg(np.arccos(delta[2] / np.linalg.norm(delta))))
    assert abs(angle - 30.) < 1e-8, angle
    from world_v2 import FreeHandWorldV2
    import gate_acceleration
    gate_acceleration.install()
    from contact_stop_motion import plan_contact_stop
    from executor400 import ExecutorV2
    from realchain_observation_single import observe
    from protocol import stream_seed
    from episode_policy import EpisodePolicy
    import contract
    contract.METHODS += ('neugraspnet',)
    from rpc import PlannerClient
    from ours_client_v2 import OursClient
    method = job['method']; scene = job['scene']
    key = (Q / 'rpc.authkey').read_bytes()
    client = OursClient(a.port, key) if method == 'ours' else PlannerClient(method, ('127.0.0.1', a.port), key)
    world = FreeHandWorldV2(job['snapshot'], software_camera=True, device='cpu', interpolate_hand_targets=True)
    assert np.isclose(world.sim.get_physics_dt(), .0025)
    world.park_hand(); world.step(20)
    for drive in world.finger_force_receipt.values():
        assert (drive['v2_max_force_n'], drive['stiffness'], drive['damping']) == (35., 2000., 100.)
    names = list(world.names); cleared = set(); state = EpisodePolicy(initial_objects=len(names))
    identity = client.identity
    write_json(a.output / 'runtime_install.json', dict(job_id=a.job, method=method, model_identity=identity,
               plan_sha256=sha(Q / 'evidence/plan.json'), source_lock_sha256=sha(Q / 'evidence/source_lock.json'),
               snapshot_sha256=job['snapshot_sha256'], physics_hz=400, control_hz=20,
               executor_sha256=sha(Q / 'code/executor400.py'), camera_angle_from_normal_deg=angle,
               camera_eye=free_hand_world.CAM_EYE, camera_target=free_hand_world.CAM_TARGET,
               finger_drive=world.finger_force_receipt, no_training=True))
    first_receipt = None

    def publish(valid=True, error=None):
        physical = [x for x in state.attempts if x['outcome'].startswith('physical_')]
        poses = world.poses()
        left = [n for n in names if .3 < poses[n][0, 3] < .7 and abs(poses[n][1, 3]) < .25 and poses[n][2, 3] > -.05]
        row = dict(schema='isaac20_episode_v1', job_id=a.job, method=method, scene_id=scene, valid=valid,
                   stop_reason=state.stop_reason, error=error, attempts=state.attempts,
                   decision_attempts=len(state.attempts), physical_attempts=len(physical),
                   physical_successes=sum(x['outcome'] == 'physical_success' for x in physical),
                   objects=names, objects_cleared=len(cleared), cleared_objects=sorted(cleared),
                   complete_scene_success=len(cleared) == len(names),
                   lost_objects=[n for n in names if n not in cleared and n not in left],
                   first_grasp_success=bool(state.attempts and state.attempts[0]['outcome'] == 'physical_success'),
                   shared_observation=first_receipt, snapshot_sha256=job['snapshot_sha256'])
        write_json(a.output / ('paired_episode.json' if state.stop_reason or not valid else 'progress.json'), row)

    for index in range(plan['max_decisions']):
        arrays = observe(world, Q / 'shared', scene, index, method, a.output)
        if index == 0:
            first_receipt = arrays['_receipt']
            write_json(a.output / 'initial_state.json', dict(poses=world.poses(), observation=first_receipt,
                                                           finger_drive=world.finger_force_receipt))
        points = arrays['points_world_m']; depth = arrays['depth_m']
        camera = np.eye(4); camera[:3, :3] = arrays['R']; camera[:3, 3] = arrays['eye']
        above = ((points[:, 2] > VISUAL_TABLE_Z_M + .005) & (points[:, 2] < VISUAL_TABLE_Z_M + .4)
                 & (points[:, 0] > .3) & (points[:, 0] < .7) & (abs(points[:, 1]) < .25))
        image = np.zeros(depth.shape, np.uint8); image[depth > 0] = above
        _, lab = cv2.connectedComponents(image, connectivity=8)
        labels = lab[depth > 0]; ids = np.flatnonzero(above)
        seed = stream_seed(plan['model_seed'], scene, index, 'method', method)
        cdir = a.output / f'planning_{index:02d}'; cdir.mkdir()
        t0 = time.monotonic()
        if method == 'ours':
            answer = client.plan(request_id=f'{scene}:{method}:{index}', seed=seed,
                                 points_world_m=points, world_from_camera=camera)
            candidates = [dict(T=np.asarray(c['world_from_contact']), width=float(c['width_m']),
                               score=c['score'], native_rank=c['native_rank']) for c in answer['native']]
        else:
            model = np.eye(4); model[:3, 3] = [.36, -.15, -.0655]
            obs = contract.Observation.from_message(dict(schema=contract.SCHEMA, request_id=f'{scene}:{method}:{index}',
                  scene_id=scene, observation_index=index, seed=seed, rgb_uint8=arrays['rgb_uint8'],
                  depth_m=depth, points_world_m=points, K=arrays['K'], world_from_camera=camera, world_from_model=model))
            answer = client.infer(obs, method)
            candidates = []
            for rank, c in enumerate(answer['candidates'], 1):
                T = np.eye(4); T[:3, :3] = c['R']; T[:3, 3] = c['t']
                candidates.append(dict(T=T, width=float(c['width']), score=c['score'], native_rank=rank))
        write_json(cdir / 'native_response.json', answer)
        decisions = []; selected = None
        for c in candidates[:plan['native_top_k']]:
            if not len(ids):
                break
            near = ids[np.argmin(np.linalg.norm(points[ids] - c['T'][:3, 3], axis=1))]
            mask = labels == labels[near]
            motion = plan_contact_stop(c['T'], c['width'], points, mask, world.geometry, TABLE_Z_M)
            decisions.append(dict(native_rank=c['native_rank'], allowed=motion['allowed'], reason=motion['reason']))
            if motion['allowed']:
                selected = (c, motion, mask); break
        write_json(cdir / 'gate.json', dict(seed=seed, native_candidates=len(candidates), decisions=decisions,
                                          planning_s=time.monotonic() - t0))
        if selected is None:
            detail = dict(failure_category='no_native_output' if not candidates else 'common_gate_rejected',
                          native_candidates=len(candidates), planning_dir=str(cdir))
            state.record('no_candidate', len(names) - len(cleared), detail)
        else:
            c, motion, mask = selected
            write_json(cdir / 'selected.json', dict(candidate=c, plan=motion))
            executor = ExecutorV2(world, a.output, contact_stop=True,
                                  observed_points=points, observed_target_mask=mask)
            result = executor.execute(c['T'], c['width'], motion, index)
            before = len(cleared); cleared.update(result['cleared_objects'])
            assert bool(result['success']) == (len(cleared) > before), 'success without new clearing'
            state.record('physical_success' if result['success'] else 'physical_failure', len(names) - len(cleared),
                         dict(failure_category=result.get('failure_reason'), target=result.get('target'),
                              cleared_objects=result['cleared_objects'], native_rank=c['native_rank'], planning_dir=str(cdir)))
        publish()
        print(json.dumps(dict(job=a.job, attempt=index, outcome=state.attempts[-1]['outcome'],
                              cleared=len(cleared), streak=state.consecutive_failures)), flush=True)
        if state.stop_reason:
            break
    assert state.stop_reason is not None
except Exception as exc:
    write_json(a.output / 'FAILED.json', dict(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()))
    if 'publish' in globals():
        publish(False, f'{type(exc).__name__}: {exc}')
    raise
finally:
    if world is not None:
        world.close_env()
    app.close()

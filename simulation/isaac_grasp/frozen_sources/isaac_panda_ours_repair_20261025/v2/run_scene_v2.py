"""Isaac free-Panda realchain v2: one scene, one method, single RGB-D frame per attempt.

Unchanged from v1: sealed snapshot, camera, single noiseless depth frame, shared first
observation per scene, method stream seeds, native top-60 through the common observed
-cloud gate without pose adjustment, stop after two consecutive physical failures or
no candidate.  Changed (PROTOCOL_V2.md): E1-E4 in world_v2/executor_v2, O1/O2 for Ours.
Exit code 75 = a required planning service was unreachable (retryable, not scored).
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import (F, PROTOCOL_V2, V2, VISUAL_TABLE_Z_M, TABLE_Z_M, NATIVE_TOP_K, OURS_MODEL_DIR,
                       install_paths, write_json, json_default)
install_paths()
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--snapshot', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
p.add_argument('--method', required=True, choices=('ours', 'vgn', 'graspgen', 'graspnet', 'equigiga',
                                                     'contact_graspnet', 'economicgrasp', 'icgnet'))
p.add_argument('--ours-mode', choices=('inprocess', 'service', 'native'), default='inprocess')
p.add_argument('--ours-port', type=int); p.add_argument('--planner-port', type=int)
p.add_argument('--planner-authkey-file', type=Path); p.add_argument('--shared-observations-root', type=Path, required=True)
p.add_argument('--record-video', action='store_true'); p.add_argument('--events-file', type=Path)
p.add_argument('--base-seed', type=int, default=20261024); p.add_argument('--max-attempts', type=int, default=20)
p.add_argument('--threads', type=int, default=2)
AppLauncher.add_app_launcher_args(p); args = p.parse_args(); app = AppLauncher(args).app

import cv2
import numpy as np
import torch
torch.set_num_threads(args.threads)
from contract import Observation, SCHEMA
from protocol import EpisodeState, stream_seed
from world_v2 import FreeHandWorldV2
from realchain_motion import plan_realchain_motion
from realchain_observation_single import observe
from executor_v2 import ExecutorV2
from single_depth_sensor import PROTOCOL as SENSOR_PROTOCOL

EXIT_SERVICE_UNAVAILABLE = 75
SOURCES = ['run_scene_v2.py', 'common_v2.py', 'world_v2.py', 'executor_v2.py', 'target_v2.py',
           'ours_clutter_v2.py', 'ours_scorer_v2.py', 'ours_client_v2.py']
V1_SOURCES = ['single_depth_sensor.py', 'realchain_observation_single.py', 'realchain_frontend.py',
              'realchain_fullflow.py', 'realchain_motion.py', 'free_hand_world.py']


def event(scene, index, phase, outcome, details=None):
    if args.events_file is None:
        return
    data = (json.dumps(dict(method=args.method, scene=scene, attempt=index, phase=phase, outcome=outcome,
                            unix_time=time.time(), details=details), default=json_default) + '\n').encode()
    fd = os.open(args.events_file, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def scene_labels(arrays):
    """Common-gate target association, identical to v1."""
    depth = arrays['depth_m']; valid = depth > 0
    points = np.asarray(arrays['points_world_m'])
    if len(points) != int(valid.sum()):
        raise ValueError('point/pixel order differs')
    above = (points[:, 2] > VISUAL_TABLE_Z_M + .005) & (points[:, 2] < VISUAL_TABLE_Z_M + .4)
    above &= (points[:, 0] > .3) & (points[:, 0] < .7) & (np.abs(points[:, 1]) < .25)
    mask = np.zeros(depth.shape, np.uint8); mask[valid] = above
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    return labels[valid], above


def inside(pose):
    x, y, z = np.asarray(pose)[:3, 3]
    return bool(.3 < x < .7 and abs(y) < .25 and z > -.05)


def observation_audit(arrays, colours):
    rgb = np.asarray(arrays['rgb_uint8']); depth = np.asarray(arrays['depth_m']); pts = np.asarray(arrays['points_world_m'])
    flat = rgb.reshape(-1, 3)
    uniq, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-counts)[:6]
    near_table = np.abs(pts[:, 2] - VISUAL_TABLE_Z_M) < .005
    return dict(rgb_shape=list(rgb.shape), rgb_dtype=str(rgb.dtype), rgb_unique_colours=int(len(uniq)),
                rgb_top_colours=[dict(rgb=uniq[i].tolist(), fraction=float(counts[i] / len(flat))) for i in order],
                bound_colours=colours, depth_valid_pixels=int((depth > 0).sum()),
                depth_range_m=[float(depth[depth > 0].min()), float(depth[depth > 0].max())] if (depth > 0).any() else None,
                points_world=int(len(pts)), points_within_5mm_of_table=int(near_table.sum()),
                points_above_table_5mm=int((pts[:, 2] > VISUAL_TABLE_Z_M + .005).sum()), frame='world (sim root)')


def main():
    out = args.output; out.mkdir(parents=True, exist_ok=False)
    world = None; state = None; cleared = set(); lifts = 0; first_receipt = None; publish = None
    names = []
    try:
        world = FreeHandWorldV2(args.snapshot, software_camera=True, device=args.device, interpolate_hand_targets=True)
        names = list(world.names); world.park_hand(); world.step(20)
        scene = f"{world.bank['dataset']}/{world.bank['layout']}/{int(world.bank['scene_index']):03d}"
        state = EpisodeState(scene, args.method, max_attempts=args.max_attempts)
        executor = ExecutorV2(world, out, record_video=args.record_video)
        frontend = scorer = client = planner = native = None
        if args.method == 'ours' and args.ours_mode == 'native':
            # Native Panda proposer variant (ours_native_v2.py service); no clutter front end.
            from ours_client_v2 import OursClient
            native = OursClient(args.ours_port, args.planner_authkey_file.read_bytes())
            identity = native.identity
        elif args.method == 'ours':
            from ours_clutter_v2 import ClutterFrontend
            frontend = ClutterFrontend()
            if args.ours_mode == 'service':
                from ours_client_v2 import OursClient, ServiceUnavailable
                client = OursClient(args.ours_port, args.planner_authkey_file.read_bytes())
                identity = client.identity
            else:
                from ours_scorer_v2 import ClutterScorer
                scorer = ClutterScorer(OURS_MODEL_DIR, args.device, frontend=frontend)
                identity = scorer.identity
        else:
            from rpc import PlannerClient
            planner = PlannerClient(args.method, ('127.0.0.1', args.planner_port), args.planner_authkey_file.read_bytes())
            identity = planner.identity
        write_json(out / 'runtime_install.json', dict(
            protocol=PROTOCOL_V2, sensor_protocol=SENSOR_PROTOCOL, method=args.method, ours_mode=args.ours_mode if frontend else None,
            source_sha256={n: hashlib.sha256((V2 / n).read_bytes()).hexdigest() for n in SOURCES},
            v1_source_sha256={n: hashlib.sha256((F / 'runtime' / n).read_bytes()).hexdigest() for n in V1_SOURCES},
            snapshot_sha256=world.bank['snapshot_file_sha256'], model_identity=identity,
            colours=world.colour_receipt, finger_drive=world.finger_force_receipt,
            native_candidate_order=True, candidate_pose_adjustment=False, arm_ik=False, native_top_k=NATIVE_TOP_K,
            physical_table_z_m=TABLE_Z_M, visual_table_z_m=VISUAL_TABLE_Z_M,
            gate_target_association='raw above-table component nearest candidate contact centre (v1, unchanged)',
            execution_target='E2 argmax collision-mesh samples between pads at commanded pose', dex_noise=False))

        def publish():
            poses = world.poses(); left = [n for n in names if inside(poses[n])]
            physical = sum(a['outcome'] in ('physical_success', 'physical_failure') for a in state.attempts)
            successes = sum(a['outcome'] == 'physical_success' for a in state.attempts)
            categories = {}
            for a in state.attempts:
                key = (a.get('detail') or {}).get('failure_category') if a['outcome'] == 'physical_failure' else a['outcome']
                if a['outcome'] != 'physical_success':
                    categories[key] = categories.get(key, 0) + 1
            report = dict(schema='paired_panda_episode_v2', protocol=PROTOCOL_V2, method=args.method, scene_id=scene,
                          valid=state.valid, stop_reason=state.stop_reason, invalid_reason=state.invalid_reason,
                          objects=names, attempts=state.attempts, snapshot_sha256=world.bank['snapshot_file_sha256'],
                          physical_attempts=physical, physical_successes=successes, lift_successes=lifts,
                          objects_cleared=len(cleared), cleared_objects=sorted(cleared),
                          complete_scene_success=len(cleared) == len(names), workspace_objects_left=left,
                          workspace_objects_left_count=len(left), lost_objects=[n for n in names if n not in left and n not in cleared],
                          failure_categories=categories, shared_observation=first_receipt)
            write_json(out / 'progress.json', report)
            if state.stop_reason:
                write_json(out / 'paired_episode.json', report)

        publish()
        for index in range(args.max_attempts):
            event(scene, index, 'observation', 'start')
            arrays = observe(world, args.shared_observations_root, scene, index, args.method, out)
            if index == 0:
                first_receipt = arrays['_receipt']
            R, eye, K = arrays['R'], arrays['eye'], arrays['K']; Twc = np.eye(4); Twc[:3, :3] = R; Twc[:3, 3] = eye
            points = arrays['points_world_m']; labels, above = scene_labels(arrays)
            seed = stream_seed(args.base_seed, scene, index, 'method', args.method)
            np.random.seed(seed); torch.manual_seed(seed)
            cdir = out / f'planning_{index:02d}'; cdir.mkdir()
            audit = dict(observation=observation_audit(arrays, world.colour_receipt)) if index == 0 else None
            candidates = []; stages = None
            t_plan = time.time()
            if native is not None:
                answer = native.plan(request_id=f'{scene}:ours_native:{index}', seed=seed,
                                     points_world_m=points, world_from_camera=Twc)
                write_json(cdir / 'native_scoring.json', {k: v for k, v in answer.items() if k != 'identity'})
                for row in answer['native']:
                    candidates.append(dict(T=np.asarray(row['world_from_contact']), width=float(row['width_m']),
                                           score=row['score'], native_rank=row['native_rank']))
            elif frontend is not None:
                f = frontend.generate(arrays['depth_m'], dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]),
                                      arrays['rgb_uint8'][:, :, ::-1], seed)
                sc = f['scene']
                if sc is not None:
                    np.savez_compressed(cdir / 'segmentation.npz', obj_img=sc['obj_img'].astype(np.int16),
                                        label=sc['label'].astype(np.int16), pts=sc['pts'].astype(np.float32))
                write_json(cdir / 'frontend.json', dict(status=f['status'], counts=f['counts'], objects=f['objects'],
                                                       plane=f['plane'], describe=frontend.describe()))
                if audit is not None:
                    audit['ours_frontend'] = dict(status=f['status'], counts=f['counts'], n_instances=len(f['objects']),
                        instance_points=[o['n_points'] for o in f['objects']], segmentation_file=str(cdir / 'segmentation.npz'),
                        object_points_camera=int(len(sc['pts'])) if sc is not None else 0,
                        scene_points_camera=int(len(f['scene_points_camera'])), frame='camera optical (real code)')
                    if sc is not None:
                        vis = (sc['obj_img'].astype(np.int32) * 47 % 255).astype(np.uint8)
                        cv2.imwrite(str(cdir / 'segmentation_labels.png'), cv2.applyColorMap(vis, cv2.COLORMAP_JET) * (sc['obj_img'] > 0)[..., None])
                        cv2.imwrite(str(cdir / 'observation_rgb.png'), np.ascontiguousarray(arrays['rgb_uint8'][:, :, ::-1]))
                if f['candidates']:
                    request = dict(request_id=f'{scene}:ours:{index}', seed=seed, candidates=f['candidates'],
                                   objects=f['objects'], object_points_camera=sc['pts'],
                                   scene_points_camera=f['scene_points_camera'], top_k=NATIVE_TOP_K)
                    answer = client.plan(**request) if client is not None else scorer.plan(request)
                    stages = answer.pop('stages')
                    write_json(cdir / 'scoring.json', {k: v for k, v in answer.items() if k not in ('scored',)} |
                               dict(scored_summary={k: v for k, v in answer['scored'].items() if k != 'ranked'},
                                    n_ranked_valid=len(answer['scored']['ranked'])))
                    for row in answer['native']:
                        T = Twc @ np.asarray(row['camera_from_contact'])
                        candidates.append(dict(T=T, width=float(row['width_m']), score=row['score'], valid=row['valid'],
                                               obj=row['obj'], native_rank=row['native_rank'], candidate_index=row['candidate_index']))
            else:
                Twm = np.eye(4); Twm[:3, 3] = [.36, -.15, -.0655]
                obs = Observation.from_message(dict(schema=SCHEMA, request_id=f'{scene}:{args.method}:{index}',
                    scene_id=scene, observation_index=index, seed=seed, rgb_uint8=arrays['rgb_uint8'], depth_m=arrays['depth_m'],
                    points_world_m=points, K=K, world_from_camera=Twc, world_from_model=Twm))
                response = planner.infer(obs, args.method); write_json(cdir / 'rpc_candidates.json', response)
                if audit is not None:
                    audit['rpc'] = dict(native_metadata=response.get('native_metadata'),
                                        candidate_filter_counts=response.get('candidate_filter_counts'),
                                        world_from_model=Twm, observation_input_identity=obs.input_identity())
                for rank, c in enumerate(response['candidates'], 1):
                    T = np.eye(4); T[:3, :3] = c['R']; T[:3, 3] = c['t']
                    candidates.append(dict(T=T, width=float(c['width']), score=c['score'], native_rank=rank))
            plan_s = time.time() - t_plan
            if audit is not None:
                write_json(out / 'input_audit.json', audit)
            selected = None; decisions = []; above_ids = np.flatnonzero(above)
            for c in candidates[:NATIVE_TOP_K]:
                if not len(above_ids):
                    break
                nearest = above_ids[np.argmin(np.linalg.norm(points[above_ids] - c['T'][:3, 3], axis=1))]
                target_mask = labels == labels[nearest]
                plan = plan_realchain_motion(c['T'], c['width'], points, target_mask, world.geometry, TABLE_Z_M)
                decisions.append(dict(native_rank=c['native_rank'], allowed=plan['allowed'], reason=plan['reason']))
                if plan['allowed']:
                    selected = (c, plan); break
            write_json(cdir / 'gate.json', dict(native_candidates=len(candidates), decisions=decisions, planning_s=plan_s,
                                               common_gate='observed_sweep_no_pose_adjustment', ik=False))
            if selected is None:
                state.record('no_candidate', remaining=len(names) - len(cleared),
                             detail=dict(native_candidates=len(candidates), planning_s=plan_s, gate=str(cdir / 'gate.json')))
                event(scene, index, 'planning', 'no_candidate'); publish(); break
            c, plan = selected
            write_json(cdir / 'selected.json', dict(candidate=c, plan=plan))
            if stages is not None and c.get('candidate_index') in stages:
                with gzip.open(cdir / 'selected_stages.json.gz', 'wt', encoding='utf-8') as s:
                    json.dump(stages[c['candidate_index']], s, default=json_default)
            event(scene, index, 'execution', 'start', dict(native_rank=c['native_rank']))
            result = executor.execute(c['T'], c['width'], plan, index)
            lifts += int(result['lift_success']); cleared.update(result['cleared_objects'])
            outcome = 'physical_success' if result['success'] else 'physical_failure'
            state.record(outcome, remaining=len(names) - len(cleared),
                         detail=dict(failure_category=result.get('failure_category'), failure_reason=result.get('failure_reason'),
                                     failure_subtype=result.get('failure_subtype'), target=result.get('target'),
                                     held_objects=result.get('held_objects'), cleared_objects=result['cleared_objects'],
                                     native_rank=c['native_rank'], planning_s=plan_s, planning_dir=str(cdir),
                                     max_net_contact_force_n=result.get('max_net_contact_force_n')))
            event(scene, index, 'execution', outcome, dict(failure_category=result.get('failure_category'),
                                                          cleared_objects=result['cleared_objects']))
            publish()
            if state.stop_reason:
                break
    except Exception as exc:
        unavailable = type(exc).__name__ in ('ServiceUnavailable', 'ConnectionRefusedError', 'ConnectionResetError', 'EOFError', 'BrokenPipeError')
        write_json(out / 'HALT.json', dict(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
                                          retryable_service_unavailable=unavailable))
        if unavailable:
            return EXIT_SERVICE_UNAVAILABLE
        if state is not None and state.stop_reason is None:
            state.record('interface_error' if args.method == 'ours' else 'model_error', remaining=len(names) - len(cleared),
                         detail=dict(error_type=type(exc).__name__, error=str(exc)))
            if publish is not None:
                publish()
        if not (out / 'paired_episode.json').exists():
            write_json(out / 'paired_episode.json', dict(schema='paired_panda_episode_v2', protocol=PROTOCOL_V2,
                       method=args.method, valid=False, stop_reason='invalid_halt', invalid_reason=str(exc), attempts=[]))
        raise
    finally:
        if world is not None:
            world.close_env()
    return 0


code = 1
try:
    code = main()
finally:
    app.close()
    sys.exit(code)

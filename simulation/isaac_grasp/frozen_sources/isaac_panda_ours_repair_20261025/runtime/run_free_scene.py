"""One paired scene: native Ours proposals, free Panda hand, real PhysX grasps."""
from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(f'{_ARTIFACT_ROOT}')
F = ROOT/'free_panda_benchmark_20261024'
B = ROOT/'multi_dataset_benchmark_20261024'
L = ROOT/'legacy_isaac_reproduction_20261023'
sys.path[:0] = [str(F/'runtime'), str(B/'runtime/vendor'), str(B/'runtime'),
                str(B/'planners'), str(ROOT/'benchmark_object_sets_20261024/compat'),
                str(L/'compatdeps'), str(L/'compat')]
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
os.environ.setdefault('OMNI_KIT_ALLOW_ROOT', '1')
os.environ.setdefault('ISAAC_ASSET_ROOT', str(L/'official_assets'))
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--snapshot', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--model-dir', type=Path, required=True)
parser.add_argument('--base-seed', type=int, default=20261024)
parser.add_argument('--max-attempts', type=int, default=20)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
import torch
from PIL import Image, ImageDraw
from isaaclab.sensors.camera.utils import create_pointcloud_from_depth
from contract import Observation
from protocol import EpisodeState, apply_dex_noise, observation_digest, stream_seed
from candidate_bridge import estimate_observed_table_z
from contact_audit import _contact_buffers, classify_contact, AUDIT_POLICY
from free_hand_world import FreeHandWorld, CAM_EYE, CAM_TARGET
from free_hand_planner import OursCandidateSource
from free_hand_gate import FreeHandGate, MAX_OPENING_M, SAMPLE_M


def serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, default=serial, allow_nan=False)+'\n')
    temp.replace(path)


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, default=serial, allow_nan=False)+'\n')


def helpers():
    source = L/'reference/RobotManipulationSuite-main/scripts/taskgeo_grasp_demo.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() ==\
        'b984032c4c014f1ca8b85cb703e6ca81c4b3059c9ff4656a441b664266b5a68d'
    names = {'camera_extrinsics', 'capture', 'estimate_table_z', 'save_video'}
    tree = ast.parse(source.read_text())
    code = ast.fix_missing_locations(ast.Module(
        body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names],
        type_ignores=[]))
    scope = dict(np=np, torch=torch, CAM_EYE=CAM_EYE, CAM_TARGET=CAM_TARGET,
                 create_pointcloud_from_depth=create_pointcloud_from_depth)
    exec(compile(code, str(source), 'exec'), scope)
    return scope


class ContactFailure(RuntimeError): pass
class MotionVeto(RuntimeError): pass


class Executor:
    def __init__(self, world, gate, output, state_path, names, scene_id):
        self.world, self.gate, self.out, self.state_path = world, gate, output, state_path
        self.names, self.scene_id = names, scene_id
        self.phase, self.target, self.index = 'transfer', None, 0
        self.frames, self.frame_counter = [], 0
        self.audit_calls = 0

    def refresh(self):
        poses = self.world.poses()
        self.gate.refresh_poses(poses)
        return poses

    def audit(self):
        self.audit_calls += 1
        contacts, proximity = [], []
        for label, sensor in self.world.contact_views.items():
            buffers = _contact_buffers(sensor)
            for i, name in enumerate(self.names):
                row = classify_contact(label, name, self.phase, self.target, buffers, i)
                if row:
                    (contacts if row['classification']=='contact' else proximity).append(row)
        if contacts or proximity:
            append(self.out/'live_contacts.jsonl', dict(attempt=self.index, phase=self.phase,
                   target=self.target, audit_policy=AUDIT_POLICY,
                   contacts=contacts, proximity_contacts=proximity))
        forbidden = [row for row in contacts if not row['allowed_target_finger_contact']]
        if forbidden: raise ContactFailure('forbidden PhysX contact: '+json.dumps(forbidden[:5]))

    def frame(self):
        self.frame_counter += 1
        if self.frame_counter % 2: return
        camera = self.world.video_cam
        camera._is_outdated[:] = True
        camera.update(dt=0., force_recompute=True)
        rgb = camera.data.output['rgb'][0, ..., :3].detach().cpu().numpy().copy()
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 720, 30), fill=(245,245,245))
        draw.text((8, 8), f'{self.scene_id} | attempt {self.index+1} | {self.phase} | {self.target}',
                  fill=(20,20,20))
        self.frames.append(np.asarray(image))

    def step(self, n=1, tcp=None):
        hand = self.world.geometry.pgi_grasp_to_hand_pose(tcp) if tcp is not None else None
        self.world.step(n, hand, on_control_step=self.frame, on_physics_step=self.audit)

    def segment(self, target, phase, gap):
        current = self.world.measured_tcp_pose()
        distance = float(np.linalg.norm(target[:3,3]-current[:3,3]))
        count = max(1, int(np.ceil(distance/SAMPLE_M)))
        for i in range(1, count+1):
            tcp = target.copy()
            tcp[:3,3] = current[:3,3]+(target[:3,3]-current[:3,3])*(i/count)
            self.phase = 'contact' if phase=='approach' and count-i < 10 else phase
            poses = self.refresh()
            anchor = None
            measured = self.world.measured_tcp_pose()
            if phase in ('lift','carry'):
                hand = self.world.geometry.pgi_grasp_to_hand_pose(measured)
                anchor = np.linalg.inv(hand)@poses[self.target]
            opening = min(MAX_OPENING_M, max(0., gap, self.world.measured_gap()))
            verdict = self.gate.check_segment(measured, tcp, opening, phase=
                      'near_contact' if self.phase=='contact' else phase,
                      target=self.target, held_anchor=anchor)
            if not verdict['allowed']: raise MotionVeto(json.dumps(verdict, default=serial))
            self.step(2 if self.phase=='contact' else 1, tcp)

    def execute(self, plan, candidate, metadata, index):
        self.index, self.target, self.phase = index, plan['target'], 'transfer'
        self.frames, self.frame_counter = [], 0
        transforms, opening = plan['transforms'], plan['open_gap_m']
        before = self.world.poses()[self.target].copy()
        self.refresh()
        precheck = self.gate.check_pose(transforms['pre'], opening, phase='pre', target=self.target)
        if not precheck['allowed']: raise MotionVeto(json.dumps(precheck))
        self.world.reset_hand_pose(transforms['pre'], opening)
        self.step(8, transforms['pre'])
        self.segment(transforms['contact'], 'approach', opening)
        self.phase = 'close'
        self.step(10, transforms['contact'])
        initial_gap = self.world.measured_gap()
        q = self.world.geometry.opening_to_joint(max(0., min(initial_gap, MAX_OPENING_M)))
        floor = float(np.nextafter(np.float32(self.world.geometry.opening_to_joint(0.)), np.float32(np.inf)))
        for _ in range(40):
            q = max(floor, q-.03*.05)
            self.world.set_finger_target(q)
            self.step(1, transforms['contact'])
        self.step(15, transforms['contact'])
        self.segment(transforms['lift'], 'lift', 0.)
        self.phase = 'lift'
        self.step(20, transforms['lift'])
        after = self.world.poses()[self.target]
        measured = self.world.measured_tcp_pose()
        lifted = float(after[2,3]-before[2,3])
        distance = float(np.linalg.norm(after[:3,3]-measured[:3,3]))
        success = lifted > .05 and distance < .10
        result = dict(target=self.target, success=success, lifted_m=lifted,
                      object_to_tcp_m=distance, gap_before_m=initial_gap,
                      gap_after_m=self.world.measured_gap(),
                      source_rank=metadata['source_rank'], cluster_id=metadata['cluster_id'],
                      candidate=candidate, actual_tcp=measured, arm_ik_used=False)
        if success:
            self.segment(transforms['place'], 'carry', 0.)
            self.phase = 'release'
            self.world.set_gap(MAX_OPENING_M)
            self.step(38, transforms['place'])
        else:
            self.phase = 'release'
            self.world.set_gap(MAX_OPENING_M)
            self.step(8, transforms['lift'])
            self.segment(transforms['retreat'], 'retreat', MAX_OPENING_M)
        self.world.park_hand()
        self.world.step(10)
        result['video'] = f'attempt_{index:02d}.mp4'
        return result


def main():
    out = args.output
    if out.exists(): raise FileExistsError('refusing to overwrite run: '+str(out))
    out.mkdir(parents=True)
    state_path = F/'state/STATUS.json'
    write(state_path, dict(phase='initializing', pid=os.getpid(), output=str(out),
                          scene_id='egad/packed/003', protocol='free_panda_same_snapshot_v1'))
    h = helpers()
    world = FreeHandWorld(args.snapshot, software_camera=True, device=args.device)
    names = tuple(world.names)
    scene_id = f"{world.bank['dataset']}/{world.bank['layout']}/{world.bank['scene_index']:03d}"
    state = EpisodeState(scene_id, 'ours', max_attempts=args.max_attempts)
    scene = {item['runtime_name']:dict(collision_path=Path(item['resolved_asset_dir'])/'collision.obj',
             T_root_object=world.poses()[item['runtime_name']]) for item in world.bank['objects']}
    gate = FreeHandGate(scene, world.geometry)
    executor = Executor(world, gate, out, state_path, names, scene_id)
    model = OursCandidateSource(args.model_dir, args.device, clutter=world.bank['layout']=='pile')
    write(out/'runtime_install.json', dict(protocol='free_panda_same_snapshot_v1',
          snapshot_sha256=world.bank['snapshot_file_sha256'], model=model.identity,
          world_restore=world.restore_receipt, arm_present=False, ik_used=False,
          hand_physics='kinematic palm and real 20N driven dynamic finger joints',
          source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__), F/'runtime/free_hand_world.py',
                                   F/'runtime/free_hand_gate.py', F/'runtime/free_hand_planner.py']}))
    reference_path = B/'results/shared_observations'/world.bank['dataset']/world.bank['layout']/f"{world.bank['scene_index']:03d}.json"
    reference = json.loads(reference_path.read_text())
    tensor = Path(reference['tensor_npz_path'])
    assert hashlib.sha256(tensor.read_bytes()).hexdigest() == reference['tensor_npz_sha256']
    frozen_first = np.load(tensor)

    def active():
        return [name for name, pose in world.poses().items()
                if pose[2,3]>-.05 and .3<pose[0,3]<.7 and abs(pose[1,3])<.25]

    def publish():
        attempts = state.attempts
        success = sum(a['outcome']=='physical_success' for a in attempts)
        physical = sum(a['outcome'] in ('physical_success','physical_failure') for a in attempts)
        remaining = len(active())
        report = dict(schema='paired_panda_episode_v1', protocol='free_panda_same_snapshot_v1',
            scene_id=scene_id, method='ours', objects=list(names), attempts=attempts,
            valid=state.valid, stop_reason=state.stop_reason, invalid_reason=state.invalid_reason,
            objects_left_on_table=remaining, physical_successes=success,
            physical_attempts=physical, objects_cleared=5-remaining,
            g6_cleared='bank_01' not in active(), contact_audit_calls=executor.audit_calls)
        write(out/'progress.json', report)
        write(state_path, dict(phase='finished' if state.stop_reason else 'running', pid=os.getpid(),
              updated_unix=time.time(), output=str(out), **report))
        if state.stop_reason: write(out/'paired_episode.json', report)

    try:
        for index in range(args.max_attempts):
            world.park_hand()
            world.step(2)
            if index == 0:
                rgb, depth, K, R, eye, points = [frozen_first[k] for k in
                   ('rgb_uint8','depth_m','K','R','eye','points_world_m')]
                noise = dict(source='frozen_paired_first_observation', reference=str(reference_path),
                             seed=reference['noise_seed'])
            else:
                _points, rgb, clean, K, (R,eye) = h['capture'](world, world.camera, 0., np.random.default_rng(0))
                depth, noise = apply_dex_noise(clean, base_seed=args.base_seed,
                                               scene_id=scene_id, observation_index=index)
                cp = create_pointcloud_from_depth(torch.as_tensor(K, device=args.device),
                        torch.as_tensor(depth, device=args.device)).cpu().numpy().astype(np.float64)
                valid = np.isfinite(cp).all(axis=1) & (cp[:,2]>0)
                points = cp[valid]@np.asarray(R).T+np.asarray(eye)
            digest = observation_digest(depth,rgb,K,R,eye)
            if index == 0 and digest != reference['digest']:
                raise RuntimeError('frozen first observation digest mismatch')
            append(out/'observation_receipts.jsonl',dict(attempt=index,digest=digest,noise=noise))
            table_z, estimate = estimate_observed_table_z(points,h['estimate_table_z'])
            camera_T=np.eye(4);camera_T[:3,:3]=R;camera_T[:3,3]=eye
            model_T=np.eye(4);model_T[:3,3]=[.36,-.15,-.0655]
            observation=Observation(f'{scene_id}:ours:free:{index}',scene_id,index,
                stream_seed(args.base_seed,scene_id,index,'method','ours'),rgb,depth,points,K,camera_T,model_T)
            np.random.seed(observation.seed)
            torch.manual_seed(observation.seed)
            began=time.monotonic()
            proposals=model.propose(observation,observation.seed,table_z=table_z)
            write(out/f'candidates_{index:02d}.json', proposals.info)
            executor.refresh()
            selected=None; decisions=[]
            for cluster in proposals.info['clusters']:
                eligible=[(i,m) for i,m in enumerate(proposals.candidate_metadata)
                          if m['cluster_id']==cluster['cluster_id'] and m.get('panda_width_eligible',True)
                          and 0<float(proposals.candidates[i]['width'])<=MAX_OPENING_M][:60]
                top=proposals.candidates[eligible[0][0]]['score'] if eligible else 0.
                best=None
                centroid=np.asarray(cluster.get('visible_centroid_root_xy',cluster['centroid_root_xy']))
                for candidate_index,meta in eligible:
                    c=proposals.candidates[candidate_index]
                    if best is not None and c['score']<top-.15:break
                    T=np.asarray(meta['root_from_pgi'])
                    plan=gate.plan_candidate(T,float(c['width']))
                    decisions.append(dict(rank=meta['source_rank'],cluster_id=meta['cluster_id'],
                                          allowed=plan['allowed'],reason=plan.get('reason'),
                                          component=plan.get('component'),obstacle=plan.get('obstacle')))
                    offset=float(np.linalg.norm(T[:2,3]-centroid))
                    if plan['allowed'] and (best is None or (c['score']>=top-.15 and offset<best[0])):
                        best=(offset,plan,c,meta)
                if best is not None: selected=best;break
            append(out/'candidate_gate_receipts.jsonl',dict(attempt=index,table_estimation=estimate,
                   native_candidates=len(proposals.candidates),decisions=decisions,
                   planning_seconds=time.monotonic()-began,ik_used=False))
            if selected is None:
                state.record('no_candidate',remaining=len(active()),detail=dict(
                    native_candidates=len(proposals.candidates),decisions=decisions))
                publish();break
            _,plan,candidate,meta=selected
            execution=None;failure=None
            try:
                execution=executor.execute(plan,candidate,meta,index)
            except Exception as error:
                failure=error
            finally:
                if executor.frames:
                    import imageio
                    imageio.mimsave(out/f'attempt_{index:02d}.mp4',executor.frames,
                                     fps=10,codec='libx264',quality=8)
                    Image.fromarray(executor.frames[len(executor.frames)//2]).save(out/f'attempt_{index:02d}_mid.png')
                    executor.frames=[]
            if failure:
                outcome=('safety_veto' if isinstance(failure,MotionVeto) else
                         'contact_audit_error' if isinstance(failure,ContactFailure) else 'interface_error')
                state.record(outcome,remaining=len(active()),detail=dict(error_type=type(failure).__name__,error=str(failure)))
            else:
                state.record('physical_success' if execution['success'] else 'physical_failure',
                             remaining=len(active()),detail=dict(execution=execution,planning=proposals.info))
            publish()
            if state.stop_reason:break
    except Exception as error:
        write(out/'HALT.json',dict(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc()))
        if not state.stop_reason:
            state.record('interface_error',remaining=len(active()),
                         detail=dict(error_type=type(error).__name__,error=str(error)))
            publish()
        raise
    finally:
        world.close_env()


try:
    main()
finally:
    app.close()

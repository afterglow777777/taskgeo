"""One shared-observation scene with Ours or an external RPC planner."""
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
parser.add_argument('--method', choices=('ours', 'vgn', 'graspgen', 'graspnet',
                                         'equigiga', 'contact_graspnet',
                                         'economicgrasp', 'icgnet'), required=True)
parser.add_argument('--model-dir', type=Path)
parser.add_argument('--planner-port', type=int)
parser.add_argument('--planner-authkey-file', type=Path)
parser.add_argument('--shared-observations-root', type=Path, required=True)
parser.add_argument('--record-video', action='store_true', default=False)
parser.add_argument('--events-file', type=Path)
parser.add_argument('--base-seed', type=int, default=20261024)
parser.add_argument('--max-attempts', type=int, default=20)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.method == 'ours' and args.model_dir is None:
    parser.error('--model-dir is required for method=ours')
if args.method != 'ours' and (args.planner_port is None or args.planner_authkey_file is None):
    parser.error('--planner-port and --planner-authkey-file are required for external methods')
app = AppLauncher(args).app

import numpy as np
import torch
from PIL import Image, ImageDraw
from isaaclab.sensors.camera.utils import create_pointcloud_from_depth
from contract import Observation, SCHEMA
from protocol import EpisodeState, apply_dex_noise, observation_digest, stream_seed
from candidate_bridge import estimate_observed_table_z
from contact_audit import _contact_buffers, classify_contact, AUDIT_POLICY
from free_hand_world import FreeHandWorld, CAM_EYE, CAM_TARGET
from free_hand_planner import OursCandidateSource
from free_hand_gate import (MAX_OPENING_M, SAMPLE_M, APPROACH_M,
                            LIFT_M, PARK_PGI_POSITION_ROOT_M,
                            WORKSPACE_X_M, WORKSPACE_Y_M)

FORCE_POLICY = 'free_panda_clearance_projected_v3'
SHARED_OBSERVATION_PROTOCOL = 'free_panda_shared_observation_v1'
PHYSICAL_TABLE_Z_M = -0.015499949455
VISUAL_TABLE_Z_M = -0.012699991463
PLANNED_CLEARANCE_M = 0.0021
MEASURED_CLEARANCE_M = 0.002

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


def append_event(path, *, method, scene, attempt, phase, outcome, details=None):
    if path is None:
        return
    row = dict(method=method, scene=scene, attempt=attempt, phase=phase,
               outcome=outcome, unix_time=time.time())
    if details is not None:
        row['details'] = details
    payload = (json.dumps(row, default=serial, allow_nan=False) + '\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    try:
        written = os.write(fd, payload)
        if written != len(payload):
            raise OSError(f'short append-only event write: {written}/{len(payload)}')
    finally:
        os.close(fd)


def load_visual_meshes():
    mesh_dir = L/'compat/assets/panda_urdf/meshes/visual'
    expected = {'hand.obj': '3c95c6f99024842a8b9e73629dacc30ac5ee459feb0dbcc16df765fd27620584',
                'finger.obj': 'c6959401c281e6d5b4486f08072140b6fdb3461678face301ac448cec06322d3'}
    result = {}
    for name in ('hand.obj', 'finger.obj'):
        path = mesh_dir/name
        digest = sha256_file(path)
        if digest != expected[name]:
            raise RuntimeError(f'visual Panda mesh SHA mismatch: {path} {digest}')
        vertices = np.asarray([[float(v) for v in line.split()[1:4]]
                               for line in path.read_text(encoding='utf-8').splitlines()
                               if line.startswith('v ')], dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or\
                not np.isfinite(vertices).all():
            raise RuntimeError(f'invalid visual mesh vertices: {path}')
        result[name] = vertices
    return result


def mesh_min_z(geometry, visual, T_pgi, gap):
    hand = geometry.pgi_grasp_to_hand_pose(np.asarray(T_pgi, dtype=np.float64))
    collision_z = []
    for vertices, _faces in geometry.collision_meshes_at_opening(float(gap)).values():
        world_vertices = vertices @ hand[:3, :3].T + hand[:3, 3]
        collision_z.append(float(world_vertices[:, 2].min()))
    q = geometry.opening_to_joint(float(gap))
    visual_z = [float((visual['hand.obj'] @ hand[:3, :3].T + hand[:3, 3])[:, 2].min())]
    left = visual['finger.obj'] + np.asarray([0., q, geometry.finger_joint_z_m])
    right = visual['finger.obj'] @ np.diag((-1., -1., 1.)) +\
            np.asarray([0., -q, geometry.finger_joint_z_m])
    visual_z.extend(float((v @ hand[:3, :3].T + hand[:3, 3])[:, 2].min())
                    for v in (left, right))
    return min(collision_z), min(visual_z)


def project_clearance_plan(plan, geometry, visual):
    """Translate trajectory upward to clear both locked table surfaces."""
    original_transforms = {key: np.asarray(value, dtype=np.float64).copy()
                           for key, value in plan['transforms'].items()}
    transforms = {key: np.asarray(value, dtype=np.float64).copy()
                  for key, value in plan['transforms'].items()}
    gaps = (float(plan['open_gap_m']), 0.0)
    raw = {}
    for key in ('pre', 'contact', 'retreat', 'lift'):
        vals = [mesh_min_z(geometry, visual, transforms[key], gap) for gap in gaps]
        raw[key] = dict(collision_min_z_m=min(v[0] for v in vals),
                        visual_min_z_m=min(v[1] for v in vals))
    surfaces = (('collision', PHYSICAL_TABLE_Z_M), ('visual', VISUAL_TABLE_Z_M))
    delta = max([0.] + [plane + PLANNED_CLEARANCE_M - x[mesh + '_min_z_m']
                        for x in raw.values() for mesh, plane in surfaces])
    for key in ('pre', 'contact', 'retreat', 'lift'):
        transforms[key][2, 3] += delta
    # A failed grasp retreats fully open; use the actual recovery opening.
    retreat_vals = [mesh_min_z(geometry, visual, transforms['retreat'], gap)
                    for gap in (0.0, MAX_OPENING_M)]
    retreat_delta = max(0., PHYSICAL_TABLE_Z_M + PLANNED_CLEARANCE_M - min(v[0] for v in retreat_vals),
                         VISUAL_TABLE_Z_M + PLANNED_CLEARANCE_M - min(v[1] for v in retreat_vals))
    transforms['retreat'][2, 3] += retreat_delta
    place = transforms['place']
    place_vals = [mesh_min_z(geometry, visual, place, gap) for gap in (0.0, MAX_OPENING_M)]
    place_collision = min(v[0] for v in place_vals)
    place_visual = min(v[1] for v in place_vals)
    place_delta = max(0., PHYSICAL_TABLE_Z_M + PLANNED_CLEARANCE_M - place_collision,
                         VISUAL_TABLE_Z_M + PLANNED_CLEARANCE_M - place_visual)
    place[2, 3] += place_delta
    projected = {}
    for key in ('pre', 'contact', 'retreat', 'lift'):
        vals=[mesh_min_z(geometry,visual,transforms[key],gap) for gap in gaps]
        pc=min(v[0] for v in vals); pv=min(v[1] for v in vals)
        projected[key]=dict(collision_min_z_m=pc,visual_min_z_m=pv,
            collision_to_physical_table_m=pc-PHYSICAL_TABLE_Z_M,
            collision_to_visual_table_m=pc-VISUAL_TABLE_Z_M,
            visual_to_physical_table_m=pv-PHYSICAL_TABLE_Z_M,
            visual_to_visual_table_m=pv-VISUAL_TABLE_Z_M)
        if min(projected[key][name] for name in ('collision_to_physical_table_m',
                    'visual_to_visual_table_m')) < PLANNED_CLEARANCE_M-1e-9:
            raise RuntimeError(f'planned Panda clearance projection failed for {key}: {projected[key]}')
    place_check=[mesh_min_z(geometry,visual,place,gap) for gap in (0., MAX_OPENING_M)]
    place_pc=min(x[0] for x in place_check); place_pv=min(x[1] for x in place_check)
    if place_pc-PHYSICAL_TABLE_Z_M<PLANNED_CLEARANCE_M-1e-9 or\
            place_pv-VISUAL_TABLE_Z_M<PLANNED_CLEARANCE_M-1e-9:
        raise RuntimeError('planned Panda clearance projection failed for place')
    plan = dict(plan)
    plan['transforms'] = transforms
    plan['clearance_projection'] = dict(
        table_collision_z_m=PHYSICAL_TABLE_Z_M, table_visual_z_m=VISUAL_TABLE_Z_M,
        required_planned_clearance_m=PLANNED_CLEARANCE_M,
        trajectory_delta_z_m=delta, place_delta_z_m=place_delta,
        retreat_delta_z_m=retreat_delta,
        original_transforms=original_transforms,
        projected_transforms={k: v.copy() for k, v in transforms.items()},
        unprojected_minima=raw, projected_minima=projected,
        place_unprojected_minima=dict(collision_min_z_m=place_collision, visual_min_z_m=place_visual),
        place_projected_minima=dict(collision_min_z_m=place_pc,visual_min_z_m=place_pv,
            collision_clearance_m=place_pc-PHYSICAL_TABLE_Z_M,
            visual_clearance_m=place_pv-VISUAL_TABLE_Z_M))
    return plan


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def shared_observation(world, capture_fn, args, *, scene_id, observation_index=0):
    """Load or atomically create the common first noisy observation for a scene."""
    import fcntl

    bank = world.bank
    rel = Path(str(bank['dataset'])) / str(bank['layout']) / f"{int(bank['scene_index']):03d}"
    directory = args.shared_observations_root / rel
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / 'observation.json'
    npz_path = directory / 'observation.npz'
    lock_path = directory / '.observation.lock'
    noise_seed = stream_seed(args.base_seed, scene_id, observation_index, 'noise')
    with lock_path.open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if json_path.exists() != npz_path.exists():
            raise RuntimeError('shared observation manifest/tensor pair is incomplete')
        if json_path.exists():
            metadata = json.loads(json_path.read_text(encoding='utf-8'))
            if metadata.get('schema') != 'free_panda_shared_observation_v1' or\
                    metadata.get('scene_id') != scene_id or\
                    metadata.get('snapshot_sha256') != bank['snapshot_file_sha256'] or\
                    metadata.get('noise_seed') != noise_seed:
                raise RuntimeError('shared observation identity differs from this snapshot/protocol')
            if metadata.get('tensor_sha256') != sha256_file(npz_path):
                raise RuntimeError('shared observation tensor SHA-256 mismatch')
            with np.load(npz_path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in
                          ('rgb_uint8', 'depth_m', 'K', 'R', 'eye', 'points_world_m')}
            digest = observation_digest(arrays['depth_m'], arrays['rgb_uint8'],
                                        arrays['K'], arrays['R'], arrays['eye'])
            if digest != metadata.get('observation_digest'):
                raise RuntimeError('shared observation content digest mismatch')
            source = 'reused_shared_root'
        else:
            _clean_points, rgb, clean_depth, K, (R, eye) = capture_fn(
                world, world.camera, 0.0, np.random.default_rng(0))
            depth, noise = apply_dex_noise(clean_depth, base_seed=args.base_seed,
                                           scene_id=scene_id,
                                           observation_index=observation_index)
            camera_points = create_pointcloud_from_depth(
                torch.as_tensor(K, device=args.device),
                torch.as_tensor(depth, device=args.device)).cpu().numpy()
            camera_points = np.asarray(camera_points, dtype=np.float64)
            valid = np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > 0)
            points = camera_points[valid] @ np.asarray(R).T + np.asarray(eye)
            arrays = dict(rgb_uint8=np.ascontiguousarray(rgb, dtype=np.uint8),
                          depth_m=np.ascontiguousarray(depth, dtype=np.float32),
                          K=np.ascontiguousarray(K), R=np.ascontiguousarray(R),
                          eye=np.ascontiguousarray(eye),
                          points_world_m=np.ascontiguousarray(points))
            digest = observation_digest(arrays['depth_m'], arrays['rgb_uint8'],
                                        arrays['K'], arrays['R'], arrays['eye'])
            temp_npz = npz_path.with_suffix('.npz.tmp')
            with temp_npz.open('wb') as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            tensor_sha = sha256_file(temp_npz)
            temp_npz.replace(npz_path)
            metadata = dict(schema='free_panda_shared_observation_v1',
                            scene_id=scene_id,
                            dataset=str(bank['dataset']), layout=str(bank['layout']),
                            scene_index=int(bank['scene_index']),
                            snapshot_sha256=bank['snapshot_file_sha256'],
                            noise_seed=noise_seed, noise=noise,
                            observation_digest=digest, tensor_file=npz_path.name,
                            tensor_sha256=tensor_sha,
                            arrays={key: dict(shape=list(value.shape), dtype=value.dtype.str)
                                    for key, value in arrays.items()})
            temp_json = json_path.with_suffix('.json.tmp')
            temp_json.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n',
                                 encoding='utf-8')
            temp_json.replace(json_path)
            source = 'created_by_this_run'
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return arrays, dict(source=source, manifest=str(json_path), tensor=str(npz_path),
                        tensor_sha256=metadata['tensor_sha256'],
                        observation_digest=metadata['observation_digest'],
                        noise=metadata.get('noise'), noise_seed=noise_seed)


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


def forced_candidate_plan(T_root_pgi, width_m, gate):
    """Build the normal free-hand trajectory without common geometric vetoes.

    Retains finite rigid-pose, measured Panda width and tabletop XY workspace
    checks. It deliberately does not call collision, path or table-clearance
    checks; PhysX contacts remain enabled and audited during execution.
    """
    T = np.asarray(T_root_pgi, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all() or\
            not np.allclose(T[3], (0., 0., 0., 1.), atol=1e-8):
        raise ValueError('forced candidate must be a finite homogeneous (4,4) pose')
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or\
            not np.isclose(np.linalg.det(R), 1., atol=1e-4):
        raise ValueError('forced candidate rotation must be proper')
    width = float(width_m)
    if not np.isfinite(width) or not 0. < width <= MAX_OPENING_M:
        raise ValueError('forced candidate width is outside the measured Panda range')
    gate.geometry.opening_to_joint(width)
    point = T[:3, 3]
    if not (WORKSPACE_X_M[0] <= point[0] <= WORKSPACE_X_M[1] and
            WORKSPACE_Y_M[0] <= point[1] <= WORKSPACE_Y_M[1]):
        return {'allowed': False, 'reason': 'outside_workspace',
                'common_geometry_gate_bypassed': True}
    target = min(gate.objects, key=lambda name: np.linalg.norm(
        gate.objects[name][1][:3, 3] - point))
    pre = T.copy()
    pre[:3, 3] -= R[:, 2] * APPROACH_M
    lift = T.copy()
    lift[:3, 3] += np.array((0., 0., LIFT_M))
    place = T.copy()
    place[:3, 3] = PARK_PGI_POSITION_ROOT_M
    transforms = {'pre': pre, 'contact': T.copy(), 'lift': lift,
                  'retreat': pre.copy(), 'place': place}
    return {'allowed': True, 'reason': 'forced_candidate', 'target': target,
            'transforms': transforms,
            'open_gap_m': min(MAX_OPENING_M, width + .015),
            'common_geometry_gate_bypassed': True,
            'semantic_metadata': {'force_policy': FORCE_POLICY}}


class ContactFailure(RuntimeError): pass
class MotionVeto(RuntimeError): pass
class ClearanceVeto(MotionVeto): pass


class ForceGateContext:
    """Live object poses and measured hand geometry without collision hulls."""
    def __init__(self, geometry, poses):
        self.geometry = geometry
        self.objects = {name: (None, np.asarray(pose, dtype=np.float64).copy())
                        for name, pose in poses.items()}

    def refresh_poses(self, poses):
        if set(poses) != set(self.objects):
            raise ValueError('live poses must contain exactly the snapshot objects')
        self.objects = {name: (None, np.asarray(poses[name], dtype=np.float64).copy())
                        for name in self.objects}


class Executor:
    def __init__(self, world, gate, output, state_path, names, scene_id, *,
                 record_video=False, force_candidate=False):
        self.world, self.gate, self.out, self.state_path = world, gate, output, state_path
        self.names, self.scene_id = names, scene_id
        self.record_video = bool(record_video)
        self.force_candidate = bool(force_candidate)
        self.phase, self.target, self.index = 'transfer', None, 0
        self.frames, self.frame_counter = [], 0
        self.audit_calls = 0
        self.actual_contact_events = 0
        self.forbidden_contact_events = 0
        self._attempt_contact_start = (0, 0)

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
        self.actual_contact_events += len(contacts)
        self.forbidden_contact_events += len(forbidden)
        self._last_actual_contacts = contacts
        if forbidden and not self.force_candidate:
            raise ContactFailure('forbidden PhysX contact: '+json.dumps(forbidden[:5]))

    def frame(self):
        if not self.record_video:
            return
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
            measured = self.world.measured_tcp_pose()
            if not self.force_candidate:
                anchor = None
                if phase in ('lift','carry'):
                    hand = self.world.geometry.pgi_grasp_to_hand_pose(measured)
                    anchor = np.linalg.inv(hand)@poses[self.target]
                opening = min(MAX_OPENING_M, max(0., gap, self.world.measured_gap()))
                verdict = self.gate.check_segment(measured, tcp, opening, phase=
                          'near_contact' if self.phase=='contact' else phase,
                          target=self.target, held_anchor=anchor)
                if not verdict['allowed']:
                    raise MotionVeto(json.dumps(verdict, default=serial))
            self.step(2 if self.phase=='contact' else 1, tcp)

    def execute(self, plan, candidate, metadata, index):
        self.index, self.target, self.phase = index, plan['target'], 'transfer'
        self.frames, self.frame_counter = [], 0
        self._attempt_contact_start = (self.actual_contact_events,
                                       self.forbidden_contact_events)
        self._last_actual_contacts = []
        transforms, opening = plan['transforms'], plan['open_gap_m']
        before_all = self.world.poses()
        planned_target = self.target
        before = before_all[self.target].copy()
        self.refresh()
        if not self.force_candidate:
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
        after_all_lift = self.world.poses()
        after = after_all_lift[self.target]
        measured = self.world.measured_tcp_pose()
        lifted = float(after[2,3]-before[2,3])
        distance = float(np.linalg.norm(after[:3,3]-measured[:3,3]))
        bilateral_by_name = {name: sum(int({'left','right'}.issubset(
            {row['body'] for row in frame['contacts'] if row['object']==name}))
            for frame in getattr(self, 'contact_window', [])[-100:]) for name in self.names}
        held_candidates=[]
        for name in self.names:
            delta=float(after_all_lift[name][2,3]-before_all[name][2,3])
            near=float(np.linalg.norm(after_all_lift[name][:3,3]-measured[:3,3]))
            if delta>.05 and near<.10 and bilateral_by_name[name]>=80:
                held_candidates.append(name)
        actual_held = (max(held_candidates, key=lambda name: (
            bilateral_by_name[name], float(after_all_lift[name][2,3]-before_all[name][2,3])))
            if held_candidates else None)
        lift_success = actual_held is not None
        if actual_held is not None:
            self.target = actual_held
            before = before_all[actual_held].copy()
            after = after_all_lift[actual_held]
            lifted = float(after[2,3]-before[2,3])
            distance = float(np.linalg.norm(after[:3,3]-measured[:3,3]))
        success = lift_success
        lift_contact_evidence = list(getattr(self, 'contact_window', [])[-100:])
        self.last_lift_evidence = dict(actual_held_target=actual_held,
            planned_target=planned_target, lift_success=lift_success,
            bilateral_steps=bilateral_by_name, before=before_all, after=after_all_lift,
            tcp=measured.copy(), contact_evidence=lift_contact_evidence)
        result = dict(target=self.target, success=success, lifted_m=lifted,
                      object_to_tcp_m=distance, gap_before_m=initial_gap,
                      gap_after_m=self.world.measured_gap(),
                      after_lift_object_pose=after.copy(), after_lift_all_object_poses=after_all_lift,
                      after_lift_tcp=measured.copy(), actual_held_target=actual_held,
                      held_candidates=held_candidates, bilateral_lift_steps_last100=bilateral_by_name[self.target],
                      bilateral_lift_steps_by_object=bilateral_by_name,
                      last100_lift_contact_evidence=lift_contact_evidence,
                      source_rank=metadata['source_rank'], cluster_id=metadata['cluster_id'],
                      candidate=candidate, actual_tcp=measured, arm_ik_used=False,
                      clearance_projection=True,
                      common_geometry_path_gate_bypassed=True)
        if success:
            self.segment(transforms['place'], 'carry', 0.)
            carry_pose = self.world.poses()[self.target].copy()
            carry_tcp = self.world.measured_tcp_pose()
            carry_lifted = float(carry_pose[2, 3] - before[2, 3])
            carry_distance = float(np.linalg.norm(carry_pose[:3, 3] - carry_tcp[:3, 3]))
            carry_bilateral = sum(int({'left', 'right'}.issubset(
                {row['body'] for row in frame['contacts'] if row['object'] == self.target}))
                for frame in self.contact_window[-100:])
            self.phase = 'release'
            self.world.set_gap(MAX_OPENING_M)
            self.step(38, transforms['place'])
        else:
            carry_bilateral = 0
            carry_pose = self.world.poses()[self.target].copy()
            carry_tcp = self.world.measured_tcp_pose()
            carry_lifted = float(carry_pose[2, 3] - before[2, 3])
            carry_distance = float(np.linalg.norm(carry_pose[:3, 3] - carry_tcp[:3, 3]))
            self.phase = 'release'
            self.world.set_gap(MAX_OPENING_M)
            self.step(8, transforms['lift'])
            self.segment(transforms['retreat'], 'retreat', MAX_OPENING_M)
        self.phase='park'
        self.world.park_hand()
        self.world.step(10, on_physics_step=self.audit)
        result['actual_contact_events'] = self.actual_contact_events-self._attempt_contact_start[0]
        result['before_target_pose'] = before.copy()
        result['carry_object_pose'] = carry_pose
        result['carry_tcp_pose'] = carry_tcp
        result['carry_lifted_m'] = carry_lifted
        result['carry_object_to_tcp_m'] = carry_distance
        result['carry_bilateral_steps_last100'] = carry_bilateral
        # The release pose may be lower than the verified lift pose. Holding is
        # established by actual two-finger contact and proximity at carry end.
        result['transport_success'] = bool(lift_success and carry_distance < .10 and
                                           carry_bilateral >= 80)
        result['forbidden_contact_events'] = (
            self.forbidden_contact_events-self._attempt_contact_start[1])
        if self.record_video:
            result['video'] = f'attempt_{index:02d}.mp4'
        return result


class ClearanceExecutor(Executor):
    def __init__(self, *args, visual, events_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.visual = visual
        self.events_path = events_path
        self._event_phase = None
        self.contact_window = []
        self.lift_successes = 0
        self.clearance_minima = {'all_meshes_m': float('inf')}

    def audit(self):
        if self.phase != self._event_phase:
            append_event(self.events_path, method=args.method, scene=self.scene_id,
                         attempt=self.index, phase=self.phase, outcome='phase_change')
            self._event_phase = self.phase
        super().audit()
        if self.phase in ('transfer', 'approach', 'contact', 'close', 'lift',
                           'carry', 'release', 'retreat', 'recovery', 'park'):
            poses = self.world.external_hand_poses()
            collision_meshes = {
                'hand': self.world.geometry.hand_vertices,
                'left': self.world.geometry.finger_vertices,
                'right': self.world.geometry.finger_vertices @ np.diag((-1., -1., 1.)),
            }
            visual_meshes = {
                'hand': self.visual['hand.obj'],
                'left': self.visual['finger.obj'],
                'right': self.visual['finger.obj'] @ np.diag((-1., -1., 1.)),
            }
            collision_z, visual_z = [], []
            for label, body in (('hand', 'panda_hand'), ('left', 'panda_leftfinger'),
                                ('right', 'panda_rightfinger')):
                T = poses['/World/FreePanda/' + body]
                collision_z.append(float((collision_meshes[label] @ T[:3, :3].T +
                                          T[:3, 3])[:, 2].min()))
                visual_z.append(float((visual_meshes[label] @ T[:3, :3].T +
                                       T[:3, 3])[:, 2].min()))
            collision_clearances=[z-PHYSICAL_TABLE_Z_M for z in collision_z]
            visual_clearances=[z-VISUAL_TABLE_Z_M for z in visual_z]
            minimum=min(collision_clearances+visual_clearances)
            self.clearance_minima['all_meshes_m'] = min(self.clearance_minima['all_meshes_m'], minimum)
            if minimum < MEASURED_CLEARANCE_M:
                raise ClearanceVeto(json.dumps(dict(collision_clearances_m=collision_clearances,
                    visual_clearances_m=visual_clearances, required_m=MEASURED_CLEARANCE_M)))
        # One contact row per physics step, retaining the actual three sensor labels.
        rows = [dict(body=row['body'], object=row['object'],
                     allowed_target_finger_contact=row.get('allowed_target_finger_contact'))
                for row in self._last_actual_contacts]
        self.contact_window.append(dict(contacts=rows, poses=self.world.poses()))
        if len(self.contact_window) > 100:
            del self.contact_window[:-100]

    def execute(self, plan, candidate, metadata, index):
        self.last_lift_evidence = None
        before_poses = self.world.poses()
        try:
            result = super().execute(plan, candidate, metadata, index)
        except ClearanceVeto:
            self.phase = 'recovery'
            self.world.park_hand()
            self.world.step(10, on_physics_step=self.audit)
            raise
        after_poses = self.world.poses()
        planned_target = plan['target']
        actual_target = result['actual_held_target'] or planned_target
        lift_success = result['actual_held_target'] is not None
        if lift_success:
            self.lift_successes += 1
        # Base executor carried/released based on the same lift/distance test. Re-evaluate
        # transport and clearing from final, unmodified PhysX poses after release.
        final_poses = self.world.poses()
        final_target = final_poses[actual_target]
        transport_success = bool(lift_success and result['transport_success'])
        object_cleared = bool(transport_success and not in_workspace(final_target))
        result.update(planned_target=planned_target, evaluated_target=actual_target,
            lift_success=lift_success, transport_success=transport_success,
            object_cleared=object_cleared, success=bool(lift_success and transport_success and object_cleared),
            before_object_poses=before_poses, after_release_object_poses=final_poses,
            last100_contact_evidence=result['last100_lift_contact_evidence'],
            last100_bilateral_contact_steps=result['bilateral_lift_steps_by_object'],
            clearance_minima_m=dict(self.clearance_minima))
        return result


def in_workspace(pose):
    p = np.asarray(pose, dtype=np.float64)[:3, 3]
    return bool(p[2] > -.05 and .3 < p[0] < .7 and abs(p[1]) < .25)


def main():
    out = args.output
    if out.exists(): raise FileExistsError('refusing to overwrite run: '+str(out))
    out.mkdir(parents=True)
    policy = FORCE_POLICY
    state_path = out/'progress.json'
    write(state_path, dict(phase='initializing', pid=os.getpid(), output=str(out),
                           method=args.method, protocol=policy,
                           shared_observation_schema=SHARED_OBSERVATION_PROTOCOL,
                           clearance_projection=True))
    h = helpers()
    world = FreeHandWorld(args.snapshot, software_camera=True, device=args.device,
                         interpolate_hand_targets=True)
    names = tuple(world.names)
    scene_id = f"{world.bank['dataset']}/{world.bank['layout']}/{world.bank['scene_index']:03d}"
    state = EpisodeState(scene_id, args.method, initial_objects=len(names),
                         max_attempts=args.max_attempts)
    gate = ForceGateContext(world.geometry, world.poses())
    visual_meshes = load_visual_meshes()
    executor = ClearanceExecutor(world, gate, out, state_path, names, scene_id,
                        record_video=args.record_video, force_candidate=True,
                        visual=visual_meshes, events_path=args.events_file)
    model = (OursCandidateSource(args.model_dir, args.device,
                                 clutter=world.bank['layout']=='pile')
             if args.method == 'ours' else None)
    planner = None
    if args.method != 'ours':
        from rpc import PlannerClient
        authkey = args.planner_authkey_file.read_bytes()
        if not authkey:
            raise ValueError('planner authkey file is empty')
        planner = PlannerClient(args.method, ('127.0.0.1', args.planner_port), authkey)
    g6_names = [str(item['runtime_name']) for item in world.bank['objects']
                if str(item.get('object_id', '')).casefold() == 'g6']
    install = dict(protocol=policy, shared_observation_schema=SHARED_OBSERVATION_PROTOCOL,
          clearance_projection=True,
          common_geometry_path_gate_bypassed=True,
          interpolate_hand_targets=True,
          clearance_assets=dict(visual_mesh_sha256={'hand.obj':sha256_file(L/'compat/assets/panda_urdf/meshes/visual/hand.obj'),
                                                    'finger.obj':sha256_file(L/'compat/assets/panda_urdf/meshes/visual/finger.obj')},
                               collision_hand_sha256=sha256_file(L/'compat/assets/panda_urdf/meshes/collision/hand.obj'),
                               collision_finger_sha256=sha256_file(L/'compat/assets/panda_urdf/meshes/collision/finger.obj')),
          actual_physx_collisions_enabled=True,
          actual_contact_audit_enabled=True,
          forbidden_contact_policy='record_and_continue',
          method=args.method,
          snapshot_sha256=world.bank['snapshot_file_sha256'],
          model=(model.identity if model is not None else None),
          planner_identity=(planner.identity if planner is not None else None),
          planner_identity_sha256=(planner.identity_sha256 if planner is not None else None),
          record_video=args.record_video,
          world_restore=world.restore_receipt, arm_present=False, ik_used=False,
          hand_physics='kinematic palm and real 20N driven dynamic finger joints',
          source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__), F/'runtime/free_hand_world.py',
                                   F/'runtime/free_hand_gate.py', F/'runtime/free_hand_planner.py',
                                   B/'planners/contract.py', B/'planners/rpc.py']} )
    if g6_names:
        install['g6_object_ids'] = g6_names
    write(out/'runtime_install.json', install)
    reference = None

    def active():
        return [name for name, pose in world.poses().items() if in_workspace(pose)]

    cleared_ids=set()
    lift_successes=0

    def publish():
        attempts = state.attempts
        success = sum(a['outcome']=='physical_success' for a in attempts)
        physical = sum(a['outcome'] in ('physical_success','physical_failure') for a in attempts)
        poses_now = world.poses()
        workspace_left = [name for name, pose in poses_now.items() if in_workspace(pose)]
        lost = [name for name, pose in poses_now.items()
                if not in_workspace(pose) and name not in cleared_ids]
        report = dict(schema='paired_panda_episode_v1', protocol=FORCE_POLICY,
            shared_observation_schema=SHARED_OBSERVATION_PROTOCOL,
            scene_id=scene_id, method=args.method, objects=list(names), attempts=attempts,
            snapshot_sha256=world.bank['snapshot_file_sha256'],
            clearance_projection=True, physical_table_z_m=PHYSICAL_TABLE_Z_M,
            visual_table_z_m=VISUAL_TABLE_Z_M,
            planned_clearance_m=PLANNED_CLEARANCE_M, measured_clearance_m=MEASURED_CLEARANCE_M,
            actual_physx_collisions_enabled=True, actual_contact_audit_enabled=True,
            actual_contact_events=executor.actual_contact_events,
            forbidden_contact_events=executor.forbidden_contact_events,
            valid=state.valid, stop_reason=state.stop_reason, invalid_reason=state.invalid_reason,
            workspace_objects_left=workspace_left, workspace_objects_left_count=len(workspace_left),
            objects_left_on_table=len(workspace_left), physical_successes=success,
            physical_attempts=physical, lift_successes=lift_successes,
            objects_cleared=len(cleared_ids), verified_normal_removals=len(cleared_ids),
            complete_scene_success=(len(cleared_ids)==len(names)), lost_objects=lost,
            contact_audit_calls=executor.audit_calls,
            shared_observation=(reference.get('receipt') if reference else None))
        if g6_names:
            report['g6_object_ids'] = g6_names
            report['g6_cleared'] = all(name in cleared_ids for name in g6_names)
        write(out/'progress.json', report)
        write(state_path, dict(phase='finished' if state.stop_reason else 'running', pid=os.getpid(),
              updated_unix=time.time(), output=str(out), **report))
        if state.stop_reason: write(out/'paired_episode.json', report)

    try:
        for index in range(args.max_attempts):
            world.park_hand()
            executor.phase='park'
            world.step(2, on_physics_step=executor.audit)
            if index == 0:
                arrays, obs_receipt = shared_observation(
                    world, h['capture'], args, scene_id=scene_id, observation_index=0)
                rgb, depth, K, R, eye, points = [arrays[k] for k in
                   ('rgb_uint8','depth_m','K','R','eye','points_world_m')]
                reference = dict(receipt=obs_receipt)
                noise = dict(source=obs_receipt['source'],
                             manifest=obs_receipt['manifest'],
                             digest=obs_receipt['observation_digest'],
                             seed=obs_receipt['noise_seed'])
            else:
                _points, rgb, clean, K, (R,eye) = h['capture'](world, world.camera, 0., np.random.default_rng(0))
                depth, noise = apply_dex_noise(clean, base_seed=args.base_seed,
                                               scene_id=scene_id, observation_index=index)
                cp = create_pointcloud_from_depth(torch.as_tensor(K, device=args.device),
                        torch.as_tensor(depth, device=args.device)).cpu().numpy().astype(np.float64)
                valid = np.isfinite(cp).all(axis=1) & (cp[:,2]>0)
                points = cp[valid]@np.asarray(R).T+np.asarray(eye)
            digest = observation_digest(depth,rgb,K,R,eye)
            if index == 0 and digest != reference['receipt']['observation_digest']:
                raise RuntimeError('shared first observation digest mismatch')
            append(out/'observation_receipts.jsonl',dict(attempt=index,digest=digest,noise=noise))
            table_z, estimate = estimate_observed_table_z(points,h['estimate_table_z'])
            camera_T=np.eye(4);camera_T[:3,:3]=R;camera_T[:3,3]=eye
            model_T=np.eye(4);model_T[:3,3]=[.36,-.15,-.0655]
            method_seed = stream_seed(args.base_seed,scene_id,index,'method',args.method)
            observation=Observation.from_message(dict(schema=SCHEMA,
                request_id=f'{scene_id}:{args.method}:free:{index}', scene_id=scene_id,
                observation_index=index, seed=method_seed, rgb_uint8=rgb,
                depth_m=depth, points_world_m=points, K=K,
                world_from_camera=camera_T, world_from_model=model_T))
            np.random.seed(observation.seed)
            torch.manual_seed(observation.seed)
            began=time.monotonic()
            if model is not None:
                proposals=model.propose(observation,observation.seed,table_z=table_z,
                                        early_stop_for_force=True)
                candidates=proposals.candidates
                candidate_metadata=proposals.candidate_metadata
                proposal_info=proposals.info
            else:
                response=planner.infer(observation,args.method)
                candidates=response['candidates']
                candidate_metadata=[dict(candidate_index=i, source_rank=i, cluster_id=None,
                    root_from_pgi=np.block([[np.asarray(c['R'],dtype=np.float64),
                                             np.asarray(c['t'],dtype=np.float64).reshape(3,1)],
                                            [np.zeros((1,3)),np.ones((1,1))]]).tolist(),
                    panda_width_eligible=True, native_metadata=c.get('native_metadata'))
                    for i,c in enumerate(candidates)]
                proposal_info=dict(method=args.method, frame=response.get('frame'),
                    identity_sha256=response.get('identity_sha256'),
                    candidate_filter_counts=response.get('candidate_filter_counts'),
                    rotation_projection=response.get('rotation_projection'),
                    native_metadata=response.get('native_metadata'),
                    candidates=candidates,
                    candidate_metadata=candidate_metadata,
                    selection_policy='rpc_return_order_first60_finite_workspace_width')
            write(out/f'candidates_{index:02d}.json', proposal_info)
            executor.refresh()
            selected=None; decisions=[]
            if model is not None:
                for cluster in proposal_info['clusters']:
                    eligible=[(i,m) for i,m in enumerate(candidate_metadata)
                              if m['cluster_id']==cluster['cluster_id'] and m.get('panda_width_eligible',True)
                              and 0<float(candidates[i]['width'])<=MAX_OPENING_M][:60]
                    top=candidates[eligible[0][0]]['score'] if eligible else 0.
                    best=None
                    centroid=np.asarray(cluster.get('visible_centroid_root_xy',cluster['centroid_root_xy']))
                    for candidate_index,meta in eligible:
                        c=candidates[candidate_index]
                        if best is not None and c['score']<top-.15:break
                        T=np.asarray(meta['root_from_pgi'])
                        plan=forced_candidate_plan(T,float(c['width']),gate)
                        decisions.append(dict(rank=meta['source_rank'],cluster_id=meta['cluster_id'],
                                              allowed=plan['allowed'],reason=plan.get('reason'),
                                              component=plan.get('component'),obstacle=plan.get('obstacle'),
                                              common_geometry_path_gate_bypassed=True))
                        offset=float(np.linalg.norm(T[:2,3]-centroid))
                        if plan['allowed'] and (best is None or (c['score']>=top-.15 and offset<best[0])):
                            best=(offset,plan,c,meta)
                    if best is not None: selected=best;break
            else:
                for candidate_index,(candidate,meta) in enumerate(zip(candidates[:60],candidate_metadata[:60])):
                    T=np.asarray(meta['root_from_pgi'],dtype=np.float64)
                    plan=forced_candidate_plan(T,float(candidate['width']),gate)
                    decisions.append(dict(rank=meta['source_rank'],cluster_id=None,
                                          allowed=plan['allowed'],reason=plan.get('reason'),
                                          component=plan.get('component'),obstacle=plan.get('obstacle'),
                                          common_geometry_path_gate_bypassed=True))
                    if plan['allowed']:
                        selected=(None,plan,candidate,meta)
                        break
            append(out/'candidate_gate_receipts.jsonl',dict(attempt=index,table_estimation=estimate,
                   native_candidates=len(candidates),decisions=decisions,
                   planning_seconds=time.monotonic()-began,ik_used=False,
                   method=args.method, selection_policy=proposal_info.get('selection_policy',
                       'ours_original_percluster_scoreband_visible_centroid_first_feasible'),
                   clearance_projection=True,
                   common_geometry_path_gate_bypassed=True))
            if selected is None:
                state.record('no_candidate',remaining=len(names)-len(cleared_ids),detail=dict(
                    native_candidates=len(candidates),decisions=decisions))
                append_event(args.events_file, method=args.method, scene=scene_id, attempt=index,
                             phase='planning', outcome='no_candidate', details={'candidate_count':len(candidates)})
                publish();break
            _,plan,candidate,meta=selected
            plan=project_clearance_plan(plan,world.geometry,visual_meshes)
            append(out/'clearance_projection.jsonl', dict(attempt=index, projection=plan['clearance_projection']))
            execution=None;failure=None
            try:
                execution=executor.execute(plan,candidate,meta,index)
            except Exception as error:
                failure=error
            finally:
                if args.record_video and executor.frames:
                    import imageio
                    imageio.mimsave(out/f'attempt_{index:02d}.mp4',executor.frames,
                                     fps=10,codec='libx264',quality=8)
                    Image.fromarray(executor.frames[len(executor.frames)//2]).save(out/f'attempt_{index:02d}_mid.png')
                    executor.frames=[]
            if failure:
                if isinstance(failure, ClearanceVeto):
                    if (getattr(executor, 'last_lift_evidence', None) or {}).get('lift_success'):
                        lift_successes += 1
                    outcome='physical_failure'
                else:
                    outcome=('safety_veto' if isinstance(failure,MotionVeto) else
                             'contact_audit_error' if isinstance(failure,ContactFailure) else 'interface_error')
                state.record(outcome,remaining=len(names)-len(cleared_ids),detail=dict(error_type=type(failure).__name__,error=str(failure),
                               lift_evidence=(getattr(executor,'last_lift_evidence',None) if isinstance(failure,ClearanceVeto) else None)))
            else:
                if execution['success']:
                    cleared_ids.add(execution['actual_held_target'])
                if execution['lift_success']:
                    lift_successes += 1
                outcome='physical_success' if execution['success'] else 'physical_failure'
                state.record(outcome,remaining=len(names)-len(cleared_ids),detail=dict(execution=execution,planning=proposal_info))
            append_event(args.events_file, method=args.method, scene=scene_id, attempt=index,
                         phase=executor.phase, outcome=outcome, details=(dict(error=str(failure)) if failure else dict(success=execution['success'])))
            publish()
            if state.stop_reason:break
    except Exception as error:
        write(out/'HALT.json',dict(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc()))
        if not state.stop_reason:
            outcome='model_error' if args.method != 'ours' and planner is not None else 'interface_error'
            state.record(outcome,remaining=len(names)-len(cleared_ids),
                         detail=dict(error_type=type(error).__name__,error=str(error)))
            publish()
        raise
    finally:
        world.close_env()


try:
    main()
except Exception as error:
    if args.output.exists():
        try:
            halt_path = args.output/'HALT.json'
            prior = json.loads(halt_path.read_text(encoding='utf-8')) if halt_path.exists() else {}
            prior.update(valid=False, stop_reason='invalid_halt',
                         invalid_reason=('model_error' if args.method != 'ours'
                                         else 'interface_error'))
            prior.setdefault('error_type', type(error).__name__)
            prior.setdefault('error', str(error))
            prior.setdefault('traceback', traceback.format_exc())
            write(halt_path, prior)
            episode_path = args.output/'paired_episode.json'
            if not episode_path.exists():
                write(episode_path, dict(schema='paired_panda_episode_v1',
                    protocol=(FORCE_POLICY),
                    shared_observation_schema=SHARED_OBSERVATION_PROTOCOL,
                    clearance_projection=True,
                    scene_id=None, valid=False, stop_reason='invalid_halt',
                    invalid_reason=prior['invalid_reason'], attempts=[]))
        except Exception:
            pass
    raise
finally:
    app.close()

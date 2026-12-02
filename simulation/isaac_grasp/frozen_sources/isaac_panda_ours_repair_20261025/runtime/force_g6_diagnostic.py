"""Frozen G6 candidate: physical execution without geometry veto, then height-only control."""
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
import traceback

F = Path(f'{_ARTIFACT_ROOT}/free_panda_benchmark_20261024')
B = F.parent/'multi_dataset_benchmark_20261024'
L = F.parent/'legacy_isaac_reproduction_20261023'
sys.path[:0] = [str(F/'runtime'), str(B/'runtime/vendor'), str(B/'runtime'),
                str(B/'planners'), str(F.parent/'benchmark_object_sets_20261024/compat'),
                str(L/'compatdeps'), str(L/'compat')]
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
os.environ.setdefault('OMNI_KIT_ALLOW_ROOT', '1')
os.environ.setdefault('ISAAC_ASSET_ROOT', str(L/'official_assets'))
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--snapshot', type=Path, required=True)
parser.add_argument('--candidate-file', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
app = AppLauncher(args).app

import numpy as np
import torch
from PIL import Image, ImageDraw
from isaaclab.sensors.camera.utils import create_pointcloud_from_depth
from free_hand_world import FreeHandWorld, CAM_EYE, CAM_TARGET
from free_hand_gate import FreeHandGate, MAX_OPENING_M, SAMPLE_M, load_obj_vertices
from contact_audit import _contact_buffers, classify_contact, AUDIT_POLICY


def serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, default=serial, allow_nan=False)+'\n')


def append(path, data):
    with path.open('a') as stream:
        stream.write(json.dumps(data, default=serial, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Reuse the exact deployed physical closure, motion and video controller.
source_path = F/'runtime/run_free_benchmark_scene.py'
tree = ast.parse(source_path.read_text())
selected = [n for n in tree.body if isinstance(n, ast.ClassDef)
            and n.name in ('ContactFailure', 'MotionVeto', 'Executor')]
exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
             str(source_path), 'exec'), globals())


class RecordingGate:
    def __init__(self, gate, out):
        self.gate, self.out = gate, out

    def refresh_poses(self, poses):
        self.gate.refresh_poses(poses)

    def record(self, verdict):
        if not verdict['allowed']:
            append(self.out/'geometry_would_veto.jsonl', verdict)
        return {**verdict, 'allowed': True, 'diagnostic_force_execution': True}

    def check_pose(self, *args, **kwargs):
        return self.record(self.gate.check_pose(*args, **kwargs))

    def check_segment(self, *args, **kwargs):
        return self.record(self.gate.check_segment(*args, **kwargs))


class ForcedExecutor(Executor):
    def audit(self):
        try:
            super().audit()
        except ContactFailure as error:
            # The diagnostic records contact instead of aborting the commanded grasp.
            append(self.out/'contact_would_abort.jsonl', dict(phase=self.phase, error=str(error)))
        poses = self.world.external_hand_poses()
        minimum = {}
        for label, name in [('hand','panda_hand'),('left','panda_leftfinger'),('right','panda_rightfinger')]:
            vertices = (self.world.geometry.hand_vertices if label == 'hand'
                        else self.world.geometry.finger_vertices)
            if label == 'right': vertices = vertices@np.diag((-1.,-1.,1.))
            pose = poses['/World/FreePanda/'+name]
            minimum[label] = float((vertices@pose[:3,:3].T+pose[:3,3])[:,2].min())
        target = self.world.poses()[self.target]
        net = {label:sensor.data.net_forces_w.detach().cpu().numpy().reshape(-1,3).sum(0)
               for label,sensor in self.world.contact_views.items()}
        finger_contact = {}
        for label in ('left','right'):
            buffers = _contact_buffers(self.world.contact_views[label])
            row = classify_contact(label,self.target,self.phase,self.target,buffers,
                                   self.names.index(self.target))
            finger_contact[label] = row is not None and row['classification']=='contact'
        append(self.out/'physics_trace.jsonl', dict(phase=self.phase,
               tcp=self.world.measured_tcp_pose(), object_pose=target,
               measured_gap_m=self.world.measured_gap(), hand_min_z_m=minimum,
               unfiltered_contact_force_N=net, target_finger_contact=finger_contact))


def helpers():
    path=L/'reference/RobotManipulationSuite-main/scripts/taskgeo_grasp_demo.py'
    assert sha(path)=='b984032c4c014f1ca8b85cb703e6ca81c4b3059c9ff4656a441b664266b5a68d'
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)
           and n.name in ('capture','camera_extrinsics','estimate_table_z')]
    scope=dict(np=np,torch=torch,CAM_EYE=CAM_EYE,CAM_TARGET=CAM_TARGET,
               create_pointcloud_from_depth=create_pointcloud_from_depth)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    return scope


def collision_table_height():
    import omni.usd
    import open3d as o3d
    from pxr import Usd, UsdGeom, UsdPhysics
    from software_camera_panda import _primitive, _matrix
    stage=omni.usd.get_context().get_stage()
    cache=UsdGeom.XformCache()
    caster=o3d.t.geometry.RaycastingScene()
    paths=[]
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not str(prim.GetPath()).startswith('/World/envs/env_0/Table/'): continue
        collision=UsdPhysics.CollisionAPI(prim)
        if not collision or not collision.GetCollisionEnabledAttr().Get(): continue
        primitive=_primitive(prim)
        if primitive is None: continue
        vertices,faces=primitive
        transform=_matrix(cache.GetLocalToWorldTransform(prim))
        vertices=vertices@transform[:3,:3].T+transform[:3,3]
        mesh=o3d.t.geometry.TriangleMesh(o3d.core.Tensor(vertices.astype(np.float32)),
                                        o3d.core.Tensor(faces.astype(np.int32)))
        caster.add_triangles(mesh)
        paths.append(str(prim.GetPath()))
    if not paths:
        return dict(status='no direct collision primitives',paths=[])
    xy=np.array([(x,y) for x in [.4,.45,.5,.55,.6] for y in [-.12,-.06,0.,.06,.12]])
    rays=np.column_stack((xy,np.ones(len(xy)),np.zeros((len(xy),2)),-np.ones(len(xy)))).astype(np.float32)
    distance=caster.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
    z=1.-distance[np.isfinite(distance)]
    return dict(status='composed USD collision mesh vertical rays',paths=paths,
                hit_z_m=z,median_z_m=float(np.median(z)) if len(z) else None)


def setup(world):
    world.park_hand()
    restore=world.restore_snapshot()
    for i,name in enumerate(world.names):
        if name=='bank_01': continue
        obj=world.objects[name]
        pose=torch.tensor([[-3.+.3*i,3.,1.,1.,0.,0.,0.]],dtype=torch.float32,device=world.device)
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1,6),dtype=torch.float32,device=world.device))
    world.step(2)
    return dict(restore=restore,
                target_initial_root_state_wxyz=world.objects['bank_01'].data.root_state_w[0].detach().cpu().numpy())


def main():
    world=FreeHandWorld(args.snapshot,software_camera=True,device='cpu')
    assert [v['object_id'] for v in world.bank['objects']]==['C5','G6','A2','E5','E6']
    frozen=json.loads(args.candidate_file.read_text())
    assert frozen['scene_id']=='egad/packed/003' and frozen['observation_index']==5
    meta=frozen['candidate_metadata'][frozen['recommended_candidate_index']]
    assert meta['panda_width_eligible']
    raw=np.asarray(meta['root_from_pgi'],dtype=np.float64)
    width=float(meta['native_record']['width_m'])
    h=helpers()
    initial=setup(world)
    clean_points,_,_,_,_=h['capture'](world,world.camera,0.,np.random.default_rng(0))
    clean_z=float(h['estimate_table_z'](clean_points))
    shift=clean_z-float(frozen['table_z_m'])
    g6=world.bank['objects'][1]
    vertices=load_obj_vertices(Path(g6['resolved_asset_dir'])/'collision.obj')
    target_pose=world.poses()['bank_01']
    bottom=float((vertices@target_pose[:3,:3].T+target_pose[:3,3])[:,2].min())
    evidence=dict(scope='G6 isolated diagnosis, not a five-object clearing result',
        initial_scene='Original scene003 G6 snapshot pose; four already-cleared objects moved off-workspace during setup',
        candidate_source=str(args.candidate_file),candidate_sha256=sha(args.candidate_file),
        recommended_native_rank=meta['source_rank'],candidate=meta,
        snapshot_sha256=world.bank['snapshot_file_sha256'],initial=initial,
        raw_noisy_table_z_m=frozen['table_z_m'],measured_clean_render_table_z_m=clean_z,
        old_gate_table_proxy_z_m=-.0155,height_only_correction_m=shift,
        target_collision_bottom_m=bottom,usd_table_collision=collision_table_height(),
        geometry_veto='record only',live_contact_abort='record only',
        object_collision_and_gravity='enabled',object_attachment=False,
        controller_sha256=sha(source_path),diagnostic_sha256=sha(Path(__file__)))
    write(args.output/'HEIGHT_EVIDENCE.json',evidence)
    reports=[]
    try:
        for label,dz in [('raw_forced',0.),('height_corrected_forced',shift)]:
            out=args.output/label;out.mkdir()
            start=setup(world)
            tcp=raw.copy();tcp[2,3]+=dz
            scene={item['runtime_name']:dict(collision_path=Path(item['resolved_asset_dir'])/'collision.obj',
                   T_root_object=world.poses()[item['runtime_name']]) for item in world.bank['objects']}
            original_gate=FreeHandGate(scene,world.geometry)
            verdict=original_gate.plan_candidate(tcp,width)
            write(out/'original_preflight.json',verdict)
            if 'transforms' not in verdict: raise ValueError('invalid frozen candidate: '+str(verdict))
            plan={**verdict,'allowed':True,'target':'bank_01'}
            executor=ForcedExecutor(world,RecordingGate(original_gate,out),out,out/'progress.json',
                                    tuple(world.names),'G6/'+label,record_video=True)
            candidate=dict(R=tcp[:3,:3],t=tcp[:3,3],width=width,score=meta['native_record']['score'])
            write(args.output/'STATUS.json',dict(phase='executing',condition=label))
            result=executor.execute(plan,candidate,meta,0)
            rows=[json.loads(v) for v in (out/'physics_trace.jsonl').read_text().splitlines()]
            held=[r for r in rows if r['phase']=='lift'][-100:]
            result.update(condition=label,height_shift_m=dz,start=start,
                bilateral_contact_lift_steps=sum(all(r['target_finger_contact'].values()) for r in held),
                lift_steps_recorded=len(held),minimum_actual_hand_z_m=min(min(r['hand_min_z_m'].values()) for r in rows),
                geometry_bypass=True,physx_collisions_enabled=True)
            write(out/'RESULT.json',result)
            import imageio
            imageio.mimsave(out/'grasp.mp4',executor.frames,fps=10,codec='libx264',quality=8)
            Image.fromarray(executor.frames[len(executor.frames)//2]).save(out/'grasp_mid.png')
            reports.append(result)
            write(args.output/'RESULTS.json',dict(height_evidence=evidence,conditions=reports))
            print(json.dumps({k:result[k] for k in ['condition','success','lifted_m','object_to_tcp_m','gap_after_m','bilateral_contact_lift_steps']},default=serial),flush=True)
        write(args.output/'STATUS.json',dict(phase='finished',conditions=[dict(condition=r['condition'],success=r['success']) for r in reports]))
    finally:
        world.close_env()


try:
    main()
except BaseException:
    write(args.output/'FAILURE.json',dict(traceback=traceback.format_exc()))
    raise
finally:
    app.close()

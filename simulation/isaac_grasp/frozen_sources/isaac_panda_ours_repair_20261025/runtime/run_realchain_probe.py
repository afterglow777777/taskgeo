"""Bounded Isaac replay: real-code perception, full scoring, observed safe motion.

One physical grasp per invocation. This is protocol diagnosis, never a formal
benchmark result. Uses fresh clean simulated depth, no synthetic-noise inversion.
"""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import argparse
import ast
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import sys
import time

F=Path(__file__).resolve().parents[1]
E=F.parent
L=E/'legacy_isaac_reproduction_20261023'
B=E/'multi_dataset_benchmark_20261024'
sys.path[:0]=[str(F/'runtime'),str(B/'runtime/vendor'),str(B/'runtime'),
             str(E/'benchmark_object_sets_20261024/compat'),str(L/'compatdeps'),str(L/'compat')]
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA','YES')
os.environ.setdefault('OMNI_KIT_ALLOW_ROOT','1')
os.environ.setdefault('ISAAC_ASSET_ROOT',str(L/'official_assets'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--snapshot',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
app=AppLauncher(args).app

import numpy as np
import torch
from PIL import Image,ImageDraw
from isaaclab.sensors.camera.utils import create_pointcloud_from_depth
from free_hand_world import FreeHandWorld, CAM_EYE, CAM_TARGET
from realchain_frontend import RealchainFrontend
from realchain_fullflow import RealChainFullFlow
from realchain_motion import plan_realchain_motion
from shared_depth_sensor import capture_median30, PROTOCOL
from contact_audit import _contact_buffers,classify_contact,AUDIT_POLICY

TABLE=-.015499949455

def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v).__name__)

def write(path,data):
    path.write_text(json.dumps(data,default=serial,indent=2,ensure_ascii=False)+'\n')

def helpers():
    source=L/'reference/RobotManipulationSuite-main/scripts/taskgeo_grasp_demo.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='b984032c4c014f1ca8b85cb703e6ca81c4b3059c9ff4656a441b664266b5a68d'
    tree=ast.parse(source.read_text())
    ns=dict(np=np,torch=torch,Image=Image,ImageDraw=ImageDraw,CAM_EYE=CAM_EYE,CAM_TARGET=CAM_TARGET,
            create_pointcloud_from_depth=create_pointcloud_from_depth,Path=Path)
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='camera_extrinsics']
    exec(compile(ast.fix_missing_locations(ast.Module(body=funcs,type_ignores=[])),str(source),'exec'),ns)
    return ns

def main():
    args.output.mkdir(parents=True,exist_ok=False)
    out=args.output
    phase='initializing';world=None;frames=[];window=deque(maxlen=100);names=[]
    h=helpers()
    try:
        world=FreeHandWorld(args.snapshot,software_camera=True,device=args.device,interpolate_hand_targets=True)
        names=list(world.names)
        world.park_hand()
        world.step(20)
        phase='median30_capture'
        write(out/'progress.json',dict(phase=phase,pid=os.getpid()))
        R,eye=h['camera_extrinsics']()
        observation=capture_median30(world,world.camera,R,eye)
        write(out/'sensor_receipt.json',observation.pop('receipt'))
        np.savez_compressed(out/'observation.npz',**observation)
        rgb,depth,K=[observation[k] for k in ('rgb_uint8','depth_m','K')]
        before=world.poses()
        phase='perception'
        write(out/'progress.json',dict(phase=phase,pid=os.getpid()))
        frontend=RealchainFrontend()
        r=frontend.generate(depth,dict(fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2]),color_bgr=rgb[:,:,::-1])
        write(out/'frontend.json',{k:v for k,v in r.items() if k in ('diagnostics','candidates','fitted_plane_camera')})
        np.savez_compressed(out/'frontend_points.npz',scene_points_camera=r['scene_points_camera'],
            object_points_camera=r['object_points_camera'],primary_component_mask=r['primary_component_mask'],
            collision_target_mask=r['collision_target_mask'])
        phase='fullflow'
        write(out/'progress.json',dict(phase=phase,pid=os.getpid(),candidates=len(r['candidates'])))
        model=RealChainFullFlow(Path(f'{_ARTIFACT_ROOT}/taskgeo_push_press_physics_20261008_01a101bd/grasp_results_curve_20261011/unified_r30c_v1'),world.geometry)
        scored=model.score(r['candidates'],r['object_points_camera'],r['scene_points_camera'])
        stages=scored.pop('stages')
        write(out/'scoring.json',scored)
        for row in scored['ranked'][:10]:write(out/f'rank_{row["native_rank"]:02d}_stages.json',stages[row['candidate_index']])
        world_from_camera=np.eye(4);world_from_camera[:3,:3]=R;world_from_camera[:3,3]=eye
        observed=r['scene_points_camera']@np.asarray(R).T+eye
        valid=(depth>.15)&(depth<1.5)
        target_mask=r['collision_target_mask'][valid].astype(bool)
        selected=None;receipts=[];phase='motion_planning'
        for row in scored['ranked'][:60]:
            if row['native_pregrasp_rejected']:continue
            T=world_from_camera@np.asarray(row['camera_from_contact'])
            plan=plan_realchain_motion(T,row['width_m'],observed,target_mask,world.geometry,TABLE)
            receipts.append(dict(native_rank=row['native_rank'],candidate_index=row['candidate_index'],plan=plan))
            if plan['allowed']:
                selected=(row,T,plan);break
        write(out/'motion_candidates.json',receipts)
        if selected is None:
            write(out/'result.json',dict(phase='complete',physics_executed=False,reason='no_safe_candidate',
                formal_benchmark=False,initial_poses=before,observation_protocol=PROTOCOL,noise='none'))
            write(out/'progress.json',dict(phase='complete',physics_executed=False,reason='no_safe_candidate'))
            return
        row,T,plan=selected
        write(out/f'rank_{row["native_rank"]:02d}_stages.json',stages[row['candidate_index']])
        write(out/'selected.json',dict(candidate=row,world_from_contact=T,plan=plan))
        poses=plan['poses'];opening=plan['open_gap_m']
        planned_target=min(before,key=lambda n:float(np.linalg.norm(before[n][:3,3]-T[:3,3])))
        count=0; physics_step=0
        def frame():
            nonlocal count
            count+=1
            if count%2:return
            camera=world.video_cam;camera._is_outdated[:]=True;camera.update(dt=0.,force_recompute=True)
            im=Image.fromarray(camera.data.output['rgb'][0,...,:3].cpu().numpy().copy())
            draw=ImageDraw.Draw(im);draw.rectangle((0,0,720,30),fill='white')
            draw.text((8,8),f'realchain probe | {phase} | native rank {row["native_rank"]}',fill='black')
            frames.append(np.asarray(im))
        def audit():
            nonlocal physics_step
            physics_step+=1
            contacts=[]
            for body,sensor in world.contact_views.items():
                buffers=_contact_buffers(sensor)
                for i,name in enumerate(names):
                    item=classify_contact(body,name,phase,planned_target,buffers,i)
                    if item and item['classification']=='contact':contacts.append(item)
            with (out/'physics_trace.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=physics_step,time_s=physics_step*.01,phase=phase,
                    hand_links=world.external_hand_poses(),objects=world.poses(),gap_m=world.measured_gap(),
                    contacts=contacts),default=serial)+'\n')
            if contacts:
                with (out/'contacts.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=physics_step,phase=phase,contacts=contacts),default=serial)+'\n')
            window.append(contacts)
            minimum=world.geometry.lowest_collision_point_world(world.measured_tcp_pose(),max(0.,min(world.geometry.max_effective_opening_m,world.measured_gap())))-TABLE
            if minimum<.002-1e-5:raise RuntimeError(f'actual table clearance {minimum:.6f} m')
            if any(c['body']=='hand' for c in contacts):raise RuntimeError('actual palm/object collision')
            if any(c['object']!=planned_target for c in contacts):
                raise RuntimeError('actual finger/non-target collision')
            at_contact=np.linalg.norm(world.measured_tcp_pose()[:3,3]-T[:3,3])<=.001
            if (phase in ('hover','hover_to_pre') or phase=='pre_to_contact' and not at_contact) and contacts:
                raise RuntimeError('object contact before closure')
        def step(n,tcp):
            world.step(n,world.geometry.pgi_grasp_to_hand_pose(tcp),on_control_step=frame,on_physics_step=audit)
        def segment(target,label):
            nonlocal phase
            phase=label
            write(out/'progress.json',dict(phase=phase,pid=os.getpid(),native_rank=row['native_rank']))
            start=world.measured_tcp_pose()
            n=max(1,int(np.ceil(np.linalg.norm(target[:3,3]-start[:3,3])/.005)))
            for i in range(1,n+1):
                pose=target.copy();pose[:3,3]=start[:3,3]+i/n*(target[:3,3]-start[:3,3]);step(1,pose)
        phase='hover'
        world.reset_hand_pose(poses['hover'],opening)
        step(8,poses['hover'])
        write(out/'hover_readback.json',dict(command=poses['hover'],actual=world.measured_tcp_pose(),objects=world.poses()))
        segment(poses['pre'],'hover_to_pre')
        segment(poses['contact'],'pre_to_contact')
        write(out/'contact_readback.json',dict(command=T,actual=world.measured_tcp_pose(),objects=world.poses(),gap=world.measured_gap()))
        phase='close'
        write(out/'progress.json',dict(phase=phase,pid=os.getpid(),native_rank=row['native_rank']))
        q=world.geometry.opening_to_joint(min(world.measured_gap(),world.geometry.max_effective_opening_m))
        floor=float(np.nextafter(np.float32(world.geometry.opening_to_joint(0)),np.float32(np.inf)))
        for _ in range(40):
            q=max(floor,q-.03*.05);world.set_finger_target(q);step(1,T)
        step(15,T)
        write(out/'close_readback.json',dict(actual=world.measured_tcp_pose(),objects=world.poses(),gap=world.measured_gap()))
        segment(poses['lift'],'lift');step(20,poses['lift'])
        after_lift=world.poses();tcp=world.measured_tcp_pose()
        bilateral={n:sum({'left','right'}.issubset({c['body'] for c in cs if c['object']==n}) for cs in window) for n in names}
        raised={n:float(after_lift[n][2,3]-before[n][2,3]) for n in names}
        held=[n for n in names if n==planned_target and raised[n]>.05 and bilateral[n]>=80 and np.linalg.norm(after_lift[n][:3,3]-tcp[:3,3])<.1]
        result=dict(formal_benchmark=False,physics_executed=True,noise='none',observation_protocol=PROTOCOL,native_rank=row['native_rank'],
            lift_success=bool(held),planned_target_for_audit=planned_target,
            target_association='nearest initial root, diagnostic only; not fed to perception or ranking',
            held_objects=held,bilateral_lift_steps=bilateral,object_rise_m=raised,
            initial_poses=before,after_lift_poses=after_lift,after_lift_tcp=tcp,gap_after=world.measured_gap(),
            candidate_pose_changed=False,prepose_teleport=False,model_identity=model.identity)
        if held:
            segment(poses['carry_raise'],'carry');segment(poses['carry'],'carry');step(20,poses['carry'])
            carry_bilateral={n:sum({'left','right'}.issubset({c['body'] for c in cs if c['object']==n}) for cs in window) for n in held}
            phase='release';world.set_gap(world.geometry.max_effective_opening_m);step(38,poses['release'])
            result['carry_bilateral_steps']=carry_bilateral
        phase='finished'
        result['after_release_poses']=world.poses()
        final=world.poses()
        # This benchmark measures clearing, not accurate placement in a bin.
        # Falling below the table while still inside its XY area cannot clear.
        result['grasp_success']=bool(held)
        result['cleared_objects']=[n for n in held if result.get('carry_bilateral_steps',{}).get(n,0)>=80 and
            not (.3<final[n][0,3]<.7 and abs(final[n][1,3])<.25)]
        result['success']=planned_target in result['cleared_objects']
        result['metric_definition']='lift_hold_then_carry_hold_then_outside_workspace_xy_v1'
        write(out/'result.json',result)
        write(out/'progress.json',dict(phase='complete',success=result['success'],physics_executed=True))
    except Exception as exc:
        if args.output.exists():write(args.output/'FAILED.json',dict(phase=phase,error_type=type(exc).__name__,error=str(exc)))
        raise
    finally:
        if frames:
            import imageio
            imageio.mimsave(out/'probe.mp4',frames,fps=10,codec='libx264',quality=8)
        if world is not None:world.close_env()

try:main()
finally:app.close()

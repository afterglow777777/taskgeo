"""Sequential common Panda benchmark: single RGB-D observation, native candidate order."""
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

F=Path(__file__).resolve().parents[1];E=F.parent
B=E/'multi_dataset_benchmark_20261024';L=E/'legacy_isaac_reproduction_20261023'
sys.path[:0]=[str(F/'runtime'),str(B/'runtime/vendor'),str(B/'runtime'),str(B/'planners'),
    str(E/'benchmark_object_sets_20261024/compat'),str(L/'compatdeps'),str(L/'compat')]
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA','YES');os.environ.setdefault('OMNI_KIT_ALLOW_ROOT','1')
os.environ.setdefault('ISAAC_ASSET_ROOT',str(L/'official_assets'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--method',required=True,choices=('ours','vgn','graspgen','graspnet','equigiga','contact_graspnet','economicgrasp','icgnet'))
p.add_argument('--model-dir',type=Path);p.add_argument('--planner-port',type=int)
p.add_argument('--planner-authkey-file',type=Path);p.add_argument('--shared-observations-root',type=Path,required=True)
p.add_argument('--record-video',action='store_true');p.add_argument('--events-file',type=Path)
p.add_argument('--base-seed',type=int,default=20261024);p.add_argument('--max-attempts',type=int,default=20)
AppLauncher.add_app_launcher_args(p);args=p.parse_args();app=AppLauncher(args).app

import cv2
import numpy as np
import torch
from contract import Observation,SCHEMA
from protocol import EpisodeState,stream_seed
from free_hand_world import FreeHandWorld
from realchain_frontend import RealchainFrontend
from realchain_fullflow import RealChainFullFlow
from realchain_motion import plan_realchain_motion
from realchain_observation_single import observe
from realchain_executor import RealchainExecutor
from single_depth_sensor import PROTOCOL

PHYSICAL_TABLE=-.015499949455
VISUAL_TABLE=-.012699991463

def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,default=serial,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def event(scene,index,phase,outcome,details=None):
    if args.events_file is None:return
    args.events_file.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(dict(method=args.method,scene=scene,attempt=index,phase=phase,outcome=outcome,
        unix_time=time.time(),details=details),default=serial)+'\n').encode()
    fd=os.open(args.events_file,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o600)
    try:
        if os.write(fd,data)!=len(data):raise OSError('short event write')
    finally:os.close(fd)

def inside(pose):
    x,y,z=np.asarray(pose)[:3,3]
    return bool(.3<x<.7 and abs(y)<.25 and z>-.05)

def scene_labels(arrays):
    depth=arrays['depth_m'];valid=depth>0
    points=np.asarray(arrays['points_world_m'])
    if len(points)!=int(valid.sum()):raise ValueError('point/pixel order differs')
    above=(points[:,2]>VISUAL_TABLE+.005)&(points[:,2]<VISUAL_TABLE+.4)
    above&=(points[:,0]>.3)&(points[:,0]<.7)&(np.abs(points[:,1])<.25)
    mask=np.zeros(depth.shape,np.uint8);mask[valid]=above
    _,labels=cv2.connectedComponents(mask,connectivity=8)
    return labels[valid],above

def main():
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    world=None;state=None;cleared=set();lifts=0;first_receipt=None;publish=None
    try:
        world=FreeHandWorld(args.snapshot,software_camera=True,device=args.device,interpolate_hand_targets=True)
        names=list(world.names);world.park_hand();world.step(20)
        scene=f"{world.bank['dataset']}/{world.bank['layout']}/{int(world.bank['scene_index']):03d}"
        state=EpisodeState(scene,args.method,max_attempts=args.max_attempts)
        executor=RealchainExecutor(world,out,record_video=args.record_video)
        frontend=RealchainFrontend() if args.method=='ours' else None
        model=RealChainFullFlow(args.model_dir,world.geometry,args.device) if frontend else None
        planner=None
        if model is None:
            from rpc import PlannerClient
            planner=PlannerClient(args.method,('127.0.0.1',args.planner_port),args.planner_authkey_file.read_bytes())
        sources=['run_realchain_scene_single.py','single_depth_sensor.py','realchain_observation_single.py',
                 'realchain_frontend.py','realchain_fullflow.py','realchain_motion.py','realchain_executor.py','free_hand_world.py']
        write(out/'runtime_install.json',dict(protocol=PROTOCOL,method=args.method,
            source_sha256={n:hashlib.sha256((F/'runtime'/n).read_bytes()).hexdigest() for n in sources},
            snapshot_sha256=world.bank['snapshot_file_sha256'],model_identity=model.identity if model else planner.identity,
            native_candidate_order=True,candidate_pose_adjustment=False,arm_ik=False,
            physical_table_z_m=PHYSICAL_TABLE,visual_table_z_m=VISUAL_TABLE,
            contact_target_association='nearest initial object root for contact audit only',
            observed_target_association='raw above-table component nearest candidate contact centre',
            dex_noise=False))

        def publish():
            poses=world.poses();left=[n for n in names if inside(poses[n])]
            physical=sum(a['outcome'] in ('physical_success','physical_failure') for a in state.attempts)
            successes=sum(a['outcome']=='physical_success' for a in state.attempts)
            report=dict(schema='paired_panda_episode_v1',protocol=PROTOCOL,method=args.method,scene_id=scene,
                valid=state.valid,stop_reason=state.stop_reason,invalid_reason=state.invalid_reason,
                objects=names,attempts=state.attempts,snapshot_sha256=world.bank['snapshot_file_sha256'],
                physical_attempts=physical,physical_successes=successes,lift_successes=lifts,
                objects_cleared=len(cleared),verified_normal_removals=len(cleared),
                complete_scene_success=len(cleared)==len(names),workspace_objects_left=left,
                workspace_objects_left_count=len(left),objects_left_on_table=len(left),
                lost_objects=[n for n in names if n not in left and n not in cleared],
                shared_observation=first_receipt,clearance_projection=False,
                actual_physx_collisions_enabled=True,actual_contact_audit_enabled=True)
            write(out/'progress.json',report)
            if state.stop_reason:write(out/'paired_episode.json',report)

        publish()
        for index in range(args.max_attempts):
            event(scene,index,'observation','start')
            arrays=observe(world,args.shared_observations_root,scene,index,args.method,out)
            if index==0:first_receipt=arrays['_receipt']
            R,eye,K=arrays['R'],arrays['eye'],arrays['K'];Twc=np.eye(4);Twc[:3,:3]=R;Twc[:3,3]=eye
            points=arrays['points_world_m'];labels,above=scene_labels(arrays)
            seed=stream_seed(args.base_seed,scene,index,'method',args.method)
            np.random.seed(seed);torch.manual_seed(seed)
            candidate_dir=out/f'planning_{index:02d}';candidate_dir.mkdir()
            candidates=[];stages=None;scored=None
            if model:
                try:
                    f=frontend.generate(arrays['depth_m'],dict(fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2]),
                        color_bgr=arrays['rgb_uint8'][:,:,::-1],seed=seed)
                except ValueError as exc:
                    # Preserve the legacy perception message used by external runtimes.
                    if not any(s in str(exc) for s in ('\u6ca1\u6709\u5728\u684c\u9762\u4e0a\u627e\u5230\u7269\u4f53','primary object contains no retained','primary component has no raw')):raise
                    f=None
                    write(candidate_dir/'frontend_empty.json',dict(reason=str(exc)))
                if f is not None:
                    retained=[];rejected_contract=[]
                    for row in f['candidates']:
                        width=float(row['width_m']);depth=float(row['engagement_depth_m'])
                        if (np.isfinite(width) and np.isfinite(depth) and 0<width<=world.geometry.max_effective_opening_m
                                and depth>0):
                            retained.append(row)
                        else:
                            rejected_contract.append(dict(candidate_id=row.get('candidate_id'),width_m=width,
                                engagement_depth_m=depth))
                    write(candidate_dir/'candidate_contract_filter.json',dict(
                        input_candidates=len(f['candidates']),retained_candidates=len(retained),
                        rejected_candidates=len(rejected_contract),rejected=rejected_contract,
                        rule='finite positive depth and 0 < width <= measured Panda maximum opening'))
                    scored=model.score(retained,f['object_points_camera'],f['scene_points_camera'])
                    stages=scored.pop('stages')
                    write(candidate_dir/'scoring.json',scored)
                    np.savez_compressed(candidate_dir/'frontend.npz',object_points_camera=f['object_points_camera'],
                        primary_component_mask=f['primary_component_mask'],collision_target_mask=f['collision_target_mask'])
                    for row in scored['ranked']:
                        if row['native_pregrasp_rejected']:continue
                        T=Twc@np.asarray(row['camera_from_contact'])
                        candidates.append(dict(T=T,width=float(row['width_m']),score=row['score'],
                            native_rank=row['native_rank'],candidate_index=row['candidate_index']))
            else:
                Twm=np.eye(4);Twm[:3,3]=[.36,-.15,-.0655]
                obs=Observation.from_message(dict(schema=SCHEMA,request_id=f'{scene}:{args.method}:{index}',
                    scene_id=scene,observation_index=index,seed=seed,rgb_uint8=arrays['rgb_uint8'],depth_m=arrays['depth_m'],
                    points_world_m=points,K=K,world_from_camera=Twc,world_from_model=Twm))
                response=planner.infer(obs,args.method);write(candidate_dir/'rpc_candidates.json',response)
                for rank,c in enumerate(response['candidates'],1):
                    T=np.eye(4);T[:3,:3]=c['R'];T[:3,3]=c['t']
                    candidates.append(dict(T=T,width=float(c['width']),score=c['score'],native_rank=rank))
            selected=None;decisions=[];above_ids=np.flatnonzero(above)
            for c in candidates[:60]:
                if not len(above_ids):break
                nearest=above_ids[np.argmin(np.linalg.norm(points[above_ids]-c['T'][:3,3],axis=1))]
                target_mask=labels==labels[nearest]
                plan=plan_realchain_motion(c['T'],c['width'],points,target_mask,world.geometry,PHYSICAL_TABLE)
                decisions.append(dict(native_rank=c['native_rank'],allowed=plan['allowed'],reason=plan['reason']))
                if plan['allowed']:selected=(c,plan);break
            write(candidate_dir/'gate.json',dict(native_candidates=len(candidates),decisions=decisions,
                common_gate='observed_sweep_no_pose_adjustment',ik=False))
            if selected is None:
                state.record('no_candidate',remaining=len(names)-len(cleared),detail=dict(native_candidates=len(candidates),gate=str(candidate_dir/'gate.json')))
                event(scene,index,'planning','no_candidate');publish();break
            c,plan=selected;current=world.poses()
            target=min((n for n in names if n not in cleared),key=lambda n:float(np.linalg.norm(current[n][:3,3]-c['T'][:3,3])))
            write(candidate_dir/'selected.json',dict(candidate=c,plan=plan,planned_target=target))
            if stages is not None:
                with gzip.open(candidate_dir/'selected_stages.json.gz','wt',encoding='utf-8') as s:
                    json.dump(stages[c['candidate_index']],s,default=serial)
            event(scene,index,'execution','start',dict(native_rank=c['native_rank']))
            result=executor.execute(c['T'],c['width'],plan,index,target)
            lifts+=int(result['lift_success']);cleared.update(result['cleared_objects'])
            outcome='physical_success' if result['success'] else 'physical_failure'
            state.record(outcome,remaining=len(names)-len(cleared),detail=dict(execution=result,planning_dir=str(candidate_dir)))
            event(scene,index,'execution',outcome,dict(failure_reason=result.get('failure_reason'),cleared_objects=result['cleared_objects']))
            publish()
            if state.stop_reason:break
    except Exception as exc:
        write(out/'HALT.json',dict(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
        if state is not None and state.stop_reason is None:
            state.record('interface_error' if args.method=='ours' else 'model_error',remaining=len(names)-len(cleared),
                detail=dict(error_type=type(exc).__name__,error=str(exc)))
            if publish is not None:publish()
        if not (out/'paired_episode.json').exists():
            write(out/'paired_episode.json',dict(schema='paired_panda_episode_v1',protocol=PROTOCOL,method=args.method,
                valid=False,stop_reason='invalid_halt',invalid_reason=str(exc),attempts=[]))
        raise
    finally:
        if world is not None:world.close_env()

try:main()
finally:app.close()

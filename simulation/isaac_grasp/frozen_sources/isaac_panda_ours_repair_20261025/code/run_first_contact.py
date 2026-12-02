"""One fresh simulator, one frozen observation, at most one physical grasp."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import traceback

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
sys.path.insert(0,str(ROOT/'v2'))
from common_v2 import install_paths,write_json,TABLE_Z_M,VISUAL_TABLE_Z_M
install_paths();sys.path.insert(0,str(ROOT/'code'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--plan',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--threads',type=int,default=2)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args();app=AppLauncher(args).app

import cv2
import numpy as np
import torch
torch.set_num_threads(args.threads)
from world_v2 import FreeHandWorldV2
from realchain_observation_single import observe
from executor_paired import ExecutorV2
import gate_acceleration
gate_acceleration.install()


def main():
    started=time.time();out=args.output;out.mkdir(parents=True,exist_ok=False)
    decision=json.loads(args.plan.read_text())
    method,scene,arm=decision['method'],decision['scene'],decision['arm']
    source=ROOT/'candidates_contact'/method/scene/'candidates.json'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==decision['candidate_sha256']
    manifest=json.loads((ROOT/'evidence/scene_manifest.json').read_text())
    row=next(x for x in manifest if x['scene']==scene)
    assert hashlib.sha256(Path(row['snapshot']).read_bytes()).hexdigest()==decision['snapshot_sha256']
    base=dict(schema='paired24_first_grasp_v1',method=method,scene=scene,arm=arm,
              candidate_sha256=decision['candidate_sha256'],snapshot_sha256=decision['snapshot_sha256'],
              observation_sha256=decision['observation_sha256'],max_physical_attempts=1,
              model_called=False,training=False,source_sha256={
                  str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                  for folder in ['code','v2','runtime'] for f in (ROOT/folder).glob('*.py')})
    world=None
    try:
        if decision['selected'] is None:
            result=dict(base,valid=True,physical_attempts=0,success=False,lift_success=False,
                        failure_reason='no_candidate',gate_reasons=decision['decisions'])
        else:
            world=FreeHandWorldV2(row['snapshot'],software_camera=True,device=args.device,
                                  interpolate_hand_targets=True)
            world.park_hand();world.step(20)
            arrays=observe(world,ROOT/'shared',scene,0,method,out)
            assert arrays['_receipt']['tensor_sha256']==decision['observation_sha256']
            initial=world.poses()
            write_json(out/'initial_state.json',dict(poses=initial,observation=arrays['_receipt'],
                       finger_drive=world.finger_force_receipt,physics_device=world.device,
                       snapshot_restore=world.restore_receipt if hasattr(world,'restore_receipt') else None))
            points=arrays['points_world_m'];depth=arrays['depth_m']
            above=(points[:,2]>VISUAL_TABLE_Z_M+.005)&(points[:,2]<VISUAL_TABLE_Z_M+.4)
            above&=(points[:,0]>.3)&(points[:,0]<.7)&(np.abs(points[:,1])<.25)
            image=np.zeros(depth.shape,np.uint8);image[depth>0]=above
            _,labels=cv2.connectedComponents(image,connectivity=8);labels=labels[depth>0]
            selected=decision['selected'];candidate=selected['candidate']
            target_mask=labels==selected['observed_label']
            executor=ExecutorV2(world,out,record_video=False,contact_stop=arm=='after',
                               observed_points=points,observed_target_mask=target_mask)
            physical=executor.execute(np.asarray(candidate['T'],float),candidate['width'],selected['plan'],0)
            result=dict(base,valid=True,physical_attempts=1,success=bool(physical['success']),
                lift_success=bool(physical['lift_success']),failure_reason=physical.get('failure_reason'),
                failure_subtype=physical.get('failure_subtype'),failed_phase=physical.get('failed_phase'),
                selected_native_rank=candidate['native_rank'],selected_candidate=candidate,
                first_contact=physical.get('first_contact'),actual_close_tcp=physical.get('actual_close_tcp'),
                requested_contact_tcp=physical.get('requested_contact_tcp'),
                max_net_contact_force_n=physical.get('max_net_contact_force_n'),
                min_table_clearance_m=physical.get('min_table_clearance_m'),
                physical_result=str(out/'attempt_00/result.json'))
        result['wall_s']=time.time()-started
        write_json(out/'result.json',result)
        print(json.dumps({k:result.get(k) for k in ['scene','method','arm','physical_attempts','success','failure_reason','wall_s']}),flush=True)
    except Exception as e:
        write_json(out/'HALT.json',dict(base,valid=False,error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc()))
        raise
    finally:
        if world is not None:world.close_env()


try:main()
finally:app.close()

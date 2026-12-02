"""Replay existing G6 candidates with >=2mm clearance; independently read the physical TCP."""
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

F=Path(f'{_ARTIFACT_ROOT}/free_panda_benchmark_20261024')
B=F.parent/'multi_dataset_benchmark_20261024'
L=F.parent/'legacy_isaac_reproduction_20261023'
sys.path[:0]=[str(F/'runtime'),str(B/'runtime/vendor'),str(B/'runtime'),str(B/'planners'),
              str(F.parent/'benchmark_object_sets_20261024/compat'),str(L/'compatdeps'),str(L/'compat')]
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA','YES')
os.environ.setdefault('OMNI_KIT_ALLOW_ROOT','1')
os.environ.setdefault('ISAAC_ASSET_ROOT',str(L/'official_assets'))
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--snapshot',type=Path,required=True)
parser.add_argument('--candidate-file',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
app=AppLauncher(args).app

import numpy as np
import torch
from PIL import Image,ImageDraw
from isaaclab.sensors.camera.utils import create_pointcloud_from_depth
from free_hand_world import FreeHandWorld,CAM_EYE,CAM_TARGET
from free_hand_gate import FreeHandGate,MAX_OPENING_M,SAMPLE_M
from contact_audit import _contact_buffers,classify_contact,AUDIT_POLICY

# Reuse the frozen physical motion/closure code, not its inference/app entry.
controller=F/'runtime/run_free_benchmark_scene.py'
classes=[n for n in ast.parse(controller.read_text()).body if isinstance(n,ast.ClassDef)
         and n.name in ('ContactFailure','MotionVeto','Executor')]
exec(compile(ast.fix_missing_locations(ast.Module(body=classes,type_ignores=[])),str(controller),'exec'),globals())
helper_source=F/'runtime/force_g6_diagnostic.py'
functions=[n for n in ast.parse(helper_source.read_text()).body if isinstance(n,ast.FunctionDef)
           and n.name in ('serial','write','append','sha','helpers','setup','collision_table_height')]
exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(helper_source),'exec'),globals())


def obj_vertices(path):
    return np.asarray([[float(v) for v in line.split()[1:4]]
                       for line in path.read_text().splitlines() if line.startswith('v ')])


def actual_bounds(world,visual):
    poses=world.external_hand_poses()
    result={}
    for kind,meshes in [('collision',{'hand':world.geometry.hand_vertices,
                                     'left':world.geometry.finger_vertices,
                                     'right':world.geometry.finger_vertices@np.diag((-1.,-1.,1.))}),
                         ('visual',visual)]:
        minimum=[]
        for part,body in [('hand','panda_hand'),('left','panda_leftfinger'),('right','panda_rightfinger')]:
            T=poses['/World/FreePanda/'+body]
            minimum.append(float((meshes[part]@T[:3,:3].T+T[:3,3])[:,2].min()))
        result[kind]=min(minimum)
    return result


def measured_patch_midpoint(world):
    poses=world.external_hand_poses()
    patch=world.geometry.inner_patch_centroid_finger_m
    left=poses['/World/FreePanda/panda_leftfinger']
    right=poses['/World/FreePanda/panda_rightfinger']
    return ((left[:3,:3]@patch+left[:3,3])+
            (right[:3,:3]@(patch*np.array((-1.,-1.,1.)))+right[:3,3]))/2


def empty_tcp_audit(world,reference):
    safe=reference.copy();safe[2,3]+=.25
    rows=[]
    for gap in [.079842,.068,.020]:
        world.reset_hand_pose(safe,gap)
        world.step(16,world.geometry.pgi_grasp_to_hand_pose(safe))
        tcp=world.measured_tcp_pose()
        actual=measured_patch_midpoint(world)
        rows.append(dict(commanded_gap_m=gap,measured_gap_m=world.measured_gap(),
            commanded_tcp=safe,actual_hand_derived_tcp=tcp,actual_patch_midpoint=actual,
            hand_tcp_translation_error_m=float(np.linalg.norm(tcp[:3,3]-safe[:3,3])),
            patch_midpoint_translation_error_m=float(np.linalg.norm(actual-safe[:3,3])),
            patch_error_world_m=actual-safe[:3,3]))
    return rows


class ClearanceExecutor(Executor):
    def __init__(self,*args,visual,physical_table_z,visual_table_z,**kwargs):
        super().__init__(*args,**kwargs)
        self.visual=visual;self.physical_table_z=physical_table_z;self.visual_table_z=visual_table_z
        self.minimum_physical=float('inf');self.minimum_visual=float('inf')
        self.lift_bilateral=[]

    def audit(self):
        super().audit()
        lowest=actual_bounds(self.world,self.visual)
        physical=lowest['collision']-self.physical_table_z
        visible=lowest['visual']-self.visual_table_z
        self.minimum_physical=min(self.minimum_physical,physical)
        self.minimum_visual=min(self.minimum_visual,visible)
        contacts={}
        for label in ('left','right'):
            buffers=_contact_buffers(self.world.contact_views[label])
            row=classify_contact(label,self.target,self.phase,self.target,buffers,self.names.index(self.target))
            contacts[label]=row is not None and row['classification']=='contact'
        if self.phase=='lift':self.lift_bilateral.append(all(contacts.values()))
        append(self.out/'clearance_trace.jsonl',dict(phase=self.phase,
            physical_clearance_m=physical,visual_clearance_m=visible,
            actual_tcp=self.world.measured_tcp_pose(),target_finger_contact=contacts))
        if physical<.002 or visible<.002:
            raise MotionVeto('Measured minimum clearance below 2mm: '+json.dumps(dict(physical=physical,visual=visible)))


def main():
    world=FreeHandWorld(args.snapshot,software_camera=True,device='cpu')
    assert world.bank['objects'][1]['object_id']=='G6'
    data=json.loads(args.candidate_file.read_text())
    saved=json.loads((F/'diagnostics/g6_force_height001/HEIGHT_EVIDENCE.json').read_text())
    table=float(saved['usd_table_collision']['median_z_m'])
    visible_table=float(saved['measured_clean_render_table_z_m'])
    assets=L/'compat/assets/panda_urdf/meshes/visual'
    vf=obj_vertices(assets/'finger.obj')
    visual={'hand':obj_vertices(assets/'hand.obj'),'left':vf,'right':vf@np.diag((-1.,-1.,1.))}
    reference=np.asarray(saved['candidate']['root_from_pgi'])
    audit=empty_tcp_audit(world,reference)
    write(args.output/'EMPTY_TCP_AUDIT.json',dict(scope='simulation empty hand, independent actual left/right patch midpoint',readings=audit))
    source_history=json.loads((F/'forced_results_v2/episodes/ours/egad/packed/003/paired_episode.json').read_text())
    already_tried={a.get('detail',{}).get('execution',{}).get('source_rank')
                   for a in source_history['attempts'] if a.get('detail',{}).get('execution',{}).get('target')=='bank_01'}
    available=[]
    centre=np.asarray(saved['initial']['target_initial_root_state_wxyz'][:3])
    for meta in data['candidate_metadata']:
        if not meta['panda_width_eligible'] or meta['source_rank'] in already_tried:continue
        raw=meta['native_record'];T=np.asarray(meta['root_from_pgi']);width=float(raw['width_m'])
        if raw['score']<2.85 or np.linalg.norm(T[:2,3]-centre[:2])>.04:continue
        hand=world.geometry.pgi_grasp_to_hand_pose(T)
        collision_low=[];visual_low=[]
        for gap in [0.,min(MAX_OPENING_M,width+.015)]:
            q=world.geometry.opening_to_joint(gap)
            for v,f in world.geometry.collision_meshes_at_opening(gap).values():
                collision_low.append(float((v@hand[:3,:3].T+hand[:3,3])[:,2].min()))
            for v in [visual['hand'],visual['left']+[0,q,world.geometry.finger_joint_z_m],
                      visual['right']+[0,-q,world.geometry.finger_joint_z_m]]:
                visual_low.append(float((v@hand[:3,:3].T+hand[:3,3])[:,2].min()))
        pc=min(collision_low)-table;vc=min(visual_low)-visible_table
        if pc>=.002 and vc>=.002:
            available.append((pc,meta,pc,vc))
    available.sort(key=lambda row:row[0])
    write(args.output/'PLAN.json',dict(scope='Isolated original-pose G6 candidate existence test, not a benchmark success rate',
        source=str(args.candidate_file),source_sha256=sha(args.candidate_file),height_shift_m=0.,
        selection='Previously unexecuted native score-band candidates with both physical and visual >=2mm, lowest first; at most three independently reset physical trials',
        already_executed_ranks=list(already_tried),eligible=[dict(rank=m['source_rank'],physical_clearance_m=p,
               visual_clearance_m=v) for _,m,p,v in available],physical_table_z_m=table,visual_table_z_m=visible_table,
        controller_sha256=sha(controller),diagnostic_sha256=sha(Path(__file__))))
    results=[]
    try:
        for _,meta,pc,vc in available[:3]:
            out=args.output/f"rank_{meta['source_rank']:02d}";out.mkdir()
            initial=setup(world)
            # Close side view changes only the evidence camera.
            world.video_cam.set_world_poses_from_view(torch.tensor([[.72,-.24,.055]]),
                                                       torch.tensor([[.477,-.012,.005]]))
            scene={o['runtime_name']:dict(collision_path=Path(o['resolved_asset_dir'])/'collision.obj',
                   T_root_object=world.poses()[o['runtime_name']]) for o in world.bank['objects']}
            gate=FreeHandGate(scene,world.geometry,table_z=table)
            T=np.asarray(meta['root_from_pgi']);width=float(meta['native_record']['width_m'])
            plan=gate.plan_candidate(T,width)
            write(out/'PREFLIGHT.json',plan)
            if not plan['allowed']:
                results.append(dict(rank=meta['source_rank'],executed=False,preflight=plan));continue
            executor=ClearanceExecutor(world,gate,out,out/'progress.json',tuple(world.names),'G6/2mm',
                record_video=True,visual=visual,physical_table_z=table,visual_table_z=visible_table)
            candidate=dict(R=T[:3,:3],t=T[:3,3],width=width,score=meta['native_record']['score'])
            write(args.output/'STATUS.json',dict(phase='executing',rank=meta['source_rank']))
            result=None;error=None
            try:result=executor.execute(plan,candidate,meta,0)
            except Exception as failure:error=dict(type=type(failure).__name__,error=str(failure))
            report=dict(rank=meta['source_rank'],executed=True,unmodified_candidate=meta,height_shift_m=0.,
                initial=initial,result=result,error=error,
                minimum_physical_clearance_m=executor.minimum_physical,
                minimum_visual_clearance_m=executor.minimum_visual,
                bilateral_lift_steps_last100=sum(executor.lift_bilateral[-100:]),
                measured_clearance_pass=executor.minimum_physical>=.002 and executor.minimum_visual>=.002)
            write(out/'RESULT.json',report)
            if executor.frames:
                import imageio
                imageio.mimsave(out/'grasp.mp4',executor.frames,fps=10,codec='libx264',quality=8)
                Image.fromarray(executor.frames[len(executor.frames)//2]).save(out/'grasp_mid.png')
            results.append(report)
            write(args.output/'RESULTS.json',dict(trials=results,empty_tcp_audit=audit))
            print(json.dumps(dict(rank=meta['source_rank'],success=result.get('success') if result else None,
                  physical_clearance_m=executor.minimum_physical,visual_clearance_m=executor.minimum_visual,error=error)),flush=True)
            if result and result['success'] and report['measured_clearance_pass']:break
        write(args.output/'STATUS.json',dict(phase='finished',trials=len(results)))
    finally:world.close_env()


try:main()
except BaseException:
    write(args.output/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
finally:app.close()

"""Height-only diagnostic of the previously successful G6 grasp with measured >=2mm clearance."""
from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import argparse,ast,hashlib,json,os,sys,traceback
from pathlib import Path
F=Path(f'{_ARTIFACT_ROOT}/free_panda_benchmark_20261024')
B=F.parent/'multi_dataset_benchmark_20261024';L=F.parent/'legacy_isaac_reproduction_20261023'
sys.path[:0]=[str(F/'runtime'),str(B/'runtime/vendor'),str(B/'runtime'),str(B/'planners'),
 str(F.parent/'benchmark_object_sets_20261024/compat'),str(L/'compatdeps'),str(L/'compat')]
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA','YES');os.environ.setdefault('OMNI_KIT_ALLOW_ROOT','1')
os.environ.setdefault('ISAAC_ASSET_ROOT',str(L/'official_assets'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--smooth-hand',action='store_true')
p.add_argument('--both-only',action='store_true')
AppLauncher.add_app_launcher_args(p);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
app=AppLauncher(args).app
import numpy as np
import torch
from PIL import Image,ImageDraw
from free_hand_world import FreeHandWorld
from free_hand_gate import FreeHandGate,MAX_OPENING_M,SAMPLE_M
from contact_audit import _contact_buffers,classify_contact,AUDIT_POLICY

controller=F/'runtime/run_free_benchmark_scene.py'
nodes=[n for n in ast.parse(controller.read_text()).body if isinstance(n,ast.ClassDef)
       and n.name in ('ContactFailure','MotionVeto','Executor')]
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(controller),'exec'),globals())
for path,names in [(F/'runtime/force_g6_diagnostic.py',{'serial','write','append','sha','setup'}),
                   (F/'runtime/g6_clearance_diagnostic.py',{'obj_vertices','actual_bounds'})]:
 nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
 exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())


class SafeExecutor(Executor):
 def __init__(self,*a,visual,physical_plane,visual_plane,require_visual,**kw):
  super().__init__(*a,**kw)
  self.visual=visual;self.physical_plane=physical_plane;self.visual_plane=visual_plane
  self.require_visual=require_visual;self.minimum_physical=float('inf');self.minimum_visual=float('inf')
  self.lift_contacts=[]
 def audit(self):
  super().audit()
  z=actual_bounds(self.world,self.visual)
  pc=z['collision']-self.physical_plane;vc=z['visual']-self.visual_plane
  self.minimum_physical=min(self.minimum_physical,pc);self.minimum_visual=min(self.minimum_visual,vc)
  contact={}
  for label in ['left','right']:
   row=classify_contact(label,self.target,self.phase,self.target,
     _contact_buffers(self.world.contact_views[label]),self.names.index(self.target))
   contact[label]=row is not None and row['classification']=='contact'
  if self.phase=='lift':self.lift_contacts.append(all(contact.values()))
  append(self.out/'trace.jsonl',dict(phase=self.phase,physical_clearance_m=pc,visual_clearance_m=vc,
                                  actual_tcp=self.world.measured_tcp_pose(),
                                  object_pose=self.world.poses()[self.target],contact=contact))
  if pc<.002 or (self.require_visual and vc<.002):
   raise MotionVeto('Actual clearance below 2mm: '+str((pc,vc)))


def main():
 world=FreeHandWorld(args.snapshot,software_camera=True,device='cpu',
                     interpolate_hand_targets=args.smooth_hand)
 evidence=json.loads((F/'diagnostics/g6_force_height001/HEIGHT_EVIDENCE.json').read_text())
 meta=evidence['candidate'];raw=np.asarray(meta['root_from_pgi']);width=float(meta['native_record']['width_m'])
 table=evidence['usd_table_collision']['median_z_m'];vtable=evidence['measured_clean_render_table_z_m']
 assets=L/'compat/assets/panda_urdf/meshes/visual';finger=obj_vertices(assets/'finger.obj')
 visual={'hand':obj_vertices(assets/'hand.obj'),'left':finger,'right':finger@np.diag((-1.,-1.,1.))}
 hand=world.geometry.pgi_grasp_to_hand_pose(raw);pl=[];vl=[]
 for gap in [0.,min(MAX_OPENING_M,width+.015)]:
  q=world.geometry.opening_to_joint(gap)
  for vertices,faces in world.geometry.collision_meshes_at_opening(gap).values():
   pl.append(float((vertices@hand[:3,:3].T+hand[:3,3])[:,2].min()))
  for vertices in [visual['hand'],visual['left']+[0,q,world.geometry.finger_joint_z_m],
                   visual['right']+[0,-q,world.geometry.finger_joint_z_m]]:
   vl.append(float((vertices@hand[:3,:3].T+hand[:3,3])[:,2].min()))
 physical_shift=max(0.,table+.0021-min(pl))
 both_shift=max(physical_shift,vtable+.0021-min(vl))
 write(args.output/'PLAN.json',dict(scope='G6 diagnostic only; original R/XY/width with explicitly recorded height shift',
  candidate=meta,original_physical_min_z_m=min(pl),original_visual_min_z_m=min(vl),physical_table_z_m=table,
  visual_table_z_m=vtable,physical_only_shift_m=physical_shift,both_meshes_shift_m=both_shift,
  nominal_min_clearance_m=.0021,required_measured_min_m=.002,source_sha256=sha(Path(__file__))))
 results=[]
 try:
  for label,delta,require_visual in [('physical_2mm',physical_shift,False),('physical_and_visual_2mm',both_shift,True)]:
   if args.both_only and not require_visual:continue
   out=args.output/label;out.mkdir();initial=setup(world)
   world.video_cam.set_world_poses_from_view(torch.tensor([[.83,-.45,.28]]),torch.tensor([[.43,.08,.08]]))
   T=raw.copy();T[2,3]+=delta
   scene={o['runtime_name']:dict(collision_path=Path(o['resolved_asset_dir'])/'collision.obj',
     T_root_object=world.poses()[o['runtime_name']]) for o in world.bank['objects']}
   gate=FreeHandGate(scene,world.geometry,table_z=table);plan=gate.plan_candidate(T,width)
   write(out/'PREFLIGHT.json',plan)
   if not plan['allowed']:
    results.append(dict(condition=label,executed=False,reason=plan));continue
   execute=SafeExecutor(world,gate,out,out/'progress.json',tuple(world.names),'G6/'+label,record_video=True,
     visual=visual,physical_plane=table,visual_plane=vtable,require_visual=require_visual)
   candidate=dict(R=T[:3,:3],t=T[:3,3],width=width,score=meta['native_record']['score'])
   write(args.output/'STATUS.json',dict(phase='executing',condition=label))
   result=None;error=None
   try:result=execute.execute(plan,candidate,meta,0)
   except Exception as err:error=dict(type=type(err).__name__,error=str(err))
   after=world.poses()['bank_01']
   remaining=after[2,3]>-.05 and .3<after[0,3]<.7 and abs(after[1,3])<.25
   report=dict(condition=label,height_shift_m=delta,result=result,error=error,initial=initial,
    interpolate_hand_targets=args.smooth_hand,after_release_object_pose=after,object_cleared=not remaining,
    minimum_physical_clearance_m=execute.minimum_physical,minimum_visual_clearance_m=execute.minimum_visual,
    bilateral_lift_steps_last100=sum(execute.lift_contacts[-100:]),
    clearance_pass=execute.minimum_physical>=.002 and (not require_visual or execute.minimum_visual>=.002))
   write(out/'RESULT.json',report)
   if execute.frames:
    import imageio
    imageio.mimsave(out/'grasp.mp4',execute.frames,fps=10,codec='libx264',quality=8)
    Image.fromarray(execute.frames[len(execute.frames)//2]).save(out/'grasp_mid.png')
   results.append(report);write(args.output/'RESULTS.json',dict(trials=results))
   print(json.dumps(dict(condition=label,success=result.get('success') if result else None,
     min_physical=execute.minimum_physical,min_visual=execute.minimum_visual,error=error)),flush=True)
  write(args.output/'STATUS.json',dict(phase='finished'))
 finally:world.close_env()

try:main()
except BaseException:
 write(args.output/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
finally:app.close()

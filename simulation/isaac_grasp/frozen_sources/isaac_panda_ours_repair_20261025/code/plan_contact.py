"""CPU-only selection of exactly one first attempt for each frozen paired cell."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import cv2
import numpy as np

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
sys.path.insert(0,str(ROOT/'v2'))
from common_v2 import install_paths,write_json,TABLE_Z_M,VISUAL_TABLE_Z_M
install_paths()
sys.path.insert(0,str(ROOT/'code'))
from ours_scorer_v2 import panda_geometry
import realchain_motion as old
from contact_stop_motion import plan_contact_stop
import gate_acceleration

ap=argparse.ArgumentParser();ap.add_argument('--scene');a=ap.parse_args()
geometry=panda_geometry()
manifest=json.loads((ROOT/'evidence/scene_manifest.json').read_text())
gate_acceleration.install()

for row in manifest:
    scene=row['scene']
    if a.scene and scene != a.scene:continue
    with np.load(ROOT/'shared'/scene/'observation.npz',allow_pickle=False) as z:
        points=z['points_world_m'].copy(); depth=z['depth_m'].copy()
    above=(points[:,2]>VISUAL_TABLE_Z_M+.005)&(points[:,2]<VISUAL_TABLE_Z_M+.4)
    above&=(points[:,0]>.3)&(points[:,0]<.7)&(np.abs(points[:,1])<.25)
    image=np.zeros(depth.shape,np.uint8);image[depth>0]=above
    _,labels=cv2.connectedComponents(image,connectivity=8);labels=labels[depth>0]
    ids=np.flatnonzero(above)
    for method in ['ours']:
        source=ROOT/'candidates_contact'/method/scene/'candidates.json'
        data=json.loads(source.read_text()); candidates=data['candidates'][:60]
        for arm,fn in [('after',plan_contact_stop)]:
            dest=ROOT/'plans_contact'/arm/method/scene/'plan.json'
            if dest.exists():continue
            start=time.monotonic();decisions=[];selected=None
            for candidate in candidates:
                if not len(ids):break
                pose=np.asarray(candidate['T'],float)
                nearest=ids[np.argmin(np.linalg.norm(points[ids]-pose[:3,3],axis=1))]
                target_mask=labels==labels[nearest]
                plan=fn(pose,candidate['width'],points,target_mask,geometry,TABLE_Z_M)
                decisions.append(dict(native_rank=candidate['native_rank'],allowed=plan['allowed'],
                                      reason=plan['reason'],failure=plan.get('failure'),
                                      predicted_first_contact=plan.get('predicted_first_contact')))
                if plan['allowed']:
                    selected=dict(candidate=candidate,plan=plan,observed_label=int(labels[nearest]))
                    break
            result=dict(arm=arm,method=method,scene=scene,selected=selected,decisions=decisions,
                native_candidates=len(data['candidates']),top_k=60,planning_s=time.monotonic()-start,
                snapshot_sha256=row['snapshot_sha256'],observation_sha256=row['observation_sha256'],
                candidate_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                valid=True,physical_attempts=0 if selected is None else None,
                failure_reason='no_candidate' if selected is None else None)
            write_json(dest,result)
            print(json.dumps(dict(scene=scene,method=method,arm=arm,selected=None if selected is None else selected['candidate']['native_rank'],
                                  checked=len(decisions),seconds=result['planning_s'])),flush=True)

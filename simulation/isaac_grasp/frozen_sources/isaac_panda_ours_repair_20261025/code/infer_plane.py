"""Frozen Panda weights; one input-adapter correction, 24 bounded first frames."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
OLD=Path(f'{_ARTIFACT_ROOT}/isaac_panda_paired24_20261025')
sys.path[:0]=[str(ROOT/'v2'),str(ROOT/'code')]
from common_v2 import install_paths,write_json
install_paths();sys.path.insert(0,str(ROOT/'code'))
from ours_native_v2 import NativeOurs
from protocol import stream_seed
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
model=NativeOurs()
write_json(ROOT/'evidence/model_identity.json',model.identity)
entries=json.loads((ROOT/'evidence/scene_manifest.json').read_text())

def request(entry):
    with np.load(ROOT/'shared'/entry['scene']/'observation.npz') as z:
        points=z['points_world_m'].copy();camera=np.eye(4);camera[:3,:3]=z['R'];camera[:3,3]=z['eye']
    return dict(seed=stream_seed(20261024,entry['scene'],0,'method','ours'),
                points_world_m=points,world_from_camera=camera)

def canonical(ans):
    return [dict(T=np.asarray(r['world_from_contact']),width=float(r['width_m']),score=float(r['score']),
                 native_rank=i,model_rank=r['model_rank']) for i,r in enumerate(ans['native'],1)]

# Reconstruct one unmodified-input list before attributing a change to preprocessing.
entry=entries[0];raw=model.plan(request(entry));rows=canonical(raw)
previous=json.loads((OLD/'candidates/ours'/entry['scene']/'candidates.json').read_text())['candidates']
assert len(rows)==len(previous),(len(rows),len(previous))
pose_error=max(float(np.max(np.abs(r['T']-np.asarray(p['T'])))) for r,p in zip(rows,previous))
score_error=max(abs(r['score']-p['score']) for r,p in zip(rows,previous))
width_error=max(abs(r['width']-p['width']) for r,p in zip(rows,previous))
write_json(ROOT/'evidence/raw_replay.json',dict(scene=entry['scene'],count=len(rows),pose_error=pose_error,
    score_error=score_error,width_error=width_error,native_answer=raw))
assert pose_error<1e-7 and score_error<1e-4 and width_error<1e-7,'Raw replay changed before input repair'

inventory=[]
for e in entries:
    started=time.monotonic();scene=e['scene'];req=request(e)
    receipt=json.loads((ROOT/'inputs'/scene/'receipt.json').read_text())
    with np.load(ROOT/'inputs'/scene/'points.npz') as z: req['prepared_model_points_m']=z['points_model'].copy()
    req['input_receipt']=receipt
    ans=model.plan(req);rows=canonical(ans)
    write_json(ROOT/'candidates/ours'/scene/'native_answer.json',ans)
    dest=ROOT/'candidates/ours'/scene/'candidates.json'
    write_json(dest,dict(method='ours',scene=scene,candidates=rows,input_receipt=receipt,model_identity=model.identity,
        snapshot_sha256=e['snapshot_sha256'],observation_sha256=e['observation_sha256'],seed=req['seed'],
        change='PyBullet SI plane_v2 input before existing native planner/veto; no frame or weight change',
        inference_s=time.monotonic()-started))
    inventory.append(dict(scene=scene,count=len(rows),candidate_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                          n_full=ans['n_full_ranked'],n_veto_rejected=ans['n_veto_rejected'],
                          elapsed_s=time.monotonic()-started))
    write_json(ROOT/'evidence/candidate_inventory.json',inventory)
    print(json.dumps(inventory[-1]),flush=True)

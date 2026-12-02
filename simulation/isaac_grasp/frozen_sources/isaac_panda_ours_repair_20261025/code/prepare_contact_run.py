"""Bounded preparation; physics queue is launched separately after inspecting receipts."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
ISAAC=f'{_ARTIFACT_ROOT}/env_isaaclab/bin/python'
NEU=f'{_ARTIFACT_ROOT}/evaluation_takeover_20261023/envs/neu001/bin/python'
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
stages=[('infer_contact',ISAAC,1200),('plan_contact',ISAAC,1200),('run_queue_contact',ISAAC,3600)]
assert json.loads((ROOT/'evidence/frame_contract.json').read_text())['passed']
status=dict(started=time.time(),stages=[],complete=False)
def save():
    (ROOT/'evidence/frame_preparation_status.json').write_text(json.dumps(status,indent=2)+'\n')
for name,python,limit in stages:
    command=[python,'-B','-u',str(ROOT/'code'/f'{name}.py')]
    stage=dict(name=name,command=command,started=time.time(),timeout_s=limit,status='running')
    status['stages'].append(stage);save()
    with (ROOT/'logs'/f'{name}.log').open('xb') as stream:
        p=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=ROOT,timeout=limit)
    stage.update(exit_code=p.returncode,status='passed' if p.returncode==0 else 'failed',finished=time.time(),
                 log_sha256=hashlib.sha256((ROOT/'logs'/f'{name}.log').read_bytes()).hexdigest())
    save()
    if p.returncode:raise SystemExit(p.returncode)
status.update(complete=True,finished=time.time());save()

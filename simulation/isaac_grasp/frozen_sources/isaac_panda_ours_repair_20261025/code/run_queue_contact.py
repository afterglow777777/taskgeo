"""Finite 24 x 4 x 2 first-grasp queue; no training or clearing loops."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
PY=f'{_ARTIFACT_ROOT}/env_isaaclab/bin/python'


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def resources():
    cg=Path('/sys/fs/cgroup')
    stats=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
    ram=(int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text())+int(stats.get('inactive_file',0)))/1048576
    gpu=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    return {'ram_available_mib':ram,'gpu_available_mib':gpu}


scenes=json.loads((ROOT/'evidence/scene_manifest.json').read_text())
jobs=[]
for scene in scenes:
    for method in ['ours']:
        for arm in ['after']:
            path=ROOT/'plans_contact'/arm/method/scene['scene']/'plan.json'
            assert path.is_file(),path
            plan=json.loads(path.read_text())
            output=ROOT/'results_contact'/arm/method/scene['scene']
            source=ROOT/'candidates_contact'/method/scene['scene']/'candidates.json'
            assert hashlib.sha256(source.read_bytes()).hexdigest()==plan['candidate_sha256']
            jid=f"{arm}/{method}/{scene['scene']}"
            if (output/'result.json').is_file():
                result=json.loads((output/'result.json').read_text())
                assert result.get('valid') and result['candidate_sha256']==plan['candidate_sha256']
                jobs.append(dict(id=jid,status='complete',output=str(output),existing_smoke=True));continue
            if plan['selected'] is None:
                write(output/'result.json',dict(schema='paired24_first_grasp_v1',method=method,scene=scene['scene'],arm=arm,
                    valid=True,physical_attempts=0,success=False,lift_success=False,failure_reason='no_candidate',
                    gate_reasons=plan['decisions'],candidate_sha256=plan['candidate_sha256'],
                    snapshot_sha256=plan['snapshot_sha256'],observation_sha256=plan['observation_sha256'],
                    max_physical_attempts=1,model_called=False,training=False,simulation_started=False))
                jobs.append(dict(id=jid,status='complete',output=str(output),static_no_candidate=True));continue
            jobs.append(dict(id=jid,status='pending',plan=str(path),output=str(output)))
assert len(jobs)==24
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
active={};started=time.time()
while True:
    for jid,(proc,log,job) in list(active.items()):
        code=proc.poll()
        if code is None:continue
        log.close();result_path=Path(job['output'])/'result.json'
        ok=code==0 and result_path.is_file() and json.loads(result_path.read_text()).get('valid') is True
        job.update(status='complete' if ok else 'failed',exit_code=code,finished=time.time())
        del active[jid]
    pending=[j for j in jobs if j['status']=='pending']
    res=resources()
    if pending and len(active)<4 and res['ram_available_mib']>12000 and res['gpu_available_mib']>4000:
        job=pending[0]
        log_path=ROOT/'logs'/('frame_first_'+job['id'].replace('/','_')+'.log')
        log=log_path.open('xb')
        command=['timeout','--signal=TERM','--kill-after=15s','1200s',PY,'-B','-u',str(ROOT/'code/run_first_contact.py'),
                 '--plan',job['plan'],'--output',job['output'],'--headless','--device','cuda:0','--threads','2']
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT,start_new_session=True)
        job.update(status='running',pid=proc.pid,started=time.time(),log=str(log_path),command=command)
        active[job['id']]=(proc,log,job)
    counts={s:sum(j['status']==s for j in jobs) for s in ['pending','running','complete','failed']}
    write(ROOT/'evidence/frame_queue_status.json',dict(started=started,updated=time.time(),counts=counts,
          resources=res,active=list(active),jobs=jobs,max_workers=4,finite_job_count=24))
    if not pending and not active:break
    if time.time()-started>7200:
        write(ROOT/'evidence/FRAME_QUEUE_LIMIT.json',dict(reason='bounded_queue_wall_limit',active=list(active),counts=counts))
        break
    time.sleep(3)
print(json.dumps(counts),flush=True)

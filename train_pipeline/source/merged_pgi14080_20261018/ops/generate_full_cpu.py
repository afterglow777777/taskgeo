"""Use the container CPU quota jointly with existing jobs, never host core count."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from training.contract import read_json, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
OLD = str(ROOT.parent / 'taskgeo_push_press_physics_20261008_01a101bd')
THREADS = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', BLIS_NUM_THREADS='1')


def quota():
    limits=[len(os.sched_getaffinity(0))]
    p=Path('/sys/fs/cgroup/cpu.max')
    if p.exists():
        a,b=p.read_text().split()
        if a!='max':limits.append(int(a)/int(b))
    p=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
    if p.exists() and int(p.read_text())>0:
        limits.append(int(p.read_text())/int(p.with_name('cpu.cfs_period_us').read_text()))
    return max(1,math.floor(min(limits)))


def process(pid):
    p=Path('/proc')/str(pid)
    s=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,ppid=int(s[1]),pgid=int(s[2]),sid=int(s[3]),state=s[0],
                tick=int(s[19]),cpu=(int(s[11])+int(s[12]))/os.sysconf('SC_CLK_TCK'),
                cpu_inclusive=sum(int(s[i]) for i in (11,12,13,14))/os.sysconf('SC_CLK_TCK'),
                argv=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'),
                group=(p/'cgroup').read_text())


def snapshot():
    rows={}
    group=Path('/proc/self/cgroup').read_text()
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                a=process(int(p.name))
                if a['group']==group:rows[a['pid']]=a
            except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    return rows


def descendants(rows,root):
    own={root} if isinstance(root,int) else set(root)
    while True:
        extra={p for p,v in rows.items() if v['ppid'] in own}-own
        if not extra:return own
        own|=extra


def worker(rank):
    splits=read_json(ROOT/'BASE_SPLITS.json')
    bases=splits['train']+splits['val']
    out=ROOT/'tip_bases'/bases[rank]
    env=dict(os.environ,**THREADS)
    for args in [
        ['-m','generation.generate','--out',str(out),'--base-list',str(ROOT/'BASE_SPLITS.json'),
         '--shard',str(rank),'--shards',str(len(bases))],
        ['-m','labels.tip_labels','--data-root',str(out),'--manifest',f'dataset_manifest_shard{rank:03d}.json']]:
        subprocess.run([sys.executable,'-B','-u',*args],cwd=ROOT,env=env,check=True,stdin=subprocess.DEVNULL)
    p=out/f'dataset_manifest_shard{rank:03d}.json'
    m=read_json(p)
    write_json(out/'COMPLETE.json',dict(status='COMPLETE',rank=rank,base=bases[rank],
               rows=len(m['records']),manifest_sha256=sha(p)),exclusive=True)


def group_members(job):
    pid=job['proc'].pid
    try:
        a=process(pid)
        if a['tick']!=job['tick'] or a['pgid']!=pid:
            raise RuntimeError('Worker process-group identity changed; no signal sent')
    except FileNotFoundError:pass
    members=[]
    for p,a in snapshot().items():
        if a['pgid']==pid and a['state']!='Z':
            if a['sid']!=pid or a['tick']<job['tick'] or (Path('/proc')/str(p)/'cwd').resolve()!=ROOT:
                raise RuntimeError('Unverified worker group member; no signal sent')
            members.append(p)
    return members


def group_signal(job,sig):
    if group_members(job):os.killpg(job['proc'].pid,sig)


def group_usage():
    for name in ['/sys/fs/cgroup/cpu/cpuacct.usage','/sys/fs/cgroup/cpuacct/cpuacct.usage']:
        p=Path(name)
        if p.exists():return int(p.read_text())/1e9
    p=Path('/sys/fs/cgroup/cpu.stat')
    if p.exists():return int(dict(x.split() for x in p.read_text().splitlines())['usage_usec'])/1e6
    raise RuntimeError('No container CPU accounting; do not estimate from host load')


class AdoptedWorker:
    def __init__(self,pid,tick,base):self.pid,self.tick,self.base=pid,tick,base
    def poll(self):
        try:
            a=process(self.pid)
            if a['tick']!=self.tick:raise RuntimeError('Adopted PID reused')
            if a['state']!='Z':return None
        except FileNotFoundError:pass
        return 0 if (ROOT/'tip_bases'/self.base/'COMPLETE.json').is_file() else 1


def main():
    if len(sys.argv)==3 and sys.argv[1]=='worker':worker(int(sys.argv[2]));return
    total=quota()
    splits=read_json(ROOT/'BASE_SPLITS.json');bases=splits['train']+splits['val']
    (ROOT/'tip_bases').mkdir(exist_ok=True);(ROOT/'generation_logs').mkdir(exist_ok=True)
    policy=dict(host_threads=os.cpu_count(),affinity_threads=len(os.sched_getaffinity(0)),
        actual_cpu_quota=total,threads_per_worker=1,policy='full total quota minus measured external demand; reserve live training workers; pause only owned generation groups',
        existing_jobs_unchanged=True,accounting='whole container CPU usage minus owned process tree, including reaped child CPU',zero_workers_if_no_capacity=True)
    write_json(ROOT/'CPU_RESOURCE_CONTRACT.json',policy)
    jobs=[];done=[];finished=[]
    initial=snapshot()
    for rank,base in enumerate(bases):
        receipt=ROOT/'tip_bases'/base/'COMPLETE.json'
        if receipt.exists():
            value=read_json(receipt);assert value['rank']==rank and value['base']==base;done.append(rank)
    for pid,a in initial.items():
        tokens=a['argv'].split()
        if 'ops.generate_full_cpu' not in tokens or 'worker' not in tokens or a['state']=='Z':continue
        if (Path('/proc')/str(pid)/'cwd').resolve()!=ROOT:continue
        rank=int(tokens[-1]);assert 0<=rank<len(bases) and a['pgid']==a['sid']==pid
        if rank in done:continue  # Receipt was committed while the wrapper is exiting.
        assert rank not in done and not any(j['rank']==rank for j in jobs)
        log=(ROOT/'generation_logs'/f'{bases[rank]}.log').open('ab')
        jobs.append(dict(rank=rank,proc=AdoptedWorker(pid,a['tick'],bases[rank]),log=log,tick=a['tick'],paused=a['state'] in ('T','t')))
    pending=[rank for rank in range(len(bases)) if rank not in done and not any(j['rank']==rank for j in jobs)]
    previous=snapshot();last=time.monotonic();last_usage=group_usage()
    own=descendants(previous,{os.getpid(),*(j['proc'].pid for j in jobs)})
    last_own=sum(a['cpu_inclusive'] for p,a in previous.items() if p in own)
    try:
        while len(done)<len(bases):
            now=time.monotonic();rows=snapshot();own=descendants(rows,{os.getpid(),*(j['proc'].pid for j in jobs)})
            elapsed=max(now-last,.01)
            usage=group_usage();owned_usage=sum(a['cpu_inclusive'] for p,a in rows.items() if p in own)
            external=max(0,(usage-last_usage)-max(0,owned_usage-last_own))/elapsed
            # Existing GPU training has 8 loaders plus its trainer. Protect its
            # CPU bursts even while the main CUDA process sleeps momentarily.
            live_train=any(OLD in a['argv'] and '/training/run_stage.py run ' in a['argv']
                           and a['state'] not in ('T','t','Z') for a in rows.values())
            reserved=max(9 if live_train else 0,math.ceil(external))
            capacity=max(0,total-reserved)
            previous,last,last_usage,last_own=rows,now,usage,owned_usage
            for job in list(jobs):
                code=job['proc'].poll()
                if code is not None:
                    job['log'].close();jobs.remove(job);finished.append(job)
                    if code:raise RuntimeError(f"Base {bases[job['rank']]} exited {code}; outputs retained")
                    assert not group_members(job), 'Completed worker left active descendants'
                    receipt=read_json(ROOT/'tip_bases'/bases[job['rank']]/'COMPLETE.json')
                    assert receipt['status']=='COMPLETE';done.append(job['rank'])
            active=[j for j in jobs if not j['paused']]
            while len(active)>capacity:
                j=active.pop();group_signal(j,signal.SIGSTOP);j['paused']=True
            for j in jobs:
                if len(active)>=capacity:break
                if j['paused']:group_signal(j,signal.SIGCONT);j['paused']=False;active.append(j)
            while len(active)<capacity and pending:
                rank=pending.pop(0)
                log=(ROOT/'generation_logs'/f'{bases[rank]}.log').open('xb')
                cmd=[sys.executable,'-B','-u','-m','ops.generate_full_cpu','worker',str(rank)]
                proc=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,**THREADS),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                a=process(proc.pid)
                j=dict(rank=rank,proc=proc,log=log,tick=a['tick'],paused=False);jobs.append(j);active.append(j)
            state=dict(status='GENERATING_AND_LABELING',cpu_quota=total,external_measured_cpu_cores=external,
                reserved_for_existing_jobs=reserved,admitted_generation_workers=capacity,active_workers=len(active),
                paused_workers=len(jobs)-len(active),completed_bases=len(done),total_bases=len(bases),
                remaining_unstarted=len(pending),worker_pids=[j['proc'].pid for j in active],updated_unix=time.time(),no_evaluation=True)
            write_json(ROOT/'GENERATION_STATUS.json',state)
            print(json.dumps({k:v for k,v in state.items() if k!='worker_pids'}),flush=True)
            if len(done)<len(bases):time.sleep(5)
        manifests=[];rows_count=0
        for rank,base in enumerate(bases):
            p=ROOT/'tip_bases'/base/f'dataset_manifest_shard{rank:03d}.json'
            m=read_json(p);assert m['label_status']=='PREPARED_PENDING_INTENT_AND_PILOT_GATES'
            manifests.append(dict(path=str(p),sha256=sha(p),base=base,rank=rank,rows=len(m['records'])))
            rows_count+=len(m['records'])
        write_json(ROOT/'TIP_MANIFESTS.json',dict(manifests=manifests,rows=rows_count),exclusive=True)
        write_json(ROOT/'GENERATION_COMPLETE.json',dict(status='COMPLETE',base_count=len(bases),rows=rows_count,
                   manifests_sha256=sha(ROOT/'TIP_MANIFESTS.json'),no_evaluation=True),exclusive=True)
        write_json(ROOT/'GENERATION_STATUS.json',dict(status='COMPLETE',rows=rows_count,updated_unix=time.time()))
    except BaseException:
        error=traceback.format_exc();cleanup_errors=[]
        cleanup_jobs=jobs+finished
        for sig in (signal.SIGTERM,signal.SIGKILL):
            for j in cleanup_jobs:
                try:
                    if j['paused']:group_signal(j,signal.SIGCONT);j['paused']=False
                    group_signal(j,sig)
                except Exception as exc:cleanup_errors.append(repr(exc))
            time.sleep(3)
        remaining=[]
        for j in cleanup_jobs:
            try:
                j['proc'].poll()
                if group_members(j):remaining.append(j['proc'].pid)
            except Exception as exc:cleanup_errors.append(repr(exc))
        write_json(ROOT/'GENERATION_FAILED_FULLCPU.json',dict(status='FAILED',error=traceback.format_exc(),
                   original_error=error,cleanup_errors=cleanup_errors,remaining_worker_groups=remaining,
                   outputs_retained=True,no_automatic_retry=True),exclusive=True)
        raise


if __name__=='__main__':main()

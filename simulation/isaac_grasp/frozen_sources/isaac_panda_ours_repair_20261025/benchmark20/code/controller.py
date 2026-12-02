"""Resumable nine-method queue. First 18 committed episodes validate interfaces only."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
from multiprocessing.connection import Client
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import fcntl
import shutil
from archive_io import pack_episode

R = Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
Q = R / 'benchmark20'
ISAAC = f'{_ARTIFACT_ROOT}/env_isaaclab/bin/python'
SCHEMA = 'panda_grasp_planner_rpc_v2'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as s:
        for b in iter(lambda: s.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def fingerprint(identity):
    digests = {}
    def walk(v, prefix=''):
        if isinstance(v, dict):
            for k, x in v.items():
                if k in ('identity_sha256', 'native_identity_sha256'):
                    continue
                walk(x, prefix + '/' + k)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(x, prefix + '/' + str(i))
        elif isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v.lower()):
            digests[prefix] = v.lower()
    walk(identity)
    assert digests, 'identity omitted traceable digests'
    return digests


def available_ram_mib():
    avail = next(int(x.split()[1]) // 1024 for x in Path('/proc/meminfo').read_text().splitlines()
                 if x.startswith('MemAvailable:'))
    cg = Path('/sys/fs/cgroup')
    cap = (cg / 'memory.max').read_text().strip()
    if cap != 'max':
        used = int((cg / 'memory.current').read_text())
        stat = dict(x.split() for x in (cg / 'memory.stat').read_text().splitlines())
        avail = min(avail, max(0, int(cap) - used + int(stat.get('inactive_file', 0))) // 1048576)
    return avail


class Queue:
    def __init__(self):
        self.lock = (Q / 'controller.lock').open('a+')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.plan = json.loads((Q / 'evidence/plan.json').read_text())
        assert sha(Q / 'evidence/source_lock.json') == self.plan['source_lock_sha256']
        self.key = (Q / 'rpc.authkey').read_bytes()
        self.service = None
        self.active = {}
        self.stop = False
        self.state = json.loads((Q / 'state.json').read_text()) if (Q / 'state.json').exists() else {}
        self.jobs = {j['id']: dict(j, status='pending', tries=0) for j in self.plan['jobs']}
        for jid, row in self.state.get('jobs', {}).items():
            self.jobs[jid].update(row)
            if row['status'] == 'running':
                pid = row.get('pid')
                if pid and Path(f'/proc/{pid}').exists():
                    raise RuntimeError(f'refusing duplicate worker {jid}: {pid}')
                self.jobs[jid]['status'] = 'pending'
        self.fingerprints = self.state.get('fingerprints', {})
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, 'stop', True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, 'stop', True))

    def event(self, kind, **kw):
        with (Q / 'events.jsonl').open('a') as s:
            s.write(json.dumps(dict(time=time.time(), event=kind, **kw)) + '\n')
        print(json.dumps(dict(event=kind, **kw)), flush=True)

    def publish(self, phase):
        counts = {}
        for row in self.jobs.values():
            counts[row['status']] = counts.get(row['status'], 0) + 1
        self.state = dict(updated=time.time(), controller_pid=os.getpid(), phase=phase, counts=counts,
                          service=None if self.service is None else dict(method=self.service['method'], pid=self.service['proc'].pid),
                          active=list(self.active), fingerprints=self.fingerprints,
                          jobs={k: {n: v for n, v in row.items() if n in ('status','tries','pid','output','error','started','finished')}
                                for k, row in self.jobs.items()})
        save(Q / 'state.json', self.state)

    def ping(self, method, port):
        prior = socket.getdefaulttimeout(); socket.setdefaulttimeout(2)
        try:
            c = Client(('127.0.0.1', port), authkey=self.key)
            try:
                c.send(dict(cmd='ping') if method == 'ours' else dict(schema=SCHEMA, cmd='ping', method=method))
                if not c.poll(3):
                    return None
                d = c.recv()
                return d if d.get('ok') else None
            finally:
                c.close()
        except (OSError, EOFError, ConnectionError):
            return None
        finally:
            socket.setdefaulttimeout(prior)

    def start_service(self, method):
        assert sha(Q / 'evidence/model_lock.json') == self.plan['model_lock_sha256']
        weights = json.loads((Q / 'evidence/model_lock.json').read_text())[method]
        for path, receipt in weights.items():
            assert Path(path).stat().st_size == receipt['bytes'] and sha(path) == receipt['sha256'], path
        reg = json.loads((Q / 'config/methods' / f'{method}.json').read_text())
        port = 49200 + self.plan['methods'].index(method)
        subs = dict(artifact_root=_ARTIFACT_ROOT, port=port, authkey_file=str(Q / 'rpc.authkey'), root=f'{_ARTIFACT_ROOT}/multi_dataset_benchmark_20261024')
        cmd = [str(x).format(**subs) for x in reg['command']]
        if '--out' in cmd:
            out = Q / 'services' / method
            if '--legacy-adapter' in cmd:
                out = Path(cmd[cmd.index('--legacy-adapter') + 1]).parent / 'services/isaac20_20261025' / method
            out.mkdir(parents=True, exist_ok=True)
            cmd[cmd.index('--out') + 1] = str(out)
        env = dict(os.environ, TASKGEO_ISAAC_ARTIFACT_ROOT=_ARTIFACT_ROOT, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        env.update({k: v.replace('{artifact_root}', _ARTIFACT_ROOT)
                    for k, v in reg.get('env', {}).items()})
        with (Q / 'logs' / f'service_{method}.log').open('ab') as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env=env, cwd=reg.get('cwd', str(R)).replace('{artifact_root}', _ARTIFACT_ROOT), start_new_session=True)
        self.service = dict(method=method, port=port, proc=proc)
        save(Q / 'services' / method / 'launch.json', dict(command=cmd, pid=proc.pid, started=time.time()))
        self.event('service_start', method=method, pid=proc.pid)
        deadline = time.time() + reg.get('startup_timeout_s', 600)
        while time.time() < deadline and not self.stop:
            if proc.poll() is not None:
                raise RuntimeError(f'{method} service exited {proc.returncode}; see service log')
            identity = self.ping(method, port)
            if identity:
                native = identity.get('identity', identity)
                fp = fingerprint(native)
                if method in self.fingerprints and fp != self.fingerprints[method]:
                    raise RuntimeError(f'{method} weight/source fingerprint changed since adapter stage')
                self.fingerprints[method] = fp
                save(Q / 'services' / method / 'identity.json', identity)
                self.event('service_ready', method=method, digests=len(fp))
                return port
            self.publish('loading_' + method)
            time.sleep(3)
        raise RuntimeError(f'{method} startup timed out or interrupted')

    def stop_service(self):
        if self.service is None:
            return
        proc = self.service['proc']
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM); proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait(timeout=10)
            except ProcessLookupError:
                pass
        self.service = None

    def finish(self, jid, code):
        row = self.jobs[jid]; out = Path(row['output'])
        error = None
        report = out / 'paired_episode.json'
        if code == 0 and report.exists():
            d = json.loads(report.read_text())
            if (d.get('valid') and d.get('job_id') == jid and d.get('stop_reason') in ('cleared', 'three_consecutive_failures')
                and 1 <= len(d['attempts']) <= 15):
                row['status'] = 'complete'
            else:
                error = f'invalid episode receipt: {d.get("error")}'
        else:
            failed = out / 'FAILED.json'
            detail = json.loads(failed.read_text()) if failed.exists() else {}
            error = f'worker exit {code}: {detail.get("error_type", "no receipt")}: {detail.get("error", "")}'
        if error:
            row['error'] = error
            row['status'] = 'pending' if row['tries'] < 2 else 'invalid'
        row.update(pid=None, finished=time.time())
        if row['status'] in ('complete', 'invalid'):
            pack_episode(row)
        self.event('job_finish', job=jid, status=row['status'], error=error)

    def run_group(self, method, phase):
        waiting = [r for r in self.jobs.values() if r['method'] == method and r['phase'] == phase and r['status'] == 'pending']
        if not waiting:
            return
        try:
            port = self.start_service(method)
            while self.active or (waiting and not self.stop):
                for jid, running in list(self.active.items()):
                    proc = running['proc']
                    if proc.poll() is None and time.time() - self.jobs[jid]['started'] > 2700:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL); proc.wait(timeout=10)
                    if proc.poll() is not None:
                        self.finish(jid, proc.returncode)
                        del self.active[jid]
                waiting = [r for r in self.jobs.values() if r['method'] == method and r['phase'] == phase and r['status'] == 'pending']
                cap = 2 if phase == 0 else 4
                heartbeat = Q / 'evidence/offload_heartbeat.json'
                storage_ok = (heartbeat.exists() and time.time() - heartbeat.stat().st_mtime < 120
                              and shutil.disk_usage(Q).free > 1.2 * 2**30)
                if storage_ok:
                    try:
                        hb = json.loads(heartbeat.read_text())
                        normalize = lambda x: str(x).replace('\\', '/').replace('//', '/').lower()
                        storage_ok &= (hb.get('plan_sha256') == sha(Q / 'evidence/plan.json')
                                       and hb.get('status') == 'ready'
                                       and normalize(hb.get('local_root')) == normalize(self.plan['storage']['local_root']))
                    except (OSError, ValueError):
                        storage_ok = False
                if waiting and not self.stop and storage_ok and len(self.active) < cap and not (Q / 'PAUSE').exists():
                    row = waiting[0]
                    # Large GraspNet meshes require extra RAM per worker.
                    reserve = 16000 if row['dataset'] == 'graspnet' else 7000
                    if not self.active or available_ram_mib() > reserve:
                        row['tries'] += 1
                        out = Q / 'results' / row['id'] / f'try_{row["tries"]:02d}'
                        out.parent.mkdir(parents=True, exist_ok=True)
                        cmd = [ISAAC, '-B', '-u', str(Q / 'code/run_scene.py'), '--job', row['id'],
                               '--output', str(out), '--port', str(port)]
                        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                   PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
                        logpath = Q / 'logs' / (row['id'].replace('/', '_') + f'_try{row["tries"]}.log')
                        with logpath.open('xb') as log:
                            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                    env=env, cwd=R, start_new_session=True)
                        row.update(status='running', pid=proc.pid, started=time.time(), output=str(out), error=None)
                        self.active[row['id']] = dict(proc=proc)
                        self.event('job_start', job=row['id'], pid=proc.pid)
                self.publish('adapter_stage' if phase == 0 else 'full_evaluation')
                if self.service['proc'].poll() is not None:
                    raise RuntimeError(f'{method} service died during requests')
                time.sleep(3)
        except Exception as exc:
            self.event('group_error', method=method, error=f'{type(exc).__name__}: {exc}')
            for row in self.jobs.values():
                if row['method'] == method and row['phase'] == phase and row['status'] == 'pending':
                    row.update(status='invalid', error=str(exc))
            # Let only owned workers finish; no unrelated process is touched.
            for jid, running in list(self.active.items()):
                proc = running['proc']
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                self.finish(jid, proc.returncode)
                if self.jobs[jid]['status'] == 'pending':
                    self.jobs[jid]['status'] = 'invalid'
                del self.active[jid]
        finally:
            self.stop_service()

    def gate(self):
        checks = []; shared = {}
        for row in self.jobs.values():
            if row['phase'] != 0:
                continue
            ok = row['status'] == 'complete'
            if ok:
                out = Path(row['output']); d = json.loads((out / 'paired_episode.json').read_text())
                runtime = json.loads((out / 'runtime_install.json').read_text())
                ok &= runtime['executor_sha256'] == sha(Q / 'code/executor400.py')
                ok &= (runtime['physics_hz'], runtime['control_hz']) == (400, 20)
                ok &= runtime['source_lock_sha256'] == self.plan['source_lock_sha256']
                ok &= runtime['plan_sha256'] == sha(Q / 'evidence/plan.json')
                ok &= abs(runtime['camera_angle_from_normal_deg'] - 30.) < 1e-8
                digest = d['shared_observation']['tensor_sha256']
                if row['scene'] in shared:
                    ok &= shared[row['scene']] == digest
                shared[row['scene']] = digest
            checks.append(dict(job=row['id'], passed=bool(ok), status=row['status'], error=row.get('error')))
        accepted = len(checks) == 18 and all(x['passed'] for x in checks)
        save(Q / 'evidence/adapter_acceptance.json', dict(passed=accepted, checks=checks,
             acceptance='valid execution and identical protocol/input identity; success rate is not an acceptance criterion'))
        return accepted

    def main(self):
        self.publish('starting')
        for m in self.plan['methods']:
            if self.stop:
                break
            self.run_group(m, 0)
        if not self.stop and self.gate():
            self.event('adapter_stage_passed', episodes=18)
            for m in self.plan['methods']:
                if self.stop:
                    break
                self.run_group(m, 1)
        else:
            self.event('full_evaluation_held', reason='adapter stage incomplete or invalid')
        self.publish('interrupted' if self.stop else ('complete' if all(r['status'] == 'complete' for r in self.jobs.values())
                                                     else 'attention_required'))


if __name__ == '__main__':
    Queue().main()

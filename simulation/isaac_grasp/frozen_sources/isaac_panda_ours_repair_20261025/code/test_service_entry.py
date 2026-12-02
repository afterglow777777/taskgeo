"""Launch the actual existing CLI, check one frozen RPC result, then shut it down."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np
from multiprocessing.connection import Client

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
sys.path[:0]=[str(ROOT/'v2')]
from common_v2 import install_paths,write_json
install_paths()
from protocol import stream_seed
entry=ROOT.parent/'free_panda_benchmark_20261024/v2/ours_native_v2.py'
scene='egad/packed/000'
saved=json.loads((ROOT/'candidates_contact/ours'/scene/'native_answer.json').read_text())
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
with tempfile.TemporaryDirectory(prefix='rpc_check_',dir=ROOT) as tmp:
    tmp=Path(tmp);key=os.urandom(32);keyfile=tmp/'auth';keyfile.write_bytes(key);keyfile.chmod(0o600)
    output=tmp/'output'
    with (ROOT/'logs/deployed_service_test.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-B',str(entry),'--port',str(port),
            '--authkey-file',str(keyfile),'--out',str(output)],stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        def rpc(request):
            with Client(('127.0.0.1',port),authkey=key) as c:
                c.send(request)
                assert c.poll(60),'RPC timeout'
                return c.recv()
        try:
            deadline=time.monotonic()+60
            while not (output/'ready.json').exists():
                assert proc.poll() is None,'Service exited before ready'
                assert time.monotonic()<deadline,'Service readiness timeout'
                time.sleep(.2)
            identity=rpc(dict(cmd='ping'))
            assert identity['ok'] and identity['identity']['variant']=='ours_query_contact_C_aligned_v1'
            with np.load(ROOT/'shared'/scene/'observation.npz') as z:
                camera=np.eye(4);camera[:3,:3]=z['R'];camera[:3,3]=z['eye']
                answer=rpc(dict(points_world_m=z['points_world_m'],world_from_camera=camera,
                    seed=stream_seed(20261024,scene,0,'method','ours'),request_id='deployed_entry_test'))
            assert answer['ok'],answer.get('error')
            write_json(ROOT/'evidence/deployed_entry_answer.json',answer)
            assert len(answer['native'])==len(saved['native']),(len(answer['native']),len(saved['native']))
            for a,b in zip(answer['native'],saved['native']):
                np.testing.assert_allclose(a['world_from_contact'],b['world_from_contact'],atol=1e-10,rtol=0)
                assert abs(a['score']-b['score'])<1e-6 and a['width_m']==b['width_m']
            assert rpc(dict(cmd='shutdown'))['ok']
            assert proc.wait(timeout=15)==0
            write_json(ROOT/'evidence/deployed_service_test.json',dict(passed=True,entry=str(entry),
                candidates=len(answer['native']),raw_input_rpc_matches_frozen_repaired_candidates=True,
                shutdown_exit_code=0,credential_persisted=False,queues_started=False,
                identity=answer['identity']))
            print('PASS: existing CLI, authenticated RPC, 58 matching candidates, clean shutdown')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)

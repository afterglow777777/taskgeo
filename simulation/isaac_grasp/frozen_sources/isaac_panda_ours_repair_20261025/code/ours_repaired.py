"""Usable raw-point RPC/API entry for the repaired Panda adapter; never starts a queue."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'v2'),str(ROOT/'code')]
from common_v2 import install_paths
install_paths();sys.path.insert(0,str(ROOT/'code'))
from contact_frame_adapter import ContactAlignedOurs

class RepairedOurs(ContactAlignedOurs):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.identity=dict(self.identity,input_preprocessing='PyBullet SI ours_depthpc_v2; same depth, model crop, fixed plane parameters')

    def plan(self,request):
        req=dict(request)
        if 'prepared_model_points_m' not in req:
            temporary=ROOT/'runtime_io';temporary.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='plane_',dir=temporary) as directory:
                directory=Path(directory);src=directory/'input.npz';dst=directory/'filtered.npz'
                np.savez_compressed(src,points_world_m=np.asarray(req['points_world_m'],np.float64))
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                subprocess.run([f'{_ARTIFACT_ROOT}/evaluation_takeover_20261023/envs/neu001/bin/python','-B',
                    str(ROOT/'code/prepare_one_input.py'),'--input',str(src),'--output',str(dst)],
                    check=True,timeout=60,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                with np.load(dst,allow_pickle=False) as z:req['prepared_model_points_m']=z['points_model'].copy()
                req['input_receipt']=json.loads(dst.with_suffix('.json').read_text())
        answer=super().plan(req)
        answer['input_receipt']=req['input_receipt']
        return answer

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--authkey-file',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    import ours_native_v2 as native
    native.NativeOurs=RepairedOurs
    native.serve(a.port,a.authkey_file,a.out)

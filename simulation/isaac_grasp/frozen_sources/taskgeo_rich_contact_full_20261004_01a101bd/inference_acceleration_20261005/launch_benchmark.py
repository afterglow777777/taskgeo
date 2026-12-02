# -*- coding: utf-8 -*-
"""Start one bounded, isolated benchmark; never resume or replace a service."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
NAME='matched_eight'
record=HERE/(NAME+'.process.json')
if record.exists():
    raise RuntimeError('Run identity already exists; refusing duplicate launch')
command=[sys.executable,'-B',str(HERE/'benchmark_acceleration.py'),
    '--configs','original_b16','original_b32','original_b64','gpu_contact_b64',
    'gpu_denoise_b64','gpu_all_wide_b64','--cases','8','--repetitions','2','--output',NAME]
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (HERE/(NAME+'.log')).open('wb') as out, (HERE/(NAME+'.stderr')).open('wb') as err:
    proc=subprocess.Popen(command,cwd=str(HERE),env=env,stdout=out,stderr=err,start_new_session=True)
record.write_text(json.dumps(dict(pid=proc.pid,started=time.time(),argv=command),indent=2),encoding='utf-8')
print(record.read_text(),flush=True)

# -*- coding: utf-8 -*-
"""Execute the accepted isolated planner on one saved observation; no physics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('observation_npz',type=Path)
    ap.add_argument('--memory-fraction',type=float,default=.4)
    args=ap.parse_args()
    import numpy as np
    import torch
    from accelerated_planner import AcceleratedPlanner
    import main_runtime
    main_runtime.verify()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    config=json.loads((HERE/'RECOMMENDED_CONFIG.json').read_text())
    lock=json.loads((ROOT/'runtime_source_lock.json').read_text())
    checkpoint=ROOT/lock['checkpoint_paths']['R']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=config['checkpoint_sha256']:
        raise RuntimeError('Checkpoint identity mismatch')
    planner=AcceleratedPlanner(str(checkpoint),model_batch=config['model_batch'],**config['switches'])
    with np.load(args.observation_npz) as data:
        cloud,camera=data['cloud_world'],data['camera_extrinsic']
    torch.cuda.synchronize()
    started=time.perf_counter()
    with torch.inference_mode():
        grasps,scores,primary_s,diag=planner.plan_from_points(cloud,camera_extrinsic=camera)
    torch.cuda.synchronize()
    result=dict(complete_planner_s=time.perf_counter()-started,primary_s=primary_s,
                number_of_outputs=len(grasps),scores=scores,diagnostics=diag,physical_execution=False)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=lambda a:a.tolist()))

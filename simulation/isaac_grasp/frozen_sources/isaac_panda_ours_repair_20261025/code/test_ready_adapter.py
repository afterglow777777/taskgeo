"""Raw-input entry and repeated GPU-context calls must match the frozen repaired candidates."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'code'))
from ours_repaired import RepairedOurs
from protocol import stream_seed
from common_v2 import write_json
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
scene='egad/packed/000'
with np.load(ROOT/'shared'/scene/'observation.npz') as z:
    points=z['points_world_m'].copy();camera=np.eye(4);camera[:3,:3]=z['R'];camera[:3,3]=z['eye']
req=dict(points_world_m=points,world_from_camera=camera,seed=stream_seed(20261024,scene,0,'method','ours'))
model=RepairedOurs();first=model.plan(req)
req['input_receipt']=first['input_receipt']
with np.load(ROOT/'inputs'/scene/'points.npz') as z:req['prepared_model_points_m']=z['points_model'].copy()
second=model.plan(req)
saved=json.loads((ROOT/'candidates_contact/ours'/scene/'native_answer.json').read_text())
checks=[]
for label,answer in [('raw_entry',first),('repeated_cached_input',second)]:
    assert len(answer['native'])==len(saved['native'])
    for actual,expected in zip(answer['native'],saved['native']):
        np.testing.assert_allclose(actual['world_from_contact'],expected['world_from_contact'],atol=1e-10,rtol=0)
        assert abs(actual['score']-expected['score'])<1e-6
        assert actual['width_m']==expected['width_m']
    checks.append(dict(name=label,passed=True,candidates=len(answer['native'])))
import panda_contact as ct
import panda_collision_check as pc
assert ct.TCP_BODY_Z_M==pc.TCP_BODY_Z_M==.022
write_json(ROOT/'evidence/ready_adapter_test.json',dict(passed=True,checks=checks,scope_restored=True,
    raw_input_preprocessor_equivalent=True,identity=model.identity,physical_success_not_tested=True))
print(json.dumps(checks))

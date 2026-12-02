"""Independent stage comparison: verify provenance, poses, contact windows and outcomes."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
from collections import Counter
import csv
import gzip
import hashlib
import json
import numpy as np

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
OLD=ROOT.parent/'isaac_panda_paired24_20261025'
STAGES=[('execution_fix',OLD,'results','plans','candidates'),
        ('plane_input',ROOT,'results','plans','candidates'),
        ('contact_frame',ROOT,'results_contact','plans_contact','candidates_contact')]
scenes=json.loads((ROOT/'evidence/scene_manifest.json').read_text())
rows=[];initial={};windows=0;metrics=0;code_hashes={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for stage,root,result_dir,plan_dir,candidate_dir in STAGES:
    for e in scenes:
        scene=e['scene'];folder=root/result_dir/'after/ours'/scene
        result=json.loads((folder/'result.json').read_text());plan=json.loads((root/plan_dir/'after/ours'/scene/'plan.json').read_text())
        cpath=root/candidate_dir/'ours'/scene/'candidates.json'
        assert result['candidate_sha256']==plan['candidate_sha256']==sha(cpath)
        assert result['snapshot_sha256']==e['snapshot_sha256'] and result['observation_sha256']==e['observation_sha256']
        assert result['valid'] and result['max_physical_attempts']==1 and not result['model_called'] and not result['training']
        row=dict(stage=stage,scene=scene,success=result['success'],lift_success=result['lift_success'],
                 physical_attempts=result['physical_attempts'],failure_reason=result.get('failure_reason'),
                 failure_subtype=result.get('failure_subtype'),selected_native_rank=result.get('selected_native_rank'),
                 candidate_sha256=sha(cpath),result_sha256=sha(folder/'result.json'))
        if result['physical_attempts']:
            poses=json.loads((folder/'initial_state.json').read_text())['poses']
            if scene not in initial:initial[scene]=poses
            error=max(float(np.max(np.abs(np.asarray(v)-np.asarray(initial[scene][k])))) for k,v in poses.items())
            assert error<=1e-5,(stage,scene,error)
            row['initial_state_max_error']=error
            p=json.loads((folder/'attempt_00/result.json').read_text())
            assert np.allclose(p['requested_contact_tcp'],plan['selected']['candidate']['T'],atol=1e-12)
            for source in ['code/executor_paired.py','code/contact_stop_motion.py','runtime/free_hand_world.py','v2/world_v2.py']:
                digest=result['source_sha256'][source]
                if stage!='execution_fix':assert digest==sha(ROOT/source),(stage,scene,source)
                code_hashes.setdefault(stage,{}).setdefault(source,set()).add(digest)
            trace=[json.loads(x) for x in gzip.open(folder/'attempt_00/physics_trace.jsonl.gz','rt')]
            first=p.get('first_contact')
            if first:assert not any(t['phase']=='pre_to_contact' and t['step']>first['step'] for t in trace)
            if 'after_lift_poses' in p:
                for phase,key in [('close','bilateral_close_steps'),('lift','bilateral_lift_steps'),('carry','carry_bilateral_steps')]:
                    reported=p.get(key) or {}
                    if not reported:continue
                    end=max(i for i,t in enumerate(trace) if t['phase']==phase)
                    window=trace[max(0,end-99):end+1]
                    actual={obj:sum({'left','right'}.issubset({c['body'] for c in t['contacts'] if c['object']==obj}) for t in window)
                            for obj in reported}
                    assert actual==reported,(stage,scene,phase)
                    windows+=1
                tcp=np.asarray(p['after_lift_tcp']);held=[]
                for obj,pose in p['after_lift_poses'].items():
                    pose=np.asarray(pose);rise=pose[2,3]-np.asarray(p['initial_poses'][obj])[2,3]
                    assert abs(rise-p['object_rise_m'][obj])<1e-9
                    if rise>.05 and p['bilateral_lift_steps'][obj]>=80 and np.linalg.norm(pose[:3,3]-tcp[:3,3])<.1:held.append(obj)
                cleared=[]
                for obj in held:
                    pose=np.asarray(p['after_release_poses'][obj]);inside=.3<pose[0,3]<.7 and abs(pose[1,3])<.25
                    if p['carry_bilateral_steps'][obj]>=80 and not inside:cleared.append(obj)
                assert held==p['held_objects'] and bool(held)==p['lift_success']
                assert cleared==p['cleared_objects'] and bool(cleared)==p['success']
                metrics+=1
            else:assert not p['success'] and not p['lift_success']
            if stage!='execution_fix':
                if not p['closure_started']:assert p['actual_close_tcp'] is None and p.get('abort_tcp') is not None
                if p.get('first_observed_contact') is not None:
                    assert p['first_observed_contact']['step']<=p.get('first_contact',p['first_observed_contact'])['step'] if p.get('first_contact') else True
            if stage=='contact_frame':
                native=json.loads((root/candidate_dir/'ours'/scene/'native_answer.json').read_text())
                n=native['native'][result['selected_native_rank']-1]
                query=np.asarray(n['world_from_query_contact_vgn'])[:3,3]
                assert np.linalg.norm(np.asarray(p['requested_contact_tcp'])[:3,3]-query)<1e-12
                row['query_to_requested_contact_error_m']=float(np.linalg.norm(np.asarray(p['requested_contact_tcp'])[:3,3]-query))
            row.update(first_contact=first,first_observed_contact=p.get('first_observed_contact'),
                failure_detail=p.get('failure_detail'),failed_phase=p.get('failed_phase'),
                closure_started=bool((folder/'attempt_00/contact_readback.json').exists()),
                max_net_force_by_phase_n=p.get('max_net_force_by_phase_n'),
                bilateral_close_steps=p.get('bilateral_close_steps'),bilateral_lift_steps=p.get('bilateral_lift_steps'),
                object_rise_m=p.get('object_rise_m'),target_was_held=p.get('target_was_held'),
                commanded_target=(p.get('execution_target') or {}).get('target'))
        rows.append(row)

summary=[]
for stage,_,_,_,_ in STAGES:
    rr=[r for r in rows if r['stage']==stage]
    summary.append(dict(stage=stage,scenes=len(rr),attempted=sum(r['physical_attempts'] for r in rr),
        lift_success=sum(r['lift_success'] for r in rr),success=sum(r['success'] for r in rr),
        failures=dict(Counter(r['failure_reason'] for r in rr if not r['success'])),
        subtypes=dict(Counter(r['failure_subtype'] for r in rr if r.get('failure_subtype')))))
pairs=[]
for e in scenes:
    s=e['scene'];rs={r['stage']:r for r in rows if r['scene']==s}
    a,b=rs['execution_fix'],rs['contact_frame']
    pairs.append(dict(scene=s,execution_fix_success=a['success'],plane_input_success=rs['plane_input']['success'],
        contact_frame_success=b['success'],before_failure=a['failure_reason'],after_failure=b['failure_reason'],
        before_rank=a['selected_native_rank'],after_rank=b['selected_native_rank']))
assert len(rows)==72 and len(pairs)==24
verification=dict(candidate_scene_observation_hashes_match=True,one_attempt=True,
    initial_state_max_error=max(r.get('initial_state_max_error',0) for r in rows),
    bilateral_windows_recomputed=windows,physical_outcomes_recomputed=metrics,
    all_contact_stops_do_not_resume=True,all_corrected_requested_contacts_equal_query_centres=True,
    source_hashes={stage:{k:sorted(v) for k,v in d.items()} for stage,d in code_hashes.items()})
out=dict(complete=True,summary=summary,pairs=pairs,rows=rows,verification=verification,
    improved=sum(not p['execution_fix_success'] and p['contact_frame_success'] for p in pairs),
    regressed=sum(p['execution_fix_success'] and not p['contact_frame_success'] for p in pairs))
(ROOT/'evidence/ours_repair_summary.json').write_text(json.dumps(out,indent=2)+'\n')
with (ROOT/'evidence/ours_repair_by_scene.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
print(json.dumps({k:out[k] for k in ['complete','summary','improved','regressed','verification']},indent=2))

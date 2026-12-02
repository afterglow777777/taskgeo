"""Read frozen traces without rerunning physics or selecting a new grasp."""
from pathlib import Path
import gzip
import hashlib
import json
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parent
BUNDLE_SHA='6916b09aba68315b23a40b8a28756381df9ae1bfe3964b86e4b020761af63d58'
path=ROOT/'ours_repair_evidence.zip'
assert hashlib.sha256(path.read_bytes()).hexdigest()==BUNDLE_SHA
rows=[]
with zipfile.ZipFile(path) as z:
    manifest=json.loads(z.read('evidence/bundle_manifest.json'))
    for name,digest in manifest.items():
        assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
    summary=json.loads(z.read('evidence/ours_repair_summary.json'))
    for row in summary['rows']:
        if row['stage']!='contact_frame' or row['success']:continue
        scene=row['scene'];prefix='results_contact/after/ours/'+scene+'/attempt_00/'
        p=json.loads(z.read(prefix+'result.json'))
        trace=[json.loads(s) for s in gzip.decompress(z.read(prefix+'physics_trace.jsonl.gz')).splitlines()]
        target=p['target'];before=np.asarray(p['initial_poses'][target])
        result=dict(scene=scene,target=target,failure=p['failure_reason'],subtype=p.get('failure_subtype'),
                    accepted_approach_stop=p.get('first_contact') is not None,
                    first_contact_phase=p['first_observed_contact']['phase'],phases={})
        if p['closure_started']:
            a=np.asarray(p['actual_close_tcp']);b=np.asarray(p['requested_contact_tcp'])
            result['close_to_requested_translation_error_m']=float(np.linalg.norm(a[:3,3]-b[:3,3]))
        for phase in ['pre_to_contact','close','lift']:
            tt=[t for t in trace if t['phase']==phase]
            if not tt:continue
            bilateral=[t['step'] for t in tt if {'left','right'}.issubset({c['body'] for c in t['contacts'] if c['object']==target})]
            displacements=[np.linalg.norm(np.asarray(t['objects'][target])[:3,3]-before[:3,3]) for t in tt]
            rises=[np.asarray(t['objects'][target])[2,3]-before[2,3] for t in tt]
            result['phases'][phase]=dict(first_step=tt[0]['step'],last_step=tt[-1]['step'],steps=len(tt),
                any_bilateral_steps=len(bilateral),first_bilateral_step=min(bilateral) if bilateral else None,
                last_bilateral_step=max(bilateral) if bilateral else None,
                gap_start_m=tt[0]['gap_m'],gap_end_m=tt[-1]['gap_m'],
                max_target_displacement_m=float(max(displacements)),final_target_displacement_m=float(displacements[-1]),
                max_target_rise_m=float(max(rises)),final_target_rise_m=float(rises[-1]),
                max_net_contact_force_n=max(t['net_contact_force_n'] for t in tt))
        if not p['closure_started']:
            result['abort_detail']=p['failure_detail']
            result['abort_force_n']=p['first_observed_contact']['net_force_n']
        # This tests actual articulated-body readback, not the command alone.
        axis_errors=[];rotation_errors=[]
        for t in trace:
            hand=np.asarray(t['hand_links']['/World/FreePanda/panda_hand'])
            for side in ['left','right']:
                finger=np.asarray(t['hand_links']['/World/FreePanda/panda_'+side+'finger'])
                rel=hand[:3,:3].T@(finger[:3,3]-hand[:3,3])
                axis_errors.append(float(np.linalg.norm(rel[[0,2]]-[0,.0584])))
                rotation_errors.append(float(np.linalg.norm(hand[:3,:3].T@finger[:3,:3]-np.eye(3))))
        result['max_finger_off_prismatic_axis_m']=max(axis_errors)
        result['max_finger_rotation_matrix_error']=max(rotation_errors)
        rows.append(result)
out=dict(bundle_sha256=BUNDLE_SHA,manifest_verified_files=len(manifest),rows=rows,
         limits=['No measured joint drive forces or saturation in existing traces',
                 'Contact model differences cannot identify the cause of slip without matched controls',
                 'No new simulation, no threshold or candidate tuning'])
(ROOT/'evidence/residual_trace_audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,indent=2))

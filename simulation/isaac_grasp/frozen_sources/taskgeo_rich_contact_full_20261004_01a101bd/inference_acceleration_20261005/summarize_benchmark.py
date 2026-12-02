# -*- coding: utf-8 -*-
"""Recompute engineering timings and consistency checks from saved records."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
source=HERE/'matched_eight.json'
report=json.loads(source.read_text(encoding='utf-8'))
if report.get('status')!='complete' or len(report['records'])!=96:
    raise RuntimeError('All six configurations x eight clouds x two repeats are required')
if not all(r['agreement']['passed'] for r in report['records']):
    raise RuntimeError('Cannot deliver a configuration that failed the equivalence gate')
result=dict(status='verified',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            records=len(report['records']),fixed_clouds=8,repetitions=2,
            all_discrete_agreement=True,configurations={})
table=[]
for name in report['configuration']:
    rows=[r for r in report['records'] if r['configuration']==name]
    times=np.array([r['elapsed_s'] for r in rows])
    med,p90=np.percentile(times,[50,90])
    modules={k:dict(median_s=float(np.median([r['module_s'].get(k,0.) for r in rows])),
                    mean_s=float(np.mean([r['module_s'].get(k,0.) for r in rows])))
             for k in rows[0]['module_s']}
    backend={}
    for group in ('postprocess','pregrasp'):
        keys=set().union(*(r.get('backend_counts',{}).get(group,{}).keys() for r in rows))
        backend[group]={k:sum(r.get('backend_counts',{}).get(group,{}).get(k,0) for r in rows) for k in sorted(keys)}
    sampler=[r.get('backend_counts',{}).get('sampler',{}) for r in rows]
    sampler=[s for s in sampler if s]
    if sampler:
        keys=['normal_rows_final_gpu','normal_rows_final_cpu','selected_poses_gpu_geometry',
              'selected_poses_cpu_geometry','gpu_geometry_seeds_visited','cpu_geometry_seeds_visited']
        backend['sampler']={k:sum(s.get(k,0) for s in sampler) for k in keys}
        backend['sampler']['all_gpu_execution_path']=all(s.get('execution_path')=='gpu_geometry' for s in sampler)
    denoise_keys=set().union(*(r.get('denoise_gpu_stats',{}).keys() for r in rows))
    backend['denoise']={k:sum(r.get('denoise_gpu_stats',{}).get(k,0) for r in rows) for k in sorted(denoise_keys)}
    v=dict(calls=len(rows),median_s=float(med),p90_s=float(p90),mean_s=float(times.mean()),
        peak_allocated_gib=max(r['peak_allocated_gib'] for r in rows),
        peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
        candidate_score_max_abs=max(r['agreement']['candidate_score_max_abs'] for r in rows),
        selected_pose_max_abs=max(r['agreement']['selected_pose_max_abs'] for r in rows),
        modules=modules,backend_counts=backend)
    result['configurations'][name]=v
    table.append(f"| {name} | {med:.3f} | {p90:.3f} | {v['peak_allocated_gib']:.2f} |")
base={(r['case'],r['repeat']):r for r in report['records'] if r['configuration']=='original_b16'}
fast={(r['case'],r['repeat']):r for r in report['records'] if r['configuration']=='gpu_all_wide_b64'}
ratios=[base[k]['elapsed_s']/fast[k]['elapsed_s'] for k in base]
result['speedup']=dict(ratio_of_medians=result['configurations']['original_b16']['median_s']/result['configurations']['gpu_all_wide_b64']['median_s'],
                     median_paired_ratio=float(np.median(ratios)),
                     time_reduction_percent=100*(1-result['configurations']['gpu_all_wide_b64']['median_s']/result['configurations']['original_b16']['median_s']))
result['coverage_limits']='8 saved initial observations chosen for prior diagnostic outcome quadrants; performance/correctness sample, not physical success or universal equality proof'
result['timing_scope']=report['timings_include']
result['load_caveat']=report['load_caveat']
(HERE/'PERFORMANCE_SUMMARY.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
(HERE/'PERFORMANCE_TABLE.md').write_text('| Configuration | Median planning time (s) | P90 (s) | Peak allocated GPU memory (GiB) |\n|---|---:|---:|---:|\n'+'\n'.join(table)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))

"""Fair comparison uses the intersection of valid scenes across all nine methods."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import json
import time

Q = Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025/benchmark20')
plan = json.loads((Q / 'evidence/plan.json').read_text())
state = json.loads((Q / 'state.json').read_text())
rows = {}
for job in plan['jobs']:
    status = state['jobs'][job['id']]
    if status['status'] == 'complete':
        path = Path(status['output']) / 'paired_episode.json'
        d = json.loads(path.read_text())
        assert d['valid'] and d['job_id'] == job['id']
        rows[(job['method'], job['scene'])] = d
scenes = sorted({j['scene'] for j in plan['jobs']})
common = [s for s in scenes if all((m, s) in rows for m in plan['methods'])]
methods = {}
for method in plan['methods']:
    subset = [rows[(method, s)] for s in common]
    physical = sum(d['physical_attempts'] for d in subset)
    cells = {}
    for dataset in plan['datasets']:
        for layout in plan['layouts']:
            data = [d for d in subset if d['scene_id'].startswith(dataset + '/' + layout + '/')]
            n = len(data)
            cells[dataset + '/' + layout] = dict(n_scenes=n,
                FGSR=sum(d['first_grasp_success'] for d in data) / n if n else None,
                DR=sum(d['objects_cleared'] for d in data) / (5 * n) if n else None)
    drs = [c['DR'] for c in cells.values()]
    hmean = (0. if any(x == 0 for x in drs) else len(drs) / sum(1 / x for x in drs)) if all(x is not None for x in drs) else None
    methods[method] = dict(paired_valid_scenes=len(subset), completed_valid_scenes=sum(m == method for m, _ in rows),
        FGSR=sum(d['first_grasp_success'] for d in subset) / len(subset) if subset else None,
        GSR=sum(d['physical_successes'] for d in subset) / physical if physical else None,
        DR=sum(d['objects_cleared'] for d in subset) / (5 * len(subset)) if subset else None,
        DR_8cell_harmonic=hmean, complete_scene_rate=sum(d['complete_scene_success'] for d in subset) / len(subset) if subset else None,
        physical_attempts=physical, decision_attempts=sum(d['decision_attempts'] for d in subset), cells=cells)
summary = dict(updated=time.time(), phase=state['phase'], job_counts=state['counts'],
               comparison_policy='all nine methods on identical jointly valid scenes; unpaired progress is not a ranking',
               planned_scenes=160, paired_valid_scenes=len(common), paired_scenes=common, methods=methods)
temp = Q / 'evidence/summary.tmp'; temp.write_text(json.dumps(summary, indent=2) + '\n')
temp.replace(Q / 'evidence/summary.json')
print(json.dumps(dict(phase=state['phase'], counts=state['counts'], paired_valid_scenes=len(common))))

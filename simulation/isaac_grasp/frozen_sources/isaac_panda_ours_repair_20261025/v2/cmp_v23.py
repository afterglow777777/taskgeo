"""Ours 24-scene comparison (scenes 000-002 x 4 datasets x 2 layouts): v2.1 live vs v2.2 vs v2.3.
GSR = successful attempts / physical attempts; DR = objects cleared / (5 x scenes)."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import collections, glob, json, sys
F = f'{_ARTIFACT_ROOT}/free_panda_benchmark_20261024'
RUNS = {'v2.1 (live run, ours)': F + '/realchain_results_v2/episodes/ours',
        'v2.2 (centroid test)': F + '/v2_test_centroid/episodes/ours',
        'v2.3 (finger mid-length frame)': F + '/v2_test_v23/episodes/ours'}
out = {}
for name, root in RUNS.items():
    agg = collections.defaultdict(lambda: [0, 0, 0, 0]); cats = collections.Counter()
    for ep in glob.glob(root + '/*/*/00[012]/paired_episode.json'):
        d = json.load(open(ep)); ds = ep.split('/')[-4]
        a = agg[ds]; a[0] += d.get('physical_attempts', 0); a[1] += d.get('physical_successes', 0)
        a[2] += d.get('objects_cleared', 0); a[3] += 1
        for k, v in (d.get('failure_categories') or {}).items():
            cats[k] += v
        for att in glob.glob(ep.rsplit('/', 1)[0] + '/attempt_*/result.json'):
            r = json.load(open(att))
            if r.get('failure_subtype'):
                cats['lift_failed/' + r['failure_subtype']] += 1
    tot = [sum(v[i] for v in agg.values()) for i in range(4)]
    out[name] = dict(per_dataset={k: dict(GSR=f"{v[1]}/{v[0]}={v[1]/max(v[0],1):.3f}", DR=f"{v[2]}/{5*v[3]}={v[2]/max(5*v[3],1):.3f}", scenes=v[3])
                                  for k, v in sorted(agg.items())},
                     ALL=dict(GSR=f"{tot[1]}/{tot[0]}={tot[1]/max(tot[0],1):.3f}", DR=f"{tot[2]}/{5*tot[3]}={tot[2]/max(5*tot[3],1):.3f}", scenes=tot[3]),
                     failure_categories=dict(cats))
print(json.dumps(out, indent=1))
json.dump(out, open(F + '/v2/p23/COMPARISON_24SCENES.json', 'w'), indent=1)

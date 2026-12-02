"""Deterministic object-paired bootstrap and full frozen scene denominators."""
import numpy as np

BOOTSTRAP_REPLICATES=10000
BOOTSTRAP_SEED=20261005


def paired_bootstrap(rows,main=False):
    objects=sorted({int(row["object_id"]) for row in rows})
    if not objects:return dict(delta=None,ci95=None,objects=0,replicates=BOOTSTRAP_REPLICATES,seed=BOOTSTRAP_SEED)
    values=np.zeros((len(objects),3),float)
    for i,object_id in enumerate(objects):
        selected=[r for r in rows if int(r["object_id"])==object_id and (not main or r["truth_feasible"])]
        values[i]=[sum(r["taskgeo_success"] for r in selected),sum(r["direct_success"] for r in selected),len(selected)]
    total=values.sum(0)
    if total[2]==0:return dict(delta=None,ci95=None,objects=len(objects),denominator=0,replicates=BOOTSTRAP_REPLICATES,seed=BOOTSTRAP_SEED)
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    sample=rng.integers(0,len(objects),size=(BOOTSTRAP_REPLICATES,len(objects)))
    draws=values[sample].sum(1)
    known=draws[:,2]>0
    delta=(draws[known,0]-draws[known,1])/draws[known,2]
    return dict(delta=float((total[0]-total[1])/total[2]),ci95=np.quantile(delta,[.025,.975]).tolist(),
                objects=len(objects),denominator=int(total[2]),replicates=BOOTSTRAP_REPLICATES,
                undefined_zero_main_denominator_replicates=int((~known).sum()),seed=BOOTSTRAP_SEED,
                resampling_unit="object",paired=True)


def summarize_scene_rows(rows):
    ids=[row["scene_id"] for row in rows]
    if len(ids)!=len(set(ids)):raise ValueError("scene denominator cannot contain duplicates")
    main=[row for row in rows if row["truth_feasible"]]
    def metric(selected,name):
        count=sum(row[name+"_success"] for row in selected)
        return dict(successes=count,denominator=len(selected),rate=None if not selected else count/len(selected))
    return dict(all_scene={name:metric(rows,name) for name in ("taskgeo","direct")},
                main_truth_feasible={name:metric(main,name) for name in ("taskgeo","direct")},
                truth_feasible=len(main),truth_unknown=sum(row["truth_unknown"] for row in rows),
                paired_bootstrap_all=paired_bootstrap(rows),paired_bootstrap_main=paired_bootstrap(rows,True),
                fixed_scene_denominator=len(rows),budget_upperbound_is_not_global_feasibility=True)

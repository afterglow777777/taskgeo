"""All fixed slots retained; raw evidence verified once before effect reporting."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from runtime.authorization import read,sha,write_new
from evaluation.evidence import verified_physical
from evaluation.statistics import summarize_scene_rows

METHODS=("truth","taskgeo","direct")


def outcome(slot):
    status=slot["status"]
    base=dict(success=False,status=status,physical_attempts=0,host_exit_code=slot.get("host_exit_code"),
              failure_mode=None,continuous={},candidate_available=status in ("prepared","submitted","complete","execution_ready"))
    if status in ("no_candidate","initialization_unknown","no_observation","no_output"):
        return base
    out=Path(slot["out"])
    if not (out/"result.json").exists():
        base.update(status="infrastructure_unknown" if (out/"failure.json").exists() else "no_output")
        return base
    result=read(out/"result.json")
    if not slot.get("job_path") or result.get("input_job_sha256")!=sha(slot["job_path"]):
        base.update(status="unverified_physical_unknown",verification_error="result/job hash mismatch");return base
    if result.get("status")=="initialization_failure":
        base.update(status="initialization_unknown",failure_mode=result["kind"]);return base
    try:
        result=verified_physical(out,slot["job_path"])
    except (OSError,ValueError,KeyError,RuntimeError,TypeError,IndexError) as exc:
        base.update(status="unverified_physical_unknown",verification_error=repr(exc));return base
    continuous={k:v for k,v in result.items() if k.endswith(("_m","_N","_fraction","_deg")) and isinstance(v,(int,float))}
    base.update(status="verified_physical",success=bool(result["success"]),physical_attempts=1,
                failure_mode=result["failure_mode"],continuous=continuous,result_sha256=sha(out/"result.json"))
    return base


def build_report(declaration,slots,task):
    scenes=[row for row in declaration["scenes"] if row["task"]==task]
    expected={(row["scene_id"],method,rank) for row in scenes for method in METHODS for rank in range(3)}
    by_key={}
    all_declared={row["scene_id"] for row in declaration["scenes"]}
    for slot in slots:
        key=(slot["scene_id"],slot["method"],int(slot["attempt_rank"]))
        if key[0] not in all_declared or key[1] not in METHODS or key[2] not in (0,1,2):
            raise RuntimeError("attempt outside declared scene/method/budget")
        if key not in expected:continue
        if key in by_key:raise RuntimeError("duplicate declared attempt slot")
        by_key[key]=slot
    counts={method:Counter() for method in METHODS};failures={method:Counter() for method in METHODS}
    actual={method:[] for method in METHODS};rows=[];continuous={method:{} for method in METHODS}
    for scene in scenes:
        sid=scene["scene_id"];row=dict(scene_id=sid,object_id=int(scene["object_id"]))
        results={}
        for method in METHODS:
            attempts=[outcome(by_key.get((sid,method,rank),dict(status="no_output"))) for rank in range(3)]
            results[method]=attempts;row[method+"_success"]=any(a["success"] for a in attempts)
            row[method+"_has_candidate"]=any(a["candidate_available"] for a in attempts)
            for attempt in attempts:
                counts[method][attempt["status"]]+=1
                if attempt["status"]=="verified_physical":actual[method].append(attempt)
                if attempt["failure_mode"]:failures[method][attempt["failure_mode"]]+=1
                for key,value in attempt["continuous"].items():continuous[method].setdefault(key,[]).append(value)
            row[method+"_attempts"]=attempts
        row["truth_feasible"]=row["truth_success"]
        row["truth_unknown"]=not row["truth_success"] and any(a["status"] in ("no_output","initialization_unknown","infrastructure_unknown","unverified_physical_unknown","no_observation") for a in results["truth"])
        rows.append(row)
    metrics=summarize_scene_rows(rows)
    unknown=sum(counts[m][name] for m in METHODS for name in ("no_output","infrastructure_unknown",
        "unverified_physical_unknown","initialization_unknown","no_observation"))
    import numpy as np
    return dict(schema="paradigm_equal_top3_effect_report_v1",task=task,status="INCOMPLETE" if unknown else "COMPLETE",
        metrics=metrics,scene_rows=rows,attempt_status_counts={m:dict(c) for m,c in counts.items()},
        failures_by_method={m:dict(c) for m,c in failures.items()},
        candidate_coverage={m:dict(count=sum(r[m+"_has_candidate"] for r in rows),denominator=len(rows)) for m in METHODS},
        single_execution_success={m:dict(successes=sum(a["success"] for a in actual[m]),denominator=len(actual[m]),
                                        unknown_or_unexecuted_slots=3*len(rows)-len(actual[m])) for m in METHODS},
        continuous={m:{k:dict(mean=float(np.mean(v)),median=float(np.median(v)),available=len(v),
                         missing_verified_physical=len(actual[m])-len(v)) for k,v in values.items()} for m,values in continuous.items()},
        attempt_budget=dict(truth=3,taskgeo=3,direct=3),all_fixed_slots_preserved=True,
        host_exit_failures={m:sum(a["host_exit_code"] is not None and a["host_exit_code"]!=0
            for row in rows for a in row[m+"_attempts"]) for m in METHODS},
        scientific_result_does_not_require_TaskGeo_advantage=True,
        push_ideal_truth_COM_tracking=task=="push",truth_is_budget_empirical_not_global_physical_upperbound=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--declaration",type=Path,required=True)
    parser.add_argument("--slots",type=Path,required=True);parser.add_argument("--task",choices=("push","press"),required=True)
    parser.add_argument("--output",type=Path,required=True);args=parser.parse_args()
    result=build_report(read(args.declaration),read(args.slots)["slots"],args.task)
    result["declaration_sha256"]=sha(args.declaration);result["slot_index_sha256"]=sha(args.slots)
    write_new(args.output,result)
    metrics=result["metrics"]
    lines=[f"# {args.task} benchmark", f"Status: {result['status']}. Up to three attempts per method and scene. All declared scenes stay in the denominator.", ""]
    for label,key in (("Full-mesh feasible scenes","main_truth_feasible"),("All scenes","all_scene")):
        values=metrics[key]
        lines.append(f"{label}: TaskGeo {values['taskgeo']['successes']}/{values['taskgeo']['denominator']}, direct {values['direct']['successes']}/{values['direct']['denominator']}.")
    for label,key in (("Full-mesh feasible scenes","paired_bootstrap_main"),("All scenes","paired_bootstrap_all")):
        values=metrics[key];delta=values.get('delta');ci=values.get('ci95')
        lines.append(f"{label} paired difference: "+("unknown." if delta is None else f"{100*delta:.2f} pp (95% CI [{100*ci[0]:.2f}, {100*ci[1]:.2f}])."))
    lines.extend(["", "Object-paired bootstrap with 10,000 replicates and seed 20261005. Full-mesh feasibility is relative to the candidate budget.",
        "See the JSON report for initialization, infrastructure, unknown and no-candidate outcomes, process exits, and completed physics results.",
        "Push uses ideal simulator COM tracking and allows rotation. The original traces and clock were replayed." if args.task=='push' else "Press uses the archived v2 spring force control. The v22.1 equilibrium LP contributes diagnostics."])
    path=args.output.with_suffix('.md')
    with path.open('x',encoding='utf-8') as target:target.write('\n\n'.join(lines)+'\n')
    short=result["metrics"]
    print(__import__("json").dumps(dict(status=result["status"],task=args.task,metrics=short),ensure_ascii=False),flush=True)


if __name__=="__main__":main()

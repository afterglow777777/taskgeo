"""One root-authorized native acquisition or one consumed world action."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

# Run as a script, this directory is sys.path[0], and runtime/queue.py would
# shadow the standard-library "queue" that Isaac Sim imports. Drop it; the
# package is still reachable as runtime.* through ROOT below.
_HERE=os.path.dirname(os.path.abspath(__file__))
sys.path[:]=[p for p in sys.path if os.path.abspath(p or os.getcwd())!=_HERE]
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from runtime.authorization import read,sha,write_new,require_native_authorization


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--job",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();job=read(args.job)
    require_native_authorization(job)
    args.out.mkdir(parents=True,exist_ok=False)
    sys.argv = [sys.argv[0]]
    app=context=None
    try:
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,width=640,height=480,renderer="RaytracedLighting",
                               multi_gpu=False,create_new_stage=False,fast_shutdown=True))
        from runtime.native import load_native
        reference,adapter=load_native(job["task"])
        context=reference.build(args,job)
        if job["phase"]=="acquisition":
            if job["task"]=="press":state=adapter.reference_state(context)
            else:state=dict(object_pose=context["initial_pose"].tolist())
            write_new(args.out/"REFERENCE_POSE.json",state)
            observation_status,reason="available",None
            try:adapter.acquire(context,args.out/"observation",job)
            except adapter.NoObservation as exc:observation_status,reason="no_observation",str(exc)
            cloud=args.out/"observation/observed_cloud.npz"
            write_new(args.out/"result.json",dict(status="acquisition_complete",scene_id=job["scene_id"],task=job["task"],
                success=None,physical_attempts=0,input_job_sha256=sha(args.job),observation_status=observation_status,
                observation_reason=reason,observation_cloud=str(cloud) if cloud.exists() else None,
                observation_sha256=sha(cloud) if cloud.exists() else None,reference_pose=str(args.out/"REFERENCE_POSE.json"),
                reference_pose_sha256=sha(args.out/"REFERENCE_POSE.json"),shared_cloud_for_both_methods=True,
                truth_pose_role="validator_and_upperbound_only_never_action_correction"))
        else:
            previous=read(job["reference_pose_json"])
            if sha(job["reference_pose_json"])!=job["reference_pose_sha256"]:raise RuntimeError("acquisition reference changed")
            if job["task"]=="press":
                receipt=adapter.paired_scene_gate(context,previous)
            else:
                receipt=adapter.rebuilt_scene_receipt(context["v"],previous["object_pose"],previous["object_pose"],
                                                      context["initial_pose"],job.get("observation_sha256"))
            write_new(args.out/"pair_scene_alignment.json",receipt)
            if receipt["status"]!="passed":raise reference.InitializationFailure("paired_reference_scene_gate",receipt)
            context["state_before_planning"]=adapter.snapshot(context)
            write_new(args.out/"OPERATION_STARTED.json",dict(status="ONE_OPERATION_ATTEMPT_RESERVED",input_job_sha256=sha(args.job),
                      scene_id=job["scene_id"],method=job["method"],attempt_rank=job["attempt_rank"]))
            if job["task"]=="push":
                from runtime.push_execution import execute
                execute(args,job,context,reference,adapter)
            else:
                from runtime.press_execution import execute
                execute(args,job,context,reference)
            result=read(args.out/"result.json")
            result.update(scene_id=job["scene_id"],attempt_rank=job["attempt_rank"],observation_sha256=job.get("observation_sha256"),
                plan_sha256=job["plan_sha256"],candidate_index=job["candidate_index"],checkpoint_sha256=job.get("checkpoint_sha256"),
                pair_scene_alignment=receipt)
            (args.out/"result.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
        context["clock"].finish()
        from runtime.recording import finalize_frames
        finalize_frames(args.out,args.job)
    except BaseException as exc:
        if "reference" in locals() and isinstance(exc,reference.InitializationFailure):
            write_new(args.out/"result.json",dict(status="initialization_failure",kind=exc.kind,detail=exc.detail,
                success=False,physical_attempts=0,scene_id=job["scene_id"],task=job["task"],method=job.get("method"),
                attempt_rank=job.get("attempt_rank"),input_job_sha256=sha(args.job),counts_in_denominator=True))
        else:
            write_new(args.out/"failure.json",dict(status="infrastructure_failure",error=repr(exc),traceback=traceback.format_exc(),
                input_job_sha256=sha(args.job),operation_consumed=(args.out/"OPERATION_STARTED.json").exists()))
            raise
    finally:
        if app is not None:app.close()


if __name__=="__main__":main()

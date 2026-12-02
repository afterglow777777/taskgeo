"""Read actual clock/trace and reproduce the declared physical criterion."""
import json
import math
from pathlib import Path
import sys
import numpy as np
from parsers.frozen import OLD_STAGE,load_path,physical_contacts
from runtime.authorization import read,sha
from runtime.protocol import assess_push,PUSH_PROTOCOL,push_stop_reason


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def same(value,expected):
    if isinstance(expected,dict):return isinstance(value,dict) and set(value)==set(expected) and all(same(value[k],v) for k,v in expected.items())
    if isinstance(expected,list):return isinstance(value,list) and len(value)==len(expected) and all(same(a,b) for a,b in zip(value,expected))
    if isinstance(expected,bool):return isinstance(value,bool) and value==expected
    if expected is None or isinstance(expected,str):return value==expected
    if isinstance(expected,(float,int)):return isinstance(value,(float,int)) and math.isclose(value,expected,rel_tol=0,abs_tol=1e-10)
    return value==expected


def verify_clock(out):
    receipt=read(Path(out)/"clock_receipt.json");ticks=records(Path(out)/"clock_trace.jsonl")
    if receipt["schema"]!="one_step_control_clock_v3" or receipt["status"]!="passed" or receipt["physics_dt_s"]!=1/240 or receipt["step_count"]!=len(ticks) or not ticks or not receipt["render_events"]:
        raise RuntimeError("complete frozen actual clock required")
    begun=False
    for index,tick in enumerate(ticks):
        if tick["phase"]!="settle":begun=True
        elif begun:raise RuntimeError("settle cannot resume inside an operation")
        if tick["clock_tick_index"]!=index or tick["post_step_index"]-tick["pre_step_index"]!=1 or abs(tick["post_step_sim_s"]-tick["pre_step_sim_s"]-1/240)>1e-8:
            raise RuntimeError("actual step differs from240Hz clock")
        if index and (tick["pre_step_index"]!=ticks[index-1]["post_step_index"] or abs(tick["pre_step_sim_s"]-ticks[index-1]["post_step_sim_s"])>1e-8):
            raise RuntimeError("nonconsecutive actual physics ticks")
    last=-1
    for render in receipt["render_events"]:
        index=render["after_clock_tick_index"];before,after=render["before"],render["after"]
        if not last<=index<len(ticks) or index<0:raise RuntimeError("render order/tick mismatch")
        last=index
        if before["step_index"]!=after["step_index"] or before["step_index"]!=ticks[index]["post_step_index"] or before["sim_s"]!=after["sim_s"] or abs(before["sim_s"]-ticks[index]["post_step_sim_s"])>1e-8:
            raise RuntimeError("render advanced physics")
        for key in set(before)-{"step_index","sim_s"}:
            if key not in after or not np.allclose(before[key],after[key],rtol=0,atol=1e-8):
                raise RuntimeError("render altered physical state: "+key)
    return ticks,receipt


def _press_sequence(rows,result,job,identity):
    folder=OLD_STAGE/"press_evaluation_control_sdk001"
    if str(folder) not in sys.path:sys.path.insert(0,str(folder))
    helper=load_path("_paradigm_frozen_press_trace_validator",folder/"trace_validate.py")
    fstar=2*identity["mass_properties"]["mass_kg"]*9.81
    helper.verify_sequence(rows,result["early_stop"],job,fstar)
    return physical_contacts().assess_press(rows,identity["initial_pose"],identity["initial_support_pose"],
        job["declared_direction_world"],identity["mass_properties"]["com_m"],fstar,result["early_stop"])


def _push_sequence(rows,result,job,identity):
    d=np.asarray(job["declared_direction_world"],float);action=job["world_action"]
    start=np.asarray(action["nominal_tcp_world"])-.05*d
    if not rows or rows[0]["phase"]!="dock":raise RuntimeError("push must begin with one docking tick")
    if not np.allclose(rows[0]["commanded_tcp"],start,rtol=0,atol=1e-8):raise RuntimeError("push dock differs from nominal start")
    steps={"dock":[],"approach":[],"push":[],"release":[],"hold":[]}
    phases=list(steps);last=0
    for row in rows:
        phase=row["phase"]
        if phase not in steps or phases.index(phase)<last:raise RuntimeError("push phase reordered")
        last=phases.index(phase);steps[phase].append(row)
        hand=np.asarray(row["commanded_hand_pose"])
        tcp=hand[:3,3]+hand[:3,:3]@np.array([0.,0.,.062])
        if not np.allclose(tcp,row["commanded_tcp"],rtol=0,atol=1e-8):raise RuntimeError("push commanded hand/TCP differ")
        expected=[k for k in ("palm","left_finger","right_finger") if row["nontool_by_link_N"][k]>.05]
        if row["support_N"]>.05:expected.append("support")
        if expected!=row["violations"]:raise RuntimeError("whole-hand contact rule changed")
    if len(steps["dock"])!=1:raise RuntimeError("one initial docking reset only")
    for i,row in enumerate(steps["approach"],1):
        if not np.allclose(row["commanded_tcp"],start+d*.02/240*i,rtol=0,atol=1e-8):raise RuntimeError("contact-trigger approach command changed")
    api=physical_contacts();mass=identity["mass_properties"]["mass_kg"]
    trigger=api.push_trigger_N(job,mass)
    if steps["push"]:
        if not steps["approach"] or steps["approach"][-1]["tool_N"]<=trigger:
            raise RuntimeError("push began before the frozen contact threshold")
        origin=np.asarray(steps["approach"][-1]["commanded_tcp"])
        initial_com=api.com(identity["initial_pose"],identity["mass_properties"]["com_m"])
        for i,row in enumerate(steps["push"],1):
            stroke=i*.015/240
            if stroke>.06+1e-12 or not np.allclose(row["commanded_tcp"],origin+d*stroke,rtol=0,atol=1e-8) or not math.isclose(row["push_hand_stroke_m"],stroke,abs_tol=1e-10):
                raise RuntimeError("push60mm bounded controller changed")
            reason=push_stop_reason(initial_com,api.com(row["object_pose"],identity["mass_properties"]["com_m"]),d,stroke)
            if reason and i!=len(steps["push"]):raise RuntimeError("push continued past its COM target/stroke limit")
    if result["early_stop"] is None and (len(steps["release"])!=60 or len(steps["hold"])!=120):
        raise RuntimeError("complete push release/hold budget changed")
    return assess_push(rows,identity["initial_pose"],d,identity["mass_properties"]["com_m"],result["early_stop"],trigger)


def verified_physical(out,job_path):
    out=Path(out);job=read(job_path);result=read(out/"result.json")
    if result["input_job_sha256"]!=sha(job_path) or result["status"]!="valid" or result["physical_attempts"]!=1 or not (out/"OPERATION_STARTED.json").exists():
        raise RuntimeError("exactly one consumed actual execution required")
    ticks,receipt=verify_clock(out);rows=records(out/"physical_trace.jsonl")
    operation=[tick for tick in ticks if tick["phase"]!="settle"]
    if len(rows)!=len(operation) or len(rows)!=result["trace_ticks"] or not rows:raise RuntimeError("operation/clock/trace count mismatch")
    for row,tick in zip(rows,operation):
        if any(row[k]!=v for k,v in tick.items()) or row["force_read_step_index"]!=row["post_step_index"] or abs(row["force_read_sim_s"]-row["post_step_sim_s"])>1e-8:
            raise RuntimeError("force read and actual control step differ")
    identity=read(out/"runtime_identity.json")
    recomputed=_push_sequence(rows,result,job,identity) if job["task"]=="push" else _press_sequence(rows,result,job,identity)
    if any(k not in result or not same(result[k],v) for k,v in recomputed.items()):raise RuntimeError("declared criterion does not reproduce from raw trace")
    return result


def verified_acquisition(out,job_path):
    """Measured camera and clock admission; no old truth-plan field required."""
    out=Path(out);job=read(job_path);result=read(out/"result.json")
    if result.get("status")!="acquisition_complete" or result.get("physical_attempts")!=0 or result.get("input_job_sha256")!=sha(job_path):
        raise RuntimeError("actual acquisition job/result identity mismatch")
    ticks,receipt=verify_clock(out)
    if any(tick["phase"]!="settle" for tick in ticks):raise RuntimeError("acquisition advanced an operation")
    if sha(result["reference_pose"])!=result["reference_pose_sha256"]:raise RuntimeError("acquisition reference drift")
    observation=out/"observation";alignment=read(observation/"geometry_alignment.json")
    for key in ("object","support"):
        if alignment[key]["status"]!="passed" or alignment[key]["maximum_source_vertex_displacement_m"]>.001:
            raise RuntimeError("camera/render geometry differs from physical scene")
    if result["observation_status"]=="available":
        if sha(result["observation_cloud"])!=result["observation_sha256"]:raise RuntimeError("measured cloud drift")
        sync=read(observation/"sync.json")
        if sync["status"]!="passed" or sync["actual_before"]!=sync["actual_after"] or sync["synthetic_noise_added"] is not False:
            raise RuntimeError("camera acquisition changed physical state or noise policy")
        if sync["planner_payload_fields"]!=["points_world","view_dir_world"] or not any(c["complete"] and c["fresh"] and c["aligned"] for c in sync["camera_calls"]):
            raise RuntimeError("fresh raw camera payload missing or contaminated")
        with np.load(result["observation_cloud"],allow_pickle=False) as z:
            from parsers.global_geometry import validate_observation
            validate_observation({key:z[key] for key in z.files})
    elif result["observation_status"]=="no_observation":
        missing=read(observation/"observation_status.json")
        if missing["status"]!="no_observation" or missing["state"]!="unknown" or result["observation_cloud"] is not None or sha(observation/"raw_camera.npz")!=missing["raw_camera_sha256"]:
            raise RuntimeError("missing cloud was not retained as measured unknown")
    else:raise RuntimeError("unexpected observation status")
    return result

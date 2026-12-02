"""D5 COM-closed-loop executor, retaining frozen force/clock/contact APIs."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from parsers.frozen import physical_contacts, contract
from .authorization import read, sha, require_native_authorization
from .protocol import validate_push_job, PUSH_PROTOCOL, push_stop_reason, assess_push
from .recording import ExecutionFrames

DT = 1/240
TCP_BODY_Z_M = .062
RENDER_EVERY = 8


def execute(args, job, context, reference, adapter):
    require_native_authorization(job)
    validate_push_job(job)
    if adapter.snapshot(context) != context["state_before_planning"]:
        raise RuntimeError("planning changed physical state")
    contacts_api = physical_contacts()
    collision = contract("tools").load_collision_source()
    lock = read(job["robot_geometry_lock"])
    if lock.get("status") != "verified" or lock["hand_urdf_sha256"] != sha(job["hand_urdf"]) or lock["finger_collision_mesh_sha256"] != sha(collision.MESH_DIR/"finger.obj"):
        raise RuntimeError("real hand collision geometry lock differs")
    vertices, faces = collision._read_obj(collision.MESH_DIR/"finger.obj")
    tool_link = contacts_api.finger_tool_triangles(job["hand_urdf"], vertices, faces)
    T, pre, tcp_stop, rotation, direction = adapter.world_action_poses(job["world_action"], job["declared_direction_world"])
    world, robot, obj = context["world"], context["robot"], context["obj"]
    com_local = context["props"]["com_m"]
    initial_com = contacts_api.com(context["initial_pose"], com_local)
    trigger = contacts_api.push_trigger_N(job, context["props"]["mass_kg"])
    reference.write(args.out/"execution_plan.json", dict(stop_palm_pose=T.tolist(), stop_tcp=tcp_stop.tolist(),
        tcp_rotation=rotation.tolist(), direction=direction.tolist(), pre_palm_pose=pre.tolist(),
        protocol_used=PUSH_PROTOCOL, trigger_N=trigger, ideal_tracking_source="simulated_object_pose_and_true_local_COM",
        tracking_is_shared_by_three_methods=True, planning_does_not_use_hidden_pose=True,
        tool_triangles_per_finger={key:len(value) for key,value in tool_link.items()}))
    rows, previous, state = [], pre.copy(), dict(seen_tool=False)
    writer = ExecutionFrames(args,job,context)
    trace = (args.out/"physical_trace.jsonl").open("x")
    events = (args.out/"contact_events.jsonl").open("x")

    def tick(P, phase, stroke=None):
        nonlocal previous
        velocity = np.r_[(P[:3,3]-previous[:3,3])/DT, np.zeros(3)]
        context["command"](P, job["jaw_span"], velocity)
        timing = context["clock"].step(phase)
        previous = P.copy()
        hp, hq = context["hand"].get_world_poses()
        H = reference.pose(hp[0], hq[0])
        linkp, linkq = context["sensors"].get_world_poses()
        link_poses = [reference.pose(p,q) for p,q in zip(linkp,linkq)]
        forces, points, normals, distances, counts, starts = [np.asarray(x) for x in context["sensors"].get_contact_force_data(dt=DT)]
        if counts.shape != (3,2) or starts.shape != (3,2) or not np.isfinite(forces).all() or np.any(starts<0) or np.any(starts+counts>len(forces)) or np.any(counts>=1024):
            raise RuntimeError("detailed whole-hand contact data unavailable or overflowed")
        summary, contacts = contacts_api.classify_tick(forces,points,normals,counts,starts,link_poses,tool_link,direction)
        p,q = obj.get_world_pose()
        object_pose = reference.pose(p,q)
        support_force = np.asarray(context["support"].get_contact_force_matrix(dt=DT))
        record = dict(phase=phase, sim_s=float(world.current_time), object_pose=object_pose.tolist(),
            object_linear_velocity=np.asarray(obj.get_linear_velocity()).tolist(),
            object_angular_velocity=np.asarray(obj.get_angular_velocity()).tolist(),
            actual_hand_pose=H.tolist(), actual_tcp=(H[:3,3]+H[:3,:3]@np.array([0.,0.,TCP_BODY_Z_M])).tolist(),
            commanded_hand_pose=P.tolist(), commanded_tcp=(P[:3,3]+P[:3,:3]@np.array([0.,0.,TCP_BODY_Z_M])).tolist(),
            finger_q=np.asarray(robot.get_joint_positions()).tolist(), object_support=bool(np.linalg.norm(support_force)>.001),
            object_support_force_N=float(np.linalg.norm(support_force)), ideal_COM_forward_m=float((contacts_api.com(object_pose,com_local)-initial_com)@direction),
            push_hand_stroke_m=stroke, **summary)
        record.update(timing, **context["clock"].force_read(timing))
        rows.append(record)
        trace.write(json.dumps(record, allow_nan=False)+"\n")
        first_tool = summary["tool_N"] > 0 and not state["seen_tool"]
        state["seen_tool"] |= summary["tool_N"] > 0
        if contacts and (summary["violations"] or first_tool or len(rows)%24==0):
            events.write(json.dumps(dict(tick=len(rows)-1,phase=phase,sim_s=record["sim_s"],violations=summary["violations"],
                first_tool_contact=first_tool,link_poses=[x.tolist() for x in link_poses],
                contacts=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in ct.items()} for ct in contacts]),allow_nan=False)+"\n")
        if len(rows)%RENDER_EVERY==0:
            context["clock"].render(phase)
            rgba = context["camera"].get_current_frame().get("rgba")
            if rgba is None:
                raise RuntimeError("actual video RGB unavailable")
            writer.append_data(np.asarray(rgba)[...,:3].astype(np.uint8))
        return record

    early, termination, hand_stroke = None, None, 0.
    try:
        qdock = Rotation.from_matrix(pre[:3,:3]).as_quat()
        robot.set_world_pose(position=pre[:3,3],orientation=np.r_[qdock[3],qdock[:3]])
        robot.set_world_velocity(np.zeros(6))
        r = tick(pre,"dock")
        if r["tool_N"]>0 or r["nontool_N"]>0 or r["support_N"]>0:
            early = "dock_contact"
        P, triggered = pre.copy(), False
        if early is None:
            step = job["approach_speed_m_s"]*DT
            for n in range(1,int(round(job["trigger_travel_m"]/step))+1):
                P=pre.copy();P[:3,3]+=direction*step*n
                r=tick(P,"approach")
                if r["violations"]:
                    early="violation";break
                if r["tool_N"]>trigger:
                    triggered=True;break
            if early is None and not triggered:
                early="no_tool_contact"
        if early is None:
            start=P.copy()
            # Bounded: at most .06/.015=4 seconds after the same contact trigger.
            step=job["push_speed_m_s"]*DT
            for n in range(1,int(round(PUSH_PROTOCOL["maximum_push_stroke_m"]/step))+1):
                hand_stroke=min(n*step,PUSH_PROTOCOL["maximum_push_stroke_m"])
                P=start.copy();P[:3,3]+=direction*hand_stroke
                r=tick(P,"push",hand_stroke)
                if r["violations"]:
                    early="violation";break
                termination=push_stop_reason(initial_com,contacts_api.com(r["object_pose"],com_local),direction,hand_stroke)
                if termination:
                    if termination=="stroke_limit":early="stroke_limit"
                    break
        if early is None:
            start=P.copy()
            for u in np.linspace(0.,1.,61)[1:]:
                P=start.copy();P[:3,3]-=direction*job["backoff_m"]*u
                if tick(P,"release",hand_stroke)["violations"]:
                    early="violation";break
        if early is None:
            for _ in range(int(job["hold_s"]/DT)):
                if tick(P,"hold",hand_stroke)["violations"]:
                    early="violation";break
        result=assess_push(rows,context["initial_pose"],direction,com_local,early,trigger)
        result.update(status="valid",physical_attempts=1,task="push",trace_ticks=len(rows),method=job["method"],
            parser_state=job["parser_state"],parser_reason=job["parser_reason"],stratum=job["stratum"],
            input_job_sha256=sha(args.job),settle_alignment=context["settle_alignment"],
            protocol_used=PUSH_PROTOCOL,trigger_N=trigger,closed_loop_termination=termination,
            final_push_hand_stroke_m=hand_stroke)
        reference.write(args.out/"result.json",result)
    finally:
        trace.close();events.close();writer.close()

"""Contract v2 contact classification and success assessment (numpy only, CPU-testable).

Contact rule (CONTRACT_V2.md section 2, identical to contract_v2/sweep.py):
a hand-object contact on a finger link is a TOOL contact iff its point lies within
1.5 mm of the union of both fingers' front-face triangles (TCP +z, cosine > .55).
There is no normal-direction test and no left/right distinction. Palm contacts and
all hand-support contacts are non-tool. A violation is a non-tool force above the
0.05 N noise threshold in any tick.
"""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

BODY_TO_GRASP = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
TOOL_BORDER_M = .0015           # = contract_v2.sweep.TOOL_BORDER_M
TOOL_AXIS, TOOL_CUT = np.array([0., 0., 1.]), .55   # = contract_v2.tools.FAMILIES["front"]
NOISE_N = .05                   # non-tool force above this is a violation
TRIGGER_N = .2                  # tool force that ends the contact-triggered approach
LINKS = ("palm", "left_finger", "right_finger")


GRAVITY = 9.81


def press_feedback_gain(protocol):
    """Press force-loop gain in m/s per N.

    v2.1 ("constant_time_constant"): gain = g_ref * k_ref / k, so the loop time constant
    1 / (gain * k) = 1 / (g_ref * k_ref) = 0.5 s for every object (g_ref = .008 m/s/N and
    k_ref = 250 N/m of the original press demo). v2 jobs carry a fixed feedback_gain_m_s_N.
    """
    if protocol.get("feedback_gain_rule") == "constant_time_constant":
        return (protocol["feedback_gain_reference_m_s_N"] * protocol["feedback_reference_stiffness_N_m"]
                / protocol["spring_stiffness_N_m"])
    return protocol["feedback_gain_m_s_N"]


def push_trigger_N(job, mass_kg):
    """Tool force that ends the contact-triggered push approach.

    v2.1 ("half_sliding_friction"): 0.5 * mu_s * m * g, below the force at which the object starts
    to slide on the table, so contact is always detected before the object moves. v2: fixed 0.2 N,
    which is above mu_s m g for objects lighter than 51 g (they slide and never trigger).
    """
    if job.get("trigger_rule") == "half_sliding_friction":
        return job["trigger_fraction"] * job["support_mu"] * mass_kg * GRAVITY
    return TRIGGER_N


def point_triangle_distance(points, tri):
    """Exact distance from each point (P,3) to the nearest of the triangles (T,3,3)."""
    p = np.asarray(points, float)[:, None, :]
    tri = np.asarray(tri, float)
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(length, 1e-15)
    h = np.sum((p - a) * n, -1)
    rel = p - h[..., None] * n - a
    d00, d01, d11 = np.sum(ab * ab, -1), np.sum(ab * ac, -1), np.sum(ac * ac, -1)
    det = d00 * d11 - d01 ** 2
    r0, r1 = np.sum(rel * ab, -1), np.sum(rel * ac, -1)
    ok = det > 1e-24
    safe = np.where(ok, det, 1.)
    u, v = (d11 * r0 - d01 * r1) / safe, (d00 * r1 - d01 * r0) / safe
    dist = np.where(ok & (u >= 0) & (v >= 0) & (u + v <= 1), np.abs(h), np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        e = y - x
        t = np.clip(np.sum((p - x) * e, -1) / np.maximum(np.sum(e * e, -1), 1e-30), 0, 1)
        dist = np.minimum(dist, np.linalg.norm(p - x - t[..., None] * e, axis=-1))
    return dist.min(1)


def finger_tool_triangles(hand_urdf, finger_vertices, finger_faces, axis=TOOL_AXIS, cut=TOOL_CUT):
    """Front-face triangles of each finger in its own link frame (same construction as runtime_d6)."""
    triangles = np.asarray(finger_vertices, float)[np.asarray(finger_faces)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    urdf = ET.parse(hand_urdf).getroot()
    out = {}
    for i, name in enumerate(("left_finger", "right_finger")):
        joint = urdf.find("joint[@name='panda_finger_joint%d']" % (i + 1))
        rpy = np.fromstring(joint.find("origin").get("rpy", "0 0 0"), sep=" ")
        local_axis = Rotation.from_euler("xyz", rpy).as_matrix().T @ BODY_TO_GRASP.T @ axis
        collision = urdf.find("link[@name='%s']" % ("panda_leftfinger" if i == 0 else "panda_rightfinger")).find("collision")
        co = collision.find("origin")
        crpy = np.zeros(3) if co is None else np.fromstring(co.get("rpy", "0 0 0"), sep=" ")
        ct = np.zeros(3) if co is None else np.fromstring(co.get("xyz", "0 0 0"), sep=" ")
        Rc = Rotation.from_euler("xyz", crpy).as_matrix()
        body_tri, body_normal = triangles @ Rc.T + ct, normals @ Rc.T
        out[name] = body_tri[body_normal @ local_axis > cut]
        if not len(out[name]):
            raise RuntimeError("Real finger mesh has no front tool face: " + name)
    return out


def classify_tick(forces, points, normals, counts, starts, link_poses, tool_link, direction):
    """Summarise one tick of RigidPrim.get_contact_force_data for [palm, left, right] x [object, support].

    link_poses: three 4x4 world poses of the links; tool_link: finger -> link-frame triangles.
    Returns (summary, contacts) where contacts lists every reported contact.
    """
    forces = np.asarray(forces, float).reshape(len(points), -1)[:, 0] if len(points) else np.zeros(0)
    union = np.concatenate([tool_link[name] @ np.asarray(link_poses[k])[:3, :3].T + np.asarray(link_poses[k])[:3, 3]
                            for k, name in ((1, "left_finger"), (2, "right_finger"))])
    contacts = []
    for link, name in enumerate(LINKS):
        for filt in range(2):
            n, start = int(counts[link, filt]), int(starts[link, filt])
            for i in range(start, start + n):
                contacts.append(dict(link=name, other="object" if filt == 0 else "support", index=i,
                                     point_world=np.asarray(points[i], float), normal_world=np.asarray(normals[i], float),
                                     normal_force_N=float(forces[i])))
    finger = [c for c in contacts if c["other"] == "object" and c["link"] != "palm"]
    if finger:
        dist = point_triangle_distance(np.array([c["point_world"] for c in finger]), union)
        for c, x in zip(finger, dist):
            c["tool_distance_m"] = float(x)
            c["tool"] = bool(x <= TOOL_BORDER_M)
    d = np.asarray(direction, float)
    s = dict(tool_N=0., tool_axial_N=0., nontool_N=0., nontool_max_single_N=0., support_N=0.,
             nontool_by_link_N={k: 0. for k in LINKS}, support_by_link_N={k: 0. for k in LINKS},
             net_axial_feedback_N=0., n_contacts=len(contacts), tool_point_world=None)
    whole, tool_point = np.zeros(3), np.zeros(3)
    for c in contacts:
        c.setdefault("tool", False)
        f = max(c["normal_force_N"], 0.)
        if c["other"] == "support":
            s["support_N"] += f
            s["support_by_link_N"][c["link"]] += f
            continue
        whole += f * c["normal_world"]
        if c["tool"]:
            s["tool_N"] += f
            s["tool_axial_N"] += f * abs(float(c["normal_world"] @ d))
            tool_point += f * c["point_world"]
        else:
            s["nontool_N"] += f
            s["nontool_by_link_N"][c["link"]] += f
            s["nontool_max_single_N"] = max(s["nontool_max_single_N"], f)
    s["net_axial_feedback_N"] = abs(float(whole @ d))
    if s["tool_N"] > 0:
        s["tool_point_world"] = (tool_point / s["tool_N"]).tolist()
    violations = [k for k in LINKS if s["nontool_by_link_N"][k] > NOISE_N]
    if s["support_N"] > NOISE_N:
        violations.append("support")
    s["violations"] = violations
    return s, contacts


def violation_kind(link):
    return {"palm": "palm", "support": "hand_support"}.get(link, "finger_nontool")


def _angles(R0, R):
    rel = R0.T @ R
    total = float(np.degrees(np.linalg.norm(Rotation.from_matrix(rel).as_rotvec())))
    tilt = float(np.degrees(np.arccos(np.clip(R0[:, 2] @ R[:, 2], -1., 1.))))
    return total, tilt


def com(T, com_local):
    T = np.asarray(T)
    return T[:3, 3] + T[:3, :3] @ np.asarray(com_local)


def tcp_slip(rows, direction, start_N=TRIGGER_N):
    """Max tangential motion of the TCP in the object frame after the first tool force > start_N."""
    start = next((i for i, r in enumerate(rows) if r["tool_N"] > start_N), None)
    if start is None:
        return None
    T0 = np.asarray(rows[start]["object_pose"])
    d_obj = T0[:3, :3].T @ np.asarray(direction, float)

    def local(r):
        T = np.asarray(r["object_pose"])
        return T[:3, :3].T @ (np.asarray(r["actual_tcp"]) - T[:3, 3])

    x0 = local(rows[start])
    out = 0.
    for r in rows[start:]:
        delta = local(r) - x0
        out = max(out, float(np.linalg.norm(delta - (delta @ d_obj) * d_obj)))
    return out


def first_violation(rows):
    for r in rows:
        if r["violations"]:
            worst = max(r["violations"], key=lambda k: r["support_N"] if k == "support" else r["nontool_by_link_N"][k])
            return dict(phase=r["phase"], sim_s=r["sim_s"], kind=violation_kind(worst), links=r["violations"],
                        nontool_by_link_N=r["nontool_by_link_N"], support_N=r["support_N"])
    return None


def assess_push(rows, initial_pose, direction, com_local, early_stop, trigger_N=TRIGGER_N):
    """Contract v2 push success (CONTRACT_V2.md section 4) plus diagnostics; early_stop names why a run ended."""
    R0, p0 = np.asarray(initial_pose)[:3, :3], com(initial_pose, com_local)
    d = np.asarray(direction, float)
    held = [r for r in rows if r["phase"] == "hold"]
    disp = np.array([com(r["object_pose"], com_local) - p0 for r in rows]) if rows else np.zeros((0, 3))
    angles = np.array([_angles(R0, np.asarray(r["object_pose"])[:3, :3]) for r in rows]) if rows else np.zeros((0, 2))
    side = np.linalg.norm(disp - (disp @ d)[:, None] * d, axis=1) if len(disp) else np.zeros(0)
    horizontal = np.linalg.norm((disp - (disp @ d)[:, None] * d)[:, :2], axis=1) if len(disp) else np.zeros(0)
    not_tipped = all(float(R0[:, 2] @ np.asarray(r["object_pose"])[:3, 2]) > 0 for r in rows)
    violation = first_violation(rows)
    out = dict(early_stop=early_stop, first_violation=violation, hold_ticks=len(held),
               maximum_rotation_deg=float(angles[:, 0].max()) if len(angles) else None,
               maximum_tilt_deg=float(angles[:, 1].max()) if len(angles) else None,
               maximum_lateral_m=float(side.max()) if len(side) else None,
               maximum_horizontal_lateral_m=float(horizontal.max()) if len(horizontal) else None,
               not_tipped=bool(not_tipped), tcp_slip_m=tcp_slip(rows, d, trigger_N),
               final_forward_m=float(disp[-1] @ d) if len(disp) else None)
    checks = {}
    if held:
        along = np.array([(com(r["object_pose"], com_local) - p0) @ d for r in held])
        out.update(minimum_forward_m=float(along.min()), maximum_forward_m=float(along.max()))
        checks = dict(no_violation=violation is None, not_tipped=bool(not_tipped),
                      supported=all(r["object_support"] for r in held),
                      forward_window=bool(np.all((along >= .025) & (along <= .035))),
                      lateral=bool(side.max() <= .005), rotation=bool(angles[:, 0].max() <= 10.))
    out["checks"] = checks
    out["success"] = bool(early_stop is None and len(held) and all(checks.values()))
    out["failure_mode"] = None if out["success"] else push_mode(out)
    return out


def push_mode(r):
    """Primary physical failure mechanism, fixed priority (first failure in time first)."""
    if r["early_stop"]:
        if r["early_stop"] in ("violation", "dock_contact") and r["first_violation"]:
            prefix = "violation" if r["early_stop"] == "violation" else "dock_contact"
            return prefix + ":" + r["first_violation"]["kind"]
        return r["early_stop"]
    c = r["checks"]
    if not c.get("no_violation", True) and r["first_violation"]:
        return "violation:" + r["first_violation"]["kind"]
    if r["maximum_tilt_deg"] is not None and (r["maximum_tilt_deg"] > 10. or not r["not_tipped"]):
        return "tipped"
    if not c.get("rotation", True):
        return "rotated"
    if not c.get("lateral", True):
        return "lateral"
    if not c.get("forward_window", True):
        return "under_pushed" if r["minimum_forward_m"] < .025 else "over_pushed"
    if not c.get("supported", True):
        return "lost_support"
    return "unknown"


def assess_press(rows, initial_pose, initial_support_pose, direction, com_local, fstar, early_stop):
    """Contract v2 press success (CONTRACT_V2.md section 4) plus diagnostics."""
    R0, p0 = np.asarray(initial_pose)[:3, :3], com(initial_pose, com_local)
    held = [r for r in rows if r["phase"] == "hold"]
    disp = np.array([com(r["object_pose"], com_local) - p0 for r in rows]) if rows else np.zeros((0, 3))
    angles = np.array([_angles(R0, np.asarray(r["object_pose"])[:3, :3]) for r in rows]) if rows else np.zeros((0, 2))
    lateral = np.linalg.norm(disp[:, :2], axis=1) if len(disp) else np.zeros(0)
    violation = first_violation(rows)
    slip = tcp_slip(rows, direction)
    out = dict(early_stop=early_stop, first_violation=violation, hold_ticks=len(held), force_target_N=float(fstar),
               maximum_rotation_deg=float(angles[:, 0].max()) if len(angles) else None,
               maximum_tilt_deg=float(angles[:, 1].max()) if len(angles) else None,
               maximum_lateral_m=float(lateral.max()) if len(lateral) else None, tcp_slip_m=slip)
    checks = {}
    if held:
        force = np.array([r["tool_axial_N"] for r in held])
        window = (force >= .8 * fstar) & (force <= 1.2 * fstar)
        drop = float(np.asarray(initial_support_pose)[2, 3]) - np.array([np.asarray(r["support_pose"])[2, 3] for r in held])
        descent = p0[2] - np.array([com(r["object_pose"], com_local)[2] for r in held])
        coupling = float(np.max(np.abs(drop - descent)))
        out.update(force_window_fraction=float(window.mean()), hold_force_mean_N=float(force.mean()),
                   hold_force_rmse_N=float(np.sqrt(np.mean((force - fstar) ** 2))),
                   minimum_support_descent_m=float(drop.min()), minimum_com_descent_m=float(descent.min()),
                   object_support_descent_difference_m=coupling)
        checks = dict(no_violation=violation is None, force_window=bool(window.mean() >= .9),
                      descent=bool(drop.min() >= .015), coupling=bool(coupling <= .001),
                      lateral=bool(lateral.max() <= .002), rotation=bool(angles[:, 0].max() <= 5.),
                      slip=bool(slip is not None and slip <= .002), supported=all(r["object_support"] for r in held))
    out["checks"] = checks
    out["success"] = bool(early_stop is None and len(held) and all(checks.values()))
    out["failure_mode"] = None if out["success"] else press_mode(out)
    return out


def press_mode(r):
    if r["early_stop"]:
        if r["early_stop"] in ("violation", "dock_contact") and r["first_violation"]:
            prefix = "violation" if r["early_stop"] == "violation" else "dock_contact"
            return prefix + ":" + r["first_violation"]["kind"]
        return r["early_stop"]
    c = r["checks"]
    if not c.get("no_violation", True) and r["first_violation"]:
        return "violation:" + r["first_violation"]["kind"]
    if not c.get("rotation", True):
        return "tipped"
    if not c.get("coupling", True):
        return "decoupled"
    if not c.get("slip", True):
        return "slipped"
    if not c.get("lateral", True):
        return "lateral"
    if not c.get("force_window", True):
        return "force_window"
    if not c.get("descent", True):
        return "insufficient_descent"
    if not c.get("supported", True):
        return "lost_support"
    return "unknown"

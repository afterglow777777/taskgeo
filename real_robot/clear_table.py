# -*- coding: utf-8 -*-
"""Repeat the single-object grasp pipeline until the table is clear. Move successful grasps to the collection zone and capture the next frame once the arm clears the camera view."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAL = Path(os.environ.get("TASKGEO_ROBOT_DEPLOYMENT_ROOT", HERE / "hardware_runtime")).expanduser() / "real_robot"


class Vision:
    def __init__(self, log_path, frame=None):
        self.frame = frame
        self.log = open(log_path, "w", encoding="utf-8")
        cmd = [sys.executable, str(HERE / "clear" / "clear_vision.py"), str(HERE / "camtest_config.json")] + (["--offline"] if frame else [])
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, cwd=str(HERE))
        self.cv = threading.Condition()
        self.ev, self.ready_info, self.dead, self.next_id = {}, None, None, 0
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.p.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            with self.cv:
                if m.get("event") == "ready":
                    self.ready_info = m
                else:
                    self.ev.setdefault(m.get("id"), {})[m["event"]] = m
                self.cv.notify_all()
        with self.cv:
            self.dead = "Perception worker exited with code %s; see %s" % (self.p.wait(), self.log.name)
            self.cv.notify_all()

    def _wait(self, pred, timeout):
        end = time.monotonic() + timeout
        with self.cv:
            while not pred():
                if self.dead:
                    raise RuntimeError(self.dead)
                left = end - time.monotonic()
                if left <= 0:
                    raise RuntimeError("Perception worker timed out after %.0f s" % timeout)
                self.cv.wait(left)

    def ready(self, timeout=180):
        self._wait(lambda: self.ready_info is not None, timeout)
        return self.ready_info

    def request(self, tag=None, *, frame_id=None):
        rid = self.next_id
        self.next_id += 1
        if frame_id is None:
            req = dict(id=rid, cmd="perceive", tag=tag, **getattr(self, "extra", {}))
            if self.frame:
                req["frame"] = self.frame
        else:
            req = dict(id=rid, cmd="next_object", frame_id=frame_id)
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return dict(id=rid, t0=time.perf_counter())

    def captured(self, h, timeout=30):
        self._wait(lambda: "captured" in self.ev.get(h["id"], {}), timeout)

    def result(self, h, timeout=120):
        self._wait(lambda: "result" in self.ev.get(h["id"], {}), timeout)
        return self.ev[h["id"]]["result"]

    def close(self):
        try:
            self.p.stdin.write(json.dumps(dict(cmd="quit")) + "\n")
            self.p.stdin.flush()
            self.p.wait(timeout=20)
        except Exception:  # noqa: BLE001
            self.p.kill()


class View:
    """Check camera occlusion by projecting the arm links and TCP, expanded by their radii, into the workspace polygon."""

    def __init__(self, arm, cfg, K, poly):
        import cv2
        import numpy as np
        from robot.rebot_clearing import arm_points_mm
        self.cv2, self.np, self.pts, self.arm, self.K = cv2, np, arm_points_mm, arm, K
        self.Tcb = np.linalg.inv(np.asarray(cfg["hand_eye"]["T_base_cam_mm"], float))
        self.poly = np.asarray(poly, np.float32).reshape(-1, 1, 2)
        c = cfg.get("clearing") or {}
        self.link_r = float(c.get("view_link_radius_mm", 30.0))
        self.tcp_r = float(c.get("view_tcp_radius_mm", 60.0))

    def clear(self, q_deg, carrying=False):
        """Use separate link and TCP occlusion radii. Use the link radius for an empty gripper."""
        np, K = self.np, self.K
        pts = self.pts(self.arm, q_deg)
        pts = [(p, self.link_r) for p, _ in pts[:-1]] + [(pts[-1][0], self.tcp_r if carrying else self.link_r)]
        for p, r in pts:
            pc = self.Tcb[:3, :3] @ np.asarray(p, float) + self.Tcb[:3, 3]
            if pc[2] <= 1.0:
                continue
            u, v = K["fx"] * pc[0] / pc[2] + K["cx"], K["fy"] * pc[1] / pc[2] + K["cy"]
            if self.cv2.pointPolygonTest(self.poly, (float(u), float(v)), True) >= -K["fx"] * r / pc[2]:
                return False
        return True


def main():
    sys.path.insert(0, str(HERE))
    import grasp_single as GS
    GS.isolate_ros()
    import numpy as np
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="Capture, plan, and check IK with the motors disabled")
    ap.add_argument("--approach", action="store_true",
                    help="Run the motion sequence with the gripper disabled: approach, descend, lift, and carry to the collection zone while capturing the next frame"
                         ", then return home and proceed to the next target. Treat the stationary gripper as closed on the object")
    ap.add_argument("--hover-wait", action="store_true",
                    help="Pause at the grasp pose. Press Enter to return home, remove the object, and press Enter to capture the next frame")
    ap.add_argument("--frame", help="Use a saved frame instead of the camera (requires --plan)")
    ap.add_argument("--step-confirm", action="store_true", help="Prompt for confirmation before every grasp")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-fail", type=int, default=3, help="Stop after this many consecutive failures")
    ap.add_argument("--empty-confirmations", type=int, default=2, help="Require this many consecutive empty frames")
    ap.add_argument("--no-pipeline", action="store_true", help="Disable overlap between execution and capture")
    ap.add_argument("--config", default=str(HERE / "robot_config.json"))
    a = ap.parse_args()
    if a.frame and not a.plan and not os.environ.get("CLEAR_DRY_ARM"):
        ap.error("--frame requires --plan")
    if sum([a.plan, a.approach, a.hover_wait]) > 1:
        ap.error("Select only one of --plan, --approach, or --hover-wait")
    mode = "plan" if a.plan else "hover" if a.hover_wait else "execute"
    no_grip = bool(a.approach)

    sys.path.insert(0, str(REAL / "fullflow"))
    from robot.executor import GraspExecutor, load_config
    from robot.hans_arm import HansError
    cfg = load_config(a.config)
    cfg["_config_dir"] = str(REAL / "rebot")
    pz, m = cfg["poses"], cfg["motion"]
    above, place = pz.get("place_above_joints_deg"), pz.get("place_joints_deg")
    if mode == "hover":
        from robot.rebot_arm import require_visual_motion_calibration
        require_visual_motion_calibration(cfg)
        m["hover_stop_short_mm"] = 1e-3
    if mode == "execute":
        if above is None or place is None:
            raise SystemExit("Clearing requires poses.place_above_joints_deg and poses.place_joints_deg in robot_config.json.")
        from robot.rebot_arm import require_calibration
        require_calibration(cfg)
    he = cfg["hand_eye"]
    print("Hand-eye: %s; TCP: %s; above collection zone: %s" % (he.get("source_candidate"), cfg["tcp"]["value_mm_deg"],
                                       None if above is None else [round(v, 1) for v in above]), flush=True)

    sess = HERE / "runs" / ("clear_%s%s" % (time.strftime("%Y%m%d_%H%M%S"), "_plan" if a.plan else ""))
    sess.mkdir(parents=True)
    steps_f = open(sess / "steps.jsonl", "a", encoding="utf-8")
    vision = Vision(sess / "vision.log", frame=a.frame)
    clr0 = cfg.get("clearing") or {}
    margin = float(cfg["gripper"]["open_margin_mm"]) - float(clr0.get("open_margin_reduce_mm", 0.0))
    cfg["gripper"]["open_margin_mm"] = margin
    table_check = None
    if clr0.get("table_check", True):
        table_check = dict(open_margin_mm=margin, pre_mm=float(m["approach_mm"]),
                           min_mm=float(clr0.get("finger_table_min_mm", -4.0)))
    vision.extra = dict(width_max=bool(clr0.get("width_max", True)),
                        pads_on_target=bool(clr0.get("pads_on_target", True)),
                        table_check=table_check)
    table_status = "threshold %.0f mm" % table_check["min_mm"] if table_check else "disabled"
    print("Candidate filtering: check target occupancy before scoring and gripper sweep after scoring; width cap %s; both pads on target %s; table clearance %s" % (
        "enabled" if vision.extra["width_max"] else "disabled",
        "enabled" if vision.extra["pads_on_target"] else "disabled",
        table_status), flush=True)
    if mode == "hover":
        print("Hover-only mode: the gripper stays stationary. Press Enter at the grasp pose to return home, then remove the object and press Enter again.", flush=True)
    elif no_grip:
        print("Approach mode: the gripper stays stationary through approach, descent, lift, transfer, and return home."
              "Gripper actuation is disabled. Objects left in the scene can be selected again.", flush=True)
    else:
        print("Clearing opening margin %.0f mm (single-object margin %.0f mm)" % (margin, margin + float(clr0.get("open_margin_reduce_mm", 0.0))), flush=True)
    print("Starting model, camera, and TSDF worker...", flush=True)

    if mode in ("execute", "hover"):
        print("Live table clearing will move the robot. Press Ctrl+C to stop.", flush=True)
        if input("Type yes to confirm: ").strip() != "yes":
            vision.close()
            return 0

    clr = cfg.get("clearing") or {}
    safe_z = float(clr.get("safe_z_mm", 300.0))
    place_drop = float(clr.get("place_drop_mm", 50.0))
    safe_z_try = [safe_z] + [z for z in range(280, 90, -20) if z < safe_z]
    q_hi = q_lo = None

    class ClearExecutor(GraspExecutor):
        """Extend GraspExecutor with collection-zone placement. Lift along a reachable vertical path, transfer to the zone, release, and pipeline camera capture once the arm clears the view."""
        on_clear = None

        def prepare(self):
            """Run the standard checks and enable the arm while substituting a no-op gripper in approach mode."""
            if not no_grip:
                return GraspExecutor.prepare(self)
            self.gate()
            self.log("Robot state: %s" % self.arm.state())
            self.apply_speed()
            self.apply_tcp()
            self.arm.reset_and_enable(arm_only=True)

            class NoGripper:
                held = False

                def state(g):
                    return 2 if g.held else 0

                def position_mm(g):
                    return 0.0

                def initialize(g):
                    pass

                def open_to(g, w):
                    g.held = False
                    return 1

                def close_on(g, w):
                    g.held = True
                    self.log(" Approach mode: treating the stationary gripper as holding the object")
                    return 2, float(w)

                def close(g):
                    pass
            self.gripper = NoGripper()

        def _tcp(self, q):
            return np.asarray(self.arm.vendor_to_tcp(self.arm.fk_end(list(q))), float)

        def _lift_straight_up(self):
            from robot.hans_arm import pose_to_T, T_to_pose
            q = self.current_joints()
            T = pose_to_T(list(self._tcp(q)))
            z0 = T[2, 3]
            r0 = float(np.hypot(T[0, 3], T[1, 3]))
            for z in sorted({float(v) for v in safe_z_try if v > z0 + 5}, reverse=True):
                for dr in (0.0, 40.0, 80.0, 120.0):
                    r = r0 - dr
                    if r < 200.0:
                        break
                    Tu = T.copy()
                    Tu[2, 3] = z
                    Tu[:2, 3] = T[:2, 3] * (r / r0)
                    try:
                        self.arm.plan_move_l(q, T_to_pose(Tu), self.tcp6)
                    except HansError:
                        continue
                    self.log(" Carry: lift from %.0f to %.0f mm (%.0f mm inward, orientation unchanged)" % (z0, z, dr))
                    self.arm.move_l(T_to_pose(Tu), m["lin_vel_mm_s"], m["lin_acc_mm_s2"], self.tcp6, "lift_safe")
                    self.arm.wait_motion(m["motion_timeout_s"])
                    return z
            self.log(" Carry: no straight lift from %.0f mm; retaining the current height" % z0)
            return z0

        def _min_z_on_ramp(self, q0, q1, n=30):
            """Return minimum TCP height along a linear joint-space ramp."""
            q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
            return min(self._tcp(q0 + s * (q1 - q0))[2] for s in np.linspace(0, 1, n))

        def place(self):
            arm = self.arm
            fired = threading.Event()
            stop = threading.Event()

            def watch():
                while not stop.is_set() and not fired.is_set():
                    q = arm._cached_joints_deg()
                    if self.on_clear and all(np.isfinite(q)) and view.clear(q, carrying=True):
                        fired.set()
                        self.on_clear()
                        return
                    time.sleep(0.05)
            th = threading.Thread(target=watch, daemon=True)
            th.start()
            try:
                from robot.hans_arm import pose_to_T, T_to_pose
                z_up = self._lift_straight_up()
                q_now = list(self.current_joints())
                q_rot = [float(q_hi[0])] + [float(v) for v in q_now[1:]]
                self.log(" Carry: rotate J1 to the collection zone at height %.0f mm (J1 %.1f degrees), lower %.0f mm, and release" % (z_up, q_hi[0], place_drop))
                arm.move_joints(q_rot, m["joint_vel_deg_s"], m["joint_acc_deg_s2"], self.tcp6, "turn_j1")
                arm.wait_motion(m["motion_timeout_s"])
                q_now = list(self.current_joints())
                Tc = pose_to_T(list(self._tcp(q_now)))
                p = self._tcp(q_hi)[:3]
                rad = np.array([p[0], p[1], 0.0]) / max(1e-9, np.hypot(p[0], p[1]))
                ax = np.cross(rad, [0.0, 0.0, 1.0])
                q_bin, tilt_used = None, None
                for tilt in range(0, 91, 10):
                    for sgn in ((1,) if tilt == 0 else (1, -1)):
                        a_ = np.radians(sgn * tilt)
                        K_ = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                        Rr = np.eye(3) + np.sin(a_) * K_ + (1 - np.cos(a_)) * K_ @ K_
                        Tt = np.eye(4)
                        Tt[:3, :3] = Rr @ Tc[:3, :3]
                        Tt[:3, 3] = p
                        sols = arm.ik_solutions(T_to_pose(Tt), [q_now])
                        if sols:
                            q_bin, tilt_used = [float(v) for v in sols[0]], sgn * tilt
                            break
                    if q_bin is not None:
                        break
                if q_bin is None:
                    q_bin, tilt_used = [float(v) for v in q_hi], None
                self.log(" Carry: above collection zone (%.0f, %.0f, %.0f) mm; %s" % (
                    p[0], p[1], p[2], "gripper tilt %+d degrees" % tilt_used if tilt_used is not None else "recorded orientation"))
                arm.move_joints(q_bin, m["joint_vel_deg_s"], m["joint_acc_deg_s2"], self.tcp6, "place_high")
                arm.wait_motion(m["motion_timeout_s"])
                T = pose_to_T(list(self._tcp(self.current_joints())))
                Td = T.copy()
                Td[2, 3] -= place_drop
                down = True
                try:
                    arm.plan_move_l(self.current_joints(), T_to_pose(Td), self.tcp6)
                except HansError as exc:
                    down = False
                    self.log(" Carry: cannot lower %.0f mm in a straight line (%s); release at the current height" % (place_drop, exc))
                if down:
                    arm.move_l(T_to_pose(Td), m["lin_vel_mm_s"], m["lin_acc_mm_s2"], self.tcp6, "place_down")
                    arm.wait_motion(m["motion_timeout_s"])
            finally:
                stop.set()
                th.join(timeout=1)
            if self.on_clear and not fired.is_set() and view.clear(self.current_joints(), carrying=True):
                fired.set()
                self.on_clear()
            self.gripper.open_to(self.max_open_mm)
            if down:
                arm.move_l(T_to_pose(T), m["lin_vel_mm_s"], m["lin_acc_mm_s2"], self.tcp6, "place_up")
                arm.wait_motion(m["motion_timeout_s"])
            self.fired = fired.is_set()

    ex = ClearExecutor(cfg, mode, auto=not a.step_confirm)
    view = None
    log = dict(steps=0, grasped=0)
    t_all = time.perf_counter()
    h = None
    try:
        ex.connect()
        info = vision.ready()
        print("Perception worker ready (%.1f s)" % info["startup_s"], flush=True)
        K = info["K"] or json.loads(sorted((HERE / "runs").glob("2026*_single_*"))[-1].joinpath("intrinsics.json").read_text())
        view = View(ex.arm, cfg, K, info["crop_polygon_px"])
        if above is not None and place is not None:
            za, zp = ex._tcp(above)[2], ex._tcp(place)[2]
            q_hi, q_lo = (above, place) if za >= zp else (place, above)
            print("Collection zone: lift vertically, then release at the higher recorded pose (TCP z %.0f mm)" % max(za, zp), flush=True)
            if not view.clear(q_hi, carrying=True):
                print("Warning: the collection release pose occludes the camera workspace", flush=True)
        if mode in ("execute", "hover"):
            ex.prepare()

        def out_of_view():
            """Capture only with the arm clear of the workspace. If needed, move home first, then to the camera pose."""
            if mode == "plan" or view.clear(ex.current_joints()):
                return
            ex.go_home()
            if view.clear(ex.current_joints()):
                return
            ex.go_photo()
            if not view.clear(ex.current_joints()):
                print("Warning: the camera pose also occludes the workspace; the arm may appear in the frame", flush=True)

        out_of_view()
        h = vision.request("clear_s01")
        empty, fails, step = 0, 0, 0
        while step < a.max_steps:
            step += 1
            rec = dict(step=step, t=time.strftime("%H:%M:%S"))
            vision.captured(h)
            t_w = time.perf_counter()
            if mode in ("execute", "hover"):
                ex.go_home()
            res = vision.result(h)
            rec.update(vision_total_s=round(time.perf_counter() - h["t0"], 2), wait_after_home_s=round(time.perf_counter() - t_w, 2))
            if not res["ok"]:
                raise RuntimeError("Perception failed: %s" % res["error"])
            em = res["emit"]
            rec.update(run_dir=res["run_dir"], n_objects=res["n_objects"], n_rows=len(em["rows"]), vision_timing=res["timing"])
            tc, pc, wc = em.get("table_check") or {}, em.get("pads_check") or {}, em.get("width_check") or {}
            gc = em.get("geometry_check") or {}
            rec.update(table_check=tc, pads_check=pc, width_check=wc, geometry_check=gc,
                       target_prefilter=em.get("target_prefilter") or [])
            print("\n== Step %d: %d objects, %d candidates (rejected for width %s, pad labels %s, table clearance %s, target occupancy %s, sweep %s); perception %.1f s (%s)" % (
                step, res["n_objects"], len(em["rows"]), wc.get("dropped", 0), pc.get("dropped", 0), tc.get("dropped", 0),
                gc.get("target_dropped", 0), gc.get("sweep_dropped", 0), rec["vision_total_s"], Path(res["run_dir"]).name), flush=True)
            pcs = (res.get("single") or {}).get("pieces") or []
            real = [p_ for p_ in pcs if p_.get("points", 0) >= 80 and p_.get("top_mm", 0) >= 10]
            if res["n_objects"] == 0 and real:
                fails += 1
                rec["result"] = "no_object_from_piece"
                print("Found %d clusters but could not segment the selected object; %d consecutive failures" % (len(real), fails), flush=True)
                steps_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                steps_f.flush()
                if fails >= a.max_fail:
                    print("Stopping after %d consecutive failures." % fails, flush=True)
                    break
                out_of_view()
                h = vision.request("clear_s%02d" % (step + 1))
                continue
            if res["n_objects"] == 0:
                empty += 1
                rec["result"] = "empty"
                steps_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                steps_f.flush()
                if empty >= a.empty_confirmations:
                    print("Table is clear after %d consecutive empty frames." % empty, flush=True)
                    break
                out_of_view()
                h = vision.request("clear_s%02d" % (step + 1))
                continue
            empty = 0
            plan = None
            rec.update(object_attempts=[], ik_checks=[], checked=0, ik_s=0.0)
            while True:
                em = res["emit"]
                checks, ik_s = [], 0.0
                if em["rows"]:
                    ex.mode = "hover" if mode == "hover" else "execute"
                    t_ik = time.perf_counter()
                    try:
                        row, plan, checks = GS.choose_ik_only(ex, em["rows"], em["plane"])
                    finally:
                        ex.mode = mode
                    ik_s = time.perf_counter() - t_ik
                rec["object_attempts"].append(dict(object=res["object_id"], run_dir=res["run_dir"],
                                                   n_rows=len(em["rows"]), checked=len(checks), ik_s=round(ik_s, 3),
                                                   rank=row["rank"] if plan is not None else None))
                rec["ik_checks"].extend(checks)
                rec.update(checked=len(rec["ik_checks"]), ik_s=round(rec["ik_s"] + ik_s, 3),
                           object=res["object_id"], run_dir=res["run_dir"], n_rows=len(em["rows"]),
                           vision_timing=res["timing"], target_prefilter=em.get("target_prefilter") or [])
                for key in ("table_check", "pads_check", "width_check", "geometry_check"):
                    rec[key] = em.get(key) or {}
                if plan is not None or not res["has_next"]:
                    break
                print("All candidates for O%d were checked; planning the next cluster in the same frame." % res["object_id"], flush=True)
                handle = vision.request(frame_id=res["frame_id"])
                res = vision.result(handle)
                if not res["ok"]:
                    raise RuntimeError("Same-frame planning failed: %s" % res["error"])
                rec["vision_total_s"] = round(rec["vision_total_s"] + time.perf_counter() - handle["t0"], 2)
            if plan is None:
                fails += 1
                rec["result"] = "no_ik" if rec["checked"] else "no_grasp"
                print("No executable candidates (%s); %d consecutive failures" % (rec["result"], fails), flush=True)
            elif mode == "plan":
                ex.mode = "plan"
                ex.run(plan)
                rec["result"] = "planned"
                steps_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print("Plan-only mode: one step completed.", flush=True)
                break
            else:
                fired = {"h": None}
                if not a.no_pipeline:
                    def on_clear(_s=step):
                        fired["h"] = vision.request("clear_s%02d" % (_s + 1))
                        fired["t"] = time.perf_counter()
                        fired["during"] = getattr(ex.arm, "_label", "?")   # Motion phase when the arm clears the camera workspace.
                        ex.log(" The arm cleared the camera workspace during %s; capturing the next frame" % fired["during"])
                    ex.on_clear = on_clear
                else:
                    ex.on_clear = None
                ex.fired = False
                t_x = time.perf_counter()
                out = ex.run(plan)
                ex.on_clear = None
                rec.update(result=out["status"], execute_s=round(time.perf_counter() - t_x, 2), grip_mm=out.get("grip_mm"),
                           width_mm=plan["width_mm"], rank=plan.get("rank"), error=out.get("error"),
                           pipelined=fired["h"] is not None, capture_during=fired.get("during"),
                           capture_after_exec_s=round(fired["t"] - t_x, 2) if fired.get("t") else None)
                print("Result: %s (execution %.1f s%s)" % (out["status"], rec["execute_s"],
                                               ", next frame started %.1f s after execution began (during %s)" % (rec["capture_after_exec_s"], fired["during"])
                                               if fired["h"] else ""), flush=True)
                if out["status"] in ("grasped", "hovered"):
                    fails = 0
                    log["grasped"] += 1
                else:
                    fails += 1
                if mode == "hover" and out["status"] == "hovered":
                    ex.go_home()
                    try:
                        input(">>> Remove the object if needed, then press Enter to capture the next frame > ")
                    except EOFError:
                        pass
                if out["status"] == "error":
                    steps_f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
                    raise HansError(out.get("error") or "execution failed")
                if fired["h"] is not None:
                    h = fired["h"]
                    steps_f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
                    steps_f.flush()
                    log["steps"] = step
                    if fails >= a.max_fail:
                        break
                    continue
            steps_f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
            steps_f.flush()
            log["steps"] = step
            if fails >= a.max_fail:
                print("Stopping after %d consecutive failures." % fails, flush=True)
                break
            if mode in ("execute", "hover"):
                out_of_view()
            h = vision.request("clear_s%02d" % (step + 1))
    except KeyboardInterrupt:
        print("\nInterrupted", flush=True)
        if ex.arm is not None and mode in ("execute", "hover"):
            ex.arm.stop()
    finally:
        try:
            if mode in ("execute", "hover") and ex.arm is not None and h is not None:
                try:
                    vision.captured(h, timeout=5)
                except Exception:  # noqa: BLE001
                    pass
            ex.close()
        finally:
            vision.close()
            summ = dict(log, total_s=round(time.perf_counter() - t_all, 1), session=str(sess))
            (sess / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
            print("Clearing finished: %d objects removed in %d steps over %.0f s. Log: %s" % (log["grasped"], log["steps"], summ["total_s"], sess), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

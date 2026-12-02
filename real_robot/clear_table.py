# -*- coding: utf-8 -*-
"""清桌：单物体流程（grasp_single 的视觉、选候选、执行、夹爪）反复执行，直到桌面清空；放到收集区。

和 grasp_single 相同（直接调用，不另写）：
  视觉 = camtest 单物体模式（clear/clear_vision.py 常驻：同样的函数，模型 / 相机 / TSDF 进程只启动一次）；
  选候选 = grasp_single.choose_ik_only；执行 = GraspExecutor.run（预张开 -> 预抓取 -> 下探 -> 闭合到接触后保持 -> 抬起），
  手眼、TCP、夹爪参数、到位校正都读同一个 robot_config.json。
清桌加的：
  1. 挑物体：桌上有多块时，按"最好抓"规则挑（够窄、周围空、顶高高的先；clear_vision.single_object_clear），
     不是单物体模式的"点数最多的一块"；挑中之后的处理与单物体完全相同。
  2. 搬运：抬起后先竖直往上直线提到安全高度（clearing.safe_z_mm，默认 200，够不到逐档降低）-> 只转 J1 到收集区方向
     -> 收集区高处 -> 低处松开 -> 回高处（两个收集区姿态按 TCP 高度排）。
  3. 流水线：搬运途中，机械臂每 50 ms 按正运动学投影到相机图像上；一离开工作区（黑框，带半径余量）就让视觉进程
     拍下一张并开始算；放置、回起始位与视觉计算同时进行。机械臂回到画面之前一定等"拍完"。
  4. 拍照位置：只用起始位（离线核对在工作区外），拍完直接从起始位去抓；不再"拍照位 -> 起始位"走两个位置。
  5. 结束：连续 empty_confirmations 张照片里没有物体 = 清空；连续 max_fail 次没抓到 / 没候选 = 停。

用法：  ./clear_table --plan                 拍一张、规划、逆解检查，不使能电机
        ./clear_table                        真机清桌（每步自动；Ctrl+C 停）
        ./clear_table --step-confirm         每次抓取前按 Enter 确认（第一次建议加）
        ./clear_table --approach             只接近不闭合（夹爪坏了时）：到抓取位停住，夹爪不动；你拿走物体后拍下一张
记录：  runs/clear_<时间>/steps.jsonl（每步：视觉、等待、执行、放置耗时和结果），每张照片的中间结果仍在 runs/<时间>_clear_sNN/
"""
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


# ============================================================================ 视觉进程客户端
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
            self.dead = "视觉进程退出（返回码 %s），见 %s" % (self.p.wait(), self.log.name)
            self.cv.notify_all()

    def _wait(self, pred, timeout):
        end = time.monotonic() + timeout
        with self.cv:
            while not pred():
                if self.dead:
                    raise RuntimeError(self.dead)
                left = end - time.monotonic()
                if left <= 0:
                    raise RuntimeError("等视觉进程超时（%.0f s）" % timeout)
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


# ============================================================================ 机械臂是否挡住工作区
class View:
    """机械臂各段（关节原点、相邻原点之间、TCP；半径 60 mm，TCP 100 mm 含夹着的物体）按手眼投影到彩色图上，
    任何一点（加半径对应的像素）进入工作区多边形 = 挡住。与 1109 清桌 OutOfView 的投影判定相同（arm_points_mm）。"""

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
        """判定余量（2026-11-17 用户：调小，让下一张拍得更早）：关节段半径 link_r（默认 30 mm，原 60），
        TCP 夹着物体 tcp_r（默认 60 mm，原 100），夹爪空着 TCP 也按 link_r。"""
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
    ap.add_argument("--plan", action="store_true", help="只拍照、规划、逆解检查，不使能电机")
    ap.add_argument("--approach", action="store_true",
                    help="夹爪不动的全流程（夹爪坏了时测速度）：预抓取 -> 下探 -> 抬起 -> 搬运到收集区（途中拍下一张）"
                         "-> 回起始位 -> 直接去下一个；夹爪不张开、不闭合，当作夹住了")
    ap.add_argument("--hover-wait", action="store_true",
                    help="（旧的只接近版本）到抓取位停住等 Enter，回起始位，你拿走物体后再 Enter 拍下一张")
    ap.add_argument("--frame", help="用保存的照片目录代替相机（只配合 --plan）")
    ap.add_argument("--step-confirm", action="store_true", help="每次抓取前按 Enter 确认")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-fail", type=int, default=3, help="连续失败多少次停")
    ap.add_argument("--empty-confirmations", type=int, default=2, help="连续多少张照片没有物体才算清空")
    ap.add_argument("--no-pipeline", action="store_true", help="不流水线：每次放完回拍照位再拍")
    ap.add_argument("--config", default=str(HERE / "robot_config.json"))
    a = ap.parse_args()
    if a.frame and not a.plan and not os.environ.get("CLEAR_DRY_ARM"):   # CLEAR_DRY_ARM：离线演练用（假机械臂）
        ap.error("--frame 只能配合 --plan")
    if sum([a.plan, a.approach, a.hover_wait]) > 1:
        ap.error("--plan / --approach / --hover-wait 只能选一个")
    mode = "plan" if a.plan else "hover" if a.hover_wait else "execute"
    no_grip = bool(a.approach)                               # 全流程，但夹爪一动不动（假装夹住）

    sys.path.insert(0, str(REAL / "fullflow"))
    from robot.executor import GraspExecutor, load_config
    from robot.hans_arm import HansError
    cfg = load_config(a.config)
    cfg["_config_dir"] = str(REAL / "rebot")
    pz, m = cfg["poses"], cfg["motion"]
    above, place = pz.get("place_above_joints_deg"), pz.get("place_joints_deg")
    if mode == "hover":
        # 与 grasp_single --approach 同一条执行分支（motion.skip_pregrasp：关节斜坡直达抓取位姿、停住等 Enter），
        # 只是夹爪完全不碰：ex.run 只有 hover_stop_short_mm == 0 时才接管夹爪（预张开），这里给 1 微米
        # （与 goto_points 不动夹爪时相同），到位用的是 plan["joints"]["grasp"]，不受这个值影响。
        from robot.rebot_arm import require_visual_motion_calibration
        require_visual_motion_calibration(cfg)
        m["hover_stop_short_mm"] = 1e-3
    if mode == "execute":
        if above is None or place is None:
            raise SystemExit("robot_config.json 的 poses.place_above_joints_deg / place_joints_deg（收集区）没设置，不能清桌。")
        from robot.rebot_arm import require_calibration
        require_calibration(cfg)
    he = cfg["hand_eye"]
    print("手眼：%s；TCP %s；收集区上方 %s" % (he.get("source_candidate"), cfg["tcp"]["value_mm_deg"],
                                       None if above is None else [round(v, 1) for v in above]), flush=True)

    sess = HERE / "runs" / ("clear_%s%s" % (time.strftime("%Y%m%d_%H%M%S"), "_plan" if a.plan else ""))
    sess.mkdir(parents=True)
    steps_f = open(sess / "steps.jsonl", "a", encoding="utf-8")
    vision = Vision(sess / "vision.log", frame=a.frame)
    # 2026-11-17 用户：清桌时夹爪张开裕量先减 4 mm，随后又要求加回 4 mm：现在与单物体相同（不减）。
    # 桌面保护：见下面（21:3x 只开桌面保护）；指垫筛选不开。
    clr0 = cfg.get("clearing") or {}
    margin = float(cfg["gripper"]["open_margin_mm"]) - float(clr0.get("open_margin_reduce_mm", 0.0))
    cfg["gripper"]["open_margin_mm"] = margin
    # 2026-11-17 21:3x 用户：只开桌面保护（不开指垫筛选）。21:26 第 6 步选中倾斜 59° 的候选，手指最低点在桌面下 38 mm，
    # 斜着插进桌面。camtest.table_clearance 原样：手指和夹爪本体的角点在抓取位、预抓取点都不低于桌面以下 4 mm。
    # 22:4x 用户：再加"只留两个指垫都在目标上的候选"（22:44 s11：网络前几名都在 120 mm 外的邻近物体上，指垫 "-"）。
    table_check = None
    if clr0.get("table_check", True):
        table_check = dict(open_margin_mm=margin, pre_mm=float(m["approach_mm"]),
                           min_mm=float(clr0.get("finger_table_min_mm", -4.0)))
    vision.extra = dict(width_max=bool(clr0.get("width_max", True)),
                        pads_on_target=bool(clr0.get("pads_on_target", True)),
                        table_check=table_check)
    table_status = "阈值 %.0f mm" % table_check["min_mm"] if table_check else "关闭"
    print("清桌候选筛选：打分前检查夹持区目标归属，打分后检查夹爪扫掠；宽度上限%s；双指垫归属%s；桌面高度检查%s" % (
        "开启" if vision.extra["width_max"] else "关闭",
        "开启" if vision.extra["pads_on_target"] else "关闭",
        table_status), flush=True)
    if mode == "hover":
        print("清桌（只接近、不闭合）：夹爪完全不动；每个物体到抓取位停住，Enter 回起始位，你拿走物体后再 Enter", flush=True)
    elif no_grip:
        print("清桌（--approach：夹爪不动的全流程）：预抓取 -> 下探 -> 抬起 -> 搬运到收集区（途中拍下一张）-> 回起始位 -> 下一个；"
              "夹爪不张开、不闭合，按夹住处理。物体没被拿走，下一张还会选到它——想看清桌顺序就在搬运时用手拿走。", flush=True)
    else:
        print("清桌：张开裕量 %.0f mm（单物体 %.0f）" % (margin, margin + float(clr0.get("open_margin_reduce_mm", 0.0))), flush=True)
    print("视觉进程启动中（加载网络、开相机、TSDF 进程）……", flush=True)

    if mode in ("execute", "hover"):
        print("即将真机清桌（机械臂会动，Ctrl+C 停）。", flush=True)
        if input("输入 yes 确认：").strip() != "yes":
            vision.close()
            return 0

    clr = cfg.get("clearing") or {}
    safe_z = float(clr.get("safe_z_mm", 300.0))              # 搬运时竖直上提的目标高度（底座系 TCP z），够不到逐档降
    place_drop = float(clr.get("place_drop_mm", 50.0))       # 到收集区高点后再竖直往下多少再松开
    safe_z_try = [safe_z] + [z for z in range(280, 90, -20) if z < safe_z]
    q_hi = q_lo = None                                        # 收集区：连上机械臂后按 TCP 高度排

    class ClearExecutor(GraspExecutor):
        """GraspExecutor 原样，只把 place()（抬起之后）换成搬运到收集区 + 途中离开画面就拍下一张：
          1. 从抬起位竖直往上直线提到安全高度（clearing.safe_z_mm，够不到就逐档降低，取能走直线的最高一档）；
          2. 只转 J1 到收集区方向（其他关节不动 = 高度不变，水平绕底座转，不扫过桌上的物体）；
          3. 到收集区高的那个姿态 -> 低的那个姿态 -> 张开 -> 回高的那个姿态。"""
        on_clear = None                                       # 离开工作区时调一次（发拍照请求）

        def prepare(self):
            """--approach（no_grip）：与 GraspExecutor.prepare 相同的检查和使能，但只使能机械臂（同 --approach），
            夹爪换成"不动"的替身：不张开、不闭合、不初始化 7 号电机，闭合时按夹住返回。"""
            if not no_grip:
                return GraspExecutor.prepare(self)
            self.gate()
            self.log("机械臂状态：%s" % self.arm.state())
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
                    self.log("   夹爪不动（--approach）：按夹住处理")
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
            # 2026-11-17 用户：闭合后要先往上抬比较多。姿态不变（不翻手腕）时，竖直姿态在物体那么远的地方只能提到
            # 约 110-160 mm（实测 16:17：83 -> 116 mm，之后关节运动去收集区途中又低到 85 mm）。所以直线往上的同时
            # 往底座方向收：高度从高往低试（safe_z_mm 起），每个高度先试原地竖直，再试往里收 40/80/120 mm（离底座不少于 200 mm），
            # 取第一个能走直线的。姿态始终不变。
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
                    self.log("   搬运：直线上提 %.0f -> %.0f mm（往底座收 %.0f mm，姿态不变）" % (z0, z, dr))
                    self.arm.move_l(T_to_pose(Tu), m["lin_vel_mm_s"], m["lin_acc_mm_s2"], self.tcp6, "lift_safe")
                    self.arm.wait_motion(m["motion_timeout_s"])
                    return z
            self.log("   搬运：从 %.0f mm 往上都走不了直线，保持抬起高度" % z0)
            return z0

        def _min_z_on_ramp(self, q0, q1, n=30):
            """关节斜坡（关节空间直线）途中 TCP 的最低高度。"""
            q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
            return min(self._tcp(q0 + s * (q1 - q0))[2] for s in np.linspace(0, 1, n))

        def place(self):
            arm = self.arm
            fired = threading.Event()
            stop = threading.Event()

            def watch():                                     # 运动途中每 50 ms 看一次是否离开工作区（夹着物体）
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
                # 2026-11-17 用户：不翻手腕。保持抓取时的姿态竖直往上提（能提多高提多高，最高 safe_z_mm）->
                # 关节运动到收集区两个记录点中较高的那个 -> 再竖直往下 place_drop_mm（默认 50 mm）-> 松开 -> 原路提回。
                from robot.hans_arm import pose_to_T, T_to_pose
                z_up = self._lift_straight_up()
                # 2026-11-17 用户：抬起后直接转过去（只转 J1 到收集区方位，其他关节不动 = 高度和姿态不变），
                # 然后就地往下压 place_drop_mm 再松开；不再去记录的那个位姿。
                q_now = list(self.current_joints())
                q_rot = [float(q_hi[0])] + [float(v) for v in q_now[1:]]
                self.log("   搬运：在 %.0f mm 高度只转 J1 到收集区（J1 %.1f°），再往下压 %.0f mm 松开" % (z_up, q_hi[0], place_drop))
                arm.move_joints(q_rot, m["joint_vel_deg_s"], m["joint_acc_deg_s2"], self.tcp6, "turn_j1")
                arm.wait_motion(m["motion_timeout_s"])
                # 2026-11-17 晚 用户：允许倾斜。竖直朝下够不到收集区（20:39：高 177 mm 时最远 290 mm，收集区在 538 mm），
                # 所以转到收集区方向之后，关节运动到记录的收集区高点（记录时的姿态，J4 约转 145°；这一段已在桌子外、
                # 离线算途中最低约 130 mm），再按那个姿态竖直往下压 place_drop_mm、松开、提回。
                # 用户：不一定要记录时的姿态，到那个位置就行。从当前姿态（竖直朝下）开始，绕"水平、垂直于收集区方向"的轴
                # 往外/往里倾斜 0、10、…、90°，取倾斜最小、在收集区高点位置有逆解的那个姿态；都不行才用记录时的关节角。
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
                self.log("   搬运：到收集区高点（%.0f, %.0f, %.0f） mm，%s" % (
                    p[0], p[1], p[2], "夹爪倾斜 %+d°" % tilt_used if tilt_used is not None else "用记录时的姿态"))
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
                    self.log("   搬运：往下 %.0f mm 走不了直线（%s），就在当前高度松开" % (place_drop, exc))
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
        print("视觉进程就绪（%.1f s）" % info["startup_s"], flush=True)
        K = info["K"] or json.loads(sorted((HERE / "runs").glob("2026*_single_*"))[-1].joinpath("intrinsics.json").read_text())
        view = View(ex.arm, cfg, K, info["crop_polygon_px"])
        if above is not None and place is not None:
            za, zp = ex._tcp(above)[2], ex._tcp(place)[2]
            q_hi, q_lo = (above, place) if za >= zp else (place, above)
            print("收集区：竖直上提后直接到两个记录点中较高的那个（TCP z %.0f mm）松开" % max(za, zp), flush=True)
            if not view.clear(q_hi, carrying=True):
                print("注意：收集区松开点挡住相机工作区", flush=True)
        if mode in ("execute", "hover"):
            ex.prepare()                                      # 使能（execute 另初始化夹爪；hover 只使能机械臂，同 --approach）

        def out_of_view():
            """机械臂不在画面里才拍（夹爪空着）。当前姿态挡住就回起始位（离线核对：起始位在工作区外），
            起始位也挡住才去拍照位。拍完直接从起始位去抓，不再多走一个拍照位。"""
            if mode == "plan" or view.clear(ex.current_joints()):
                return
            ex.go_home()
            if view.clear(ex.current_joints()):
                return
            ex.go_photo()
            if not view.clear(ex.current_joints()):
                print("注意：拍照位也挡住了工作区，照片里可能有机械臂", flush=True)

        out_of_view()
        h = vision.request("clear_s01")
        empty, fails, step = 0, 0, 0
        while step < a.max_steps:
            step += 1
            rec = dict(step=step, t=time.strftime("%H:%M:%S"))
            vision.captured(h)
            t_w = time.perf_counter()
            if mode in ("execute", "hover"):
                ex.go_home()                                   # 规划起点（与 grasp_single 相同）；与视觉计算同时进行
            res = vision.result(h)
            rec.update(vision_total_s=round(time.perf_counter() - h["t0"], 2), wait_after_home_s=round(time.perf_counter() - t_w, 2))
            if not res["ok"]:
                raise RuntimeError("视觉出错：%s" % res["error"])
            em = res["emit"]
            rec.update(run_dir=res["run_dir"], n_objects=res["n_objects"], n_rows=len(em["rows"]), vision_timing=res["timing"])
            tc, pc, wc = em.get("table_check") or {}, em.get("pads_check") or {}, em.get("width_check") or {}
            gc = em.get("geometry_check") or {}
            rec.update(table_check=tc, pads_check=pc, width_check=wc, geometry_check=gc,
                       target_prefilter=em.get("target_prefilter") or [])
            print("\n== 第 %d 步：物体 %d 个，候选 %d 个（宽度淘汰 %s，双指垫归属淘汰 %s，桌面淘汰 %s，夹持区归属淘汰 %s，扫掠淘汰 %s）；视觉 %.1f s（%s）" % (
                step, res["n_objects"], len(em["rows"]), wc.get("dropped", 0), pc.get("dropped", 0), tc.get("dropped", 0),
                gc.get("target_dropped", 0), gc.get("sweep_dropped", 0), rec["vision_total_s"], Path(res["run_dir"]).name), flush=True)
            # 23:1x：只有"一块像样的东西都没有"（点数 >= 80 且顶高 >= 10 mm 的块一个都没有）才算桌面空了；
            # 有块但这次挑中的块没分出物体，按失败处理、重拍，不当成清空。
            pcs = (res.get("single") or {}).get("pieces") or []
            real = [p_ for p_ in pcs if p_.get("points", 0) >= 80 and p_.get("top_mm", 0) >= 10]
            if res["n_objects"] == 0 and real:
                fails += 1
                rec["result"] = "no_object_from_piece"
                print("有 %d 块东西，但这次挑中的块没分出物体，连续失败 %d 次" % (len(real), fails), flush=True)
                steps_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                steps_f.flush()
                if fails >= a.max_fail:
                    print("连续 %d 次没成功，停止。" % fails, flush=True)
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
                    print("连续 %d 张照片没有物体：桌面已清空。" % empty, flush=True)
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
                print("O%d 的候选全部试完，继续规划同一帧的下一块。" % res["object_id"], flush=True)
                handle = vision.request(frame_id=res["frame_id"])
                res = vision.result(handle)
                if not res["ok"]:
                    raise RuntimeError("同帧下一块规划出错：%s" % res["error"])
                rec["vision_total_s"] = round(rec["vision_total_s"] + time.perf_counter() - handle["t0"], 2)
            if plan is None:
                fails += 1
                rec["result"] = "no_ik" if rec["checked"] else "no_grasp"
                print("没有可执行的候选（%s），连续失败 %d 次" % (rec["result"], fails), flush=True)
            elif mode == "plan":
                ex.mode = "plan"
                ex.run(plan)
                rec["result"] = "planned"
                steps_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print("--plan：只算一步，结束。", flush=True)
                break
            else:
                fired = {"h": None}
                if not a.no_pipeline:
                    def on_clear(_s=step):
                        fired["h"] = vision.request("clear_s%02d" % (_s + 1))
                        fired["t"] = time.perf_counter()
                        fired["during"] = getattr(ex.arm, "_label", "?")   # 哪一段运动途中离开画面
                        ex.log("   机械臂已离开相机工作区（%s 途中）：开始拍下一张" % fired["during"])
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
                print("结果：%s（执行 %.1f s%s）" % (out["status"], rec["execute_s"],
                                               "，执行开始后 %.1f s（%s 途中）就开始拍下一张" % (rec["capture_after_exec_s"], fired["during"])
                                               if fired["h"] else ""), flush=True)
                if out["status"] in ("grasped", "hovered"):
                    fails = 0
                    log["grasped"] += 1
                else:
                    fails += 1
                if mode == "hover" and out["status"] == "hovered":
                    ex.go_home()                               # 与 grasp_single 相同：到位确认后回规划起点
                    try:
                        input(">>> 请用手把刚才这个物体拿走（不拿也行），然后按 Enter 拍下一张 > ")
                    except EOFError:
                        pass
                if out["status"] == "error":
                    steps_f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
                    raise HansError(out.get("error") or "执行出错")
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
                print("连续 %d 次没成功，停止。" % fails, flush=True)
                break
            if mode in ("execute", "hover"):
                out_of_view()
            h = vision.request("clear_s%02d" % (step + 1))
    except KeyboardInterrupt:
        print("\n已中断", flush=True)
        if ex.arm is not None and mode in ("execute", "hover"):
            ex.arm.stop()
    finally:
        try:
            if mode in ("execute", "hover") and ex.arm is not None and h is not None:
                try:
                    vision.captured(h, timeout=5)
                except Exception:  # noqa: BLE001
                    pass
            ex.close()                                        # 厂家 end()：回零位并失能
        finally:
            vision.close()
            summ = dict(log, total_s=round(time.perf_counter() - t_all, 1), session=str(sess))
            (sess / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
            print("清桌结束：抓走 %d 个，%d 步，用时 %.0f s。记录：%s" % (log["grasped"], log["steps"], summ["total_s"], sess), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

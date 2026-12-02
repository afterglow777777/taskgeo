# -*- coding: utf-8 -*-
"""单物体抓取流程测试：感知和规划用 camtest（本文件夹），运动规划和夹爪闭合原样用 taskgeo_rebot_20261109。

  电机进程（本脚本）：taskgeo_rebot_20261109 的 GraspExecutor + rebot/robot_config.json
      （手眼标定、TCP、拍照位/规划起点、运动规划、预张开、夹爪闭合到接触后保持、抬起、放置）
  视觉子进程：camtest.py（拍照 -> 找框裁剪 -> 分割 -> '最好抓'排序 -> 只留目标物体的候选 -> 网络+解析器 -> 几何检查 -> 选择），
      电机进程里不加载相机和 PyTorch（与 1109 单物体相同的做法，避免拖慢厂家 500 Hz 控制环）。

流程（与 1109 单物体 run_rebot_trial 相同）：使能 -> 拍照位 -> 视觉子进程 -> 执行器逐个检查候选（逆解/轨迹）
      -> 回规划起点 -> 执行 -> 回规划起点 -> 退出（厂家 end：回零位并失能）。

用法：  ./grasp_single --plan                 拍一张、规划、做逆解/轨迹检查，不使能电机（机械臂不动）
        ./grasp_single --plan --frame DIR     用保存的照片
        ./grasp_single --approach             到抓取点停住、夹爪保持张开，按 Enter 退回（1109 --approach 同款）
        ./grasp_single                        完整抓取：预张开 -> 到抓取点 -> 闭合到接触 -> 保持 -> 抬起 -> 放置/手接
记录：  视觉结果在 runs/<时间>_single_<模式>/，机械臂检查与执行结果写进同一目录的 08_arm.json；
        runs/arm_log.tsv 每次一行（使能、拍照位、视觉、检查、回位、执行各段耗时和结果）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAL = Path(os.environ.get("TASKGEO_ROBOT_DEPLOYMENT_ROOT", HERE / "hardware_runtime")).expanduser() / "real_robot"
PY = sys.executable
ARM_LOG = HERE / "runs" / "arm_log.tsv"
ARM_COLS = ["run_id", "mode", "status", "object", "chosen_rank", "width_mm", "grip_mm", "n_rows", "n_checked",
            "enable_s", "move_photo_s", "vision_s", "arm_check_s", "move_home_s", "execute_s", "return_s", "total_s", "note"]


def isolate_ros():
    """与 1109 入口相同：去掉终端里加载的 ROS 路径（/opt/ros 的 pinocchio 按 NumPy 1.x 编译，会让本环境崩溃），再重启自己。"""
    sys.path.insert(0, str(REAL))
    from _taskgeo_env import isolate_ros_paths
    sys.path.pop(0)
    isolate_ros_paths()


def main():
    isolate_ros()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--plan", action="store_true", help="只规划和检查，不使能电机")
    m.add_argument("--approach", action="store_true", help="到抓取点停住、不闭合，Enter 退回")
    ap.add_argument("--frame", help="保存的照片目录（只能配合 --plan）")
    ap.add_argument("--config", default=str(HERE / "robot_config.json"),
                    help="机械臂配置；默认本文件夹的 robot_config.json（= 1109 配置 + 2026-11-13 23:09 新手眼标定）")
    ap.add_argument("--tag", default="", help="写进运行目录名")
    a = ap.parse_args()
    mode = "plan" if a.plan else "hover" if a.approach else "execute"
    if a.frame and mode != "plan":
        ap.error("--frame 只能配合 --plan")

    os.environ.update(FF_GRIPPER_JSON=str(REAL / "models" / "gripper_cheap" / "gripper.json"), FF_PLANNER="fast",
                      FF_ROBOT_BACKEND="rebot_rs")
    sys.path.insert(0, str(REAL / "fullflow"))
    from robot.executor import GraspExecutor, load_config
    cfg = load_config(a.config)
    cfg["_config_dir"] = str(REAL / "rebot")                 # 相对路径（URDF、故障快照、运动日志）与 1109 完全相同
    he = cfg["hand_eye"]
    print("手眼标定：%s（RMS %.2f mm，最大 %.2f mm）" % (he.get("source_candidate", he.get("source_sessions")),
                                                 he.get("rms_residual_mm", float("nan")), he.get("max_residual_mm", float("nan"))), flush=True)
    if mode != "plan":                                        # 与 1109 ff_core.configure_robot 相同的标定检查
        from robot.rebot_arm import require_calibration, require_visual_motion_calibration
        (require_visual_motion_calibration if mode == "hover" else require_calibration)(cfg)
        print("即将以 %s 模式运行单物体抓取（机械臂会动）。" % mode, flush=True)
        if input("输入 yes 确认：").strip() != "yes":
            return 0

    t = {}
    t_all = time.perf_counter()

    def stage(name, fn, *args):
        t0 = time.perf_counter()
        try:
            return fn(*args)
        finally:
            t[name] = t.get(name, 0.0) + time.perf_counter() - t0

    rec = dict(mode=mode, config=a.config, started=time.strftime("%Y-%m-%d %H:%M:%S"), status="", note="")
    emit = None
    if mode == "hover":
        # 与 1109 ./grasp --approach 完全相同：grasp_once 给 ff_single 传 --hover-stop-mm 0 --auto-preopen，
        # 即正好到抓取点（不是配置里的 hover_stop_short_mm 25 mm）、接近前先把空夹爪张开到 宽度 + open_margin。
        cfg["motion"]["hover_stop_short_mm"] = 0
    ex = GraspExecutor(cfg, mode, auto=False, auto_preopen=(mode == "hover"))
    try:
        ex.connect()
        if mode != "plan":
            stage("enable_s", ex.prepare)
            stage("move_photo_s", ex.go_photo)                # 拍照位（poses.photo_joints_deg）
        # ---- 视觉子进程（camtest）
        tag = "single_%s%s" % (mode, "_" + a.tag if a.tag else "")
        emit_path = HERE / "runs" / (".emit_%d.json" % os.getpid())
        cmd = [PY, str(HERE / "camtest.py"), "--tag", tag, "--emit", str(emit_path), "--scene", "single"] + (["--frame", a.frame] if a.frame else [])
        # 2026-11-16: 单物体抓取的视觉走单物体模式（原始深度单帧、不滤波、不切分取最大一块、±105 mm 窗口），工作区仍是黑框
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=str(HERE))
        t["vision_s"] = time.perf_counter() - t0
        if r.returncode != 0 or not emit_path.exists():
            raise RuntimeError("视觉进程失败（返回码 %s）" % r.returncode)
        emit = json.loads(emit_path.read_text(encoding="utf-8"))
        emit_path.unlink()
        rec.update(run_id=emit["run_id"], run_dir=emit["run_dir"], object=emit["object"], n_rows=len(emit["rows"]))
        if not emit["rows"]:
            rec.update(status="no_grasp", note="视觉没有给出可行抓取")
            print("视觉没有给出可行抓取，不执行。", flush=True)
            return 0
        # ---- 执行器检查（逆解、官方轨迹、桌面余量等，1109 原样）
        if mode == "plan":
            ex.mode = "execute"                               # 按完整抓取的路径做检查，执行时再切回只打印
        ik_only = bool(json.loads((HERE / "camtest_config.json").read_text(encoding="utf-8"))["selection"].get("ik_only"))
        chooser = (lambda rows, plane: choose_ik_only(ex, rows, plane)) if ik_only else ex.choose
        if ik_only:
            print("候选选择：按网络输出的排名从高到低执行；排名高的只有在没有逆解时才跳过，换下一名（selection.ik_only）。", flush=True)
        row, plan, report = stage("arm_check_s", chooser, emit["rows"], emit["plane"])
        ex.mode = mode
        rec.update(checks=report, n_checked=len(report))
        print("== 机械臂候选检查（O%s，共 %d 个，按选择偏好顺序）：" % (emit["object"], len(report)), flush=True)
        for c in report:
            print("   #%-2s %s" % (c["rank"], c["result"]), flush=True)
        if plan is None:
            rec.update(status="no_safe_grasp", note="所有候选都没通过机械臂检查")
            print("所有候选都没有通过机械臂检查，不执行。", flush=True)
            return 0
        rec.update(chosen_rank=row["rank"], width_mm=plan["width_mm"], chosen_row=row, plan=plan)
        if mode != "plan" and ex.photo_pose() is not None:
            stage("move_home_s", ex.go_home)                  # 回规划起点：候选是从这里规划的（1109 同款）
        result = stage("execute_s", ex.run, plan)
        rec.update(status=result["status"], outcome=result, grip_mm=result.get("grip_mm"), note=result.get("error", ""))
        if mode != "plan":
            stage("return_s", ex.go_home)
        return 0 if result["status"] in ("planned", "hovered", "grasped") else 1
    except KeyboardInterrupt:
        rec.update(status="interrupted")
        print("\n已中断", flush=True)
        if ex.arm is not None:
            ex.arm.stop()
        return 1
    except Exception as exc:                                  # 任何错误都记下来，机械臂交给 finally 里的厂家 end()
        rec.update(status="error", note="%s: %s" % (type(exc).__name__, exc))
        print("任务停止：%s" % exc, flush=True)
        if ex.arm is not None:
            try:
                ex.arm.stop()
            except Exception:
                pass
        return 1
    finally:
        try:
            ex.close()
        except Exception as exc:
            rec["shutdown_error"] = str(exc)
            print("退出处理：%s" % exc, flush=True)
        t["total_s"] = time.perf_counter() - t_all
        rec["timing_s"] = {k: round(v, 3) for k, v in t.items()}
        rep = getattr(getattr(ex, "arm", None), "report", None)
        if rep is not None:
            try:
                rec["arm_report"] = rep()
            except Exception:
                pass
        if rec.get("run_dir"):
            Path(rec["run_dir"], "08_arm.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float),
                                                         encoding="utf-8")
        write_arm_log(rec, t)
        print("结果：%s%s | 耗时 %s" % (rec["status"], ("（%s）" % rec["note"]) if rec.get("note") else "",
                                       " ".join("%s %.2f" % (k[:-2], v) for k, v in t.items())), flush=True)
        if rec.get("run_dir"):
            print("记录：%s/08_arm.json，%s" % (rec["run_dir"], ARM_LOG), flush=True)


def choose_ik_only(ex, rows, plane):
    """2026-11-14 user: no limits on the candidate choice; a candidate is skipped only when it has no IK.

    In the network's order, the first candidate whose needed poses all have a joint solution inside the joint
    limits (vendor solve_ik from the planning start plus random restarts, RebotOfficialArm.ik_solutions) is
    taken: approach (hover with skip_pregrasp) needs the grasp pose only; a full grasp needs grasp, pre-grasp
    (approach_mm back along the fingers) and lift (lift_mm up). Both finger orders (0/180 deg about the
    approach) are tried; the one with the smaller joint change to the first pose wins. No trajectory,
    workspace, table, width or collision checks; the opening is only clamped into the gripper's range."""
    import numpy as np
    from robot.executor import Rz_deg
    from robot.hans_arm import T_to_pose
    cfg = ex.cfg
    m, g2t, g = cfg["motion"], cfg["grasp_to_tool"], cfg["gripper"]
    up, _ = ex.table_in_base(plane)
    ref = list(ex.plan_start())
    needed = ("grasp",) if ex.mode == "hover" and m.get("skip_pregrasp") else ("grasp", "pre", "lift")
    names = dict(grasp="抓取", pre="预抓取", lift="抬起")
    report = []
    for r in rows:
        T_cg = np.asarray(r["camera_frame"]["T_cam_from_grasp"], float).copy()
        T_cg[:3, 3] *= 1000.0
        T_bg = ex.T_base_cam @ T_cg
        best, why = None, "抓取点没有逆解"
        for flip in (0.0, 180.0):
            T_gt = np.eye(4)
            T_gt[:3, :3] = Rz_deg(g2t["closing_axis_rz_deg"] + flip)
            T_gt[:3, 3] = [0, 0, g2t["approach_offset_mm"]]
            T = T_bg @ T_gt
            Tpre, Tlift, Thov = T.copy(), T.copy(), T.copy()
            Tpre[:3, 3] -= m["approach_mm"] * T[:3, 2]
            Tlift[:3, 3] += m["lift_mm"] * up
            Thov[:3, 3] -= m["hover_stop_short_mm"] * T[:3, 2]
            poses = dict(pre=T_to_pose(Tpre), grasp=T_to_pose(T), lift=T_to_pose(Tlift), hover=T_to_pose(Thov))
            joints, seed, ok = {}, ref, True
            for k in needed:
                sols = ex.arm.ik_solutions(poses[k], [seed])
                if not sols:
                    ok, why = False, "%s点没有逆解" % names[k]
                    break
                joints[k] = sols[0].tolist()
                seed = joints[k]
            if not ok:
                continue
            for k in ("pre", "lift", "hover"):
                joints.setdefault(k, joints["grasp"])
            first = joints["grasp"] if needed == ("grasp",) else joints["pre"]
            cost = max(abs(a - b) for a, b in zip(first, ref))
            if best is None or cost < best["cost"]:
                best = dict(flip_deg=flip, poses=poses, joints=joints, cost=cost)
        report.append(dict(rank=r["rank"], object=r.get("object"), valid=r.get("valid"), result="ok" if best else why))
        if best is not None:
            w = min(max(float(r["jaw_width_mm"]), float(g["min_open_mm"])), float(ex.max_open_mm))
            best.update(width_mm=w, min_finger_height_mm=None, raised_mm=0.0, up_base=up.tolist(), rank=r.get("rank"),
                        object=r.get("object"))
            return r, best, report
    return None, None, report


def write_arm_log(rec, t):
    ARM_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not ARM_LOG.exists()
    row = {k: rec.get(k, "") for k in ARM_COLS}
    for k in ARM_COLS:
        if k.endswith("_s"):
            row[k] = "%.3f" % t.get(k, 0.0)
    row["run_id"] = rec.get("run_id", time.strftime("%Y%m%d_%H%M%S") + "_novision")
    row["note"] = str(rec.get("note", "")).replace("\t", " ").replace("\n", " ")[:200]
    with open(ARM_LOG, "a", encoding="utf-8") as f:
        if new:
            f.write("\t".join(ARM_COLS) + "\n")
        f.write("\t".join(str(row[k]) for k in ARM_COLS) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

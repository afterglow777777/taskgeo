"""run(): Python version of run_all.sh. Every stage resumes from its receipts, so `run` can be
started again after any interruption. Stages: preflight -> verify config -> grasp -> verify data
-> fingertip (tip) -> verify data -> train -> verify model. Generation stages are retried
(sleep n x 120 s), every stage runs under cost_meter.py and is booked in cost_ledger.jsonl.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from .config import TrainConfig

PKG_ROOT = Path(__file__).resolve().parents[1]
METER = "taskgeo_multitask_contact_demo_20261008_01a101bd/runtime/cost_meter.py"
NON_PERSISTENT_FS = {"overlay", "tmpfs", "ramfs", "devtmpfs", "squashfs", "aufs"}


def read(p):
    return json.loads(Path(p).read_bytes().decode("utf-8-sig"))


def _env():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(PKG_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


class Chain:
    def __init__(self, ws, python=None):
        self.ws = Path(ws).resolve()
        self.rec = read(self.ws / "WORKSPACE.json")
        self.cfg = TrainConfig.from_json(self.rec["config"])
        self.tag = self.rec["tag"]
        self.GR, self.ME = self.ws / self.rec["grasp_dir"], self.ws / self.rec["merged_dir"]
        self.py = python or sys.executable
        self.status = self.ws / "CHAIN_STATUS.txt"

    def say(self, msg):
        line = "%s %s" % (time.strftime("%F %T"), msg)
        print(line, flush=True)
        with self.status.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ------------------------------------------------------------------ checks
    def check_disk(self, allow_nonpersistent=False):
        real = os.path.realpath(str(self.ws))
        problems = []
        if real.startswith(("/tmp/", "/dev/shm/", "/var/tmp/")):
            problems.append("workspace is under a temporary directory: " + real)
        best, fstype = "", None
        try:
            for line in Path("/proc/mounts").read_text().splitlines():
                parts = line.split()
                mnt = parts[1].replace("\\040", " ")
                if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
                    best, fstype = mnt, parts[2]
        except OSError:
            pass
        if fstype in NON_PERSISTENT_FS:
            problems.append("workspace is on %s (%s): use a persistent data volume to preserve generated data and checkpoints" % (best, fstype))
        if problems and not allow_nonpersistent:
            raise SystemExit("DISK CHECK FAILED\n  " + "\n  ".join(problems) +
                             "\n  (if you are sure the disk survives restarts, pass --allow-nonpersistent)")
        for p in problems:
            self.say("WARNING " + p)
        free = shutil.disk_usage(str(self.ws)).free / 2 ** 30
        need = self.cfg.disk_need_gb(grasp_done=(self.GR / "evidence/grasp_stage_complete.json").exists(),
                                     tip_done=(self.ME / "GENERATION_COMPLETE.json").exists())
        if free < need:
            raise SystemExit("DISK CHECK FAILED: %.1f GB free on %s, need %.1f GB for the remaining stages "
                             "(estimate from the base count +20%%; set min_free_gb to override)" % (free, best or real, need))
        return dict(mount=best, fstype=fstype, free_gb=round(free, 1), required_gb=round(need, 2))

    def check_env(self):
        code = r"""
import json, sys
out = dict(python=sys.version.split()[0])
import numpy, scipy
out.update(numpy=numpy.__version__, scipy=scipy.__version__)
for m in ('skimage', 'trimesh'):
    __import__(m)
import torch
out.update(torch=torch.__version__, cuda=torch.version.cuda, cuda_ok=torch.cuda.is_available())
if out['cuda_ok']:
    a = torch.ones(64, 64).cuda()
    out['matmul_ok'] = float((a @ a).sum()) == 64 ** 3
    p = torch.cuda.get_device_properties(0)
    out.update(gpu=p.name, gpu_gb=round(p.total_memory / 2 ** 30, 1))
if WARP:
    import warp as wp
    wp.config.quiet = True
    wp.init()
    out.update(warp=wp.__version__, warp_cuda_devices=wp.get_cuda_device_count())
print(json.dumps(out))
""".replace("WARP", "True" if self.cfg.gpu_field else "False")
        p = subprocess.run([self.py, "-c", code], capture_output=True, text=True, env=_env())
        if p.returncode:
            raise SystemExit("ENV CHECK FAILED (run `bash %s/env_setup.sh` with PY=%s):\n%s"
                             % (self.ws, self.py, p.stderr[-3000:]))
        info = json.loads(p.stdout.strip().splitlines()[-1])
        bad = []
        if not info.get("cuda_ok") or not info.get("matmul_ok"):
            bad.append("torch cannot use the GPU (env_setup.sh installs the CUDA 12.8 build)")
        if self.cfg.gpu_field and not info.get("warp_cuda_devices"):
            bad.append("warp sees no CUDA device; set gpu_field=False or fix warp-lang")
        if bad:
            raise SystemExit("ENV CHECK FAILED: " + "; ".join(bad) + "\n" + json.dumps(info))
        for k, v in (("numpy", "1.26.4"), ("scipy", "1.13.1")):
            if info[k] != v:
                self.say("WARNING %s %s differs from the formal run (%s); env_setup.sh pins it" % (k, info[k], v))
        if info.get("gpu_gb", 0) < 24:
            self.say("WARNING GPU has %.0f GB; train_only.py admits training only with >= 24 GB free" % info.get("gpu_gb", 0))
        if not shutil.which("nvidia-smi"):
            self.say("WARNING nvidia-smi not found: the cost ledger will have no GPU energy")
        return info

    # ------------------------------------------------------------------ stages
    def metered(self, name, kind, cmd, cwd, count_dir=None, note=""):
        full = [self.py, "-B", str(self.ws / METER), "run", "--tag", "%s_%s" % (self.tag, name), "--kind", kind,
                "--ledger", str(self.ws / "cost_ledger.jsonl"), "--note", note or name]
        if count_dir:
            full += ["--count-dir", str(count_dir)]
        full += ["--"] + cmd
        with (self.ws / ("logs_%s.log" % name.split("_try")[0])).open("ab") as log:
            return subprocess.call(full, cwd=str(cwd), env=_env(), stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL)

    def retry(self, name, cwd, fail, cmd, kind="generate", count_dir=None):
        for n in range(1, self.cfg.retries + 1):
            self.say("start %s try %d" % (name, n))
            if self.metered("%s_try%d" % (name, n), kind, cmd, cwd, count_dir) == 0:
                self.say("done %s" % name)
                return
            self.say("failed %s try %d" % (name, n))
            if fail and (cwd / fail).exists():
                (cwd / fail).rename(cwd / ("%s.try%d" % (fail, n)))
            if n < self.cfg.retries:
                time.sleep(n * 120)
        self.say("giving up %s" % name)
        raise SystemExit(1)

    def verify(self, stage, label=None):
        cmd = [self.py, "-B", "-m", "taskgeo_train", "verify", str(self.ws), stage]
        with (self.ws / "logs_verify.log").open("ab") as log:
            rc = subprocess.call(cmd, cwd=str(PKG_ROOT), env=_env(), stdout=log, stderr=subprocess.STDOUT)
        v = self.ws / ("VERIFY_%s.json" % stage)
        if rc or not v.exists() or not read(v)["passed"]:
            self.say("verify %s FAILED (see logs_verify.log and %s)" % (label or stage, v.name))
            raise SystemExit(1)
        r = read(v)
        self.say("verify %s passed %d/%d" % (label or stage, r["n"], r["n"]))

    def run(self, allow_nonpersistent=False, skip_env_check=False, stage="all"):
        if stage not in ("all", "generate", "train"):
            raise ValueError(f"Unknown pipeline stage: {stage}")
        lock = self.ws / "RUN.lock"
        if lock.exists():
            old = read(lock)
            if old.get("host") == socket.gethostname() and _alive(old.get("pid")):
                raise SystemExit("another run is active (pid %s); use `status`" % old["pid"])
        lock.write_text(json.dumps(dict(pid=os.getpid(), host=socket.gethostname(), start=time.time())))
        try:
            self._run(allow_nonpersistent, skip_env_check, stage)
        finally:
            lock.unlink()

    def _run(self, allow_nonpersistent, skip_env_check, stage):
        GR, ME, py = self.GR, self.ME, self.py
        grasp_receipt = GR / "evidence/grasp_stage_complete.json"
        tip_receipt = ME / "GENERATION_COMPLETE.json"
        if stage == "train" and not (grasp_receipt.exists() and tip_receipt.exists()):
            raise SystemExit("Run --stage generate and verify data before training.")
        self.say("chain start %s (python %s, stage %s)" % (self.ws, py, stage))
        pre = dict(disk=self.check_disk(allow_nonpersistent), time=time.strftime("%F %T"),
                   config_changes_from_default=self.cfg.changes_from_default())
        if not skip_env_check:
            pre["env"] = self.check_env()
        with (self.ws / "PREFLIGHT.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(pre, ensure_ascii=False) + "\n")
        self.say("preflight ok: %s" % json.dumps(pre, ensure_ascii=False))
        self.verify("config")
        if stage != "train":
            if not grasp_receipt.exists():
                self.retry("grasp", GR, None, [py, "-B", "-u", "ops/grasp_stage.py"], count_dir=GR / "data/train")
            self.verify("data", "grasp data")
            if not tip_receipt.exists():
                self.retry("tip", ME, "GENERATION_FAILED_FULLCPU.json", [py, "-B", "-u", "-m", "ops.generate_full_cpu"],
                           count_dir=ME / "tip_bases")
        self.verify("data", "tip data")
        if stage == "generate":
            self.say("DATA READY")
            return
        if not (ME / "COMPLETE.json").exists():
            self.say("start train")
            if self.metered("train", "train", [py, "-B", "-u", "-m", "ops.train_only"], ME):
                self.say("train FAILED (see logs_train.log)")
                raise SystemExit(1)
            self.say("done train")
        self.verify("model")
        self.summary()
        self.say("ALL DONE")

    def summary(self):
        rows = []
        led = self.ws / "cost_ledger.jsonl"
        if led.exists():
            rows = [json.loads(l) for l in led.read_text(encoding="utf-8").splitlines() if l.strip()]
        tot = {}
        for r in rows:
            stage = r["tag"][len(self.tag) + 1:].split("_try")[0]
            t = tot.setdefault(stage, dict(wall_h=0.0, cpu_h=0.0, gpu_h=0.0, gpu_kwh=0.0, runs=0))
            t["runs"] += 1
            for k, src in (("wall_h", "wall_h"), ("cpu_h", "cpu_h"), ("gpu_h", "gpu_h"), ("gpu_kwh", "gpu_energy_kwh_measured")):
                t[k] += r.get(src) or 0.0
        out = dict(workspace=str(self.ws), finished=time.strftime("%F %T"), model=str(self.ME / "training_run/rich30/final.pt"),
                   train_plan=str(self.ME / "TRAIN_PLAN.json"), cost_by_stage=tot,
                   verify={s: read(self.ws / ("VERIFY_%s.json" % s))["passed"] for s in ("config", "data", "model")},
                   config_changes_from_default=self.cfg.changes_from_default())
        (self.ws / "RUN_SUMMARY.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        subprocess.call([self.py, "-B", str(self.ws / METER), "report", "--ledger", str(led), "--md",
                         str(self.ws / "COST_REPORT.md")], env=_env())


def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def run(ws, python=None, background=False, allow_nonpersistent=False, skip_env_check=False, stage="all"):
    ws = Path(ws).resolve()
    if not background:
        Chain(ws, python).run(allow_nonpersistent, skip_env_check, stage)
        return
    cmd = [sys.executable, "-B", "-m", "taskgeo_train", "run", str(ws), "--foreground", "--stage", stage]
    if python:
        cmd += ["--python", python]
    if allow_nonpersistent:
        cmd.append("--allow-nonpersistent")
    if skip_env_check:
        cmd.append("--skip-env-check")
    out = (ws / "chain.out").open("ab")
    p = subprocess.Popen(cmd, cwd=str(PKG_ROOT), env=_env(), stdout=out, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    print("started pid %d; the chain keeps running after you log out.\n"
          "  progress : python -m taskgeo_train status %s\n"
          "  live log : tail -f %s/CHAIN_STATUS.txt %s/chain.out" % (p.pid, ws, ws, ws))


def status(ws):
    ws = Path(ws).resolve()
    rec = read(ws / "WORKSPACE.json")
    GR, ME = ws / rec["grasp_dir"], ws / rec["merged_dir"]
    print("workspace", ws, "| gripper", rec["tag"], "| config changes", rec["config_changes_from_default"] or "none")
    lock = ws / "RUN.lock"
    if lock.exists():
        l = read(lock)
        print("runner pid %s on %s: %s" % (l["pid"], l["host"], "alive" if _alive(l["pid"]) else "NOT RUNNING (stale lock)"))
    else:
        print("runner: not running")
    st = ws / "CHAIN_STATUS.txt"
    if st.exists():
        print("--- CHAIN_STATUS.txt (last 8)")
        print("\n".join(st.read_text(encoding="utf-8").splitlines()[-8:]))

    def show(title, p, keys=None):
        if p.exists():
            try:
                d = read(p)
                d = {k: d[k] for k in keys if k in d} if keys else d
                print("---", title, json.dumps(d, ensure_ascii=False)[:600])
            except (ValueError, OSError) as e:
                print("---", title, "unreadable:", e)

    show("grasp", GR / "evidence/grasp_generation_status.json",
         ["accepted", "target", "rejected", "running", "crashed", "pairs", "elapsed_s", "eta_h"])
    show("grasp labels done", GR / "evidence/grasp_stage_complete.json")
    show("grasp failure", GR / "evidence/grasp_stage_failure.json")
    for p in sorted(ME.glob("GENERATION_*.json")):
        show("tip " + p.name, p, ["status", "active_workers", "completed", "remaining", "admitted_generation_workers",
                                   "cpu_quota", "error", "updated"])
    for p in sorted(ME.glob("TRAINING*.json")) + [ME / "STATE.json", ME / "COMPLETE.json"]:
        show("train " + p.name, p, ["status", "state", "epoch", "updated", "error"])
    show("train progress", ME / "training_run/rich30/progress.json")
    for s in ("config", "data", "model"):
        show("verify " + s, ws / ("VERIFY_%s.json" % s), ["passed", "n", "failed"])
    show("summary", ws / "RUN_SUMMARY.json", ["finished", "model", "verify", "cost_by_stage"])

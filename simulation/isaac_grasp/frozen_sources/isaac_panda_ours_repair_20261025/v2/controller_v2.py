"""Unattended, resumable controller for Isaac free-Panda realchain v2.

Queue order: phase 0 oracle (V1 physics calibration, 4 datasets x 5 objects), phase 1
pilot (scene 000 of all 64 method/dataset/layout cells), phase 2 full (scenes 001-049).
Total episodes 3200 (+4 oracle jobs).  No result ever gates the next phase (decided by
the main session); everything is recorded for later review.

* Workers: one Isaac process per job, 2 threads each; count grows while the 1-min load
  average is below LOAD_TARGET and RAM/GPU keep a 3 GB / 2 GB reserve (config hot-reload
  from controller_config.json every tick).
* External methods: at most `max_services` RPC services loaded; a service is drained
  after >= 25 jobs if another method is waiting, or when it has no work in the current
  phase.  Ours runs in-process (`ours_mode=inprocess`) or against the resident GPU
  service (`ours_mode=service`).
* Failures: OOM-like worker deaths and service-unavailable exits are retried with
  backoff 30 s -> 2 min -> 8 min (partial output moved aside, never deleted); other
  failures are recorded as invalid episodes.  Service crashes are retried with the same
  backoff before a method is blocked.
* Restart-safe: running jobs whose worker is still alive are adopted; dead ones are
  resolved from their receipts.  Stop: touch PAUSE (no new dispatch) or SIGTERM
  (finish running jobs, then exit).
"""
from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import B, DIRS, F, ISAAC_PYTHON, V2, write_json  # noqa: E402

METHODS = ("ours", "vgn", "graspgen", "graspnet", "equigiga", "contact_graspnet", "economicgrasp", "icgnet")
EXTERNAL = METHODS[1:]
DATASETS = ("egad", "giga", "graspnet", "gso")
LAYOUTS = ("packed", "pile")
SCENES = 50
RPC_SCHEMA = "panda_grasp_planner_rpc_v2"
PORT0 = 48701
OURS_PORT = 48790
SERVICE_GPU_OVERRIDE_MIB = {"graspgen": 8192, "vgn": 2048, "graspnet": 3072}   # v1 measured overrides
BACKOFF_S = (30, 120, 480)
QUANTUM = 25
CONFIG_DEFAULT = dict(max_workers=12, max_ours=2, max_services=2, load_target=16.0, cpu_target_cores=14.0,
                      ours_mode="inprocess",
                      ram_reserve_mib=3072, gpu_reserve_mib=2048, launch_interval_s=20,
                      worker_ram_mib=3500, worker_gpu_mib=800, ours_inproc_ram_mib=7500, ours_inproc_gpu_mib=11500,
                      service_ram_mib=2500, ours_service_gpu_mib=12000, ours_service_ram_mib=7000,
                      timeout_s=2700, ours_service_threads=4, record_video=False)
Q = DIRS["queue"]; RES = DIRS["results"]; SHARED = DIRS["shared"]; SERV = DIRS["services"]


def now():
    return time.time()


def resources():
    try:
        line = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,memory.used",
                                        "--format=csv,noheader,nounits"], text=True, timeout=8).splitlines()[0]
        gfree, gused = (int(x) for x in line.split(","))
        avail = next(int(r.split()[1]) // 1024 for r in Path("/proc/meminfo").read_text().splitlines()
                     if r.startswith("MemAvailable:"))
        cg = Path("/sys/fs/cgroup")
        if (cg / "memory.max").exists() and (cg / "memory.max").read_text().strip() != "max":
            cap = int((cg / "memory.max").read_text()); used = int((cg / "memory.current").read_text())
            stats = dict(r.split() for r in (cg / "memory.stat").read_text().splitlines())
            avail = min(avail, max(0, cap - used + int(stats.get("inactive_file", 0))) // 1048576)
        return dict(gpu_free_mib=gfree, gpu_total_mib=gfree + gused, ram_available_mib=avail,
                    load1=os.getloadavg()[0], cpu_cores_used_60s=CPU.cores())
    except Exception as exc:
        return dict(error=f"{type(exc).__name__}: {exc}")


class _CgroupCPU:
    """Cores actually consumed by this container (cgroup v2 cpu.stat usage_usec), 60 s window.

    The 1-min load average over-counts here: each Isaac process keeps ~100 threads
    runnable (Kit task workers), so load ~16 is reached with only 2-3 workers while
    most of the 16-core quota is idle.  Real usage is the right saturation signal.
    """

    def __init__(self):
        self.samples = []

    def _usage(self):
        for row in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
            if row.startswith("usage_usec"):
                return int(row.split()[1]) / 1e6
        raise RuntimeError("cgroup cpu.stat lacks usage_usec")

    def cores(self):
        t = time.time()
        self.samples.append((t, self._usage()))
        self.samples = [s for s in self.samples if t - s[0] <= 65] or self.samples[-1:]
        (t0, u0), (t1, u1) = self.samples[0], self.samples[-1]
        return (u1 - u0) / (t1 - t0) if t1 - t0 >= 5 else None


CPU = _CgroupCPU()


def alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


class Controller:
    def __init__(self):
        Q.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
        SHARED.mkdir(parents=True, exist_ok=True); SERV.mkdir(parents=True, exist_ok=True)
        import fcntl
        self.lock = (Q / "controller.lock").open("a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.db = sqlite3.connect(Q / "queue.sqlite"); self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, phase INTEGER, kind TEXT, method TEXT, "
                        "dataset TEXT, layout TEXT, scene INTEGER, status TEXT DEFAULT 'pending', tries INTEGER DEFAULT 0, "
                        "not_before REAL DEFAULT 0, pid INTEGER, started REAL, finished REAL, log TEXT, error TEXT)")
        rows = [(f"oracle/{d}", 0, "oracle", "oracle", d, "single", 0) for d in DATASETS]
        rows += [(f"{m}/{d}/{l}/{s:03d}", 1 if s == 0 else 2, "episode", m, d, l, s)
                 for s in range(SCENES) for d in DATASETS for l in LAYOUTS for m in METHODS]
        self.db.executemany("INSERT OR IGNORE INTO jobs(id,phase,kind,method,dataset,layout,scene) VALUES(?,?,?,?,?,?,?)", rows)
        self.db.commit()
        key = Q / "rpc.authkey"
        if not key.exists():
            with key.open("xb") as s:
                s.write(os.urandom(32))
            key.chmod(0o600)
        self.key_file = key; self.key = key.read_bytes()
        self.ports = {m: PORT0 + i for i, m in enumerate(EXTERNAL)}
        self.services = {}   # method -> dict(process|pid, status, started, served, draining)
        self.active = {}     # job id -> dict(process|None, pid, row)
        self.faults = self._load("SERVICE_FAULTS.json", {})
        self.blocked = self._load("METHOD_BLOCKED.json", {})
        self.stopping = False
        self.last_launch = 0.0
        self.cfg = dict(CONFIG_DEFAULT)
        self._reconcile()

    # ---------------------------------------------------------------- helpers
    def _load(self, name, default):
        p = Q / name
        return json.loads(p.read_text()) if p.exists() else default

    def _save(self, name, value):
        write_json(Q / name, value)

    def event(self, kind, **kw):
        line = json.dumps(dict(time=now(), event=kind, **kw), default=str) + "\n"
        with (Q / "events.jsonl").open("a") as s:
            s.write(line)
        print(line, end="", flush=True)

    def reload_config(self):
        p = Q / "controller_config.json"
        if not p.exists():
            write_json(p, CONFIG_DEFAULT)
        try:
            self.cfg = dict(CONFIG_DEFAULT, **json.loads(p.read_text()))
        except (OSError, ValueError) as exc:
            self.event("config_error", error=str(exc))

    def out_dir(self, row):
        if row["kind"] == "oracle":
            return RES / "oracle" / row["dataset"]
        return RES / "episodes" / row["method"] / row["dataset"] / row["layout"] / f"{row['scene']:03d}"

    def set(self, jid, **kw):
        cols = ",".join(f"{k}=?" for k in kw)
        self.db.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*kw.values(), jid)); self.db.commit()

    def move_aside(self, row, tag):
        out = self.out_dir(row)
        if out.exists():
            dest = RES / "_retries" / f"{row['id'].replace('/', '__')}__{tag}_{int(now())}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(out), str(dest))
            return str(dest)
        return None

    # ---------------------------------------------------------------- reconcile/adopt
    def _reconcile(self):
        for row in self.db.execute("SELECT * FROM jobs WHERE status='running'").fetchall():
            if row["pid"] and alive(row["pid"]):
                self.active[row["id"]] = dict(process=None, pid=row["pid"], row=dict(row))
                self.event("adopt_worker", job=row["id"], pid=row["pid"])
            else:
                self._finish(dict(row), None)
        for m, info in self._load("SERVICES.json", {}).items():
            if info.get("pid") and alive(info["pid"]):
                if self._ping(m):
                    self.services[m] = dict(process=None, pid=info["pid"], status="ready", started=info.get("started", now()),
                                            served=info.get("served", 0), draining=False)
                    self.event("adopt_service", method=m, pid=info["pid"])
                else:
                    try:
                        os.killpg(info["pid"], signal.SIGTERM)
                    except OSError:
                        pass

    # ---------------------------------------------------------------- job completion
    def _classify(self, row, code):
        out = self.out_dir(row)
        receipt = out / "paired_episode.json"
        log = Path(row["log"]) if row.get("log") else None
        text = ""
        if log and log.exists():
            with log.open("rb") as s:
                s.seek(max(0, log.stat().st_size - 200000))
                text = s.read().decode("utf-8", "replace")
        halt = out / "HALT.json"
        if code == 75 or (halt.exists() and json.loads(halt.read_text()).get("retryable_service_unavailable")):
            return "retry", "service_unavailable"
        oom = code in (-9, 137) or any(s in text for s in ("CUDA out of memory", "OutOfMemoryError", "MemoryError",
                                                           "std::bad_alloc", "Cannot allocate memory"))
        if oom:
            return "retry", f"oom_or_kill(exit={code})"
        if receipt.exists():
            try:
                data = json.loads(receipt.read_text())
            except ValueError as exc:
                return "invalid", f"malformed receipt: {exc}"
            if data.get("valid") is True and data.get("stop_reason") and code in (0, None):
                return "complete", None
            return "invalid", f"exit={code} invalid_reason={data.get('invalid_reason')}"
        if code is None or code in (124, -15, 143):
            return "retry", f"interrupted_or_timeout(exit={code})"
        return "invalid", f"worker exit {code} without receipt; see {log}"

    def _finish(self, row, code):
        status, error = self._classify(row, code)
        if status == "retry":
            tries = int(row["tries"] or 0) + 1
            if tries > len(BACKOFF_S):
                status, error = "invalid", f"retries exhausted: {error}"
            else:
                moved = self.move_aside(row, f"try{tries}")
                self.set(row["id"], status="pending", tries=tries, not_before=now() + BACKOFF_S[tries - 1],
                         pid=None, error=f"{error}; moved={moved}")
                self.event("job_retry", job=row["id"], tries=tries, error=error, backoff_s=BACKOFF_S[tries - 1])
                return
        self.set(row["id"], status=status, finished=now(), pid=None, error=error)
        self.event("job_finish", job=row["id"], status=status, error=error, exit=code)

    def reap(self):
        for jid, a in list(self.active.items()):
            if a["process"] is not None:
                code = a["process"].poll()
                if code is None:
                    continue
            else:
                if alive(a["pid"]):
                    continue
                code = None
            row = dict(self.db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())
            self._finish(row, code)
            del self.active[jid]

    # ---------------------------------------------------------------- services
    def _ping(self, method):
        port = OURS_PORT if method == "ours" else self.ports[method]
        prior = socket.getdefaulttimeout(); socket.setdefaulttimeout(4)
        try:
            c = Client(("127.0.0.1", port), authkey=self.key)
            try:
                c.send({"schema": RPC_SCHEMA, "cmd": "ping", "method": method} if method != "ours" else {"cmd": "ping"})
                if not c.poll(4):
                    return False
                ans = c.recv()
                return isinstance(ans, dict) and ans.get("ok") is True
            finally:
                c.close()
        except (OSError, EOFError, ConnectionError):
            return False
        finally:
            socket.setdefaulttimeout(prior)

    def _registry(self, method):
        return json.loads((B / "config" / "methods" / f"{method}.json").read_text())

    def service_gpu(self, method):
        if method == "ours":
            return self.cfg["ours_service_gpu_mib"]
        reg = self._registry(method)
        return SERVICE_GPU_OVERRIDE_MIB.get(method, int(reg.get("gpu_memory_mib", reg.get("gpu_memory_mib_estimate", 2048))))

    def launch_service(self, method):
        if method == "ours":
            out = SERV / "ours" / f"run_{int(now())}"
            cmd = [ISAAC_PYTHON, "-B", str(V2 / "ours_service_v2.py"), "--port", str(OURS_PORT),
                   "--authkey-file", str(self.key_file), "--out", str(out), "--threads", str(self.cfg["ours_service_threads"]),
                   "--model-frame", str(self.cfg.get("ours_model_frame", "v22"))]
            env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(self.cfg["ours_service_threads"]))
            cwd = str(V2); timeout = 900
        else:
            reg = self._registry(method)
            subs = {"port": str(self.ports[method]), "authkey_file": str(self.key_file), "root": str(B)}
            cmd = [str(x).format(**subs) for x in reg["command"]]
            if "--out" in cmd:
                out = SERV / method
                if "--legacy-adapter" in cmd:
                    adapter = Path(cmd[cmd.index("--legacy-adapter") + 1]).resolve()
                    out = adapter.parent / "services" / "free_panda_realchain_v2" / method
                out.mkdir(parents=True, exist_ok=True)
                cmd[cmd.index("--out") + 1] = str(out)
            env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            env.update({k: str(v).format(**subs) for k, v in reg.get("env", {}).items()})
            cwd = reg.get("cwd", str(B)); timeout = reg.get("startup_timeout_s", 900)
        log = Q / f"service_{method}.log"
        with log.open("ab", buffering=0) as s:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=s, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        self.services[method] = dict(process=proc, pid=proc.pid, status="loading", started=now(), served=0,
                                     draining=False, timeout=timeout)
        self.event("service_start", method=method, pid=proc.pid)

    def stop_service(self, method, reason):
        s = self.services.pop(method)
        try:
            os.killpg(s["pid"], signal.SIGTERM)
        except OSError:
            pass
        if s["process"] is not None:
            try:
                s["process"].wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(s["pid"], signal.SIGKILL)
        self.event("service_stop", method=method, pid=s["pid"], reason=reason, served=s["served"])

    def service_failed(self, method, why):
        f = self.faults.setdefault(method, dict(failures=0))
        f["failures"] += 1
        f["not_before"] = now() + BACKOFF_S[min(f["failures"], len(BACKOFF_S)) - 1]
        f["last_error"] = why
        self._save("SERVICE_FAULTS.json", self.faults)
        self.event("service_failed", method=method, failures=f["failures"], error=why)
        if f["failures"] > len(BACKOFF_S):
            self.blocked[method] = why
            self._save("METHOD_BLOCKED.json", self.blocked)
            self.event("method_blocked", method=method, error=why)

    def refresh_services(self):
        for m, s in list(self.services.items()):
            dead = (s["process"].poll() is not None) if s["process"] is not None else not alive(s["pid"])
            if dead:
                self.services.pop(m)
                self.service_failed(m, f"service exited ({s['process'].returncode if s['process'] else 'adopted'})")
                continue
            if s["status"] == "loading":
                if self._ping(m):
                    s["status"] = "ready"
                    self.faults.pop(m, None); self._save("SERVICE_FAULTS.json", self.faults)
                    self.event("service_ready", method=m, load_s=now() - s["started"])
                elif now() - s["started"] > s.get("timeout", 900):
                    self.stop_service(m, "startup timeout")
                    self.service_failed(m, "startup timeout")
        self._save("SERVICES.json", {m: dict(pid=s["pid"], status=s["status"], started=s["started"], served=s["served"])
                                     for m, s in self.services.items()})

    # ---------------------------------------------------------------- dispatch
    def pending(self):
        t = now()
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM jobs WHERE status='pending' AND not_before<=? ORDER BY phase,scene,dataset,layout,method", (t,))
            if r["method"] not in self.blocked]

    def can_fit(self, res, ram, gpu):
        # Processes launched in the last 3 min may not have allocated yet: count their budget.
        t = now()
        pr = sum(a.get("need", (0, 0))[0] for a in self.active.values() if t - a.get("t0", 0) < 180)
        pg = sum(a.get("need", (0, 0))[1] for a in self.active.values() if t - a.get("t0", 0) < 180)
        for m, s in self.services.items():
            if s["status"] == "loading":
                pg += self.service_gpu(m); pr += self.cfg["service_ram_mib"]
        return ("error" not in res and res["ram_available_mib"] - pr >= ram + self.cfg["ram_reserve_mib"] and
                res["gpu_free_mib"] - pg >= gpu + self.cfg["gpu_reserve_mib"])

    def manage_services(self, pend, res):
        g = min((r["phase"] for r in pend), default=None)
        by_method = {}
        for r in pend:
            by_method.setdefault(r["method"], []).append(r["phase"])
        # Ours service lifecycle
        if self.cfg["ours_mode"] == "service" and "ours" not in self.services and "ours" not in self.blocked\
                and now() >= self.faults.get("ours", {}).get("not_before", 0) and\
                self.can_fit(res, self.cfg["ours_service_ram_mib"], self.cfg["ours_service_gpu_mib"]):
            self.launch_service("ours")
        ext = {m: s for m, s in self.services.items() if m != "ours"}
        waiting = [m for m in EXTERNAL if m in by_method and m not in ext and m not in self.blocked
                   and now() >= self.faults.get(m, {}).get("not_before", 0)]
        waiting_now = [m for m in waiting if g is not None and min(by_method[m]) <= g]
        for m, s in ext.items():
            if s["status"] != "ready":
                continue
            busy = any(a["row"]["method"] == m for a in self.active.values())
            has = m in by_method
            # Phases are a priority order, not a barrier: a loaded service keeps serving its
            # later-phase jobs; it is rotated out only after a full quantum when another
            # method is waiting (waiting methods are loaded lowest-phase first).
            s["draining"] = (not has) or (bool(waiting) and s["served"] >= QUANTUM)
            if s["draining"] and not busy:
                self.stop_service(m, "drained")
        ext = {m: s for m, s in self.services.items() if m != "ours"}
        if len(ext) < self.cfg["max_services"] and waiting and not any(s["status"] == "loading" for s in ext.values()):
            choice = sorted(waiting, key=lambda m: (min(by_method[m]), -len(by_method[m]), EXTERNAL.index(m)))[0]
            if self.can_fit(res, self.cfg["service_ram_mib"], self.service_gpu(choice)):
                self.launch_service(choice)

    def dispatch(self, pend, res):
        if self.stopping or (Q / "PAUSE").exists() or "error" in res:
            return
        if len(self.active) >= self.cfg["max_workers"] or now() - self.last_launch < self.cfg["launch_interval_s"]:
            return
        cores = res.get("cpu_cores_used_60s")
        if self.active and (cores is None or cores >= self.cfg["cpu_target_cores"]):
            return
        n_ours = sum(a["row"]["method"] == "ours" for a in self.active.values())
        busy_scenes = {(a["row"]["dataset"], a["row"]["layout"], a["row"]["scene"]) for a in self.active.values()}
        for r in pend:
            # GraspNet-1B meshes (up to 9e5 faces each) make those workers far larger.
            extra_ram = int(self.cfg.get("dataset_extra_ram_mib", {}).get(r["dataset"], 0))
            if r["kind"] == "oracle":
                need = (self.cfg["worker_ram_mib"] + extra_ram, self.cfg["worker_gpu_mib"])
            elif r["method"] == "ours":
                if n_ours >= self.cfg["max_ours"]:
                    continue
                if self.cfg["ours_mode"] == "service":
                    s = self.services.get("ours")
                    if s is None or s["status"] != "ready":
                        continue
                    need = (self.cfg["worker_ram_mib"], self.cfg["worker_gpu_mib"])
                else:
                    need = (self.cfg["ours_inproc_ram_mib"], self.cfg["ours_inproc_gpu_mib"])
            else:
                s = self.services.get(r["method"])
                if s is None or s["status"] != "ready" or s["draining"]:
                    continue
                need = (self.cfg["worker_ram_mib"], self.cfg["worker_gpu_mib"])
            need = (need[0] + (extra_ram if r["kind"] != "oracle" else 0), need[1])
            # The first observation of a scene is shared; avoid two concurrent creators.
            key = (r["dataset"], r["layout"], r["scene"])
            if r["kind"] == "episode" and key in busy_scenes and not (SHARED / r["dataset"] / r["layout"] /
                                                                      f"{r['scene']:03d}" / "observation.json").exists():
                continue
            if not self.can_fit(res, *need):
                continue
            self.launch(r, need)
            return

    def launch(self, r, need=(0, 0)):
        out = self.out_dir(r)
        if out.exists():
            self.move_aside(r, "stale")
        logdir = Q / "logs"; logdir.mkdir(exist_ok=True)
        log = logdir / f"{r['id'].replace('/', '__')}__{int(now())}.log"
        common = ["timeout", "--signal=TERM", "--kill-after=15s", f"{int(self.cfg['timeout_s'])}s", ISAAC_PYTHON, "-B"]
        if r["kind"] == "oracle":
            cmd = common + [str(V2 / "oracle_v2.py"), "--dataset", r["dataset"], "--output", str(out),
                            "--device", "cuda:0", "--headless"]
            if self.cfg.get("record_video", False):
                cmd.append("--record-video")
        else:
            cmd = common + [str(V2 / "run_scene_v2.py"), "--snapshot",
                            str(B / "scene_bank/snapshots" / r["dataset"] / r["layout"] / f"scene_{r['scene']:03d}.json"),
                            "--output", str(out), "--method", r["method"], "--shared-observations-root", str(SHARED),
                            "--events-file", str(Q / "scene_events.jsonl"), "--device", "cuda:0", "--headless",
                            "--threads", "2", "--planner-authkey-file", str(self.key_file)]
            # Video only when explicitly enabled (user 2026-10-25: no per-scene video).
            if r["scene"] == 0 and self.cfg.get("record_video", False):
                cmd.append("--record-video")
            if r["method"] == "ours":
                cmd += ["--ours-mode", self.cfg["ours_mode"], "--ours-port", str(OURS_PORT)]
            else:
                cmd += ["--planner-port", str(self.ports[r["method"]])]
        xdg = Q / "xdg" / f"{r['id'].replace('/', '__')}_{int(now())}"; xdg.mkdir(parents=True, mode=0o700)
        env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   OMNI_KIT_ACCEPT_EULA="YES", OMNI_KIT_ALLOW_ROOT="1", XDG_RUNTIME_DIR=str(xdg),
                   VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json",
                   ISAAC_ASSET_ROOT=f"{_ARTIFACT_ROOT}/legacy_isaac_reproduction_20261023/official_assets")
        with log.open("ab", buffering=0) as s:
            proc = subprocess.Popen(cmd, cwd=str(F), env=env, stdin=subprocess.DEVNULL, stdout=s,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        self.active[r["id"]] = dict(process=proc, pid=proc.pid, row=r, need=tuple(need), t0=now())
        self.set(r["id"], status="running", pid=proc.pid, started=now(), log=str(log))
        if r["method"] in self.services:
            self.services[r["method"]]["served"] += 1
        self.last_launch = now()
        self.event("job_start", job=r["id"], pid=proc.pid)

    # ---------------------------------------------------------------- status
    def status(self, res):
        counts = {}
        for row in self.db.execute("SELECT phase,status,COUNT(*) c FROM jobs GROUP BY phase,status"):
            counts.setdefault(str(row["phase"]), {})[row["status"]] = row["c"]
        data = dict(schema="realchain_v2_status", updated=now(), controller_pid=os.getpid(), config=self.cfg,
                    counts_by_phase=counts, resources=res, blocked=self.blocked, service_faults=self.faults,
                    services={m: dict(pid=s["pid"], status=s["status"], served=s["served"], draining=s["draining"])
                              for m, s in self.services.items()},
                    active=[dict(job=j, pid=a["pid"]) for j, a in self.active.items()],
                    paused=(Q / "PAUSE").exists(), stopping=self.stopping)
        write_json(Q / "STATUS.json", data)
        return data

    def run(self):
        (Q / "controller.pid").write_text(f"{os.getpid()}\n")
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stopping", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stopping", True))
        self.event("controller_start", pid=os.getpid())
        try:
            while True:
                self.reload_config()
                self.reap()
                self.refresh_services()
                res = resources()
                pend = self.pending()
                if not self.stopping:
                    self.manage_services(pend, res)
                    self.dispatch(pend, res)
                self.status(res)
                left = self.db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('pending','running')").fetchone()[0]
                if left == 0 and not self.active:
                    write_json(Q / "COMPLETE.json", self.status(res)); break
                if self.stopping and not self.active:
                    write_json(Q / "STOPPED.json", self.status(res)); break
                time.sleep(5)
        finally:
            for m in list(self.services):
                self.stop_service(m, "controller exit")
            self.db.close()


if __name__ == "__main__":
    Controller().run()

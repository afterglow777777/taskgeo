"""P1 proof: the GPU service reproduces the in-Isaac in-process scores and ranking on one saved frame.

Frame: smoke run ours giga/packed/000, attempt 0 (shared first observation).  The
candidate batch is regenerated with the same deterministic front end and stream seed,
sent to a freshly started ours_service_v2 instance, and compared element by element
with the scoring.json written by the in-process Isaac run.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import F, V2, ISAAC_PYTHON, install_paths, write_json
install_paths()
import numpy as np
from protocol import stream_seed
from ours_clutter_v2 import ClutterFrontend
from ours_client_v2 import OursClient

SMOKE = V2 / "smoke/ours_giga_packed_000"
OUT = V2 / "p1"; OUT.mkdir(exist_ok=True)
PORT = 48791
key_file = F / "realchain_queue_v2/rpc.authkey"

scene = "giga/packed/000"
seed = stream_seed(20261024, scene, 0, "method", "ours")
with np.load(V2 / "smoke/shared/giga/packed/000/observation.npz") as z:
    depth, rgb, K = z["depth_m"], z["rgb_uint8"], z["K"]
fe = ClutterFrontend()
f = fe.generate(depth, dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]), rgb[:, :, ::-1], seed)
ref_front = json.loads((SMOKE / "planning_00/frontend.json").read_text())
assert f["counts"] == ref_front["counts"], (f["counts"], ref_front["counts"])

proc = subprocess.Popen([ISAAC_PYTHON, "-B", str(V2 / "ours_service_v2.py"), "--port", str(PORT), "--authkey-file",
                         str(key_file), "--out", str(OUT / "service"), "--threads", "4"],
                        stdout=(OUT / "service.log").open("w"), stderr=subprocess.STDOUT)
try:
    client = None
    for _ in range(180):
        try:
            client = OursClient(PORT, key_file.read_bytes()); break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("service died; see p1/service.log")
            time.sleep(2)
    t = time.time()
    ans = client.plan(request_id="p1", seed=seed, candidates=f["candidates"], objects=f["objects"],
                      object_points_camera=f["scene"]["pts"], scene_points_camera=f["scene_points_camera"], top_k=60)
    wall = time.time() - t
    ref = json.loads((SMOKE / "planning_00/scoring.json").read_text())
    s_ref, s_new = np.asarray(ref["scores"]), np.asarray(ans["scores"])
    nat_ref = [r["candidate_index"] for r in ref["native"]]
    nat_new = [r["candidate_index"] for r in ans["native"]]
    report = dict(frame=str(SMOKE / "planning_00"), seed=seed, n_candidates=len(s_new),
                  scores_identical=bool(np.array_equal(s_ref, s_new)),
                  max_abs_score_diff=float(np.max(np.abs(s_ref - s_new))) if len(s_new) else 0.0,
                  valid_identical=ref["valid"] == ans["valid"],
                  clutter_order_identical=ref["clutter_order"] == ans["clutter_order"],
                  native_list_identical=nat_ref == nat_new, native_len=len(nat_new),
                  native_scores_identical=[r["score"] for r in ref["native"]] == [r["score"] for r in ans["native"]],
                  object_order_identical=[o.get("order") for o in ref["objects"]] == [o.get("order") for o in ans["objects"]],
                  service_wall_s=wall, service_elapsed_s=ans["service_elapsed_s"],
                  inprocess_isaac_elapsed_s=ref["service_elapsed_s"])
    report["PASS"] = all(report[k] for k in ("scores_identical", "valid_identical", "clutter_order_identical",
                                               "native_list_identical", "native_scores_identical", "object_order_identical"))
    write_json(OUT / "P1_EQUIVALENCE.json", report)
    print(json.dumps(report, indent=1))
    client._request(dict(cmd="shutdown"))
finally:
    time.sleep(2)
    if proc.poll() is None:
        proc.terminate()

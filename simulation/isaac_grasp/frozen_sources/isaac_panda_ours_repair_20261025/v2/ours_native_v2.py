"""Ours with its native Panda candidate proposer (r60c bf32e48e, no retraining), for Isaac.

Ported from the PyBullet SI 'ours' depthpc / list-mode service (weste
pybullet_si_20261024/services/svc_ours_list.py + si_common DEPTHPC_*):
* input: the dense back-projection of the single depth frame (table included), in the
  same 0.3 m VGN workspace the external methods use (world_from_model translation
  (.36, -.15, -.0655); physical table at model z 0.05), cropped to x,y in [0, 0.3],
  z in [0.04, 0.3] (DEPTHPC_XY / DEPTHPC_Z);
* planner: the frozen accelerated R planner, native constants (no panda_contact_origin
  rebase, exactly as the SI service), plan_from_points(size=0.3, camera_extrinsic=E);
* selection: full native ranked list (pregrasp_veto=False), then the planner's own
  pregrasp check (gpu_pregrasp.check_pregrasp, as _veto_walk) in native order, rejected
  rows dropped -- the first survivor is the SI single-grasp answer.  No centroid rule.
* TCP: the native VGN pose N is the planner's nominal TCP; its collision hand is 62 mm
  behind N.  The physical inner-patch centre is C = N + (0.10578 - 0.062) * approach =
  N + 43.78 mm * approach (elfin_panda_frame.native_vgn_to_hand_and_contact, measured
  from the locked finger mesh).  Isaac executes the commanded C exactly; the SI
  PyBullet path instead commanded deep and stopped on contact.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import OURS_MODEL_DIR, NATIVE_TOP_K, install_paths, write_json, json_default  # noqa: E402

install_paths()
import numpy as np  # noqa: E402

SCHEMA = "ours_v2_service_rpc_v1"
WORLD_FROM_MODEL_T = np.array([.36, -.15, -.0655])
DEPTHPC_XY = (0.0, 0.3)
DEPTHPC_Z = (0.04, 0.3)


class NativeOurs:
    def __init__(self, device="cuda:0"):
        from elfin_panda_model import NativePandaModel
        from ours_scorer_v2 import panda_geometry
        self.geometry = panda_geometry()
        self.owner = NativePandaModel(OURS_MODEL_DIR, device, self.geometry, table_crop=False)
        self.planner = self.owner.planner
        self.identity = dict(self.owner.identity, variant="native_panda_proposer_depthpc_list_v1",
                             tcp_mapping="C = N + (contact_hand_z - 0.062) * approach",
                             selection="native ranked list minus native pregrasp veto (SI svc_ours_list)",
                             workspace=dict(world_from_model_t=WORLD_FROM_MODEL_T.tolist(), xy=DEPTHPC_XY, z=DEPTHPC_Z))

    def _native_constants_ok(self):
        import panda_collision_check as pc
        import panda_contact as ct
        if not (pc.TCP_BODY_Z_M == ct.TCP_BODY_Z_M == .022):
            raise RuntimeError("native planner must run with its unrebased constants")

    def plan(self, request):
        import torch
        import compact_patch_planner as cpp
        from elfin_panda_frame import native_vgn_to_hand_and_contact
        t0 = time.perf_counter()
        self._native_constants_ok()
        seed = int(request["seed"])
        pts_w = np.asarray(request["points_world_m"], np.float64)
        Twc = np.asarray(request["world_from_camera"], np.float64)
        Twm = np.eye(4); Twm[:3, 3] = WORLD_FROM_MODEL_T
        P = pts_w - WORLD_FROM_MODEL_T
        m = ((P[:, 0] >= DEPTHPC_XY[0]) & (P[:, 0] <= DEPTHPC_XY[1]) & (P[:, 1] >= DEPTHPC_XY[0]) &
             (P[:, 1] <= DEPTHPC_XY[1]) & (P[:, 2] >= DEPTHPC_Z[0]) & (P[:, 2] <= DEPTHPC_Z[1]))
        P = P[m]
        if "prepared_model_points_m" in request:
            # Exact SI plane-v2 points, already derived from this frozen depth.
            from plane_input import digest
            prepared = np.asarray(request["prepared_model_points_m"], np.float64)
            receipt = request["input_receipt"]
            if digest(P) != receipt["cropped_sha256"] or digest(prepared) != receipt["filtered_sha256"]:
                raise ValueError("Prepared input does not match the frozen cropped observation")
            if prepared.ndim != 2 or prepared.shape[1] != 3 or not np.isfinite(prepared).all():
                raise ValueError("Invalid prepared points")
            P = prepared
        E = np.linalg.inv(np.linalg.inv(Twm) @ Twc)          # model -> camera extrinsic
        np.random.seed(seed); torch.manual_seed(seed)
        pl = self.planner
        old = pl.pregrasp_veto
        pl.pregrasp_veto = False
        try:
            gs, scores, secs, diag = pl.plan_from_points(P, size=0.3, camera_extrinsic=E)
        finally:
            pl.pregrasp_veto = old
        if pl.switches.get("veto_gpu"):
            from gpu_pregrasp import check_pregrasp
            veto = lambda g: check_pregrasp(g, P, device=pl.device)["reject"]
        else:
            from panda_collision_check import check_pregrasp
            veto = lambda g: check_pregrasp(g, P)["reject"]
        rows, n_rej, n_wide = [], 0, 0
        veto_audit = []
        for rank, (g, s) in enumerate(zip(gs, scores), 1):
            rejected = bool(veto(g))
            veto_audit.append(dict(model_rank=rank, rejected=rejected, score=float(s), width_m=float(g.width)))
            if rejected:
                n_rej += 1
                continue
            TN = np.eye(4); TN[:3, :3] = g.pose.rotation.as_matrix(); TN[:3, 3] = g.pose.translation
            _hand, TC = native_vgn_to_hand_and_contact(Twm @ TN, self.geometry)
            width = float(g.width)
            if not 0 < width <= self.geometry.max_effective_opening_m:
                n_wide += 1
                continue
            rows.append(dict(native_rank=len(rows) + 1, model_rank=rank, score=float(s), width_m=width,
                             world_from_contact=TC, world_from_native_tcp=Twm @ TN))
            if len(rows) >= NATIVE_TOP_K:
                break
        return dict(native=rows, veto_audit=veto_audit, n_input_points=int(len(P)), n_full_ranked=len(gs), n_veto_rejected=n_rej,
                    n_over_width=n_wide, diag={k: diag.get(k) for k in ("n_proposed", "n_selected", "n_valid", "reason")},
                    identity=self.identity, seed=seed, service_elapsed_s=time.perf_counter() - t0)


def prove(frames, out):
    """Pad triangles at the mapped C pose coincide with the native planner's own pad placement."""
    no = NativeOurs()            # model init installs the native backend import paths
    import panda_contact as ct
    from panda_contact_origin import panda_contact_origin
    from elfin_panda_frame import assert_native_geometry_chain
    from common_v2 import DIRS
    from protocol import stream_seed
    pl = no.planner
    tri_native = [np.asarray(t) for t in ct._pad_triangles()]           # planner frame, origin N
    with panda_contact_origin(no.geometry):
        tri_C = [np.asarray(t) for t in ct._pad_triangles()]            # contact frame, origin C
    ct._pad_triangles.cache_clear()
    report = dict(frames=[], native_minus_contact_pad_z_m=float(tri_native[0][..., 1].min() - tri_C[0][..., 1].min()),
                  expected_m=float(no.geometry.contact_tcp_in_hand_m[2] - .062))
    worst = 0.0
    for scene in frames:
        with np.load(DIRS["shared"] / scene / "observation.npz") as z:
            pts, R, eye = z["points_world_m"], z["R"], z["eye"]
        Twc = np.eye(4); Twc[:3, :3] = R; Twc[:3, 3] = eye
        ans = no.plan(dict(seed=stream_seed(20261024, scene, 0, "method", "ours"), points_world_m=pts, world_from_camera=Twc))
        errs = []
        for r in ans["native"][:20]:
            TN, TC = np.asarray(r["world_from_native_tcp"]), np.asarray(r["world_from_contact"])
            # VGN pose (Panda axes, closing +y) -> planner/PGI axes (closing +x): PGI_FROM_PANDA
            from panda_hand import PGI_FROM_PANDA
            RN = TN[:3, :3] @ PGI_FROM_PANDA.T
            nat = np.concatenate([TN[:3, 3] + (np.c_[np.zeros(t.reshape(-1, 2).shape[0]), t.reshape(-1, 2)] @ RN.T) for t in tri_native])
            phy = np.concatenate([TC[:3, 3] + (np.c_[np.zeros(t.reshape(-1, 2).shape[0]), t.reshape(-1, 2)] @ TC[:3, :3].T) for t in tri_C])
            errs.append(float(np.max(np.abs(nat - phy))))
            assert_native_geometry_chain(TN, no.geometry)
        worst = max([worst] + errs)
        report["frames"].append(dict(scene=scene, n_native=len(ans["native"]), checked=len(errs),
                                     pad_vertex_max_abs_m=max(errs) if errs else None,
                                     n_full_ranked=ans["n_full_ranked"], n_veto_rejected=ans["n_veto_rejected"],
                                     n_input_points=ans["n_input_points"], plan_s=ans["service_elapsed_s"]))
    report["PASS"] = bool(worst <= 1e-9 and abs(report["native_minus_contact_pad_z_m"] - report["expected_m"]) <= 1e-9)
    write_json(Path(out) / "TCP_MAPPING.json", report)
    print(json.dumps(report, indent=1))


def serve(port, authkey_file, out):
    import torch
    from multiprocessing.connection import Listener
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    no = NativeOurs()
    identity = dict(no.identity, schema=SCHEMA, pid=os.getpid())
    write_json(out / "identity.json", identity)
    listener = Listener(("127.0.0.1", port), authkey=authkey_file.read_bytes())
    write_json(out / "ready.json", dict(ok=True, pid=os.getpid(), port=port))
    trace = (out / "trace.jsonl").open("a", buffering=1)
    while True:
        conn = listener.accept()
        try:
            req = conn.recv()
            if req.get("cmd") == "ping":
                conn.send(dict(ok=True, schema=SCHEMA, identity=identity))
            elif req.get("cmd") == "shutdown":
                conn.send(dict(ok=True)); break
            else:
                t = time.time()
                try:
                    ans = dict(no.plan(req), ok=True, schema=SCHEMA, request_id=req.get("request_id"))
                except Exception as exc:
                    ans = dict(ok=False, error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
                conn.send(ans)
                trace.write(json.dumps(dict(time=t, request_id=req.get("request_id"), ok=ans["ok"], wall_s=time.time() - t,
                                            n=len(ans.get("native", []))), default=json_default) + "\n")
        except (EOFError, OSError):
            pass
        finally:
            conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int); ap.add_argument("--authkey-file", type=Path); ap.add_argument("--out", type=Path)
    ap.add_argument("--prove", nargs="*")
    a = ap.parse_args()
    if a.prove:
        prove(a.prove, a.out)
    else:
        serve(a.port, a.authkey_file, a.out)

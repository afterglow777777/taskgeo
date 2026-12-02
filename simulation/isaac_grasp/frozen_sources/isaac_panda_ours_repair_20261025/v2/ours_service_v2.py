"""P1: resident GPU service for Ours v2 (one model load, serial batched scoring over RPC).

Each request carries one observation's full candidate batch (up to 5 x 500 clutter
candidates) and is scored in GPU model batches of 64 by the unchanged native planner.
Isaac workers no longer load the 11 GB model themselves.  Requests are served one at a
time (the native planner keeps per-call state and is not re-entrant); concurrent
workers queue on the listener.

Transport: multiprocessing.connection on loopback with a 32-byte authkey file, the same
transport the external method workers use.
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
from common_v2 import install_paths, write_json, json_default  # noqa: E402

install_paths()

SCHEMA = "ours_v2_service_rpc_v1"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--authkey-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model-frame", choices=("v22", "v23"), default=None,
                    help="network frame: v22 contact frame C (default), v23 finger mid-length")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    from multiprocessing.connection import Listener
    from ours_scorer_v2 import ClutterScorer
    args.out.mkdir(parents=True, exist_ok=True)
    authkey = args.authkey_file.read_bytes()
    if len(authkey) < 16:
        raise SystemExit("authkey too short")
    t0 = time.time()
    scorer = ClutterScorer(model_frame=args.model_frame)
    identity = dict(scorer.identity, schema=SCHEMA, pid=os.getpid(), load_s=time.time() - t0,
                    threads=args.threads,
                    cuda_allocated_bytes_after_load=int(torch.cuda.memory_allocated()))
    write_json(args.out / "identity.json", identity)
    listener = Listener(("127.0.0.1", args.port), authkey=authkey)
    write_json(args.out / "ready.json", dict(ok=True, pid=os.getpid(), port=args.port, time=time.time()))
    trace = (args.out / "trace.jsonl").open("a", buffering=1)
    served = 0
    try:
        while True:
            conn = listener.accept()
            try:
                request = conn.recv()
                cmd = request.get("cmd") if isinstance(request, dict) else None
                if cmd == "ping":
                    conn.send(dict(ok=True, schema=SCHEMA, identity=identity, served=served))
                elif cmd == "shutdown":
                    conn.send(dict(ok=True, stopped=True))
                    break
                elif cmd == "plan":
                    t = time.time()
                    try:
                        answer = scorer.plan(request)
                        answer.update(ok=True, schema=SCHEMA, request_id=request.get("request_id"))
                        served += 1
                    except Exception as exc:
                        answer = dict(ok=False, schema=SCHEMA, request_id=request.get("request_id"),
                                      error_type=type(exc).__name__, error=str(exc),
                                      traceback=traceback.format_exc())
                    conn.send(answer)
                    trace.write(json.dumps(dict(time=t, request_id=request.get("request_id"),
                                                ok=answer["ok"], n=len(request.get("candidates", [])),
                                                wall_s=time.time() - t,
                                                error=answer.get("error")), default=json_default) + "\n")
                else:
                    conn.send(dict(ok=False, error="unknown command"))
            except (EOFError, ConnectionError, OSError) as exc:
                trace.write(json.dumps(dict(time=time.time(), transport_error=str(exc))) + "\n")
            finally:
                conn.close()
    finally:
        listener.close()
        trace.close()


if __name__ == "__main__":
    main()

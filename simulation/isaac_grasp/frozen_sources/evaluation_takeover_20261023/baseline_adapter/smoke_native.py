"""One frozen bank observation through one already running native service."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from client import NativeBaselineClient
from server import HERE, EXPECTED


def sha_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("vgn", "graspnet", "neugraspnet", "graspgen"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    if HERE not in output.parents:
        raise ValueError("smoke output must stay in baseline_adapter")
    output.mkdir(parents=True, exist_ok=True)
    bank = json.loads(args.bank.read_text(encoding="utf-8"))
    scene = bank["scenes"][0]
    depth = np.load(args.bank.parent / scene["depth_file"], allow_pickle=False)
    points = np.load(args.bank.parent / scene["cloud_file"], allow_pickle=False)
    if depth.dtype != np.float32 or points.dtype != np.float64:
        raise ValueError("frozen bank dtype differs from expected float32 depth/float64 cloud")
    if sha_array(depth) != scene["initial_depth_sha256"] or sha_array(points) != scene["initial_cloud_sha256"]:
        raise ValueError("frozen bank observation array SHA mismatch")
    key = {"vgn": "vgn_checkpoint", "graspnet": "graspnet_checkpoint",
           "neugraspnet": "neu_checkpoint", "graspgen": "graspgen_generator"}[args.method]
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))["files"][key]["sha256"]
    client = NativeBaselineClient(args.method, args.port, expected)
    call_seed = int(np.random.SeedSequence([0, 0, 0, 99]).generate_state(1)[0])
    answer = client.plan(depth=depth, points=points, K=np.asarray(scene["camera_intrinsic"]),
                         camera_extrinsic=np.asarray(scene["camera_extrinsic"]),
                         size=6 * 0.05, seed=call_seed, request_id=f"bank-round000-{args.method}")
    for index, grasp in enumerate(answer["grasps"]):
        R, t = np.asarray(grasp["R"]), np.asarray(grasp["t"])
        if R.shape != (3, 3) or t.shape != (3,) or not np.isfinite(R).all() or not np.isfinite(t).all() \
                or not np.isfinite(grasp["width"]) or not np.isfinite(grasp["score"]) \
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-3) \
                or not np.isclose(np.linalg.det(R), 1.0, atol=1e-3):
            raise ValueError(f"nonfinite or nonproper native grasp {index}")
    receipt = {"method": args.method, "bank_sha256": hashlib.sha256(args.bank.read_bytes()).hexdigest(),
               "bank_round": 0, "call_seed": call_seed, "identity": client.identity,
               "identity_sha256": client.identity_sha256, "response": answer,
               "n_grasps": len(answer["grasps"]), "first_grasp": answer["grasps"][0] if answer["grasps"] else None}
    target = output / f"smoke_{args.method}.json"
    target.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"method": args.method, "n_grasps": receipt["n_grasps"],
                      "native_plan_s": answer["native_plan_s"],
                      "baseline_perception_s": answer["baseline_perception_s"],
                      "identity_sha256": client.identity_sha256,
                      "response_sha256": answer["response_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()

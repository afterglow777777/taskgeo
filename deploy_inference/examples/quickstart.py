"""Run TaskGeo planning on a saved point cloud in a fresh Python process."""
import argparse
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", choices=("panda", "rgi"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--panda-mesh-dir", type=Path)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--table-z-m", type=float, default=0.05)
    args = parser.parse_args()
    if args.planner == "rgi" and args.geometry is None:
        parser.error("--geometry is required with --planner rgi")
    if args.planner == "panda" and args.calibration is None:
        parser.error("--calibration is required with --planner panda")
    if args.panda_mesh_dir is not None:
        os.environ["TASKGEO_PANDA_MESH_DIR"] = str(args.panda_mesh_dir.resolve())

    import numpy as np

    with np.load(args.observation, allow_pickle=False) as observation:
        cloud = observation["cloud_world"]
        world_to_camera = observation["camera_extrinsic"]

    sys.path.insert(0, str(HERE))
    if args.planner == "rgi":
        os.environ["TASKGEO_FROZEN_ROOT"] = str(HERE / "parser_runtime")
        os.environ["RGI14_GEOMETRY_CONFIG"] = str(args.geometry.resolve())
        from taskgeo_backend.rgi import FastRGIPlanner

        planner = FastRGIPlanner(args.checkpoint, device=args.device)
        result = planner.plan(cloud, np.linalg.inv(world_to_camera), table_z_m=args.table_z_m,
                              return_candidates=True)
        best = None
        if not result["no_grasp"]:
            best = {
                "window": result["selected_window_index"],
                "score": result["score"],
                "opening_m": result["width_m"],
                "T_base_grasp": result["T_base_grasp"],
            }
        output = {"ranked": len(result.get("ranked_candidates", [])), "reason": result.get("reason"), "best": best}
    else:
        from taskgeo_backend import Backend

        use_cuda = args.device.startswith("cuda")
        planner = Backend.from_checkpoint(args.checkpoint, gripper="panda", device=args.device,
                                          calibration=args.calibration,
                                          gpu=use_cuda, model_batch=64 if use_cuda else 16)
        result = planner.plan(cloud, camera_extrinsic=world_to_camera)
        best = None
        if result.best is not None:
            best = {
                "proposal": result.best.proposal_id,
                "tier": result.best.tier,
                "score": result.best.score,
                "opening_m": result.best.width,
                "T_world_tcp": result.best.pose_world.tolist(),
            }
        output = {"ranked": len(result.ranked()), "reason": result.reason, "best": best}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()


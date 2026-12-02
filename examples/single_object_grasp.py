
"""Plan and render a single-object TaskGeo grasp in PyBullet DIRECT."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation


TABLE_Z = 0.05
DT = 1 / 240
FPS = 30
CENTER = np.array([0.15, 0.15, TABLE_Z])
MESH_FROM_TCP = 0.062
FINGER_FROM_MESH = 0.0584


def camera(eye, target, width, height):
    view = p.computeViewMatrix(eye, target, [0, 0, 1])
    projection = p.computeProjectionMatrixFOV(44, width / height, 0.02, 1.5)
    return view, projection


def observe():
    """Unproject the rendered depth buffer and return a world-to-camera pose."""
    size = 224
    view, projection = camera([0.39, -0.22, 0.52], CENTER, size, size)
    _, _, _, depth, _ = p.getCameraImage(size, size, view, projection, renderer=p.ER_TINY_RENDERER)
    depth = np.asarray(depth).reshape(size, size)
    pixel = 2 * (np.arange(size) + 0.5) / size - 1
    u, v = np.meshgrid(pixel, -pixel)
    clip = np.stack((u, v, 2 * depth - 1, np.ones_like(depth)), axis=-1).reshape(-1, 4)
    world_to_gl = np.asarray(view).reshape(4, 4, order="F")
    projection = np.asarray(projection).reshape(4, 4, order="F")
    world = clip @ np.linalg.inv(projection @ world_to_gl).T
    xyz = world[:, :3] / world[:, 3:]
    mask = (depth.ravel() < 0.999) & np.all((xyz[:, :2] >= 0) & (xyz[:, :2] <= 0.30), axis=1)
    xyz = xyz[mask]
    _, keep = np.unique(np.floor(xyz / 0.0025).astype(int), axis=0, return_index=True)
    return xyz[keep], np.diag([1, -1, -1, 1]) @ world_to_gl


def box(half, position, color, mass=0, orientation=(0, 0, 0, 1)):
    collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
    return p.createMultiBody(mass, collision, visual, position, orientation)


def make_hand(meshes, position, orientation):
    """Build a free palm and two physically actuated prismatic fingers."""
    palm = str(meshes / "hand.obj")
    finger = str(meshes / "finger.obj")
    colors = ([0.13, 0.20, 0.25, 1], [0.81, 0.88, 0.90, 1])
    palm_collision = p.createCollisionShape(p.GEOM_MESH, fileName=palm)
    finger_collision = p.createCollisionShape(p.GEOM_MESH, fileName=finger)
    palm_visual = p.createVisualShape(p.GEOM_MESH, fileName=palm, rgbaColor=colors[0])
    finger_visual = p.createVisualShape(p.GEOM_MESH, fileName=finger, rgbaColor=colors[1])
    hand = p.createMultiBody(
        baseMass=0.35, baseCollisionShapeIndex=palm_collision, baseVisualShapeIndex=palm_visual,
        basePosition=position, baseOrientation=orientation,
        linkMasses=[0.024, 0.024], linkCollisionShapeIndices=[finger_collision] * 2,
        linkVisualShapeIndices=[finger_visual] * 2, linkPositions=[[0, 0, FINGER_FROM_MESH]] * 2,
        linkOrientations=[[0, 0, 0, 1], [0, 0, 1, 0]],
        linkInertialFramePositions=[[0, 0, 0]] * 2, linkInertialFrameOrientations=[[0, 0, 0, 1]] * 2,
        linkParentIndices=[0, 0], linkJointTypes=[p.JOINT_PRISMATIC] * 2,
        linkJointAxis=[[0, 1, 0]] * 2,
    )
    for link in range(2):
        p.resetJointState(hand, link, 0.04)
        p.changeDynamics(hand, link, lateralFriction=1.2)
    return hand


def draw_frame(writer, view, projection, phase, rise=None):
    width, height = 720, 540
    _, _, pixels, _, _ = p.getCameraImage(width, height, view, projection, renderer=p.ER_TINY_RENDERER)
    frame = cv2.cvtColor(np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4), cv2.COLOR_RGBA2BGR)
    cv2.rectangle(frame, (0, 0), (width, 69), (34, 44, 49), -1)
    cv2.putText(frame, "TaskGeo  |  Single-object grasp", (22, 31), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, (245, 247, 247), 2, cv2.LINE_AA)
    label = phase if rise is None else f"{phase}  |  object lift {1000 * rise:.1f} mm"
    cv2.putText(frame, label, (23, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (194, 225, 234), 1, cv2.LINE_AA)
    writer.write(frame)


def execute(obj, table, candidate, mesh_dir, writer, trace):
    pose = candidate.pose_sim
    rotation, tcp = pose[:3, :3], pose[:3, 3]
    palm = tcp - MESH_FROM_TCP * rotation[:, 2]
    approach = palm - 0.05 * rotation[:, 2]
    lifted = palm + np.array([0., 0., 0.085])
    quat = Rotation.from_matrix(rotation).as_quat()
    base_z = p.getBasePositionAndOrientation(obj)[0][2]
    view, proj = camera([-0.13, 0.43, 0.33], CENTER + [0, 0, 0.062], 720, 540)
    for _ in range(FPS):
        draw_frame(writer, view, proj, "Depth observation")
    hand = make_hand(mesh_dir, approach, quat)
    # Drive the hand only. The object remains a free rigid body.
    driver = p.createConstraint(hand, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0],
                                [0, 0, 0], approach, childFrameOrientation=quat)
    constraints = (p.getConstraintInfo(p.getConstraintUniqueId(i)) for i in range(p.getNumConstraints()))
    object_constraints = sum(obj in (constraint[0], constraint[2]) for constraint in constraints)

    def move(phase, start, end, steps, target):
        p.setJointMotorControlArray(hand, [0, 1], p.POSITION_CONTROL, targetPositions=[target] * 2,
                                    forces=[20, 20], positionGains=[0.16, 0.16])
        for i in range(steps):
            position = start + (end - start) * ((i + 1) / steps)
            p.changeConstraint(driver, position, jointChildFrameOrientation=quat, maxForce=200)
            p.stepSimulation()
            height = p.getBasePositionAndOrientation(obj)[0][2]
            contacts = p.getContactPoints(hand, obj)
            pads = sorted({c[3] for c in contacts if c[3] in (0, 1) and c[9] > 0.05})
            trace.append({"step": len(trace), "phase": phase, "object_z_m": height,
                          "bilateral": pads == [0, 1], "palm_z_m": p.getBasePositionAndOrientation(hand)[0][2],
                          "object_on_table": bool(p.getContactPoints(obj, table))})
            if len(trace) % int(1 / (DT * FPS)) == 0:
                draw_frame(writer, view, proj, phase, height - base_z)

    move("Planned grasp", approach, approach, 120, 0.04)
    move("Approach", approach, palm, 288, 0.04)
    move("Close fingers", palm, palm, 240, 0.0)
    move("Lift", palm, lifted, 336, 0.0)
    move("Hold", lifted, lifted, 360, 0.0)
    tail = trace[-120:]
    retained = sum(row["bilateral"] and not row["object_on_table"] for row in tail)
    rise = min(row["object_z_m"] - base_z for row in tail)
    return {"success": rise >= 0.05 and retained >= 114 and object_constraints == 0,
            "min_final_lift_m": rise, "object_constraints": object_constraints,
            "bilateral_airborne_steps_in_final_0_5_s": retained, "initial_object_z_m": base_z,
            "final_object_z_m": trace[-1]["object_z_m"], "physics_steps": len(trace)}


def run(args):
    mesh_dir = args.sim_dir / "assets/panda_collision/inference"
    checkpoint = args.sim_dir / "sim.pt"
    calibration = args.sim_dir / "calibration.pt"
    for path in (checkpoint, calibration, mesh_dir / "hand.obj", mesh_dir / "finger.obj"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing release artifact: {path}")
    os.environ["TASKGEO_PANDA_MESH_DIR"] = str(mesh_dir.resolve())
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy_inference"))

    from taskgeo_backend import Backend

    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)
    p.setPhysicsEngineParameter(numSolverIterations=100, deterministicOverlappingPairs=1)
    table = box([0.20, 0.20, 0.016], CENTER - [0, 0, 0.016], [0.73, 0.77, 0.78, 1])
    half = [0.024, 0.031, 0.031]
    obj = box(half, CENTER + [0, 0, half[2] + 0.002], [0.82, 0.43, 0.19, 1], mass=0.095,
              orientation=p.getQuaternionFromEuler([0, 0, 0.32]))
    p.changeDynamics(obj, -1, lateralFriction=1.0)
    for _ in range(120):
        p.stepSimulation()
    cloud, extrinsic = observe()
    use_cuda = args.device.startswith("cuda")
    planner = Backend.from_checkpoint(checkpoint, calibration=calibration, device=args.device,
                                      gpu=use_cuda, model_batch=64 if use_cuda else 16)
    result = planner.plan(cloud, camera_extrinsic=extrinsic, proposal_seed=0)
    candidate = result.best
    report = {"simulator": "PyBullet DIRECT", "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
              "calibration_sha256": sha256(calibration.read_bytes()).hexdigest(),
              "depth_cloud_points": len(cloud), "ranked_candidates": len(result.ranked()),
              "planning_seconds": result.t_total, "success": False}
    if candidate is None:
        report["reason"] = result.reason or "No feasible grasp"
        return report
    report.update(proposal=candidate.proposal_id, score=candidate.score, tier=candidate.tier,
                  planned_width_m=candidate.width, T_world_tcp=candidate.pose_world.tolist(),
                  T_world_sim_grasp=candidate.pose_sim.tolist())
    writer = cv2.VideoWriter(str(args.output / "grasp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (720, 540))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot open an MP4 video writer")
    trace = []
    try:
        report.update(execute(obj, table, candidate, mesh_dir, writer, trace))
    finally:
        writer.release()
    (args.output / "trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", type=Path, required=True, help="The sim/ directory from the TaskGeo artifact snapshot")
    parser.add_argument("--output", type=Path, required=True, help="Write grasp.mp4, result.json and trace.json here")
    parser.add_argument("--device", default="cpu", help="PyTorch device (default: cpu)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    client = p.connect(p.DIRECT)
    try:
        report = run(args)
    finally:
        p.disconnect(client)
    report_json = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "result.json").write_text(report_json + "\n", encoding="utf-8")
    print(report_json)
    return 0 if report["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

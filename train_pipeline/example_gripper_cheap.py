"""Example: the gripper_cheap run of 2026-11-07, written as a user would fill it in.

    python example_gripper_cheap.py ./workspace_gripper          # build only
    python example_gripper_cheap.py ./workspace_gripper --run    # build and start in the background

Copy this file for a new gripper and change the numbers. Units: mm, N, kg.
Frame: origin at the pad centre (TCP); x closes the jaw, y along the pad width, z towards the object.
"""
import sys

from taskgeo_train import GripperSpec, TrainConfig, build_workspace, run
from taskgeo_train.examples import GRIPPER_CHEAP_DRAWING, GRIPPER_CHEAP_TEXT


def make_spec():
    return GripperSpec(
        name="gripper_cheap",
        # opening between the two pad surfaces, working range
        min_gap_mm=5, max_gap_mm=90,
        mechanical_total_stroke_mm=100,          # for the record (50 mm per finger)
        # contact pad: width along y, depth along z
        pad_width_mm=20, pad_depth_mm=30,
        # one finger: x thickness including the 2 mm pad, y width, length from pad centre to finger root
        finger_thickness_mm=15, finger_width_mm=20, finger_length_mm=45,
        # collision boxes of the body, [[x0, y0, z0], [x1, y1, z1]], below the finger root (z = -45)
        body_boxes_mm=[[[-85, -22, -75], [85, 22, -45]],     # rail seat with carriages, 170 x 44 x 30
                       [[-40, -30, -130], [40, 30, -75]]],   # motor box, 80 x 60 x 55
        approach_distance_mm=50,
        friction_coefficient=0.6,                # nominal pad friction
        normal_force_per_finger_N=20,            # force used by the certificates
        max_normal_force_per_finger_N=20,
        body_mass_kg=0.8,
        # independent table typed again from the drawing; verify checks against it
        drawing_table=GRIPPER_CHEAP_DRAWING,
        # free text copied into gripper.json (device, drawing number, notes)
        **GRIPPER_CHEAP_TEXT)


def make_config():
    # Defaults are the formal run: 30 epochs, batch 192, sqrt LR rule, 14 loaders, 310 + 32 bases,
    # 2 variants, diversity patch v1, GPU implicit field. Anything changed is written to the run record.
    return TrainConfig()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ws = build_workspace(make_spec(), make_config(), sys.argv[1])
    if "--run" in sys.argv:
        run(ws, background=True)

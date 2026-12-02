"""Paths and protocol constants for the Isaac free-Panda realchain protocol v2.

Every constant here carries its source.  Nothing in this file was tuned on
benchmark success rates (protocol rule: no parameter may be chosen from
evaluation outcomes).  v1 files under F/runtime are imported read-only and are
never modified by v2.
"""
from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

import hashlib
import json
import os
from pathlib import Path
import sys

V2 = Path(__file__).resolve().parent
F = V2.parent                                   # artifacts/free_panda_benchmark_20261024
E = F.parent                                    # artifacts
B = E / "multi_dataset_benchmark_20261024"
L = E / "legacy_isaac_reproduction_20261023"
OBJSETS = E / "benchmark_object_sets_20261024"
REAL_CODE = Path(f"{_ARTIFACT_ROOT}/real_robot_code/issac2/oneclick")
OURS_MODEL_DIR = Path(f"{_ARTIFACT_ROOT}/taskgeo_push_press_physics_20261008_01a101bd/"
                      "grasp_results_curve_20261011/unified_r30c_v1")   # same as v1 controller
ISAAC_PYTHON = f"{_ARTIFACT_ROOT}/env_isaaclab/bin/python"

PROTOCOL_V2 = "isaac_panda_realchain_v2.1"   # v2.1: E1(a) approach-only (main-session decision 2026-10-25)

# ---------------------------------------------------------------- real-code sources (sha-locked)
# Byte-identical to the local audit copy _audit_issac2_20261023/issac2/oneclick (verified 2026-10-25).
REAL_GRASP_ONECLICK = REAL_CODE / "grasp_oneclick.py"
REAL_GRASP_ONECLICK_SHA256 = "cf959a837b3ff280cfdcbc889d527d3e30b3145b3cc8ca60008728db81b78a67"
REAL_CLUTTER_ONECLICK = REAL_CODE / "clutter_oneclick.py"
REAL_CLUTTER_ONECLICK_SHA256 = "a6362ec1f4648bffa13fb3d2123df876dfce3b23a8a8d8ba55922c5ad23eed25"

# ---------------------------------------------------------------- O1: clutter defaults
# clutter_oneclick.parse_args defaults (lines 239-245); tilt/width_pad/table_clear are the
# same defaults as grasp_oneclick.  Not chosen by us.
CLUTTER_ARGS = dict(max_seeds=250, max_candidates=6000, max_per_object=500,
                    tilt_deg=20.0, width_pad=0.001, table_clear=0.002)
# Length of the native candidate list handed to the common gate: protocol constant shared by
# all eight methods since v1 ("native top 60 through the same gate").
NATIVE_TOP_K = 60

# ---------------------------------------------------------------- E1: execution abort rules
# (a) libfranka default Cartesian collision threshold: Robot::setCollisionBehavior default
#     lower/upper force thresholds 20 N (franka_ros / libfranka examples, setDefaultBehavior).
FORCE_LIMIT_N = 20.0
# (c) hand-to-table clearance kept from v1 realchain_executor.MIN_TABLE_CLEARANCE_M.
MIN_TABLE_CLEARANCE_M = 0.002
TABLE_Z_M = -0.015499949455          # v1 realchain_executor.TABLE_Z_M (physical table top)
VISUAL_TABLE_Z_M = -0.012699991463   # v1 run_realchain_scene_single.VISUAL_TABLE

# ---------------------------------------------------------------- E3: grip force
# Franka Hand datasheet: continuous grasping force 70 N (two fingers) -> 35 N per finger.
# The Panda model's training config franka_panda.json uses the same 35 N/finger.
FINGER_MAX_FORCE_N = 35.0

# ---------------------------------------------------------------- E4: observation colour
# No prepared asset carries an object-specific colour (GSO/GraspNet textures were not
# retained by the download scripts; EGAD/GIGA meshes have no material).  Plan E4: every
# object gets one identical neutral colour, so colour cannot leak identity.  The value is
# the neutral grey v1 already used for every surface.
OBJECT_NEUTRAL_RGB = (0.65, 0.65, 0.65)

# ---------------------------------------------------------------- E2 / success (unchanged v1 numbers)
# These three thresholds are copied from v1 realchain_executor (held-object test) and are
# applied unchanged to every object instead of only the planned target.
HELD_RISE_M = 0.05
HELD_BILATERAL_STEPS = 80      # of the last 100 physics steps (1 s at 100 Hz)
HELD_TCP_DISTANCE_M = 0.10
WORKSPACE_X = (0.3, 0.7)       # v1 inside(): .3 < x < .7 and |y| < .25
WORKSPACE_ABS_Y = 0.25

# ---------------------------------------------------------------- E2: target region sampling
# Collision-mesh surface samples at a fixed areal density, so per-object counts are
# proportional to surface area inside the pad region (comparable across objects).
TARGET_SAMPLE_SPACING_M = 0.0015
TARGET_SAMPLE_MAX = 60000

DIRS = dict(queue=F / "realchain_queue_v2", results=F / "realchain_results_v2",
            shared=F / "realchain_shared_observations_v2", services=F / "realchain_services_v2")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_text(path, expected) -> str:
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(f"source hash mismatch: {path}: {actual} != {expected}")
    return raw.decode("utf-8")


def install_paths():
    """Same import order as v1 run_realchain_scene_single, with F/v2 first."""
    paths = [str(V2), str(F / "runtime"), str(B / "runtime/vendor"), str(B / "runtime"),
             str(B / "planners"), str(OBJSETS / "compat"), str(L / "compatdeps"), str(L / "compat")]
    for p in reversed(paths):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")
    os.environ.setdefault("ISAAC_ASSET_ROOT", str(L / "official_assets"))


def json_default(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, default=json_default, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)

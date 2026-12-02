"""taskgeo_train: new gripper -> grasp data -> labels -> push/press (fingertip) data -> unified model.

    from taskgeo_train import GripperSpec, TrainConfig, build_workspace, run
    ws = build_workspace(spec, TrainConfig(), "artifacts/my_gripper_ws")
    run(ws, background=True)
"""
from .config import TrainConfig
from .runner import run, status
from .spec import DERIVATION_RULES, GripperSpec, derive_gripper_json
from .workspace import build_workspace


def verify(ws, stage):
    """Run one verification stage (config | data | model) in a subprocess; returns the exit code."""
    import subprocess
    import sys
    from .runner import PKG_ROOT, _env
    return subprocess.call([sys.executable, "-B", "-m", "taskgeo_train", "verify", str(ws), stage],
                           cwd=str(PKG_ROOT), env=_env())


__all__ = ["GripperSpec", "TrainConfig", "derive_gripper_json", "build_workspace", "run", "status", "verify",
           "DERIVATION_RULES"]

"""Direct-prepared-USD scene bank replay for the old Elfin/Panda Demo.

Install into a source-executed Demo namespace before Demo() construction. The
generator owns snapshot creation; this module only verifies and restores it.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


SCHEMA = "scene_bank_snapshot_v1"
WORKSPACE_X = (.36, .66)
WORKSPACE_Y = (-.15, .15)
TABLE_Z = -.0155
STATE_ATOL = {"object_position": 2e-5, "object_quaternion": 2e-5,
              "object_velocity": 2e-4, "joint_position": 2e-5,
              "joint_velocity": 2e-4}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _arr(value, size, label):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if len(arr) != size or not np.isfinite(arr).all():
        raise ValueError(f"{label} must contain {size} finite numbers")
    return arr


def load_snapshot(snapshot_path):
    path = Path(snapshot_path).resolve(strict=True)
    seal = Path(str(path) + ".sha256")
    expected = seal.read_text(encoding="ascii").strip().split()[0]
    if len(expected) != 64 or _sha(path) != expected:
        raise ValueError("scene bank SHA-256 seal mismatch")
    bank = json.loads(path.read_text(encoding="utf-8"))
    if bank.get("schema") != SCHEMA or bank.get("layout") not in ("packed", "pile"):
        raise ValueError("unsupported scene bank schema/layout")
    if (tuple(bank.get("workspace", {}).get("x", ())) != WORKSPACE_X or
            tuple(bank.get("workspace", {}).get("y", ())) != WORKSPACE_Y or
            float(bank.get("table_top_z", float("nan"))) != TABLE_Z):
        raise ValueError("scene bank workspace or table differs from protocol")
    objects = bank.get("objects")
    if not isinstance(objects, list) or len(objects) != 5:
        raise ValueError("scene bank must contain exactly five objects")
    names = [item.get("runtime_name") for item in objects]
    if names != [f"bank_{index:02d}" for index in range(5)]:
        raise ValueError("scene bank requires ordered bank_00..bank_04 runtime slots")
    for index, item in enumerate(objects):
        if item.get("prim_path") != f"/World/envs/env_0/o_bank_{index:02d}":
            raise ValueError("scene bank prim path disagrees with old slot_name")
        state = _arr(item.get("root_state_robot_frame_wxyz"), 13, "object root state")
        if not .9999 <= np.linalg.norm(state[3:7]) <= 1.0001:
            raise ValueError("object quaternion is not normalized")
        asset = Path(item["usd_path"])
        if not asset.is_absolute():
            asset = (path.parent / asset).resolve()
        if asset.name != "object.usda" or asset.parent.parent.parent.name != "prepared":
            raise ValueError("snapshot asset must be direct prepared USD")
        if _sha(asset) != item.get("asset_sha256"):
            raise ValueError("snapshot USD asset SHA-256 mismatch")
        meta = json.loads((asset.parent / "geometry.json").read_text(encoding="utf-8"))
        if (meta.get("schema") != "panda_adapted_geometry_v1" or
                meta.get("object_id") != item.get("object_id") or
                meta.get("dataset") != item.get("prepared_dataset") or
                meta.get("output_sha256", {}).get("object.usda") != item["asset_sha256"]):
            raise ValueError("prepared asset identity or geometry metadata mismatch")
        item["resolved_usd_path"] = str(asset)
        item["resolved_asset_dir"] = str(asset.parent)
    bank["snapshot_file_sha256"] = expected
    bank["snapshot_path"] = str(path)
    return bank


def install_prepared_pool(namespace, bank, *, replace=False):
    """Change only the source-executed ycb_scene module, before make_env()."""
    scene = namespace["ycb_scene"]
    if hasattr(scene, "_multi_dataset_installed") and not replace:
        raise RuntimeError("prepared pool is already installed")
    pool = {}
    direct = {}
    for item in bank["objects"]:
        name = item["runtime_name"]
        directory = Path(item["resolved_asset_dir"])
        meta = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
        bounds = np.asarray(meta["prepared_visual_bounds_m"], dtype=np.float64)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[1] <= bounds[0]).any():
            raise ValueError("invalid prepared visual bounds")
        pool[name] = dict(size=tuple((bounds[1] - bounds[0]).tolist()),
                          mass=float(meta["mass_kg"]), orient=("flat",),
                          color=(.65, .65, .65), approx="convexDecomposition")
        direct[name] = Path(item["resolved_usd_path"])
        if scene.slot_name(name) != Path(item["prim_path"]).name:
            raise ValueError("old scene slot naming changed")
    scene.POOL = pool
    scene.wrapper_path = lambda _asset_dir, name: direct[name]
    scene.ensure_wrappers = lambda _asset_dir, _nucleus_dir: None
    scene._multi_dataset_installed = dict(bank_sha256=bank["snapshot_file_sha256"],
                                          assets={name: str(path) for name, path in direct.items()})
    return {name: path.parent for name, path in direct.items()}


def _like(array, template):
    import torch
    return torch.as_tensor(array, dtype=template.dtype, device=template.device)


def snapshot_runtime(demo, names):
    origin = _arr(demo.rand.env_origin, 3, "environment origin")
    objects = {}
    for name in names:
        obj = demo.rand.objects[name]
        state = _arr(obj.data.root_state_w[0], 13, name)
        state[:3] -= origin
        objects[name] = state
    robot = demo.u.scene["robot"]
    q = _arr(robot.data.joint_pos[0], len(robot.joint_names), "robot q")
    dq = _arr(robot.data.joint_vel[0], len(robot.joint_names), "robot dq")
    return objects, list(robot.joint_names), q, dq


def restore_snapshot(demo, bank):
    """Write root 13D states and check readback; no extra physics settle step."""
    names = [item["runtime_name"] for item in bank["objects"]]
    current, _joint_names, _q, _dq = snapshot_runtime(demo, names)
    if set(current) != set(names):
        raise RuntimeError("runtime objects differ from bank")
    origin = _arr(demo.rand.env_origin, 3, "environment origin")
    for item in bank["objects"]:
        name = item["runtime_name"]
        obj = demo.rand.objects[name]
        state = _arr(item["root_state_robot_frame_wxyz"], 13, name).copy()
        pose = state[:7].copy()
        pose[:3] += origin
        obj.write_root_pose_to_sim(_like(pose[None], obj.data.root_state_w))
        obj.write_root_velocity_to_sim(_like(state[None, 7:], obj.data.root_state_w))
    actual, _joint_names, _q, _dq = snapshot_runtime(demo, names)
    errors = {}
    for item in bank["objects"]:
        name = item["runtime_name"]
        expected = _arr(item["root_state_robot_frame_wxyz"], 13, name)
        measured = actual[name]
        for field, sl in (("object_position", slice(0, 3)),
                          ("object_quaternion", slice(3, 7)),
                          ("object_velocity", slice(7, 13))):
            errors[field] = max(errors.get(field, 0.0), float(np.max(np.abs(measured[sl] - expected[sl]))))
    if any(errors[key] > STATE_ATOL[key] for key in errors):
        raise RuntimeError("scene snapshot readback exceeded tolerance: " + json.dumps(errors))
    return names, errors

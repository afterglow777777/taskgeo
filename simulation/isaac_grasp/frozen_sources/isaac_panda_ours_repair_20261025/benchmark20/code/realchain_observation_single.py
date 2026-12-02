"""Shared first single-frame observation for offline Isaac method comparisons.

The first frame is acquired once per locked scene snapshot and reused byte for
byte by every method. Later attempts acquire their own synchronized single RGB-D
frame. This module never adds synthetic DEX noise or touches model/robot code.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from single_depth_sensor import PROTOCOL, capture_single


SCHEMA = "realchain_shared_single_v1"
_CORE = ("rgb_uint8", "depth_m", "K", "R", "eye", "points_world_m")
_RAW = ("raw_depth_frames_m", "valid_frame_count", "frame_time_s")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _array_digest(arrays: dict) -> str:
    h = hashlib.sha256()
    for key in _CORE:
        value = np.ascontiguousarray(arrays[key])
        h.update(key.encode("ascii"))
        h.update(value.dtype.str.encode("ascii"))
        h.update(np.asarray(value.shape, dtype="<i8").tobytes())
        h.update(value.tobytes())
    return h.hexdigest()


def _camera_extrinsics():
    # Identical optical-to-world construction to the frozen camera_extrinsics
    # used by run_realchain_probe.py; the constants set FreeHandWorld's camera.
    from free_hand_world import CAM_EYE, CAM_TARGET

    eye, target = np.asarray(CAM_EYE, float), np.asarray(CAM_TARGET, float)
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-12) or np.linalg.det(R) < .999999:
        raise RuntimeError("camera extrinsics are not a proper optical frame")
    return R, eye


def _points_world(depth: np.ndarray, K: np.ndarray, R: np.ndarray, eye: np.ndarray):
    depth = np.asarray(depth, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if depth.ndim != 2 or K.shape != (3, 3):
        raise ValueError("single depth/K shape mismatch")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("camera focal lengths must be positive")
    v, u = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    camera = np.stack(((u[valid] - K[0, 2]) / K[0, 0] * z,
                       (v[valid] - K[1, 2]) / K[1, 1] * z, z), axis=1)
    return np.ascontiguousarray(camera @ R.T + eye, dtype=np.float64)


def _atomic_npz(path: Path, arrays: dict) -> str:
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        digest = _sha256_file(temp)
        os.replace(temp, path)
        return digest
    finally:
        temp.unlink(missing_ok=True)


def _atomic_json(path: Path, data: dict):
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _capture(world):
    R, eye = _camera_extrinsics()
    result = capture_single(world, world.camera, R, eye)
    if result["receipt"].get("protocol") != PROTOCOL:
        raise RuntimeError("single-frame capture protocol mismatch")
    arrays = {key: np.ascontiguousarray(result[key]) for key in _CORE[:-1]}
    arrays["points_world_m"] = _points_world(arrays["depth_m"], arrays["K"], R, eye)
    raw = {key: np.ascontiguousarray(result[key]) for key in _RAW}
    return arrays, raw, result["receipt"]


def _load_checked(npz_path: Path, metadata: dict, *, include_raw: bool = False):
    if _sha256_file(npz_path) != metadata["tensor_sha256"]:
        raise RuntimeError(f"observation tensor SHA mismatch: {npz_path}")
    keys = _CORE + (_RAW if include_raw else ())
    with np.load(npz_path, allow_pickle=False) as archive:
        if not set(keys).issubset(archive.files):
            raise RuntimeError("observation tensor fields missing")
        arrays = {key: archive[key].copy() for key in _CORE}
    if _array_digest(arrays) != metadata["observation_digest"]:
        raise RuntimeError("observation content digest mismatch")
    return arrays


def _advance_cached_world(world):
    dt = float(world.sim.get_physics_dt())
    if not np.isclose(dt, .0025, atol=1e-10):
        raise ValueError("shared single-frame requires 400 Hz physics")
    # capture_single advances 100 physics substeps. FreeHandWorld.step has
    # five substeps per control step; camera raycasts do not advance physics.
    world.step(20)


def _object_poses(world):
    poses = world.poses()
    result = {str(name): np.asarray(pose, dtype=np.float64) for name, pose in poses.items()}
    if any(pose.shape != (4, 4) or not np.isfinite(pose).all() for pose in result.values()):
        raise ValueError("invalid object pose after observation")
    return result


def _verify_cached_poses(world, metadata):
    expected = metadata.get("after_capture_object_poses")
    if not isinstance(expected, dict):
        raise RuntimeError("shared first observation has no final object poses")
    actual = _object_poses(world)
    if set(actual) != set(expected):
        raise RuntimeError("shared first observation object names differ")
    for name, pose in actual.items():
        saved = np.asarray(expected[name], dtype=np.float64)
        if saved.shape != (4, 4) or not np.isfinite(saved).all():
            raise RuntimeError(f"invalid cached object pose: {name}")
        translation_error = float(np.max(np.abs(pose[:3, 3] - saved[:3, 3])))
        rotation_error = float(np.max(np.abs(pose[:3, :3] - saved[:3, :3])))
        if translation_error > 1e-5 or rotation_error > 1e-5:
            raise RuntimeError(f"shared first observation physical pose mismatch: {name}: "
                               f"translation={translation_error:.9g}, rotation={rotation_error:.9g}")


def observe(world, shared_root, scene_id, attempt_index, method, output_dir) -> dict:
    """Return one contract-compatible observation and its `_receipt`.

    The caller supplies a fresh world restored from the same scene snapshot
    before attempt zero. The first call for each scene creates the shared cache;
    cache hits still advance 100 physics steps before returning that tensor.
    Each later attempt independently captures one new RGB-D frame and saves its
    arrays in its method output folder. The raw first frame lives in the common
    first-observation cache.
    """
    if not isinstance(attempt_index, int) or attempt_index < 0:
        raise ValueError("attempt_index must be a nonnegative integer")
    bank = world.bank
    snapshot_sha = str(bank["snapshot_file_sha256"])
    rel = Path(str(bank["dataset"])) / str(bank["layout"]) / f"{int(bank['scene_index']):03d}"
    common = Path(shared_root).resolve() / rel
    destination = Path(output_dir).resolve() / "observations"
    destination.mkdir(parents=True, exist_ok=True)
    if attempt_index == 0:
        common.mkdir(parents=True, exist_ok=True)
        npz_path, json_path = common / "observation.npz", common / "observation.json"
        with (common / ".observation.lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                if npz_path.exists() != json_path.exists():
                    raise RuntimeError("shared single-frame cache pair is incomplete")
                if json_path.exists():
                    metadata = json.loads(json_path.read_text(encoding="utf-8"))
                    expected = dict(schema=SCHEMA, protocol=PROTOCOL, scene_id=str(scene_id),
                                    snapshot_sha256=snapshot_sha)
                    if any(metadata.get(k) != v for k, v in expected.items()):
                        raise RuntimeError("shared first observation identity mismatch")
                    arrays = _load_checked(npz_path, metadata, include_raw=True)
                    _advance_cached_world(world)
                    _verify_cached_poses(world, metadata)
                    source = "reused_shared_root"
                else:
                    arrays, raw, sensor_receipt = _capture(world)
                    tensor_sha = _atomic_npz(npz_path, {**arrays, **raw})
                    metadata = dict(schema=SCHEMA, protocol=PROTOCOL, scene_id=str(scene_id),
                                    dataset=str(bank["dataset"]), layout=str(bank["layout"]),
                                    scene_index=int(bank["scene_index"]), snapshot_sha256=snapshot_sha,
                                    tensor_file=npz_path.name, tensor_sha256=tensor_sha,
                                    observation_digest=_array_digest(arrays), sensor=sensor_receipt,
                                    after_capture_object_poses={name: pose.tolist() for name, pose in
                                                                _object_poses(world).items()},
                                    raw1_saved=True)
                    _atomic_json(json_path, metadata)
                    source = "created_shared_root"
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        receipt = dict(source=source, attempt=0, method=str(method), scene_id=str(scene_id),
                       protocol=PROTOCOL, observation_digest=metadata["observation_digest"],
                       tensor_sha256=metadata["tensor_sha256"], tensor=str(npz_path),
                       manifest=str(json_path), raw1_saved_once=True, dex_noise=False)
    else:
        arrays, _, sensor_receipt = _capture(world)
        npz_path = destination / f"attempt_{attempt_index:02d}.npz"
        json_path = destination / f"attempt_{attempt_index:02d}.json"
        tensor_sha = _atomic_npz(npz_path, arrays)
        metadata = dict(schema=SCHEMA, protocol=PROTOCOL, scene_id=str(scene_id),
                        snapshot_sha256=snapshot_sha, method=str(method), attempt=attempt_index,
                        tensor_file=npz_path.name, tensor_sha256=tensor_sha,
                        observation_digest=_array_digest(arrays), sensor=sensor_receipt,
                        raw1_saved=False)
        _atomic_json(json_path, metadata)
        receipt = dict(source="independent_single", attempt=attempt_index,
                       method=str(method), scene_id=str(scene_id), protocol=PROTOCOL,
                       observation_digest=metadata["observation_digest"],
                       tensor_sha256=tensor_sha, tensor=str(npz_path),
                       manifest=str(json_path), raw1_saved_once=False, dex_noise=False)
    return {**arrays, "_receipt": receipt}

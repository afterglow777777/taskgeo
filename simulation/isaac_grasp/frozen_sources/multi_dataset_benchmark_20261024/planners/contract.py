"""Strict model-independent RPC contract for the 8-method benchmark.

This module performs validation and frame conversions only.  It never imports
a model, runs inference, or interprets an exception as an empty candidate set.
All lengths are metres and transforms use column-vector convention.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import numpy as np


SCHEMA = "panda_grasp_planner_rpc_v2"
METHODS = ("ours", "vgn", "graspgen", "graspnet", "equigiga",
           "contact_graspnet", "economicgrasp", "icgnet")
IMAGE_SHAPE = (480, 640)
MAX_CONTACT_OPENING_M = 0.079842  # measured Panda inner-patch opening; never clamp
SIM_TCP_TO_PATCH_M = 0.1057795150233522 - 0.062
PGI_FROM_PANDA = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]], dtype=np.float64)


def _numeric_array(value: Any, shape_tail: tuple[int, ...], name: str,
                   *, allow_empty: bool = False) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite numeric array")
    if arr.ndim != len(shape_tail) + 1 or arr.shape[1:] != shape_tail:
        raise ValueError(f"{name} must have shape (N,{','.join(map(str, shape_tail))})")
    if not allow_empty and len(arr) == 0:
        raise ValueError(f"{name} must not be empty")
    return np.ascontiguousarray(arr)


def _rotation(value: Any, name: str = "R") -> np.ndarray:
    R = np.asarray(value, dtype=np.float64)
    if R.shape != (3, 3) or not np.isfinite(R).all():
        raise ValueError(f"{name} must be finite (3,3)")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(R), 1., atol=1e-4):
        raise ValueError(f"{name} must be a proper rotation (orthonormal, det=+1)")
    return R


def _project_rotation(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Project an already-valid near-rotation onto SO(3) to remove float noise."""
    u, _, vt = np.linalg.svd(R)
    correction = np.eye(3, dtype=np.float64)
    correction[2, 2] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    projected = u @ correction @ vt
    return projected, float(np.linalg.norm(projected - R, ord="fro"))


def _transform(value: Any, name: str) -> np.ndarray:
    T = np.asarray(value, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f"{name} must be a finite homogeneous (4,4) transform")
    _rotation(T[:3, :3], name + ".R")
    return T


def array_identity(value: Any) -> dict[str, Any]:
    arr = np.ascontiguousarray(value)
    return {"shape": list(arr.shape), "dtype": arr.dtype.str,
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}


@dataclass(frozen=True)
class Observation:
    """One common depth/cloud observation in the Elfin simulation world.

    ``world_from_camera`` maps optical camera coordinates to the immutable
    simulation world.  ``points_world_m`` must derive from this exact depth
    capture, not from another view or ground truth.  ``world_from_model`` is
    supplied only when a native model requires a bounded legacy workspace;
    the worker must fail if that placement is not explicitly configured.
    """

    request_id: str
    scene_id: str
    observation_index: int
    seed: int
    rgb_uint8: np.ndarray
    depth_m: np.ndarray
    points_world_m: np.ndarray
    K: np.ndarray
    world_from_camera: np.ndarray
    world_from_model: np.ndarray | None = None

    @classmethod
    def from_message(cls, message: dict[str, Any]) -> "Observation":
        required = {"schema", "request_id", "scene_id", "observation_index", "seed",
                    "rgb_uint8", "depth_m", "points_world_m", "K", "world_from_camera"}
        allowed = required | {"world_from_model"}
        if not isinstance(message, dict) or set(message) - allowed or not required.issubset(message):
            raise ValueError("observation keys do not match planner RPC schema")
        if message["schema"] != SCHEMA:
            raise ValueError("planner RPC schema mismatch")
        for key in ("request_id", "scene_id"):
            if not isinstance(message[key], str) or not message[key] or len(message[key]) > 200:
                raise ValueError(f"{key} must be a nonempty string of at most 200 characters")
        for key in ("observation_index", "seed"):
            if isinstance(message[key], bool) or not isinstance(message[key], int) or message[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        depth = np.asarray(message["depth_m"])
        if depth.dtype != np.float32 or depth.shape != IMAGE_SHAPE or not np.isfinite(depth).all() or (depth < 0).any():
            raise ValueError("depth_m must be finite nonnegative float32 (480,640), metres")
        rgb = np.asarray(message["rgb_uint8"])
        if rgb.dtype != np.uint8 or rgb.shape != (*IMAGE_SHAPE, 3):
            raise ValueError("rgb_uint8 must be the captured uint8 image with shape (480,640,3)")
        points = _numeric_array(message["points_world_m"], (3,), "points_world_m", allow_empty=True)
        if points.dtype not in (np.float32, np.float64):
            raise ValueError("points_world_m must be float32 or float64, metres")
        K = np.asarray(message["K"], dtype=np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("K must be finite calibrated (3,3) pinhole intrinsics")
        if not np.allclose(K[2], [0, 0, 1], atol=1e-8) or abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8:
            raise ValueError("K must be a standard pinhole calibration matrix")
        Twc = _transform(message["world_from_camera"], "world_from_camera")
        Twm = None if "world_from_model" not in message else _transform(message["world_from_model"], "world_from_model")
        return cls(message["request_id"], message["scene_id"], message["observation_index"],
                   message["seed"], np.ascontiguousarray(rgb), np.ascontiguousarray(depth), points, K, Twc, Twm)

    def input_identity(self) -> dict[str, Any]:
        return {name: array_identity(value) for name, value in (
            ("rgb_uint8", self.rgb_uint8), ("depth_m", self.depth_m), ("points_world_m", self.points_world_m), ("K", self.K),
            ("world_from_camera", self.world_from_camera))}


def world_to_model_points(points_world_m: Any, world_from_model: Any) -> np.ndarray:
    """Map world points into explicit model-workspace coordinates."""
    pts = _numeric_array(points_world_m, (3,), "points_world_m", allow_empty=True).astype(np.float64, copy=False)
    Twm = _transform(world_from_model, "world_from_model")
    Tmw = np.linalg.inv(Twm)
    return np.ascontiguousarray(pts @ Tmw[:3, :3].T + Tmw[:3, 3])


def camera_from_model(world_from_camera: Any, world_from_model: Any) -> np.ndarray:
    """Return T_camera_model from explicit world transforms."""
    Twc = _transform(world_from_camera, "world_from_camera")
    Twm = _transform(world_from_model, "world_from_model")
    return _transform(np.linalg.inv(Twc) @ Twm, "camera_from_model")


def model_pose_to_world(R_model: Any, t_model: Any, world_from_model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Map a native model-frame pose into world, preserving its frame axes."""
    R = _rotation(R_model, "R_model")
    t = np.asarray(t_model, dtype=np.float64)
    if t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError("t_model must be finite (3,)")
    Twm = _transform(world_from_model, "world_from_model")
    return Twm[:3, :3] @ R, Twm[:3, :3] @ t + Twm[:3, 3]


def simulator_tcp_to_contact_patch(R_world_sim_tcp: Any, t_world_sim_tcp: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert the already calibrated Panda simulator-TCP pose to contact frame.

    This is valid only for methods whose source/adapter identity explicitly
    declares the same Panda simulator-TCP convention.  The 43.779515 mm shift
    is the measured inner-patch-centre location minus the 62 mm hand-origin
    backoff in the frozen native bridge; it is not a generic TCP assumption.
    """
    R = _rotation(R_world_sim_tcp, "R_world_sim_tcp")
    t = np.asarray(t_world_sim_tcp, dtype=np.float64)
    if t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError("t_world_sim_tcp must be finite (3,)")
    approach = R[:, 2]
    return R @ PGI_FROM_PANDA.T, t + SIM_TCP_TO_PATCH_M * approach


def validate_candidates(method: str, request_id: str, candidates: Any,
                        *, frame: str = "panda_contact_patch_v1") -> dict[str, Any]:
    """Validate a successful model response; malformed output raises, never empties."""
    if method not in METHODS:
        raise ValueError(f"unknown planner method: {method}")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("request_id is required")
    if frame != "panda_contact_patch_v1":
        raise ValueError("all candidates must be mapped to panda_contact_patch_v1 before RPC return")
    if not isinstance(candidates, (list, tuple)):
        raise TypeError("candidates must be a list; a planner exception is not an empty list")
    out = []
    over_opening = 0
    rotation_residuals = []
    for i, candidate in enumerate(candidates):
        if not isinstance(candidate, dict) or set(candidate) != {"R", "t", "width", "score"}:
            raise ValueError(f"candidate {i} must contain exactly R,t,width,score")
        R = _rotation(candidate["R"], f"candidate[{i}].R")
        R, rotation_residual = _project_rotation(R)
        rotation_residuals.append(rotation_residual)
        t = np.asarray(candidate["t"], dtype=np.float64)
        width = float(candidate["width"])
        score = float(candidate["score"])
        if t.shape != (3,) or not np.isfinite(t).all():
            raise ValueError(f"candidate {i} translation must be finite world metres (3,)")
        if not np.isfinite(width) or width <= 0:
            raise ValueError(f"candidate {i} width must be finite and positive")
        if not np.isfinite(score):
            raise ValueError(f"candidate {i} score must be finite")
        if width > MAX_CONTACT_OPENING_M:
            over_opening += 1
            continue
        out.append({"R": R.tolist(), "t": t.tolist(), "width": width, "score": score})
    return {"schema": SCHEMA, "ok": True, "method": method,
            "request_id": request_id, "frame": frame, "candidates": out,
            "candidate_filter_counts": {"input": len(candidates),
                                        "over_max_opening": over_opening,
                                        "retained": len(out)},
            "rotation_projection": {
                "kind": "nearest_SO3_svd_numerical_orthogonalization",
                "projected_count": len(rotation_residuals),
                "max_frobenius_residual": max(rotation_residuals, default=0.0)}}


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()

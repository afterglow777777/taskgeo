"""Offline oneclick perception/candidate front end with the locked Panda hand mesh.

This module extracts only pure functions from the archived real oneclick source.
It never imports that script's capture, robot, model, or execution entry points.
Candidate generation remains the archived algorithm; its output expression is
extended to retain the original seed and approach depth for native scoring.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree


_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = (_ROOT / "free_panda_benchmark_20261024" / "diagnostics"
                     / "four_failed_scenes_20261024" / "realchain_reference" / "grasp_oneclick.py")
DEFAULT_PANDA_SOURCE = _ROOT / "legacy_isaac_reproduction_20261023" / "compat" / "panda_hand.py"
DEFAULT_PANDA_ASSETS = _ROOT / "legacy_isaac_reproduction_20261023" / "compat" / "assets" / "panda_urdf"
REFERENCE_SHA256 = "cf959a837b3ff280cfdcbc889d527d3e30b3145b3cc8ca60008728db81b78a67"
PANDA_SOURCE_SHA256 = "0f5c1ee2f7c810c392c4aaefc04c607dccf4f21a1435d5a5a7ec935d92ca0a31"
_PURE_FUNCTIONS = ("backproject", "fit_plane", "segment_object", "workspace_frame",
                   "voxel_down", "gripper_axes", "box_corners", "generate_candidates")


def _checked_source(path: Path, expected: str) -> str:
    path = Path(path).resolve()
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(f"source hash mismatch: {path}: {actual} != {expected}")
    return raw.decode("utf-8")


def _load_panda(source: Path, assets: Path):
    source = Path(source).resolve()
    _checked_source(source, PANDA_SOURCE_SHA256)
    module = sys.modules.get("panda_hand")
    if module is not None:
        loaded_path = getattr(module, "__file__", None)
        if loaded_path is None or Path(loaded_path).resolve() != source:
            raise ValueError("loaded panda_hand is not the requested locked source")
        _checked_source(Path(loaded_path), PANDA_SOURCE_SHA256)
        if not hasattr(module, "PandaContactFrame"):
            raise ValueError("loaded panda_hand lacks PandaContactFrame")
    else:
        spec = importlib.util.spec_from_file_location("panda_hand", source)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load Panda geometry source: {source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["panda_hand"] = module  # dataclass and native scorer use this class
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules["panda_hand"]
            raise
    assets = Path(assets).resolve()
    return module.PandaContactFrame.from_assets(
        assets / "hand.urdf", assets / "meshes" / "collision" / "hand.obj",
        assets / "meshes" / "collision" / "finger.obj")


def _load_real_functions(source: Path) -> dict:
    tree = ast.parse(_checked_source(source, REFERENCE_SHA256), filename=str(source))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _PURE_FUNCTIONS]
    if {n.name for n in selected} != set(_PURE_FUNCTIONS):
        raise ValueError("locked real source is missing a required pure function")
    generator = next(n for n in selected if n.name == "generate_candidates")
    append_sites = []
    for n in ast.walk(generator):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "out"
                and n.func.attr == "append"):
            append_sites.append(n)
    if len(append_sites) != 1 or append_sites[0].lineno != 299:
        raise ValueError("locked candidate append site changed")
    payload = append_sites[0].args[0]
    if not isinstance(payload, ast.Call) or not isinstance(payload.func, ast.Name) or payload.func.id != "dict":
        raise ValueError("locked candidate payload changed")
    for name, expression in (("source_id", "len(out)"), ("surface_w", "s.copy()"),
                             ("depth_m", "float((tcp - s) @ R[:, 2])")):
        payload.keywords.append(ast.keyword(arg=name, value=ast.parse(expression, mode="eval").body))
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    scope = {"np": np, "cv2": cv2, "math": math, "cKDTree": cKDTree}
    exec(compile(module, str(source), "exec"), scope)
    return scope


class RealchainFrontend:
    """Generate the real oneclick's primary-object candidates for an offline frame.

    All coordinates are metres. Input depth is metres and BGR is optional; K
    contains fx, fy, cx, cy. Output pose axes are closing +x, pad +y, approach
    +z, with translation at the measured contact-frame TCP.
    """

    def __init__(self, *, reference_path: Path = DEFAULT_REFERENCE,
                 panda_source_path: Path = DEFAULT_PANDA_SOURCE,
                 panda_assets_path: Path = DEFAULT_PANDA_ASSETS):
        self.reference_path = Path(reference_path).resolve()
        self.panda_source_path = Path(panda_source_path).resolve()
        self.panda_assets_path = Path(panda_assets_path).resolve()
        self.real = _load_real_functions(self.reference_path)
        self.panda = _load_panda(self.panda_source_path, self.panda_assets_path)
        self.max_opening_m = float(self.panda.max_effective_opening_m)
        self._set_mesh_geometry()

    def _mesh_boxes(self, opening_m: float):
        # Transform the actual hand-link collision vertices into contact axes.
        T = self.panda.pgi_grasp_to_hand_pose(np.eye(4))
        meshes = self.panda.collision_meshes_at_opening(float(opening_m))
        boxes = {}
        for name, (vertices, _) in meshes.items():
            p = vertices @ T[:3, :3].T + T[:3, 3]
            boxes[name] = (p.min(axis=0), p.max(axis=0))
            if not (np.all(p >= boxes[name][0] - 1e-12) and
                    np.all(p <= boxes[name][1] + 1e-12)):
                raise AssertionError(f"{name} mesh is outside its collision box")
        return boxes

    def _set_mesh_geometry(self):
        samples = [0.0, self.max_opening_m / 2, self.max_opening_m]
        boxes = [self._mesh_boxes(w) for w in samples]
        fingers = [b[n] for b in boxes for n in ("left", "right")]
        hand = boxes[0]["hand"]
        fz = (min(lo[2] for lo, _ in fingers), max(hi[2] for _, hi in fingers))
        finger_half_y = max(max(abs(lo[1]), abs(hi[1])) for lo, hi in fingers)
        finger_t = max(max(abs(lo[0]), abs(hi[0])) - w / 2
                       for w, b in zip(samples, boxes)
                       for n in ("left", "right") for lo, hi in (b[n],))
        # The patch bounds come from the same verified collision finger mesh.
        patch = self.panda.inner_patch_bounds_finger_m
        p_corners = np.array([[x, y, z] for x in patch[:, 0] for y in patch[:, 1]
                              for z in patch[:, 2]])
        q = self.panda.opening_to_joint(samples[1])
        patch_hand = p_corners + np.array([0., q, self.panda.finger_joint_z_m])
        T = self.panda.pgi_grasp_to_hand_pose(np.eye(4))
        patch_contact = patch_hand @ T[:3, :3].T + T[:3, 3]
        self.G = {
            "finger_z": fz,
            "finger_half_y": finger_half_y,
            "finger_t": finger_t,
            "body_half_x": max(abs(hand[0][0]), abs(hand[1][0])),
            "body_half_y": max(abs(hand[0][1]), abs(hand[1][1])),
            "body_z": (float(hand[0][2]), float(hand[1][2])),
            "pad_w": 2 * float(np.abs(patch_contact[:, 1]).max()),
            "pad_d": 2 * float(np.abs(patch_contact[:, 2]).max()),
        }
        # The source's three collision boxes are now conservative bounds of
        # the actual opening-specific collision meshes, not PGI dimensions.
        self.real.update(G=self.G, MIN_JAW=0.0, MAX_JAW=self.max_opening_m,
                         gripper_boxes=lambda w: tuple(self._mesh_boxes(w)[n]
                                                       for n in ("left", "right", "hand")))
        for function in _PURE_FUNCTIONS:
            self.real[function].__globals__.update(self.real)

    def generate(self, depth_m: np.ndarray, K: dict, *, color_bgr: np.ndarray | None = None,
                 roi: tuple[int, int, int, int] | None = None, seed: int = 0,
                 max_seeds: int = 160, tilt_deg: float = 20.0, table_clear_m: float = 0.002,
                 width_pad_m: float = 0.001, max_candidates: int = 4000) -> dict:
        """Return one primary component and its original generated candidates.

        An empty object component raises ValueError. No GT segmentation, robot
        capture, model inference, execution, or candidate reranking occurs here.
        """
        depth = np.asarray(depth_m, dtype=np.float64)
        if depth.ndim != 2:
            raise ValueError("depth_m must be an HxW array in metres")
        depth = np.where(np.isfinite(depth), depth, 0.0)
        K = {key: float(K[key]) for key in ("fx", "fy", "cx", "cy")}
        if K["fx"] <= 0 or K["fy"] <= 0:
            raise ValueError("focal lengths must be positive")
        if color_bgr is None:
            color = np.zeros((*depth.shape, 3), dtype=np.uint8)
        else:
            color = np.asarray(color_bgr)
            if color.shape != (*depth.shape, 3) or color.dtype != np.uint8:
                raise ValueError("color_bgr must be uint8 HxWx3")
        if max_seeds < 1 or max_candidates < 1:
            raise ValueError("max_seeds and max_candidates must be positive")
        rng = np.random.default_rng(seed)
        valid = (depth > 0.15) & (depth < 1.5)
        if int(valid.sum()) < 3:
            raise ValueError("too few valid depth pixels to fit a plane")
        scene_points = self.real["backproject"](depth, K)[valid]
        try:
            points, colors, pixels, mask, plane = self.real["segment_object"](
                color, depth, K, rng, roi=roi)
        except SystemExit as exc:
            raise ValueError(str(exc)) from exc
        if len(points) == 0:
            raise ValueError("primary object contains no retained depth points")
        visualization = None
        if color_bgr is not None:
            visualization = color.copy()
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(visualization, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)
        n = np.asarray(plane["n"], dtype=np.float64)
        # The real front end cleans the mask before proposing grasps. That
        # cleaned mask cannot label neighbours: its removed silhouette pixels
        # still belong to the same observed object. Recover the raw height
        # component with greatest overlap, without changing the model cloud.
        dense_camera = self.real["backproject"](depth, K)
        height = dense_camera @ n + float(plane["d"])
        raw_object = valid & (height > .005) & (height < .40)
        _, raw_labels = cv2.connectedComponents(raw_object.astype(np.uint8), connectivity=8)
        overlap = np.bincount(raw_labels[mask & raw_object].ravel())
        if len(overlap) <= 1:
            raise ValueError("primary component has no raw object support")
        overlap[0] = 0
        collision_target_mask = raw_labels == int(overlap.argmax())
        origin, R_camera_workspace = self.real["workspace_frame"](points, n, plane["d"])
        points_w = (points - origin) @ R_camera_workspace
        camera_w = -origin @ R_camera_workspace
        args = SimpleNamespace(max_seeds=max_seeds, tilt_deg=tilt_deg,
                               table_clear=table_clear_m, width_pad=width_pad_m,
                               max_candidates=max_candidates, n_geometric=0)
        generated = self.real["generate_candidates"](points_w, camera_w, rng, args)
        candidates = []
        for item in generated:
            R = R_camera_workspace @ item["R_w"]
            tcp = origin + R_camera_workspace @ item["tcp_w"]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, tcp
            surface_camera = origin + R_camera_workspace @ item["surface_w"]
            width = float(item["width"])
            mesh_boxes = self._mesh_boxes(width)
            candidates.append({
                "candidate_id": int(item["source_id"]),
                "source_candidate_id": int(item["source_id"]),
                "camera_from_contact": T,
                "surface_point_camera": surface_camera,
                "engagement_depth_m": float(item["depth_m"]),
                "depth_m": float(item["depth_m"]),
                "width_m": width,
                "theta_rad": float(item["theta"]),
                "tilt_rad": float(item["tilt"]),
                "geometry_diagnostics": {"mesh_boxes_contact": mesh_boxes,
                                         "opening_joint_m": float(self.panda.opening_to_joint(width))},
            })
        return {
            "scene_points_camera": scene_points,
            "object_points_camera": points,
            "object_colors_rgb": colors,
            "object_pixels_uv": pixels,
            "primary_component_mask": mask,
            "collision_target_mask": collision_target_mask,
            "visualization_bgr": visualization,
            "fitted_plane_camera": plane,
            "camera_from_workspace": np.block([[R_camera_workspace, origin[:, None]],
                                                 [np.zeros((1, 3)), np.ones((1, 1))]]),
            "candidates": candidates,
            "diagnostics": {
                "source_sha256": REFERENCE_SHA256,
                "panda_geometry_source_sha256": PANDA_SOURCE_SHA256,
                "max_effective_opening_m": self.max_opening_m,
                "mesh_derived_generator_G": self.G,
                "n_geometric_before_subsample": int(args.n_geometric),
                "n_returned": len(candidates),
                "collision_target_pixels": int(collision_target_mask.sum()),
                "recovered_target_boundary_pixels": int((collision_target_mask & ~mask).sum()),
                "collision_target_rule": "raw height component with greatest primary-mask overlap",
            },
        }

"""CPU raycast camera for FreePanda, copied from frozen old-hand camera.

Import only after AppLauncher has started.  This module does not alter IsaacLab or
the legacy source.  Geometry is read from the composed USD stage; live rigid-body
poses come from IsaacLab asset data, never from potentially stale Fabric xforms.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d
import torch
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg as _CameraCfg
from isaaclab.sensors.camera.camera_data import CameraData
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.utils import configclass


_SCENE = None
_COLORS = {}
_BANK_VIDEO_COLORS = (
    (0.91, 0.36, 0.29), (0.25, 0.66, 0.89), (0.95, 0.72, 0.24),
    (0.55, 0.76, 0.39), (0.77, 0.49, 0.82),
)


def bind_scene(scene, colors_by_slot=None):
    """Bind one initialized InteractiveScene before either camera is read."""
    global _SCENE, _COLORS
    _SCENE = scene
    _COLORS = dict(colors_by_slot or {})


def _video_color(slot, original):
    if slot.startswith("o_bank_") and slot[7:].isdigit():
        index = int(slot[7:])
        if 0 <= index < len(_BANK_VIDEO_COLORS):
            return np.asarray(_BANK_VIDEO_COLORS[index], dtype=np.float64)
    if "table" in slot.lower() or "ground" in slot.lower():
        return np.asarray((0.70, 0.66, 0.58), dtype=np.float64)
    if slot.lower() in ("robot", "freepanda"):
        return np.asarray((0.34, 0.40, 0.49), dtype=np.float64)
    return original


def _shade_video_rgb(rgb, normals, depth):
    if normals.shape != (*depth.shape, 3) or rgb.shape != normals.shape:
        raise ValueError("VideoCam raycast normal/image shapes differ")
    safe_normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
    light = np.array((0.4, -0.45, 0.8), dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.clip(safe_normals @ light, 0.0, 1.0)
    illumination = 0.55 + 0.45 * diffuse
    valid = np.isfinite(depth)
    distance = np.clip(1.20 - 0.25 * np.where(valid, depth, 0.0), 0.68, 1.08)
    shaded = np.clip(np.rint(rgb.astype(np.float64) *
                            (illumination * distance)[..., None]), 0, 255).astype(np.uint8)
    shaded[~valid] = rgb[~valid]
    return shaded


def _matrix(m):
    # Gf.Matrix4d applies row vectors and stores translation in its last row.
    # The rest of this module uses column vectors and translation in the last column.
    return np.array([[m[i][j] for j in range(4)] for i in range(4)], dtype=np.float64).T


def _triangulate(mesh):
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    faces = []
    offset = 0
    for count in counts:
        polygon = indices[offset : offset + count]
        for i in range(1, count - 1):
            faces.append((polygon[0], polygon[i], polygon[i + 1]))
        offset += count
    return points, np.asarray(faces, dtype=np.uint32).reshape(-1, 3)


def _primitive(prim):
    """Visible USD gprims used by YCB machine parts and robot/pad assets."""
    if prim.IsA(UsdGeom.Mesh):
        return _triangulate(UsdGeom.Mesh(prim))
    if prim.IsA(UsdGeom.Cube):
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2.0
        vertices = np.array([(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)])
        faces = np.array(
            [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
             (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)], dtype=np.uint32
        )
        return vertices, faces
    if prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        radius = float(cyl.GetRadiusAttr().Get())
        half = float(cyl.GetHeightAttr().Get()) / 2.0
        angles = 2 * np.pi * np.arange(32) / 32
        ring = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
        vertices = np.vstack((np.column_stack((ring, np.full(32, -half))),
                              np.column_stack((ring, np.full(32, half))),
                              [[0, 0, -half], [0, 0, half]]))
        faces = []
        for i in range(32):
            j = (i + 1) % 32
            faces.extend(((i, j, 32 + j), (i, 32 + j, 32 + i), (64, j, i), (65, 32 + i, 32 + j)))
        axis = str(cyl.GetAxisAttr().Get())
        if axis == "X":
            vertices = vertices[:, [2, 0, 1]]
        elif axis == "Y":
            vertices = vertices[:, [1, 2, 0]]
        return vertices, np.asarray(faces, dtype=np.uint32)
    if prim.IsA(UsdGeom.Sphere):
        radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        rings, sectors = 16, 32
        polar = np.pi * np.arange(rings + 1) / rings
        azimuth = 2 * np.pi * np.arange(sectors) / sectors
        vertices = np.array([(radius * np.sin(p) * np.cos(a), radius * np.sin(p) * np.sin(a),
                              radius * np.cos(p)) for p in polar for a in azimuth])
        faces = []
        for r in range(rings):
            for s in range(sectors):
                a, b = r * sectors + s, r * sectors + (s + 1) % sectors
                c, d = a + sectors, b + sectors
                faces.extend(((a, b, d), (a, d, c)))
        return vertices, np.asarray(faces, dtype=np.uint32)
    return None


def _pose(pos, quat_wxyz):
    pose = np.eye(4, dtype=np.float64)
    q = np.asarray(quat_wxyz, dtype=np.float64)
    pose[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    pose[:3, 3] = pos
    return pose


def _asset_root_path(asset):
    matches = sim_utils.find_matching_prims(asset.cfg.prim_path)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one camera asset root for {asset.cfg.prim_path}")
    return str(matches[0].GetPath())


def _asset_poses(scene, stage):
    """Map USD rigid prims to authoritative current IsaacLab poses (env 0)."""
    poses = {}
    for obj in scene._rigid_objects.values():
        path = _asset_root_path(obj)
        d = obj.data
        poses[path] = _pose(d.root_pos_w[0].detach().cpu().numpy(), d.root_quat_w[0].detach().cpu().numpy())
    rigid_paths = [str(prim.GetPath()) for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
                   if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    for robot in scene._articulations.values():
        root = _asset_root_path(robot)
        d = robot.data
        for i, name in enumerate(robot.body_names):
            matches = [p for p in rigid_paths if p.startswith(root + "/") and p.rsplit("/", 1)[-1] == name]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one USD rigid prim for {root}/{name}, found {matches}")
            poses[matches[0]] = _pose(
                d.body_pos_w[0, i].detach().cpu().numpy(), d.body_quat_w[0, i].detach().cpu().numpy()
            )
    external = getattr(scene, "_software_camera_external_poses", None)
    if external is not None:
        extra = external()
        allowed = set(getattr(scene, "_software_camera_external_paths", ()))
        if set(extra) != allowed or set(extra) & set(poses):
            raise RuntimeError("FreePanda camera external rigid-pose paths changed or overlap scene assets")
        for path, transform in extra.items():
            matrix = np.asarray(transform, dtype=np.float64)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise RuntimeError(f"Invalid FreePanda live rigid pose: {path}")
            poses[path] = matrix
    return poses


class _Geometry:
    def __init__(self, stage, *, video_style=False):
        self.stage = stage
        self.video_style = bool(video_style)
        self.parts = []
        cache = UsdGeom.XformCache()
        prefix = "/World/envs/env_0/"
        external_paths = set(getattr(_SCENE, "_software_camera_external_paths", ()))
        if external_paths and any(not str(p).startswith("/World/FreePanda/") for p in external_paths):
            raise RuntimeError("Unexpected external camera geometry root")
        live_poses = _asset_poses(_SCENE, stage)
        dynamic_roots = [_asset_root_path(asset)
                         for group in (_SCENE._rigid_objects, _SCENE._articulations)
                         for asset in group.values()]
        dynamic_roots.extend(sorted(external_paths))
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            is_external = any(path == p or path.startswith(p + "/") for p in external_paths)
            if not path.startswith(prefix) and not is_external:
                continue
            imageable = UsdGeom.Imageable(prim)
            if not imageable or imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if str(imageable.ComputePurpose()) not in ("default", "render"):
                continue
            primitive = _primitive(prim)
            if primitive is None:
                continue
            vertices, faces = primitive
            if not len(vertices) or not len(faces):
                continue
            anchor = prim
            while anchor.IsValid() and not anchor.HasAPI(UsdPhysics.RigidBodyAPI):
                anchor = anchor.GetParent()
            anchor_path = str(anchor.GetPath()) if anchor.IsValid() else None
            if anchor_path is not None and anchor_path not in live_poses:
                if any(anchor_path == root or anchor_path.startswith(root + "/") for root in dynamic_roots):
                    raise RuntimeError(f"Dynamic camera mesh has no live pose: {anchor_path}")
                anchor_path = None  # USD-authored rigid table or other unregistered static asset
            world_from_mesh = _matrix(cache.GetLocalToWorldTransform(prim))
            if anchor_path is not None:
                world_from_anchor = _matrix(cache.GetLocalToWorldTransform(anchor))
                local_from_mesh = np.linalg.inv(world_from_anchor) @ world_from_mesh
            else:
                local_from_mesh = world_from_mesh
            homogeneous = np.column_stack((vertices, np.ones(len(vertices))))
            local_vertices = (homogeneous @ local_from_mesh.T)[:, :3]
            slot = path[len(prefix) :].split("/", 1)[0] if path.startswith(prefix) else "FreePanda"
            color = np.asarray(_COLORS.get(slot, (0.65, 0.65, 0.65)), dtype=np.float64)
            if self.video_style:
                color = _video_color(slot, color)
            self.parts.append((anchor_path, local_vertices, faces, np.uint8(np.clip(color, 0, 1) * 255)))

    def raycast(self, eye, rotation, intrinsic, height, width, clipping_range):
        poses = _asset_poses(_SCENE, self.stage)
        caster = o3d.t.geometry.RaycastingScene()
        colors = {}
        for anchor, vertices, faces, color in self.parts:
            if anchor is not None:
                if anchor not in poses:
                    raise RuntimeError(f"No live rigid pose for camera mesh anchor: {anchor}")
                pose = poses[anchor]
                vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
            mesh = o3d.t.geometry.TriangleMesh(
                o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces)
            )
            geometry_id = int(caster.add_triangles(mesh))
            colors[geometry_id] = color
        if not colors:
            raise RuntimeError("No composed USD meshes found for software camera")

        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]
        # IsaacLab create_pointcloud_from_depth uses integer pixel coordinates.
        vv, uu = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        optical = np.stack(((uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)), axis=-1)
        norm = np.linalg.norm(optical, axis=-1)
        dirs = (optical / norm[..., None]) @ rotation.T
        origins = np.broadcast_to(eye, dirs.shape)
        rays = np.concatenate((origins, dirs), axis=-1).astype(np.float32)
        result = caster.cast_rays(o3d.core.Tensor(rays))
        t_hit = result["t_hit"].numpy()
        geometry_id = result["geometry_ids"].numpy()
        depth = np.where(np.isfinite(t_hit), t_hit / norm, np.inf).astype(np.float32)
        near, far = clipping_range
        depth[(depth < near) | (depth > far)] = np.inf
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        for gid, color in colors.items():
            rgb[geometry_id == gid] = color
        if self.video_style:
            rgb = _shade_video_rgb(rgb, result["primitive_normals"].numpy(), depth)
        return depth, rgb


class SoftwareCamera(SensorBase):
    """Subset of Camera used by the unchanged legacy capture/video call sites."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._geometry = None
        self._eye = None
        self._rotation = None

    @property
    def data(self):
        self._update_outdated_buffers()
        return self._data

    def _initialize_impl(self):
        super()._initialize_impl()
        if self.num_instances != 1:
            raise RuntimeError("SoftwareCamera currently supports only one environment")
        self._data = CameraData()
        self._data.image_shape = (self.cfg.height, self.cfg.width)
        self._data.output = {}
        self._data.info = [{}]
        # Match IsaacLab Camera._update_intrinsic_matrices: aperture offsets and
        # vertical aperture are currently ignored by that implementation.
        focal = self.cfg.width * self.cfg.spawn.focal_length / self.cfg.spawn.horizontal_aperture
        self._data.intrinsic_matrices = torch.tensor(
            [[focal, 0.0, self.cfg.width * 0.5], [0.0, focal, self.cfg.height * 0.5], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

    def set_world_poses_from_view(self, eyes, targets, env_ids=None):
        if env_ids is not None:
            raise RuntimeError("SoftwareCamera only supports env 0")
        self._eye = eyes[0].detach().cpu().numpy().astype(np.float64)
        target = targets[0].detach().cpu().numpy().astype(np.float64)
        forward = target - self._eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        self._rotation = np.column_stack((right, down, forward))
        if self.is_initialized:
            self._is_outdated[:] = True

    def _update_buffers_impl(self, env_ids):
        if _SCENE is None or self._eye is None:
            raise RuntimeError("Call bind_scene and set_world_poses_from_view before reading software camera")
        if self._geometry is None:
            self._geometry = _Geometry(self.stage,
                                       video_style=self.cfg.prim_path.endswith("/VideoCam"))
        intrinsic = self._data.intrinsic_matrices[0].detach().cpu().numpy()
        depth, rgb = self._geometry.raycast(
            self._eye, self._rotation, intrinsic, self.cfg.height, self.cfg.width, self.cfg.spawn.clipping_range
        )
        device = torch.device(self.device)
        if "distance_to_image_plane" in self.cfg.data_types:
            self._data.output["distance_to_image_plane"] = torch.from_numpy(depth[None, ..., None]).to(device)
        self._data.output["rgb"] = torch.from_numpy(rgb[None]).to(device)

    def _set_debug_vis_impl(self, debug_vis):
        if debug_vis:
            raise RuntimeError("SoftwareCamera has no debug visualization")


@configclass
class CameraCfg(_CameraCfg):
    class_type: type = SoftwareCamera

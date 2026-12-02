"""IsaacLab scene with the old Elfin demo's table/YCB pool and only a Panda hand.

Import after AppLauncher.  This is a new Panda protocol: it deliberately has no
Elfin arm, arm collision bodies, IK, reward manager, or robot observation terms.
"""

from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import torch
import omni.usd
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, PinholeCameraCfg, SimulationCfg, SimulationContext
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaacsim.core.simulation_manager import SimulationManager

from panda_hand import EXPECTED_VISUAL_SHA256, PandaContactFrame


REF = Path(f"{_ARTIFACT_ROOT}/legacy_isaac_reproduction_20261023/reference/RobotManipulationSuite-main")
sys.path.insert(0, str(REF / "scripts"))
sys.path.insert(0, str(REF / "source" / "BasicRobotTasks"))
import ycb_scene  # noqa: E402
from basic_robot_tasks.isaac_asset import isaac_asset_path  # noqa: E402


PHYSICS_DT = .01        # old LiftEnvCfg.sim.dt
CONTROL_DECIMATION = 5  # old LiftEnvCfg.decimation, 20 Hz controller
TABLE_TOP_Z = ycb_scene.TABLE_TOP_Z
IMG_W, IMG_H, FOCAL = 640, 480, 615.0
CAM_EYE, CAM_TARGET = (.80, 0., .42), (.51, 0., .03)
VIDEO_EYE, VIDEO_TARGET = (.95, -.55, .38), (.48, 0., .07)


@configclass
class LegacyTableSceneCfg(InteractiveSceneCfg):
    """Only old LiftEnvCfg static assets; YCB objects/cameras added at runtime."""

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, 0], rot=[1, 0, 0, 0]),
        spawn=UsdFileCfg(usd_path=isaac_asset_path("Props/Mounts/ThorlabsTable/table_instanceable.usd")),
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -.8]),
        spawn=GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(.75, .75, .75), intensity=3000.0),
    )


def _obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if any(len(line.split()) != 4 for line in lines if line.startswith("f ")):
        raise ValueError(f"Panda visual OBJ has nontriangular faces: {path}")
    vertices = np.array([[float(x) for x in line.split()[1:4]] for line in lines if line.startswith("v ")], dtype=np.float64)
    faces = np.array([[int(x.split("/")[0]) - 1 for x in line.split()[1:4]]
                      for line in lines if line.startswith("f ")], dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Unexpected Panda OBJ: {path}")
    return vertices, faces


def _mesh(stage, path: str, vertices: np.ndarray, faces: np.ndarray, collision: bool, rpy_z: float):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if rpy_z:
        UsdGeom.Xformable(mesh.GetPrim()).AddRotateZOp().Set(float(np.degrees(rpy_z)))
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("convexHull")
    return mesh.GetPrim()


def _pose_xyzw(T: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]


def _matrix_xyzw(pose: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


class FreePandaWorld:
    """A direct InteractiveScene, preserving the old physical YCB/table setup."""

    def __init__(self, *, asset_dir: Path, panda_urdf: Path, panda_hand_collision: Path,
                 panda_finger_collision: Path, software_camera: bool = False, device: str = "cpu",
                 render_interval: int = CONTROL_DECIMATION):
        self.asset_dir = Path(asset_dir)
        self.panda_urdf = Path(panda_urdf)
        self.geometry = PandaContactFrame.from_assets(panda_urdf, panda_hand_collision, panda_finger_collision)
        self.device = device
        self.software_camera = software_camera
        self.sim = SimulationContext(SimulationCfg(
            dt=PHYSICS_DT, device=device, render_interval=render_interval,
            gravity=(0., 0., -9.81),
            physx=PhysxCfg(bounce_threshold_velocity=.01,
                           gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
                           gpu_total_aggregate_pairs_capacity=256 * 1024,
                           friction_correlation_distance=.00625)))
        ycb_scene.ensure_wrappers(self.asset_dir, ISAAC_NUCLEUS_DIR)
        scene_cfg = LegacyTableSceneCfg(num_envs=1, env_spacing=2.5)
        for name, obj_cfg in ycb_scene.object_cfgs(self.asset_dir).items():
            setattr(scene_cfg, name, obj_cfg)
        if software_camera:
            from software_camera_panda import CameraCfg, bind_scene
        else:
            from isaaclab.sensors import CameraCfg
            bind_scene = None
        scene_cfg.depth_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/DepthCam", update_period=0.0, height=IMG_H, width=IMG_W,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=[FOCAL, 0, IMG_W / 2, 0, FOCAL, IMG_H / 2, 0, 0, 1],
                width=IMG_W, height=IMG_H, clipping_range=(.1, 2.5)),
        )
        scene_cfg.video_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/VideoCam", update_period=0.0, height=540, width=720,
            data_types=["rgb"],
            spawn=PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=[700, 0, 360, 0, 700, 270, 0, 0, 1],
                width=720, height=540, clipping_range=(.05, 4.0)),
        )
        self.scene = InteractiveScene(scene_cfg)
        if bind_scene:
            bind_scene(self.scene, {ycb_scene.slot_name(n): spec["color"] for n, spec in ycb_scene.POOL.items()})
        self._build_hand()
        self.sim.reset()
        self.scene.reset()
        self.view = SimulationManager.get_physics_sim_view()
        self.hand_paths = ["/World/FreePanda/panda_hand", "/World/FreePanda/panda_leftfinger",
                           "/World/FreePanda/panda_rightfinger"]
        self.hand = self.view.create_rigid_body_view(self.hand_paths)
        if list(self.hand.prim_paths) != self.hand_paths:
            raise RuntimeError("Panda hand rigid-body ordering differs")
        self.hand_ids = torch.arange(3, dtype=torch.int32, device=self.device)
        self.hand_root_id = torch.tensor([0], dtype=torch.int32, device=self.device)
        self.finger_ids = torch.tensor([1, 2], dtype=torch.int32, device=self.device)
        self.scene._software_camera_external_paths = tuple(self.hand_paths)
        self.scene._software_camera_external_poses = self.external_hand_poses
        self.park_hand()
        self.camera = self.scene["depth_cam"]
        self.video_cam = self.scene["video_cam"]
        offset = self.scene.env_origins[:1]
        self.camera.set_world_poses_from_view(torch.tensor([CAM_EYE], device=device) + offset,
                                              torch.tensor([CAM_TARGET], device=device) + offset)
        self.video_cam.set_world_poses_from_view(torch.tensor([VIDEO_EYE], device=device) + offset,
                                                torch.tensor([VIDEO_TARGET], device=device) + offset)

    @property
    def unwrapped(self):
        return self

    def _build_hand(self):
        stage = omni.usd.get_context().get_stage()
        root = ET.parse(self.panda_urdf).getroot()
        UsdGeom.Xform.Define(stage, "/World/FreePanda")
        mat = UsdShade.Material.Define(stage, "/World/FreePanda/FingerFriction")
        physics_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics_mat.CreateStaticFrictionAttr(1.0)  # hand.urdf lateral_friction
        physics_mat.CreateDynamicFrictionAttr(1.0)
        physics_mat.CreateRestitutionAttr(0.0)
        self.visual_sha256 = {}
        for name in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):
            link = root.find(f"./link[@name='{name}']")
            path = "/World/FreePanda/" + name
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
            # Initial rigid-body poses must be valid before PhysX parses joints.
            dy = {"panda_hand": 0.0, "panda_leftfinger": .04, "panda_rightfinger": -.04}[name]
            dz = 0.0 if name == "panda_hand" else self.geometry.finger_joint_z_m
            UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(-3., -3. + dy, -1. + dz))
            UsdPhysics.RigidBodyAPI.Apply(prim)
            if name == "panda_hand":
                UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
            inert = link.find("inertial")
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(float(inert.find("mass").get("value")))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*np.fromstring(inert.find("origin").get("xyz"), sep=" ")))
            I = inert.find("inertia")
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(I.get(k)) for k in ("ixx", "iyy", "izz"))))
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateSolverPositionIterationCountAttr(16)
            body.CreateSolverVelocityIterationCountAttr(4)
            coll_v = self.geometry.hand_vertices if name == "panda_hand" else self.geometry.finger_vertices
            coll_f = self.geometry.hand_faces if name == "panda_hand" else self.geometry.finger_faces
            collision = link.find("collision")
            coll_origin = collision.find("origin")
            coll_rz = float(coll_origin.get("rpy").split()[2]) if coll_origin is not None else 0.0
            collision_prim = _mesh(stage, path + "/collision", coll_v, coll_f, True, coll_rz)
            UsdGeom.Imageable(collision_prim).MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(collision_prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
            visual = link.find("visual")
            visual_mesh = self.panda_urdf.parent / visual.find("geometry/mesh").get("filename")
            if not visual_mesh.is_file():
                raise FileNotFoundError(f"Panda visual mesh missing: {visual_mesh}")
            self.visual_sha256[name] = hashlib.sha256(visual_mesh.read_bytes()).hexdigest()
            if self.visual_sha256[name] != EXPECTED_VISUAL_SHA256[visual_mesh.name]:
                raise ValueError(f"Panda visual asset SHA changed: {visual_mesh}")
            vis_v, vis_f = _obj(visual_mesh)
            vis_origin = visual.find("origin")
            vis_rz = float(vis_origin.get("rpy").split()[2]) if vis_origin is not None else 0.0
            _mesh(stage, path + "/visual", vis_v, vis_f, False, vis_rz)
        UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath("/World/FreePanda/panda_leftfinger"))\
            .CreateFilteredPairsRel().AddTarget("/World/FreePanda/panda_rightfinger")
        self.drive_attrs = []
        for name, finger, mirrored in (("panda_finger_joint1", "panda_leftfinger", False),
                                       ("panda_finger_joint2", "panda_rightfinger", True)):
            joint_xml = root.find(f"./joint[@name='{name}']")
            joint = UsdPhysics.PrismaticJoint.Define(stage, "/World/FreePanda/" + name)
            joint.CreateBody0Rel().SetTargets(["/World/FreePanda/panda_hand"])
            joint.CreateBody1Rel().SetTargets(["/World/FreePanda/" + finger])
            joint.CreateAxisAttr("Y")
            q = Gf.Quatf(0, 0, 0, 1) if mirrored else Gf.Quatf(1, 0, 0, 0)
            origin = np.fromstring(joint_xml.find("origin").get("xyz"), sep=" ")
            joint.CreateLocalPos0Attr(Gf.Vec3f(*origin))
            joint.CreateLocalRot0Attr(q)
            joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            joint.CreateLocalRot1Attr(q)
            limit = joint_xml.find("limit")
            joint.CreateLowerLimitAttr(float(limit.get("lower")))
            joint.CreateUpperLimitAttr(float(limit.get("upper")))
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(1.0e4)
            drive.CreateDampingAttr(60.0)
            drive.CreateMaxForceAttr(float(limit.get("effort")))
            self.drive_attrs.append(drive.CreateTargetPositionAttr(self.geometry.opening_to_joint(.069)))

    def hand_poses(self, T_hand: np.ndarray, q: float) -> np.ndarray:
        from scipy.spatial.transform import Rotation
        result = [T_hand]
        for side in (1.0, -1.0):
            child = T_hand.copy()
            child[:3, 3] += T_hand[:3, :3] @ [0.0, side * q, self.geometry.finger_joint_z_m]
            result.append(child)
        return np.stack([_pose_xyzw(x) for x in result])

    def set_finger_target(self, q: float):
        if not 0 <= q <= self.geometry.joint_upper_m:
            raise ValueError("Panda joint limit exceeded")
        for attr in self.drive_attrs:
            attr.Set(float(q))

    def teleport_hand(self, T_hand: np.ndarray, width_m: float):
        q = self.geometry.opening_to_joint(width_m)
        pose = torch.tensor(self.hand_poses(T_hand, q), dtype=torch.float32, device=self.device)
        self.hand.set_transforms(pose, self.hand_ids)
        self.hand.set_velocities(torch.zeros((2, 6), device=self.device), self.finger_ids)
        self.hand.set_kinematic_targets(pose, self.hand_root_id)
        self.set_finger_target(q)
        self.commanded_hand_pose = T_hand.copy()

    def target_hand(self, T_hand: np.ndarray):
        pose = torch.tensor(self.hand_poses(T_hand, 0.0), dtype=torch.float32, device=self.device)
        self.hand.set_kinematic_targets(pose, self.hand_root_id)
        self.commanded_hand_pose = T_hand.copy()

    def park_hand(self):
        pose = np.eye(4)
        pose[:3, 3] = [-3.0, -3.0, -1.0]
        self.teleport_hand(pose, .069)

    def measured_hand_pose(self) -> np.ndarray:
        pose = self.hand.get_transforms().detach().cpu().numpy()[0]
        return _matrix_xyzw(pose)

    def external_hand_poses(self) -> dict[str, np.ndarray]:
        """Authoritative PhysX hand poses for the optional CPU video raycaster."""
        poses = self.hand.get_transforms().detach().cpu().numpy()
        if poses.shape != (3, 7):
            raise RuntimeError(f"Unexpected FreePanda rigid-body view shape: {poses.shape}")
        return {path: _matrix_xyzw(pose) for path, pose in zip(self.hand_paths, poses)}

    def measured_tcp_pose(self) -> np.ndarray:
        return self.geometry.hand_pose_to_pgi_grasp(self.measured_hand_pose())

    def measured_opening(self) -> float:
        poses = self.hand.get_transforms().detach().cpu().numpy()
        root = _matrix_xyzw(poses[0]); left = _matrix_xyzw(poses[1]); right = _matrix_xyzw(poses[2])
        q_left = float((root[:3, :3].T @ (left[:3, 3] - root[:3, 3]))[1])
        q_right = -float((root[:3, :3].T @ (right[:3, 3] - root[:3, 3]))[1])
        return q_left + q_right + 2 * float(self.geometry.inner_patch_centroid_finger_m[1])

    def step(self, control_steps: int = 1, T_hand: np.ndarray | None = None,
             on_control_step=None):
        for _ in range(control_steps):
            for _ in range(CONTROL_DECIMATION):
                self.scene.write_data_to_sim()
                if T_hand is not None:
                    self.target_hand(T_hand)
                self.sim.step(render=False)
                self.scene.update(PHYSICS_DT)

            if on_control_step is not None:
                on_control_step()

    def close(self, on_control_step=None):
        # Old CAD branch: 40 control steps ramping each finger at 3 cm/s,
        # followed by 15 steps.  The Panda URDF force limit remains 20 N.
        current = self.measured_opening()
        q = self.geometry.opening_to_joint(max(0.0, min(current, self.geometry.max_effective_opening_m)))
        for _ in range(40):
            q = max(0.0, q - .03 * (PHYSICS_DT * CONTROL_DECIMATION))
            self.set_finger_target(q)
            self.step(1, self.commanded_hand_pose, on_control_step)
        self.step(15, self.commanded_hand_pose, on_control_step)

    def close_env(self):
        SimulationContext.clear_instance()

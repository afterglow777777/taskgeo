"""Five-object prepared scene with a free kinematic Panda palm and physical fingers.

Import after AppLauncher.  No arm, inverse kinematics, planner or old YCB pool is
created here.  Snapshot assets and root states are verified before simulation.
"""

from __future__ import annotations

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))

from pathlib import Path
import json

import numpy as np
import torch
from pxr import Gf, PhysxSchema

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import MassPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim import PinholeCameraCfg, SimulationCfg, SimulationContext, PhysxCfg
from isaaclab.scene import InteractiveScene
from isaacsim.core.simulation_manager import SimulationManager
from isaaclab.sensors import ContactSensorCfg

import sys


BENCH = Path(f"{_ARTIFACT_ROOT}/multi_dataset_benchmark_20261024")
LEGACY = Path(f"{_ARTIFACT_ROOT}/legacy_isaac_reproduction_20261023")
COMPAT = LEGACY / "compat"
TABLE_USD = (LEGACY / "official_assets/Isaac/Props/Mounts/ThorlabsTable/"
             "table_instanceable.usd")
PANDA = COMPAT / "assets/panda_urdf"
PHYSICS_DT = 0.01
CONTROL_DECIMATION = 5
IMG_W, IMG_H, FOCAL = 640, 480, 615.0
CAM_TARGET = np.array((0.51, 0.0, 0.03), dtype=np.float64)
_OLD_EYE = np.array((0.80, 0.0, 0.42), dtype=np.float64)
_OFFSET = _OLD_EYE - CAM_TARGET
_DISTANCE = float(np.linalg.norm(_OFFSET))
CAM_EYE = CAM_TARGET + np.r_[_DISTANCE * np.cos(np.deg2rad(60.0)) *
                             _OFFSET[:2] / np.linalg.norm(_OFFSET[:2]),
                             _DISTANCE * np.sin(np.deg2rad(60.0))]
VIDEO_EYE, VIDEO_TARGET = (0.95, -0.55, 0.38), (0.48, 0.0, 0.07)

# The frozen hand implementation provides only URDF-based mesh/joint construction
# and PhysX target/readback methods.  Its old default object-pool constructor is
# deliberately not called by this subclass.
for _path in (str(COMPAT), str(BENCH / "runtime")):
    if _path not in sys.path:
        sys.path.insert(0, _path)
from prepared_scene_replay import load_snapshot, STATE_ATOL  # noqa: E402
from _legacy_free_panda_world import FreePandaWorld as _HandMechanics, LegacyTableSceneCfg  # noqa: E402
from panda_hand import PandaContactFrame  # noqa: E402


class FreeHandWorld(_HandMechanics):
    """One sealed five-object snapshot with the current Panda physical hand.

    ``T_hand`` is a 4x4 world-frame hand-base transform.  ``step(n,T_hand)``
    advances ``n`` control steps, each with five real 0.01 s physics steps.
    Object states are never kinematically driven after snapshot restoration.
    """

    def __init__(self, snapshot_path: str | Path, software_camera: bool = True,
                 device: str = "cuda:0", interpolate_hand_targets: bool = False):
        self.snapshot_path = Path(snapshot_path)
        self.bank = load_snapshot(self.snapshot_path)
        self.requested_device = str(device)
        self.device = "cpu"  # Isaac 5.1 GPU raw rigid view lacks kinematic targets.
        device = self.device
        self.software_camera = software_camera
        self.interpolate_hand_targets = bool(interpolate_hand_targets)
        self.panda_urdf = PANDA / "hand.urdf"
        for path in (TABLE_USD, self.panda_urdf,
                     PANDA / "meshes/collision/hand.obj",
                     PANDA / "meshes/collision/finger.obj"):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.geometry = PandaContactFrame.from_assets(
            self.panda_urdf, PANDA / "meshes/collision/hand.obj",
            PANDA / "meshes/collision/finger.obj")
        self.sim = SimulationContext(SimulationCfg(
            dt=PHYSICS_DT, device=device, render_interval=CONTROL_DECIMATION,
            gravity=(0.0, 0.0, -9.81),
            physx=PhysxCfg(bounce_threshold_velocity=0.01,
                           gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
                           gpu_total_aggregate_pairs_capacity=256 * 1024,
                           friction_correlation_distance=0.00625)))
        cfg = LegacyTableSceneCfg(num_envs=1, env_spacing=2.5)
        cfg.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0),
                                                     rot=(1.0, 0.0, 0.0, 0.0)),
            spawn=UsdFileCfg(usd_path=str(TABLE_USD)))
        self.names = tuple(item["runtime_name"] for item in self.bank["objects"])
        for index, item in enumerate(self.bank["objects"]):
            name = item["runtime_name"]
            meta = json.loads((Path(item["resolved_asset_dir"]) / "geometry.json").read_text())
            setattr(cfg, "o_" + name, RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/o_" + name,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(1.8 + 0.3 * (index % 6), -1.2 + 0.6 * (index // 6), 0.35),
                    rot=(1.0, 0.0, 0.0, 0.0)),
                spawn=UsdFileCfg(
                    usd_path=item["resolved_usd_path"],
                    rigid_props=RigidBodyPropertiesCfg(
                        solver_position_iteration_count=16,
                        solver_velocity_iteration_count=2,
                        max_depenetration_velocity=1.0,
                        max_linear_velocity=5.0,
                        max_angular_velocity=50.0,
                        kinematic_enabled=False, disable_gravity=False),
                    mass_props=MassPropertiesCfg(mass=float(meta["mass_kg"])))))
        filters = ["{ENV_REGEX_NS}/o_" + name for name in self.names]
        for label, body in (("hand", "panda_hand"), ("left", "panda_leftfinger"),
                            ("right", "panda_rightfinger")):
            setattr(cfg, "free_contact_" + label, ContactSensorCfg(
                prim_path="/World/FreePanda/" + body, update_period=0.0,
                history_length=0, debug_vis=False,
                filter_prim_paths_expr=filters, track_contact_points=True,
                max_contact_data_count_per_prim=256))
        if software_camera:
            from software_camera_panda import CameraCfg, bind_scene
        else:
            from isaaclab.sensors import CameraCfg
            bind_scene = None
        cfg.depth_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/DepthCam", update_period=0.0,
            height=IMG_H, width=IMG_W,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=[FOCAL, 0, IMG_W / 2,
                                  0, FOCAL, IMG_H / 2, 0, 0, 1],
                width=IMG_W, height=IMG_H, clipping_range=(0.1, 2.5)))
        cfg.video_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/VideoCam", update_period=0.0,
            height=540, width=720, data_types=["rgb"],
            spawn=PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=[700, 0, 360, 0, 700, 270, 0, 0, 1],
                width=720, height=540, clipping_range=(0.05, 4.0)))
        self.scene = InteractiveScene(cfg)
        self.objects = {name: self.scene["o_" + name] for name in self.names}
        if bind_scene:
            # Colors only affect raycast video; depth derives from the actual USD.
            bind_scene(self.scene, {"o_" + name: (0.65, 0.65, 0.65)
                                    for name in self.names})
        self._build_hand()
        self.sim.reset()
        self.scene.reset()
        self.view = SimulationManager.get_physics_sim_view()
        self.hand_paths = ["/World/FreePanda/panda_hand",
                           "/World/FreePanda/panda_leftfinger",
                           "/World/FreePanda/panda_rightfinger"]
        self.hand = self.view.create_rigid_body_view(self.hand_paths)
        if list(self.hand.prim_paths) != self.hand_paths:
            raise RuntimeError("FreePanda rigid-body view ordering changed")
        self.hand_ids = torch.arange(3, dtype=torch.int32, device=device)
        self.hand_root_id = torch.tensor([0], dtype=torch.int32, device=device)
        self.finger_ids = torch.tensor([1, 2], dtype=torch.int32, device=device)
        self.scene._software_camera_external_paths = tuple(self.hand_paths)
        self.scene._software_camera_external_poses = self.external_hand_poses
        self.contact_views = {
            label: self.scene.sensors["free_contact_" + label]
            for label in ("hand", "left", "right")
        }
        for label, sensor in self.contact_views.items():
            if sensor.contact_physx_view.filter_count != len(self.names):
                raise RuntimeError("Panda contact filter coverage changed: " + label)
        self.park_hand()  # Only the off-table hand is initialized by direct pose write.
        self.camera = self.scene["depth_cam"]
        self.video_cam = self.scene["video_cam"]
        origin = self.scene.env_origins[:1]
        self.camera.set_world_poses_from_view(
            torch.as_tensor(CAM_EYE[None], dtype=torch.float32, device=device) + origin,
            torch.as_tensor(CAM_TARGET[None], dtype=torch.float32, device=device) + origin)
        self.video_cam.set_world_poses_from_view(
            torch.as_tensor([VIDEO_EYE], dtype=torch.float32, device=device) + origin,
            torch.as_tensor([VIDEO_TARGET], dtype=torch.float32, device=device) + origin)
        self.restore_receipt = self.restore_snapshot()

    def _build_hand(self):
        super()._build_hand()
        # Match the current Elfin+Panda overlay, not the superseded FreePanda
        # prototype's 10000/60 drive.  URDF mass/inertia and 20 N stay native.
        for drive in self.drive_attrs:
            joint = drive.GetPrim()
            joint.GetAttribute("drive:linear:physics:stiffness").Set(2000.0)
            joint.GetAttribute("drive:linear:physics:damping").Set(100.0)
        stage = __import__("omni.usd", fromlist=["get_context"]).get_context().get_stage()
        for body in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):
            prim = stage.GetPrimAtPath("/World/FreePanda/" + body)
            if not prim.IsValid():
                raise RuntimeError("Panda contact body is missing: " + body)
            translate = prim.GetAttribute("xformOp:translate")
            old = translate.Get()
            if old is None or abs(float(old[0]) + 3.0) > 1e-6 or\
                    not -1.01 <= float(old[2]) <= -0.9:
                raise RuntimeError("superseded Panda off-table initial pose changed")
            translate.Set(Gf.Vec3d(float(old[0]), float(old[1]), float(old[2]) + 2.0))
            rigid = PhysxSchema.PhysxRigidBodyAPI(prim)
            # The mounted Panda is part of the old robot articulation whose
            # solver uses 8/0.  Separate rigid bodies cannot be identical to
            # that articulation, but use the same iteration counts explicitly.
            rigid.GetSolverPositionIterationCountAttr().Set(8)
            rigid.GetSolverVelocityIterationCountAttr().Set(0)
            PhysxSchema.PhysxContactReportAPI.Apply(prim)
        for joint_name in ("panda_finger_joint1", "panda_finger_joint2"):
            prim = stage.GetPrimAtPath("/World/FreePanda/" + joint_name)
            if not prim.IsValid():
                raise RuntimeError("Panda finger joint is missing: " + joint_name)
            velocity = PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr(0.2)
            if not np.isclose(float(velocity.Get()), 0.2, rtol=0.0, atol=1e-8):
                raise RuntimeError("Panda finger joint velocity authoring failed")

    def restore_snapshot(self) -> dict:
        """Apply sealed robot-frame root states once and verify immediate readback."""
        origin = self.scene.env_origins[0].detach().cpu().numpy()
        errors = {key: 0.0 for key in ("object_position", "object_quaternion",
                                          "object_velocity")}
        for item in self.bank["objects"]:
            name = item["runtime_name"]
            obj = self.objects[name]
            state = np.asarray(item["root_state_robot_frame_wxyz"], dtype=np.float64)
            pose = state[:7].copy()
            pose[:3] += origin
            template = obj.data.root_state_w
            obj.write_root_pose_to_sim(torch.as_tensor(pose[None], dtype=template.dtype,
                                                      device=template.device))
            obj.write_root_velocity_to_sim(torch.as_tensor(state[None, 7:],
                                                          dtype=template.dtype,
                                                          device=template.device))
            actual = obj.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
            actual[:3] -= origin
            for field, sl in (("object_position", slice(0, 3)),
                              ("object_quaternion", slice(3, 7)),
                              ("object_velocity", slice(7, 13))):
                errors[field] = max(errors[field],
                                    float(np.max(np.abs(actual[sl] - state[sl]))))
        if any(errors[key] > STATE_ATOL[key] for key in errors):
            raise RuntimeError("FreePanda snapshot readback mismatch: " + json.dumps(errors))
        return {"snapshot_sha256": self.bank["snapshot_file_sha256"],
                "names": list(self.names), "max_abs_errors": errors,
                "warmstart_restored": False,
                "requested_device": self.requested_device,
                "physics_device": self.device}

    def teleport_hand(self, T_hand: np.ndarray, width_m: float):
        """Initialize only the hand; PhysX raw view requires all three velocities."""
        q = self.geometry.opening_to_joint(width_m)
        pose = torch.as_tensor(self.hand_poses(T_hand, q), dtype=torch.float32,
                               device=self.device)
        self.hand.set_transforms(pose, self.hand_ids)
        self.hand.set_velocities(torch.zeros((3, 6), dtype=torch.float32,
                                             device=self.device), self.finger_ids)
        self.hand.set_kinematic_targets(pose, self.hand_root_id)
        self.set_finger_target(q)
        self.commanded_hand_pose = np.asarray(T_hand, dtype=np.float64).copy()

    def park_hand(self):
        """Initialize the entire hand outside the workspace, above the floor."""
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = (-3.0, -3.0, 1.0)
        self.teleport_hand(pose, 0.069)

    def set_gap(self, width_m: float):
        width = float(width_m)
        if not np.isfinite(width) or not 0.0 <= width <= self.geometry.max_effective_opening_m:
            raise ValueError("Panda effective finger gap outside physical limits")
        self.set_finger_target(self.geometry.opening_to_joint(width))

    def reset_hand_pose(self, T_root_pgi: np.ndarray, gap_m: float):
        """Place only the hand at a caller-verified collision-free pregrasp/park.

        Never use this in contact, close, lift or carry phases.  Subsequent
        motion must use step() and PhysX finger joints; objects are untouched.
        """
        target = np.asarray(T_root_pgi, dtype=np.float64)
        if target.shape != (4, 4) or not np.isfinite(target).all() or\
                not np.allclose(target[3], (0, 0, 0, 1), atol=1e-9):
            raise ValueError("invalid PGI grasp transform")
        self.set_gap(gap_m)
        hand_pose = self.geometry.pgi_grasp_to_hand_pose(target)
        self.teleport_hand(hand_pose, float(gap_m))
        return self.measured_tcp_pose()

    def contact_data(self):
        """Per-hand-body five-slot PhysX point buffers and physics dt.

        Each raw tuple follows get_contact_data: force, point, normal,
        separation, count and start-index.  Consumers may apply the shared v9
        classification without reducing point-level evidence here.
        """
        return {label: dict(dt_s=float(sensor._sim_physics_dt),
                            names=self.names,
                            raw=sensor.contact_physx_view.get_contact_data(
                                dt=sensor._sim_physics_dt))
                for label, sensor in self.contact_views.items()}

    def measured_gap(self) -> float:
        return self.measured_opening()

    def step(self, n: int = 1, T_hand: np.ndarray | None = None,
             on_control_step=None, on_physics_step=None):
        if type(n) is not int or n < 0:
            raise ValueError("control step count must be a nonnegative integer")
        interpolate = bool(getattr(self, "interpolate_hand_targets", False))
        for _ in range(n):
            if interpolate and T_hand is not None:
                start = self.measured_hand_pose()
                target = np.asarray(T_hand, dtype=np.float64)
                if not np.allclose(start[:3, :3], target[:3, :3], atol=1e-6, rtol=0):
                    raise ValueError("hand target rotation changed during translation interpolation")
            for substep in range(CONTROL_DECIMATION):
                self.scene.write_data_to_sim()
                if T_hand is not None:
                    if interpolate:
                        command = target.copy()
                        command[:3, 3] = start[:3, 3] + (target[:3, 3] - start[:3, 3]) * (
                            (substep + 1) / CONTROL_DECIMATION)
                        self.target_hand(command)
                    else:
                        self.target_hand(T_hand)
                self.sim.step(render=False)
                self.scene.update(PHYSICS_DT)
                if on_physics_step is not None:
                    on_physics_step()
            if on_control_step is not None:
                on_control_step()

    def poses(self, names=None) -> dict[str, np.ndarray]:
        """Current object root poses as world-frame 4x4 matrices."""
        from _legacy_free_panda_world import _matrix_xyzw
        requested = self.names if names is None else tuple(names)
        if any(name not in self.objects for name in requested):
            raise KeyError("unknown snapshot object")
        result = {}
        for name in requested:
            state_wxyz = self.objects[name].data.root_state_w[0, :7].detach().cpu().numpy()
            pose_xyzw = np.r_[state_wxyz[:3], state_wxyz[4:7], state_wxyz[3]]
            result[name] = _matrix_xyzw(pose_xyzw)
        return result

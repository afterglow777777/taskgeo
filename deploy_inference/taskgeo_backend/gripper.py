# -*- coding: utf-8 -*-
"""Gripper description used by every geometric step of the backend.

``GripperSpec.panda()`` reproduces the frozen planner exactly (it is built from
the frozen constants/meshes themselves and routes every step to the frozen
functions).  ``GripperSpec.from_json(path)`` builds a box-finger gripper from a
``gripper.json`` in the generator schema (gripper/physics/sampling + the
optional ``finger_z_bounds_m``, ``body_boxes_m``, ``planner``, ``margin_scales``
blocks, as in gripper_cheap_20261107/gripper.json).

Frame: our grasp frame, x = closing, y = pad width, z = approach (into the
object), origin = TCP.  All lengths in metres.

Which number is used where (frozen Panda value in brackets):
  proposal.finger_height     y-extent of the finger box in the proposer/prefilter  [0.021]
  proposal.finger_thickness  x-thickness of a finger                               [0.0264]
  proposal.depth_base        finger extent behind the surface seed point            [0.046]
  proposal.max_width         maximum opening                                        [0.08]
  depths / width_margin_m / min_width / voxel_m / seed_voxel_m / n_points ...       [(0.01,0.02), 0.015, 0.01, 0.004, 0.01, 300]
  official                   finger box of the collision/empty check, the official
                             contact region and the occlusion sample grid
                             [GraspNet evaluator box: h 0.02, ft 0.01, db 0.02, w 0.1]
  pad_triangles              inward pad footprint (y, z) per jaw for first contacts
                             and patch kernels                                      [finger.obj inward faces]
  contact_reach_m / layer_radius_m                                                 [0.04 / 0.012]
  margin_scales              normalisation of the 5 predicted margins               [(0.4,1,0.002,1,0.01)]
  pregrasp_meshes / pregrasp_offset_m / veto points / penetration floor           [GIGA hand.obj+finger.obj open, 0.112, 3, 0.002]
  max_open_m                 clip of the returned width                             [0.08]
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from . import _frozen

_frozen.setup()


@dataclass
class GripperSpec:
    name: str
    config_path: str
    proposal: object                      # graspnet_bench.gripper.GripperParams
    official: object                      # GripperParams for collision/empty/region/occlusion
    depths: Tuple[float, ...] = (0.01, 0.02)
    width_margin_m: float = 0.015
    min_width: float = 0.01
    voxel_m: float = 0.004
    seed_voxel_m: float = 0.01
    n_points: int = 300
    n_angles: int = 6
    max_candidates: int = 256
    budget: int = 64
    max_open_m: float = 0.08
    contact_reach_m: float = 0.04
    layer_radius_m: float = 0.012
    margin_scales: Tuple[float, ...] = (0.4, 1.0, 0.002, 1.0, 0.01)
    pad_triangles: Optional[Tuple[np.ndarray, np.ndarray]] = None
    pregrasp_meshes: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    pregrasp_offset_m: float = 0.112
    pregrasp_veto_points: int = 3
    penetration_floor_m: float = 0.002
    table_z: float = 0.05
    frozen_panda: bool = False
    source: dict = field(default_factory=dict)

    # ----------------------------------------------------------------- Panda
    @classmethod
    def panda(cls):
        import compact_patch_planner as cpp
        import panda_collision_check as pcc
        from panda_contact import _pad_triangles
        from graspnet_bench.gripper import GripperParams
        return cls(name='franka_panda_giga', config_path=str(cpp.CONFIG_PATH),
                   proposal=cpp.PANDA_GRIPPER, official=GripperParams(),
                   pad_triangles=_pad_triangles(), pregrasp_meshes=pcc.open_hand_meshes(),
                   pregrasp_offset_m=pcc.TCP_BODY_Z_M + pcc.BASE_INERTIAL_Z_M + pcc.PREGRASP_M,
                   max_open_m=cpp.PANDA_MAX_WIDTH_M, frozen_panda=True,
                   source={'kind': 'frozen_panda'})

    # ----------------------------------------------------------------- JSON
    @classmethod
    def from_json(cls, path, overrides=None):
        """Box-finger gripper from a generator-schema gripper.json.

        Derivations (each can be overridden in a ``"taskgeo_backend"`` block of
        the json or via ``overrides``):
          finger box     y = pad_width, x = finger_thickness, along z the finger
                         spans ``finger_z_bounds_m`` (TCP frame, default
                         [-finger_length, 0]); depth_base = -z_lo - min(depths)
                         (finger extent behind the surface seed point when the
                         TCP sits ``depth`` past it).
          pads           rectangle y in +-pad_width/2, z in [z_hi - pad_depth, z_hi].
          collision box  the same finger box (``official``), max width = max_gap.
          pregrasp       left/right finger boxes at the full opening + ``body_boxes_m``,
                         retracted by approach_distance.
        """
        from graspnet_bench.gripper import GripperParams
        path = Path(path)
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        g = raw['gripper']
        planner = dict(raw.get('planner', {}))
        extra = dict(raw.get('taskgeo_backend', {}))
        extra.update(overrides or {})
        mm = 1e-3
        pad_w, pad_d = g['pad_width_mm'] * mm, g['pad_depth_mm'] * mm
        ft, length = g['finger_thickness_mm'] * mm, g['finger_length_mm'] * mm
        max_gap = g['max_gap_mm'] * mm
        z_lo, z_hi = raw.get('finger_z_bounds_m', [-length, 0.0])
        depths = tuple(float(d) for d in extra.get('depths_m', planner.get('depths_m', (0.01, 0.02))))
        depth_base = float(extra.get('depth_base_m', -float(z_lo) - min(depths)))
        if not depth_base > 0:
            raise ValueError('derived depth_base must be positive; set taskgeo_backend.depth_base_m')
        finger = GripperParams(finger_height=pad_w, finger_thickness=ft, depth_base=depth_base,
                               max_width=max_gap, depth_bins=depths)
        official = GripperParams(finger_height=float(extra.get('collision_finger_height_m', pad_w)),
                                 finger_thickness=float(extra.get('collision_finger_thickness_m', ft)),
                                 depth_base=float(extra.get('collision_depth_base_m', depth_base)),
                                 max_width=float(extra.get('collision_max_width_m', max_gap)),
                                 depth_bins=depths)
        pz0, pz1 = float(z_hi) - pad_d, float(z_hi)
        rect = np.array([[[-pad_w / 2, pz0], [pad_w / 2, pz0], [pad_w / 2, pz1]],
                         [[-pad_w / 2, pz0], [pad_w / 2, pz1], [-pad_w / 2, pz1]]])
        meshes = box_gripper_meshes(max_gap, ft, pad_w, z_lo, z_hi, raw.get('body_boxes_m', []))
        approach = g.get('approach_distance_mm', 50.0) * mm
        return cls(name=g.get('name', path.stem), config_path=str(path), proposal=finger,
                   official=official, depths=depths,
                   width_margin_m=float(extra.get('width_margin_m', planner.get('width_margin_m', 0.015))),
                   min_width=float(extra.get('min_width_m', planner.get('min_width_m', 0.01))),
                   voxel_m=float(extra.get('voxel_m', planner.get('voxel_m', 0.004))),
                   seed_voxel_m=float(extra.get('seed_voxel_m', planner.get('seed_voxel_m', 0.01))),
                   n_points=int(extra.get('n_points', planner.get('n_points', 300))),
                   n_angles=int(extra.get('n_angles', planner.get('n_angles', 6))),
                   max_candidates=int(extra.get('max_candidates', planner.get('max_candidates', 256))),
                   budget=int(extra.get('budget', planner.get('budget', 64))),
                   max_open_m=max_gap, contact_reach_m=float(extra.get('contact_reach_m', max_gap / 2)),
                   layer_radius_m=float(extra.get('layer_radius_m', 0.012)),
                   margin_scales=tuple(float(x) for x in raw.get('margin_scales',
                                                                 (0.4, 1.0, 0.002, 1.0, 0.01))),
                   pad_triangles=(rect.copy(), rect.copy()), pregrasp_meshes=meshes,
                   pregrasp_offset_m=float(extra.get('pregrasp_offset_m', approach)),
                   pregrasp_veto_points=int(extra.get('pregrasp_veto_points',
                                                      planner.get('pregrasp_veto_points', 3))),
                   penetration_floor_m=float(extra.get('penetration_floor_m',
                                                       planner.get('pregrasp_veto_depth_m', 0.002))),
                   frozen_panda=False, source={'kind': 'json', 'path': str(path)})

    @classmethod
    def resolve(cls, gripper):
        if gripper is None or (isinstance(gripper, str) and gripper.lower() == 'panda'):
            return cls.panda()
        if isinstance(gripper, GripperSpec):
            return gripper
        return cls.from_json(gripper)

    def summary(self):
        p, o = self.proposal, self.official
        return {'name': self.name, 'frozen_panda': self.frozen_panda, 'config_path': self.config_path,
                'proposal_box': dict(finger_height=p.finger_height, finger_thickness=p.finger_thickness,
                                     depth_base=p.depth_base, max_width=p.max_width),
                'collision_box': dict(finger_height=o.finger_height, finger_thickness=o.finger_thickness,
                                      depth_base=o.depth_base, max_width=o.max_width),
                'depths': list(self.depths), 'width_margin_m': self.width_margin_m,
                'min_width': self.min_width, 'voxel_m': self.voxel_m, 'seed_voxel_m': self.seed_voxel_m,
                'budget': self.budget, 'max_open_m': self.max_open_m,
                'contact_reach_m': self.contact_reach_m, 'margin_scales': list(self.margin_scales),
                'pregrasp_offset_m': self.pregrasp_offset_m,
                'pregrasp_meshes': {k: [len(v), len(f)] for k, (v, f) in (self.pregrasp_meshes or {}).items()}}


def box_mesh(lo, hi):
    """Closed outward-wound AABB triangles (same layout as pgi_geometry.box_mesh)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if lo.shape != (3,) or hi.shape != (3,) or not np.all(hi > lo):
        raise ValueError('box needs increasing finite xyz bounds')
    vertices = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                         for z in (lo[2], hi[2])])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)
    return vertices, faces


def box_gripper_meshes(opening, thickness, width, z_lo, z_hi, body_boxes):
    """Open fingers at ``opening`` plus body boxes, TCP frame (x closing, z approach)."""
    half = opening / 2
    meshes = {'left_finger': box_mesh([-half - thickness, -width / 2, z_lo], [-half, width / 2, z_hi]),
              'right_finger': box_mesh([half, -width / 2, z_lo], [half + thickness, width / 2, z_hi])}
    if body_boxes:
        vs, fs, n = [], [], 0
        for lo, hi in body_boxes:
            v, f = box_mesh(lo, hi)
            vs.append(v)
            fs.append(f + n)
            n += len(v)
        meshes['palm'] = (np.concatenate(vs), np.concatenate(fs))
    return meshes

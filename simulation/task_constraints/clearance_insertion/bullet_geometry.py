"""Static queries on exactly the collision shapes loaded by the executor.

This separate DIRECT client never steps dynamics. The native URDF loading
flags, table scaling, TCP-to-COM transform and per-link margins are retained.
Observed points use computational spheres of the existing point-cloud band;
their radius is added back to every Bullet distance, so it is not clearance.
"""
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from task_params import apply, invert, transform

PARTS = {-1: 'palm', 0: 'left_finger', 1: 'right_finger'}


class BulletGeometry:
    def __init__(self, table_z_m, point_band_m):
        import sim_support
        self.sim = sim_support.make_sim()
        self.sim.world.reset()
        self.sim.place_table(float(table_z_m))
        self.p = self.sim.world.p
        self.table = next(iter(self.sim.world.bodies))
        self.hand = self.p.loadURDF(str(self.sim.gripper.urdf_path))
        self.com_from_tcp = invert(self.sim.gripper.T_body_tcp.as_matrix())
        self.radius = float(point_band_m)
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('Existing observed-point band must be positive')
        shape = self.p.createCollisionShape(self.p.GEOM_SPHERE, radius=self.radius)
        self.point = self.p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape)
        self.p.changeDynamics(self.point, -1, collisionMargin=0.)
        self.environment = {}
        self._environment_key = None
        self.local_vertices = {link: np.asarray(self.p.getMeshData(
            self.hand, link, flags=self.p.MESH_DATA_SIMULATION_MESH)[1], float)
            for link in PARTS}
        if any(v.ndim != 2 or v.shape[1] != 3 or not len(v) for v in self.local_vertices.values()):
            raise ValueError('Actual native hand collision vertices unavailable')
        self.margins = {link: float(self.p.getDynamicsInfo(self.hand, link)[11]) for link in PARTS}
        self.pose = np.eye(4)

    def set_environment(self, obstacles):
        """Load exact declared plane/box shapes using executor creation calls."""
        key = repr([(o['name'], o['kind'],
                     o.get('point'), o.get('normal'), o.get('lo'), o.get('hi'),
                     o.get('world_to_box')) for o in obstacles if o['kind'] != 'points'])
        if key == self._environment_key:
            return
        for uid in self.environment.values():
            self.p.removeBody(uid)
        self.environment = {}
        for obstacle in obstacles:
            name, kind = obstacle['name'], obstacle['kind']
            if name == 'table' or kind == 'points':
                continue
            if kind == 'box':
                lo, hi = obstacle['lo'], obstacle['hi']
                frame = invert(obstacle['world_to_box'])
                center = apply(frame, [(lo + hi) / 2])[0]
                quaternion = Rotation.from_matrix(frame[:3, :3]).as_quat()
                shape = self.p.createCollisionShape(self.p.GEOM_BOX, halfExtents=(hi-lo)/2)
                uid = self.p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                    basePosition=center, baseOrientation=quaternion)
            elif kind == 'plane':
                shape = self.p.createCollisionShape(self.p.GEOM_PLANE,
                    planeNormal=obstacle['normal'])
                uid = self.p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                    basePosition=obstacle['point'])
            else:
                raise ValueError(kind)
            self.environment[name] = uid
        self._environment_key = key

    def set_hand(self, T_world_tcp, width_m):
        self.pose = transform(T_world_tcp)
        width = float(width_m)
        if not np.isfinite(width) or not 0 <= width <= .08:
            raise ValueError('Opening width outside native Panda range')
        com = self.pose @ self.com_from_tcp
        self.p.resetBasePositionAndOrientation(self.hand, com[:3, 3],
            Rotation.from_matrix(com[:3, :3]).as_quat())
        for joint in (0, 1):
            self.p.resetJointState(self.hand, joint, width/2)

    def hand_vertices_world(self):
        result = {}
        for link, vertices in self.local_vertices.items():
            if link == -1:
                position, quaternion = self.p.getBasePositionAndOrientation(self.hand)
            else:
                state = self.p.getLinkState(self.hand, link, computeForwardKinematics=1)
                position, quaternion = state[0], state[1]  # world COM, not URDF-link frame
            R = Rotation.from_quat(quaternion).as_matrix()
            result[PARTS[link]] = vertices @ R.T + np.asarray(position)
        return result

    def hand_exact_gaps(self, name, max_distance_m):
        uid = self.table if name == 'table' else self.environment[name]
        return {PARTS[link]: min((float(c[8]) for c in self.p.getClosestPoints(
                    self.hand, uid, float(max_distance_m), linkIndexA=link)),
                    default=float('inf')) for link in PARTS}

    def table_box_world(self):
        shape=self.p.getCollisionShapeData(self.table,-1)
        if len(shape)!=1 or shape[0][2]!=self.p.GEOM_BOX:
            raise ValueError('Native table collision is not the audited box')
        position,quaternion=self.p.getBasePositionAndOrientation(self.table)
        rotation=Rotation.from_quat(quaternion).as_matrix() @ Rotation.from_quat(shape[0][6]).as_matrix()
        if not np.allclose(rotation,np.eye(3),rtol=0,atol=1e-12):
            raise ValueError('Native table box is not world-axis aligned')
        center=np.asarray(position)+Rotation.from_quat(quaternion).apply(shape[0][5])
        half=np.asarray(shape[0][3])/2
        return center-half,center+half

    def hand_point_gaps(self, points_world, band_m):
        points = np.asarray(points_world, float).reshape(-1, 3)
        result = {}
        search = float(band_m) + self.radius
        for link, name in PARTS.items():
            gaps = np.full(len(points), float('inf'))
            lo, hi = np.asarray(self.p.getAABB(self.hand, link))
            near = np.flatnonzero(np.all((points >= lo-band_m) & (points <= hi+band_m), axis=1))
            for i in near:
                self.p.resetBasePositionAndOrientation(self.point, points[i], [0,0,0,1])
                closest = self.p.getClosestPoints(self.hand, self.point, search, linkIndexA=link)
                if closest:
                    gaps[i] = min(float(c[8]) for c in closest) + self.radius
            result[name] = gaps
        return result

    def derive_hand_radius(self):
        """TCP-centred effective collision support bound over native closure.

        Native finger translations are linear in opening. Norm is convex, so
        the two endpoint widths bound every intermediate width. Each convex
        shape's own Bullet margin is included by the triangle inequality.
        """
        maximum = 0.
        records = []
        for width in (0., .08):
            self.set_hand(np.eye(4), width)
            for link, name in PARTS.items():
                vertices = self.hand_vertices_world()[name]
                radius = float(np.linalg.norm(vertices, axis=1).max()) + self.margins[link]
                records.append({'width_m': width, 'link_index': link, 'part': name,
                    'vertex_count': len(vertices), 'margin_m': self.margins[link],
                    'effective_radius_bound_m': radius})
                maximum = max(maximum, radius)
        return {'hand_max_radius_from_tcp_m': maximum, 'per_link_endpoints': records,
                'physics_steps': 0, 'source': 'native Bullet simulation collision vertices plus actual per-link margin'}

    def metadata(self):
        return {'hand_shape_source': 'native Bullet loadURDF default flags',
                'hand_urdf': str(self.sim.gripper.urdf_path),
                'hand_margins_m': {PARTS[k]: v for k,v in self.margins.items()},
                'table_margin_m': float(self.p.getDynamicsInfo(self.table, -1)[11]),
                'environment_margins_m': {name: float(self.p.getDynamicsInfo(uid, -1)[11])
                    for name,uid in self.environment.items()},
                'physics_steps': 0, 'point_radius_cancelled_in_distance': True}

    def close(self):
        self.p.disconnect()


@lru_cache(maxsize=1)
def get_bullet_geometry(table_z_m, point_band_m):
    return BulletGeometry(table_z_m, point_band_m)

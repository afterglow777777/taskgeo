"""Structured task parameters. T_A_B maps B coordinates into A coordinates."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def transform(value):
    T=np.asarray(value,dtype=np.float64)
    if T.shape != (4,4) or not np.isfinite(T).all():
        raise ValueError('Finite 4x4 transform required')
    if not np.allclose(T[3],[0,0,0,1],atol=1e-10):
        raise ValueError('SE(3) homogeneous row differs')
    R=T[:3,:3]
    if not np.allclose(R.T@R,np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(R),1.,atol=1e-8):
        raise ValueError('Proper orthonormal rotation required')
    return T


def invert(T):
    T=transform(T)
    out=np.eye(4);out[:3,:3]=T[:3,:3].T;out[:3,3]=-out[:3,:3]@T[:3,3]
    return out


def apply(T, points):
    T=transform(T);P=np.asarray(points,dtype=float)
    return P@T[:3,:3].T+T[:3,3]


def translate(vector):
    out=np.eye(4);out[:3,3]=np.asarray(vector,dtype=float).reshape(3)
    return out


def rotate_about(axis, point, angle):
    axis=np.asarray(axis,dtype=float).reshape(3)
    if not np.isfinite(axis).all() or np.linalg.norm(axis)==0:
        raise ValueError('Nonzero finite axis required')
    R=Rotation.from_rotvec(axis/np.linalg.norm(axis)*float(angle)).as_matrix()
    p=np.asarray(point,dtype=float).reshape(3)
    out=np.eye(4);out[:3,:3]=R;out[:3,3]=p-R@p
    return out


def world_deltas(deltas, frame, T_world_object0):
    if frame not in ['world','object0']:
        raise ValueError('Task frame must be world or fixed object0')
    frame_pose=np.eye(4) if frame=='world' else transform(T_world_object0)
    return [frame_pose@transform(D)@invert(frame_pose) for D in deltas]


def grasp_trajectory(deltas_world,T_world_grasp0):
    G=transform(T_world_grasp0)
    return [transform(D)@G for D in deltas_world]


def object_deltas(object_poses,T_world_object0):
    return [transform(T)@invert(T_world_object0) for T in object_poses]


def sample_keyframes(keyframes,linear_step_m,angular_step_rad,point_radius_m=None):
    """Fixed SE(3) interpolation: linear translation and shortest rotation."""
    if linear_step_m<=0 or angular_step_rad<=0:
        raise ValueError('Positive interpolation steps required')
    keys=[transform(T) for T in keyframes]
    if not keys:return []
    result=[keys[0].copy()]
    for A,B in zip(keys[:-1],keys[1:]):
        angle=Rotation.from_matrix(B[:3,:3]@A[:3,:3].T).magnitude()
        displacement=float(np.linalg.norm(B[:3,3]-A[:3,3]))
        n=max(1,int(np.ceil(displacement/linear_step_m)),int(np.ceil(angle/angular_step_rad)))
        if point_radius_m is not None:
            if not np.isfinite(point_radius_m) or point_radius_m<=0:
                raise ValueError('Positive finite initial point radius required')
            n=max(n,int(np.ceil((displacement+point_radius_m*angle)/linear_step_m)))
        rotations=Slerp([0.,1.],Rotation.from_matrix(np.stack([A[:3,:3],B[:3,:3]])))
        for alpha in np.linspace(0.,1.,n+1)[1:]:
            T=np.eye(4);T[:3,:3]=rotations(alpha).as_matrix();T[:3,3]=(1-alpha)*A[:3,3]+alpha*B[:3,3]
            result.append(T)
    return result


@dataclass(frozen=True)
class TaskParams:
    value: dict

    @classmethod
    def from_dict(cls,value):
        if value is None or value=={}:return cls({})
        value=json.loads(json.dumps(value,allow_nan=False))
        allowed={'frame','motion','goal','environment','load','keep_free'}
        if not isinstance(value,dict) or set(value)-allowed:
            raise ValueError('Unknown task parameter')
        if value.get('frame') not in ['world','object0']:
            raise ValueError('Explicit world or fixed object0 frame required')
        if 'motion' in value and 'goal' in value:
            raise ValueError('Use motion or goal, not redundant descriptions')
        if 'motion' in value:
            if set(value['motion']) != {'deltas'} or not value['motion']['deltas']:
                raise ValueError('Motion requires a nonempty relative-transform sequence')
            for D in value['motion']['deltas']:transform(D)
        if 'goal' in value:
            goal=value['goal'];transform(goal['pose'])
            if not goal.get('translation_axes') and not goal.get('rotation_axis'):
                raise ValueError('Goal must identify the constrained degrees of freedom')
            if set(goal)-{'pose','translation_axes','rotation_axis','position_tolerance_m','angle_tolerance_rad'}:
                raise ValueError('Unknown goal parameter')
            for axis in goal.get('translation_axes',[]):
                if axis not in [0,1,2]:raise ValueError('Translation axis must be 0, 1 or 2')
            if 'rotation_axis' in goal and np.linalg.norm(goal['rotation_axis'])==0:
                raise ValueError('Goal rotation axis must be nonzero')
            for k in ['position_tolerance_m','angle_tolerance_rad']:
                if k in goal and goal[k]<=0:raise ValueError('Positive goal tolerance required')
        for key in ['environment','keep_free']:
            for geom in value.get(key,[]):
                if geom.get('type')=='plane':
                    if np.linalg.norm(geom.get('normal',[0,0,0]))==0:raise ValueError('Plane normal required')
                    np.asarray(geom['point'],float).reshape(3)
                elif geom.get('type')=='box':
                    lo,hi=np.asarray(geom['min'],float),np.asarray(geom['max'],float)
                    if lo.shape!=(3,) or hi.shape!=(3,) or not np.all(hi>lo):raise ValueError('Positive box extents required')
                elif geom.get('type')=='points':
                    P=np.asarray(geom['points'],float)
                    if P.ndim!=2 or P.shape[1]!=3:raise ValueError('Point region must be Nx3')
                else:raise ValueError('Environment requires plane, box or explicit points')
        for case in value.get('load',[]):
            if 'wrench' in case:
                if set(case)!={'wrench','reference_point'}:raise ValueError('Direct wrench and force/point descriptions cannot coexist')
                np.asarray(case['wrench'],float).reshape(6)
                np.asarray(case['reference_point'],float).reshape(3)
            else:
                if set(case)-{'force','point','direct_torque'} or not {'force','point'}<=set(case):
                    raise ValueError('Load requires force, point, optional direct torque')
                for k in case:np.asarray(case[k],float).reshape(3)
        return cls(value)

    @classmethod
    def read(cls,path):return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))

    def write(self,path):Path(path).write_text(json.dumps(self.value,indent=2,allow_nan=False),encoding='utf-8')

    @property
    def empty(self):return not self.value

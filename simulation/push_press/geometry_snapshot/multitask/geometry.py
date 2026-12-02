"""Mesh-derived Panda contact faces and geometric (nonsemantic) task queries.

Frame: x closes, y pad width, z approach; all physical coordinates are metres.
The finger mesh first receives its URDF joint +0.0584 m, then the body origin
is shifted by TCP_BODY_Z+BASE_INERTIAL_Z=0.062 m.  Right URDF finger is rotated
pi about body z.  The named task only routes construction; no task token,
certificate, true COM or relevance mask appears in model features.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np
from scipy.spatial import ConvexHull
from .source_api import load_collision_source

TASKS = ("grasp", "push", "press")
QUERY_DIM = 31
BODY_TO_GRASP = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x)
    if n < 1e-12:
        raise ValueError("Zero direction is not a geometric query")
    return x / n


def array_sha(x):
    a = np.ascontiguousarray(x)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def triangle_normals(tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    return n / np.maximum(2 * area[:, None], 1e-15), area


@dataclass
class Face:
    name: str
    owner: str
    triangles: np.ndarray
    center: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    half_span: np.ndarray

    def projected_inside(self, points, edge_tolerance=0.):
        p = (np.asarray(points) - self.center) @ np.column_stack((self.u, self.v))
        t = (self.triangles - self.center) @ np.column_stack((self.u, self.v))
        inside = np.zeros(len(p), bool)
        for tri in t:
            a, b, c = tri
            ab, ac = b-a, c-a
            den = ab[0]*ac[1]-ab[1]*ac[0]
            if abs(den) < 1e-14:
                continue
            d = p-a
            x = (d[:, 0]*ac[1]-d[:, 1]*ac[0])/den
            y = (ab[0]*d[:, 1]-ab[1]*d[:, 0])/den
            inside |= (x >= 0) & (y >= 0) & (x+y <= 1)
            if edge_tolerance:
                for s, e in ((a,b),(b,c),(c,a)):
                    vec=e-s
                    f=np.clip((p-s)@vec/max(vec@vec,1e-15),0,1)
                    inside |= np.sum((p-s-f[:,None]*vec)**2,axis=1)<=edge_tolerance**2
        return inside

    def sample(self, n, rng):
        _, area = triangle_normals(self.triangles)
        idx = rng.choice(len(area), int(n), p=area/area.sum())
        a = np.sqrt(rng.random(int(n))); b = rng.random(int(n))
        tri = self.triangles[idx]
        return ((1-a)[:,None]*tri[:,0]+(a*(1-b))[:,None]*tri[:,1]+(a*b)[:,None]*tri[:,2])


def _face(name, owner, triangles, normal):
    if not len(triangles):
        raise RuntimeError(f"Real Panda mesh has no {name} surface")
    normal=unit(normal)
    _, area=triangle_normals(triangles)
    center=np.average(triangles.mean(1),axis=0,weights=area)
    ref=np.array([0.,0.,1.]) if abs(normal[2])<.9 else np.array([0.,1.,0.])
    u=unit(np.cross(ref,normal)); v=np.cross(normal,u)
    projected=(triangles.reshape(-1,3)-center)@np.column_stack((u,v))
    half=np.max(np.abs(projected),axis=0)
    return Face(name,owner,triangles,center,normal,u,v,half)


@lru_cache(maxsize=32)
def hand_geometry(jaw_span=.06):
    """Actual collision triangle meshes in planner TCP coordinates, no boxes."""
    pc=load_collision_source()
    hv,hf=pc._read_obj(pc.MESH_DIR / "hand.obj")
    fv,ff=pc._read_obj(pc.MESH_DIR / "finger.obj")
    pc._assert_closed(hv,hf,"hand");pc._assert_closed(fv,ff,"finger")
    left=fv+np.array([0.,jaw_span/2,pc.FINGER_JOINT_Z_M])
    right=fv*np.array([-1.,-1.,1.])+np.array([0.,-jaw_span/2,pc.FINGER_JOINT_Z_M])
    result={}
    for name,(v,f) in {"palm":(hv,hf),"left_finger":(left,ff),"right_finger":(right,ff)}.items():
        result[name]=((v-np.array([0.,0.,pc.TCP_BODY_Z_M+pc.BASE_INERTIAL_Z_M]))@BODY_TO_GRASP.T,f)
    return result


def active_faces(task, jaw_span=.06):
    geometry=hand_geometry(round(float(jaw_span),8))
    result=[]
    for name, desired in (("left_finger",[-1.,0.,0.]),("right_finger",[1.,0.,0.])):
        v,f=geometry[name];tri=v[f];normals,_=triangle_normals(tri)
        if task=="grasp":
            selected=tri[normals@np.asarray(desired)>.9]
            result.append(_face(name+"_inner",name,selected,desired))
        elif name=="left_finger":
            axis=np.array([0.,0.,1.]) if task=="push" else np.array([0.,-1.,0.])
            cut=.55 if task=="push" else .9
            selected=tri[normals@axis>cut]
            # A real side surface, not an invented rectangle or the distal face.
            result.append(_face(name+("_front" if task=="push" else "_side_minus_y"),name,selected,axis))
    if task not in TASKS:
        raise ValueError(task)
    return result


@dataclass
class TaskQuery:
    task: str
    tcp: np.ndarray
    rotation: np.ndarray
    direction: np.ndarray
    jaw_span: float
    table_z: float=0.
    mu: float=.4
    approach_m: float=.05

    def __post_init__(self):
        self.tcp=np.asarray(self.tcp,dtype=np.float64).reshape(3)
        self.rotation=np.asarray(self.rotation,dtype=np.float64).reshape(3,3)
        self.direction=unit(self.direction)
        if self.task not in TASKS or not 0<self.jaw_span<=.08:
            raise ValueError("Unknown task or Panda jaw span outside (0, .08]")
        if not np.allclose(self.rotation.T@self.rotation,np.eye(3),atol=1e-10) or not np.isclose(np.linalg.det(self.rotation),1,atol=1e-10):
            raise ValueError("Query rotation must be right handed and orthonormal")

    @property
    def faces(self):
        return active_faces(self.task,self.jaw_span)

    def to_local(self,points):
        return (np.asarray(points)-self.tcp)@self.rotation

    def to_world(self,points):
        return np.asarray(points)@self.rotation.T+self.tcp

    def as_dict(self):
        return {"task":self.task,"tcp":self.tcp.tolist(),"rotation":self.rotation.tolist(),
                "direction":self.direction.tolist(),"jaw_span":float(self.jaw_span),
                "table_z":float(self.table_z),"mu":float(self.mu),"approach_m":float(self.approach_m),
                "face_names":[f.name for f in self.faces]}

    @classmethod
    def from_dict(cls,d):
        return cls(**{k:d[k] for k in ("task","tcp","rotation","direction","jaw_span","table_z","mu","approach_m")})

    def features(self, norm_scale=.08):
        """31 geometry-only values; task string, true COM, labels excluded."""
        rows=[self.jaw_span/norm_scale,.08/norm_scale,self.approach_m/norm_scale,self.mu]
        rows.extend((np.array([0.,0.,-1.])@self.rotation).tolist())
        rows.extend((np.array([0.,0.,1.])@self.rotation).tolist())
        rows.append((self.tcp[2]-self.table_z)/norm_scale)
        rows.extend((self.direction@self.rotation).tolist())
        rows.append(len(self.faces)/2.)
        for face in self.faces:
            rows.extend((face.center/norm_scale).tolist());rows.extend(face.normal.tolist())
            rows.extend((face.half_span/norm_scale).tolist())
        while len(rows)<QUERY_DIM:
            rows.extend([0.]*8)
        if len(rows)!=QUERY_DIM:
            raise RuntimeError("Geometric query schema drift")
        return np.array(rows,np.float32)


def query_for_site(task, point, jaw_span=.06, table_z=0., mu=.4, rotation=None):
    """Geometric construction for the limited tabletop demo, not IK planning."""
    if rotation is None:
        if task=="grasp":
            rotation=np.diag([1.,-1.,-1.])
        elif task=="push":
            rotation=np.column_stack(([0.,1.,0.],[0.,0.,1.],[1.,0.,0.]))
        else:
            rotation=np.column_stack(([1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]))
    faces=active_faces(task,jaw_span)
    center=np.mean([f.center for f in faces],axis=0)
    tcp=np.asarray(point)-np.asarray(rotation)@center
    direction=rotation[:,2] if task=="grasp" else rotation@faces[0].normal
    return TaskQuery(task,tcp,rotation,direction,jaw_span,table_z,mu)


def hull_edge_margin(points2, center2):
    points2=np.unique(np.asarray(points2),axis=0)
    if len(points2)<3 or np.linalg.matrix_rank(points2-points2.mean(0))<2:
        return None
    hull=ConvexHull(points2)
    equations=hull.equations
    distances=-(equations[:,:2]@center2+equations[:,2]) / np.linalg.norm(equations[:,:2],axis=1)
    return float(distances.min()),float(hull.volume),hull.vertices

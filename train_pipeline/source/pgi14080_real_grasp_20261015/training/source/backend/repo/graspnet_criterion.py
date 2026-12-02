"""GraspNet-1Billion success criterion, re-implemented on point clouds.

Reference: graspnetAPI (github.com/graspnet/graspnetAPI, commit eb57dd2) --
``utils/eval_utils.py`` (``collision_detection``, ``get_grasp_score``,
``eval_grasp``), ``utils/config.py`` and the vendored dex-net
``utils/dexnet/grasping/{grasp,contacts,quality}.py``.  Read those files before
changing anything here; every rule below is annotated with the line it mirrors.

What the official evaluator actually computes for one grasp
-----------------------------------------------------------
1. Width is clipped to [0, 0.1] (graspnet_eval.py ``eval_scene``).
2. Collision / empty test in the grasp frame (x = approach, y = closing,
   z = height; origin = translation) against the voxel-downsampled (8 mm) object
   models of the scene plus a table slab, cropped to the object AABB +- 5 cm
   (eval_utils.py ``collision_detection``).  Colliding or "empty" (< 10 points
   strictly between the fingers) grasps score -1.
3. Otherwise the grasp becomes a dex-net ``ParallelJawPtGrasp3D`` with
   ``center = translation + depth * approach`` (the finger-TIP line),
   ``axis = R[:, 1]`` and the clipped width.
4. ``close_fingers``: each jaw starts at ``center -+ width/2 * axis`` and marches
   along the axis TOWARDS THE CENTRE ONLY (half the width), stopping at the first
   SDF zero-crossing (``|sdf| < 0.707 voxel``).  Both jaws must hit, otherwise
   the quality is 0.  Contacts therefore lie ON the grasp axis.
5. ``PointGraspMetrics3D.grasp_quality`` with ``quality_method='force_closure'``
   and exactly two contacts takes the **antipodal shortcut**
   ``PointGraspMetrics3D.force_closure(c1, c2, mu)`` (quality.py:105-109):
   for each contact, ``alpha = arccos(|n . (p_other - p)| / (|n| |p_other - p|))``
   and the grasp fails if ``alpha > arctan(mu)`` at either contact.
   Consequently ``num_cone_faces=8``, ``soft_fingers``, ``torque_scaling``,
   ``wrench_norm_thresh`` and ``wrench_regularizer`` from config.py are **never
   used** for parallel-jaw grasps -- the QP / wrench-cone branch
   (``force_closure_qp``) is only reached with != 2 contacts.  We still provide
   an exact port of that branch (``wrench_cone_force_closure``) for diagnostics.
6. ``get_grasp_score`` sweeps mu = 1.2, 1.0, ..., 0.2 and returns the smallest
   mu of the contiguous force-closure run starting at 1.2 (``-1`` if not FC at
   1.2).  Labels / API scores use ``s = 1.1 - mu``.

Two contact models (steps 4-5); everything else is shared
-------------------------------------------------------
``contact_model="sdf"`` -- exact vectorised port of dex-net's SDF path
  (``SdfGrid`` = ``Sdf3D`` trilinear lookup incl. clamping, ``sdf_find_contacts`` =
  line march with samples_per_grid=2, ``|sdf| < res*sqrt(2)/2`` surface band,
  quadratic zero crossing incl. its "next |sdf| smaller" rule and 1e-10 / +-1
  voxel rejections, ``Contact3D`` normal = SVD plane fit to the 27 offsets of
  radius 1.5 voxels that fall in the band).  On the official ``textured.sdf``
  data it reproduces the evaluator bit-for-bit (validation: 100 % mu*).  From a
  point cloud, ``SdfGrid.from_points`` fills the grid with the signed distance
  to the nearest point's tangent plane, on GraspNet's grid rule (100^3 cells,
  resolution = max AABB extent / 90, centred -- verified on 6 models).  This is
  the variant to use when the whole object is available in its model frame:
  the official SDF normal differs from the true surface normal by a median of
  ~6 deg (voxel quantisation of the 27-sample plane fit), and those artefacts
  are only reproducible on the same grid.
``contact_model="geometric"`` -- grid-free approximation for reduced / partial
  geometry, where the official grid is unknowable:
* Surface  = the given points.  The line of action becomes a cylinder of radius
  ``capture_radius`` around the grasp axis; a jaw's contact is the candidate
  point with the smallest travel along its closing direction inside
  ``[jaw start - r, centre + r]`` (the +-r margin mirrors dex-net's
  0.707-voxel surface band plus its 1-voxel quadratic zero-crossing slack).
  The contact position is that point projected onto the axis (dex-net contacts
  are on the axis too).
* Default ``capture_radius = 1.5 * h`` with ``h = sqrt(area per point)``
  estimated from the 8-NN distance (``h = median(d_8) * sqrt(pi / 8)``).  For a
  uniformly random surface sample the probability that the line pierces a face
  without any point inside the cylinder is ``exp(-pi r^2 / h^2) ~ 1e-3`` at
  1.5 h (normal incidence); larger radii start to catch edges the thin dex-net
  line would pass.
* Normals = supplied normals or PCA over k nearest neighbours; orientation is
  irrelevant for the official test (it uses ``|n . d|``).

Everything is batched over grasps with numpy (GEMM based, chunked).

Related facts (same commit)
---------------------------
* AP averages over all SIX mu values incl. 1.2: list at graspnet_eval.py:117,
  (TOP_K, 6) Precision@k matrix filled at :191-197, ``ap = np.mean(res)`` over the
  whole (scenes, 256, 50, 6) array at :246-247 (also :266, :285, :304).  The
  CVPR paper text's 0.2..1.0 is not what the code does.
* Stored ``grasp_label/NNN_labels.npz`` scores use mu in {0.1, 0.2, ..., 1.0}; the
  evaluator's value is the smallest list entry >= the label (checked on 440
  label grasps of object 024: 100 % after this mapping; label -1 can be
  evaluator 1.2).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

# ----------------------------------------------------------------------------- constants
FRICTION_COEFS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)          # graspnet_eval.py list_coe_of_friction
FORCE_CLOSURE_CONFIG = dict(                               # utils/config.py get_config()
    quality_method="force_closure", num_cone_faces=8, soft_fingers=1,
    quality_type="quasi_static", all_contacts_required=1, check_approach=False,
    torque_scaling=0.01, wrench_norm_thresh=0.001, wrench_regularizer=1e-10)
FINGER_HEIGHT = 0.02          # eval_utils.collision_detection: height
DEPTH_BASE = 0.02             # depth_base
FINGER_WIDTH = 0.01           # finger_width (thickness along the closing axis)
MAX_WIDTH = 0.1               # eval_scene(max_width=0.1)
EMPTY_THRESH = 10             # collision_detection(empty_thresh=10)
WORKSPACE_OUTLIER = 0.05      # collision_detection(outlier=0.05)
COLLISION_VOXEL = 0.008       # eval_scene: voxel_sample_points(model, 0.008)
SOFT_FINGER_RADIUS = 0.005    # quality.grasp_matrix default finger_radius
DEFAULT_CAPTURE_FACTOR = 1.5
DEFAULT_NORMAL_K = 16


# ----------------------------------------------------------------------------- grasps
@dataclass
class Grasps:
    """Batch of parallel-jaw grasps in GraspNet convention.

    R[:, :, 0] = approach, R[:, :, 1] = closing (jaw) axis, R[:, :, 2] = height axis;
    t = gripper-frame origin; fingers span x in (-depth_base, depth)."""
    R: np.ndarray        # (G, 3, 3)
    t: np.ndarray        # (G, 3)
    width: np.ndarray    # (G,)
    depth: np.ndarray    # (G,)

    def __len__(self):
        return len(self.t)

    @classmethod
    def from_array(cls, arr, clip_width=True, max_width=MAX_WIDTH):
        """From a GraspGroup-style (G, 17) array [score, width, height, depth, R(9), t(3), obj]."""
        arr = np.asarray(arr, dtype=np.float64).reshape(-1, 17)
        w = arr[:, 1].copy()
        if clip_width:                                       # graspnet_eval.py eval_scene
            w[w < 0] = 0
            w[w > max_width] = max_width
        return cls(arr[:, 4:13].reshape(-1, 3, 3).copy(), arr[:, 13:16].copy(), w,
                   arr[:, 3].copy())

    @classmethod
    def grasp_frame(cls, width, depth):
        """Identity poses: use when the points are already expressed in the grasp frame."""
        width = np.atleast_1d(np.asarray(width, dtype=np.float64))
        depth = np.broadcast_to(np.asarray(depth, dtype=np.float64), width.shape).copy()
        G = len(width)
        return cls(np.repeat(np.eye(3)[None], G, 0), np.zeros((G, 3)), width, depth)

    def to_array(self, score=None, height=FINGER_HEIGHT, object_id=-1):
        G = len(self)
        out = np.zeros((G, 17))
        out[:, 0] = 0 if score is None else score
        out[:, 1], out[:, 2], out[:, 3] = self.width, height, self.depth
        out[:, 4:13] = self.R.reshape(G, 9)
        out[:, 13:16] = self.t
        out[:, 16] = object_id
        return out

    def dexnet_center_axis(self):
        """eval_utils.collision_detection: center = t + R @ [depth, 0, 0]; axis = R[:, 1]
        (ParallelJawPtGrasp3D normalises the axis)."""
        center = self.t + self.R[:, :, 0] * self.depth[:, None]
        axis = self.R[:, :, 1] / np.linalg.norm(self.R[:, :, 1], axis=1, keepdims=True)
        return center, axis


# ----------------------------------------------------------------------------- geometry
def point_spacing(points, k=8):
    """Area-per-point length h = sqrt(A / N) from the k-NN distance (median)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=np.float64)
    k = min(k, len(points) - 1)
    d, _ = cKDTree(points).query(points, k=k + 1)
    return float(np.median(d[:, k]) * math.sqrt(math.pi / k))


def estimate_normals(points, k=DEFAULT_NORMAL_K):
    """Unoriented PCA normals from k nearest neighbours (orientation is irrelevant
    for the official antipodal test, which uses |n . d|)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=np.float64)
    k = min(k, len(points))
    _, idx = cKDTree(points).query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vec = np.linalg.eigh(cov)
    return vec[:, :, 0]


def voxel_downsample(points, voxel=COLLISION_VOXEL):
    """Open3D ``voxel_down_sample`` (the evaluator's ``voxel_sample_points``): voxel
    grid anchored at min_bound - voxel/2, one averaged point per occupied voxel.
    Output order differs from Open3D (unordered map); the point set is the same."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return points.copy()
    origin = points.min(axis=0) - voxel * 0.5
    key = np.floor((points - origin) / voxel).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, points)
    return out / cnt[:, None]


def crop_workspace(scene_points, object_points, outlier=WORKSPACE_OUTLIER):
    """collision_detection's crop: scene points inside the object AABB +- outlier (strict)."""
    lo = object_points.min(axis=0) - outlier
    hi = object_points.max(axis=0) + outlier
    m = np.all((scene_points > lo) & (scene_points < hi), axis=1)
    return scene_points[m]


# ----------------------------------------------------------------------------- collision
def collision_empty_masks(scene_points, grasps: Grasps, empty_thresh=EMPTY_THRESH,
                          chunk_elems=2_000_000, return_inner_count=False):
    """Verbatim port of eval_utils.collision_detection masks (strict inequalities).

    ``scene_points`` must already be what the evaluator would use: voxel-downsampled
    (8 mm) object model(s) + table, cropped with ``crop_workspace`` for the object
    the grasp is assigned to.  Returns (collision, empty); like the official code
    the returned ``collision`` does NOT include ``empty`` -- combine with ``|``."""
    P = np.asarray(scene_points, dtype=np.float64)
    G = len(grasps)
    coll = np.zeros(G, dtype=bool)
    inner_n = np.zeros(G, dtype=np.int64)
    if len(P) == 0 or G == 0:
        empty = inner_n < empty_thresh
        return (coll, empty, inner_n) if return_inner_count else (coll, empty)
    h, db, fw = FINGER_HEIGHT, DEPTH_BASE, FINGER_WIDTH
    step = max(1, chunk_elems // len(P))
    for s in range(0, G, step):
        sl = slice(s, s + step)
        R, t = grasps.R[sl], grasps.t[sl]
        w = grasps.width[sl][:, None]
        d = grasps.depth[sl][:, None]
        # target = (workspace - grasp_point) @ grasp_pose   (row vectors)
        tx = P @ R[:, :, 0].T - np.einsum("gi,gi->g", t, R[:, :, 0])  # (N, g)
        ty = P @ R[:, :, 1].T - np.einsum("gi,gi->g", t, R[:, :, 1])
        tz = P @ R[:, :, 2].T - np.einsum("gi,gi->g", t, R[:, :, 2])
        tx, ty, tz = tx.T, ty.T, tz.T                                    # (g, N)
        mask1 = (tz > -h / 2) & (tz < h / 2)
        mask2 = (tx > -db) & (tx < d)
        mask3 = ty > -(w / 2 + fw)
        mask4 = ty < -w / 2
        mask5 = ty < (w / 2 + fw)
        mask6 = ty > w / 2
        mask7 = (tx > -(db + fw)) & (tx < -db)
        left = mask1 & mask2 & mask3 & mask4
        right = mask1 & mask2 & mask5 & mask6
        bottom = mask1 & mask3 & mask5 & mask7
        inner = mask1 & mask2 & (~mask4) & (~mask6)
        coll[sl] = np.any(left | right | bottom, axis=1)
        inner_n[sl] = inner.sum(axis=1)
    empty = inner_n < empty_thresh
    return (coll, empty, inner_n) if return_inner_count else (coll, empty)


# ----------------------------------------------------------------------------- contacts
def find_contacts(points, normals, centers, axes, widths, capture_radius,
                  normal_mode="first", chunk_elems=2_000_000):
    """Point-set version of ParallelJawPtGrasp3D.close_fingers (check_approach=False).

    Jaw 1 starts at c - w/2 a and moves along +a, jaw 2 starts at c + w/2 a and
    moves along -a; each only travels to the centre.  Returns dict with
    found (G,), s (G,2) axial coordinates of the contacts, points (G,2,3) (on
    the axis, like dex-net), normals (G,2,3) (outward w.r.t. the jaw, i.e.
    n . in_direction <= 0 as in Contact3D._compute_normal) and index (G,2)."""
    P = np.asarray(points, dtype=np.float64)
    Nrm = np.asarray(normals, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    a = np.asarray(axes, dtype=np.float64)
    w = np.asarray(widths, dtype=np.float64)
    G, N = len(c), len(P)
    r = float(capture_radius)
    s_out = np.full((G, 2), np.nan)
    idx_out = np.full((G, 2), -1, dtype=np.int64)
    n_out = np.full((G, 2, 3), np.nan)
    if N == 0 or G == 0:
        found = np.zeros(G, dtype=bool)
        return dict(found=found, s=s_out, points=np.full((G, 2, 3), np.nan), normals=n_out,
                    index=idx_out)
    pp = np.einsum("ni,ni->n", P, P)
    step = max(1, chunk_elems // N)
    for st in range(0, G, step):
        sl = slice(st, st + step)
        cc, aa, ww = c[sl], a[sl], w[sl][:, None]
        g = len(cc)
        s = (P @ aa.T).T - np.einsum("gi,gi->g", cc, aa)[:, None]                  # (g, N)
        dist2 = pp[None, :] - 2.0 * (P @ cc.T).T + np.einsum("gi,gi->g", cc, cc)[:, None]
        near = (dist2 - s * s) <= r * r
        cand1 = near & (s >= -ww / 2 - r) & (s <= r)
        cand2 = near & (s <= ww / 2 + r) & (s >= -r)
        s1 = np.where(cand1, s, np.inf)
        s2 = np.where(cand2, s, -np.inf)
        i1, i2 = s1.argmin(axis=1), s2.argmax(axis=1)
        ar = np.arange(g)
        v1, v2 = s1[ar, i1], s2[ar, i2]
        ok1, ok2 = np.isfinite(v1), np.isfinite(v2)
        s_out[sl, 0] = np.where(ok1, v1, np.nan)
        s_out[sl, 1] = np.where(ok2, v2, np.nan)
        idx_out[sl, 0] = np.where(ok1, i1, -1)
        idx_out[sl, 1] = np.where(ok2, i2, -1)
        for j, (ii, vv, cand, ok) in enumerate(((i1, v1, cand1, ok1), (i2, v2, cand2, ok2))):
            nh = Nrm[ii]                                                             # (g, 3)
            if normal_mode == "layer":
                # mean of sign-aligned normals of the first surface layer (|s - s_hit| <= r)
                layer = cand & (np.abs(s - np.where(ok, vv, 0)[:, None]) <= r)
                sign = np.sign(nh @ Nrm.T)                                           # (g, N)
                sign[sign == 0] = 1
                nh = (layer * sign) @ Nrm
                nh /= np.maximum(np.linalg.norm(nh, axis=1, keepdims=True), 1e-12)
            elif normal_mode != "first":
                raise ValueError(normal_mode)
            in_dir = aa if j == 0 else -aa
            flip = np.einsum("gi,gi->g", nh, in_dir) > 0                            # outward
            nh = np.where(flip[:, None], -nh, nh)
            n_out[sl, j] = np.where(ok[:, None], nh, np.nan)
    found = np.isfinite(s_out).all(axis=1)
    cpts = c[:, None, :] + s_out[:, :, None] * a[:, None, :]
    return dict(found=found, s=s_out, points=cpts, normals=n_out, index=idx_out)


# ----------------------------------------------------------------------------- force closure
def antipodal_angles(p1, n1, p2, n2):
    """Angles used by PointGraspMetrics3D.force_closure (use_abs_value=True).

    alpha_k = arccos(|n_k . (p_other - p_k)| / (|n_k| |p_other - p_k|)).
    Degenerate contacts can produce NaN; antipodal_force_closure rejects it."""
    p1, n1, p2, n2 = (np.asarray(x, dtype=np.float64) for x in (p1, n1, p2, n2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = []
        for n, p, q in ((-n1, p1, p2), (-n2, p2, p1)):
            diff = q - p
            proj = np.abs(np.sum(n * diff, axis=-1)) / np.linalg.norm(n, axis=-1)
            out.append(np.arccos(proj / np.linalg.norm(diff, axis=-1)))
    same = np.all(p1 == p2, axis=-1)
    return out[0], out[1], same


def antipodal_force_closure(alpha1, alpha2, same_point, mu, valid=True):
    """PointGraspMetrics3D.force_closure with non-finite angles rejected."""
    th = np.arctan(mu)
    bad = ~np.isfinite(alpha1) | ~np.isfinite(alpha2) | (alpha1 > th) | (alpha2 > th)
    return np.asarray(valid) & ~np.asarray(same_point) & ~bad


def official_min_mu(fc_table, coefs=FRICTION_COEFS):
    """Vectorised eval_utils.get_grasp_score.

    ``fc_table`` is (G, len(coefs)) bool in ASCENDING mu order.  The official loop
    walks mu descending (1.2 -> 0.2) and returns the last mu before the first
    failure, i.e. the bottom of the contiguous FC run that starts at 1.2; -1 if
    the grasp is not FC at 1.2."""
    fc = np.asarray(fc_table, dtype=bool)
    desc = fc[:, ::-1]
    coefs_desc = np.round(np.asarray(coefs, dtype=np.float64)[::-1], 2)
    fail = ~desc
    any_fail = fail.any(axis=1)
    first_fail = fail.argmax(axis=1)
    mu = np.where(any_fail, coefs_desc[np.maximum(first_fail - 1, 0)], coefs_desc[-1])
    return np.where(desc[:, 0], mu, -1.0)


def score_from_mu(mu):
    """Label / API convention s = 1.1 - mu; -1 stays -1 (never FC / invalid)."""
    mu = np.asarray(mu, dtype=np.float64)
    return np.where(mu > 0, 1.1 - mu, -1.0)


# ----------------------------------------------------------------------------- SDF port
_SDF_OFFSETS = None


def _sdf_offsets():
    """Sdf3D.surface_normal sample offsets (delta=1.5, same loop order and float values)."""
    global _SDF_OFFSETS
    if _SDF_OFFSETS is None:
        out, delta = [], 1.5
        dx = -delta
        while dx <= delta:
            dy = -delta
            while dy <= delta:
                dz = -delta
                while dz <= delta:
                    d = np.array([dx, dy, dz])
                    if dx != 0 or dy != 0 or dz != 0:
                        d = delta * d / np.linalg.norm(d)
                    out.append(d)
                    dz += delta
                dy += delta
            dx += delta
        _SDF_OFFSETS = np.array(out)
    return _SDF_OFFSETS


def _f32(x):
    """autolab_core PointCloud casts coordinates to float32 on every frame change."""
    return np.asarray(x, dtype=np.float32).astype(np.float64)


@dataclass
class SdfGrid:
    """Signed distance grid with dex-net ``Sdf3D`` semantics (negative inside, metres).

    grid -> object:  x = resolution * g + origin   (autolab SimilarityTransform)
    object -> world: x_w = pose[:3, :3] @ x + pose[:3, 3]  (optional)."""
    data: np.ndarray
    origin: np.ndarray
    resolution: float
    pose: np.ndarray = None

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=np.float64)
        self.origin = np.asarray(self.origin, dtype=np.float64)
        self.dims = np.array(self.data.shape)
        self.surface_thresh = self.resolution * np.sqrt(2) / 2          # Sdf3D.__init__
        self._inv_s = 1.0 / self.resolution
        self._surface_world = None

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_sdf_file(cls, path, pose=None):
        """meshpy SdfFile._read_3d format (dims / origin / resolution / values, x fastest)."""
        with open(path, "r") as f:
            dims = [int(v) for v in f.readline().split()]
            origin = [float(v) for v in f.readline().split()]
            res = float(f.readline())
            vals = np.array(f.read().split(), dtype=np.float64)
        data = vals.reshape(dims[2], dims[1], dims[0]).transpose(2, 1, 0)
        return cls(data, np.array(origin), res, pose)

    @staticmethod
    def official_grid(points, dims=100, padding=5):
        """GraspNet's SDF grid rule, verified on 6 models: cubic ``dims``^3 grid,
        resolution = max AABB extent / (dims - 2 * padding), centred on the AABB."""
        points = np.asarray(points, dtype=np.float64)
        lo, hi = points.min(axis=0), points.max(axis=0)
        res = float((hi - lo).max() / (dims - 2 * padding))
        origin = 0.5 * (lo + hi) - 0.5 * dims * res
        return origin, res

    @classmethod
    def from_points(cls, points, normals, origin=None, resolution=None, dims=100,
                    band=3.0, pose=None):
        """Node values from an oriented point set: signed distance to the tangent plane
        of the nearest point (within ``band`` voxels; signed Euclidean distance
        beyond).  ``points``/``normals`` in the object frame of the grid; normals
        must point outwards (see ``orient_normals``)."""
        from scipy.spatial import cKDTree
        P = np.asarray(points, dtype=np.float64)
        Nn = np.asarray(normals, dtype=np.float64)
        Nn = Nn / np.linalg.norm(Nn, axis=1, keepdims=True)
        if origin is None or resolution is None:
            origin, resolution = cls.official_grid(P, dims)
        dims = np.broadcast_to(np.asarray(dims), (3,))
        axes = [np.arange(d) * resolution + o for d, o in zip(dims, origin)]
        X = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        d, i = cKDTree(P).query(X, workers=1)
        plane = np.einsum("ij,ij->i", X - P[i], Nn[i])
        val = np.where(d <= band * resolution, plane, np.sign(plane) * d)
        return cls(val.reshape(tuple(dims)), np.asarray(origin), float(resolution), pose)

    # -- frames -----------------------------------------------------------------
    def world_to_grid(self, x):
        x = _f32(x)
        if self.pose is not None:
            x = (x - self.pose[:3, 3]) @ self.pose[:3, :3]
        return x * self._inv_s + (-self._inv_s * self.origin)

    def grid_to_world(self, g):
        x = _f32(g) * self.resolution + self.origin
        if self.pose is not None:
            x = x @ self.pose[:3, :3].T + self.pose[:3, 3]
        return x

    def dir_to_grid(self, v):
        v = np.asarray(v, dtype=np.float64)
        return v if self.pose is None else v @ self.pose[:3, :3]

    def dir_to_world(self, v):
        v = np.asarray(v, dtype=np.float64)
        return v if self.pose is None else v @ self.pose[:3, :3].T

    # -- Sdf3D._signed_distance, vectorised ------------------------------------
    def values(self, coords):
        """Trilinear SDF value at grid coords (..., 3).  In-bounds: clamp to the grid,
        corners outside count as 0 (as Sdf3D).  Out-of-bounds: distance to the
        nearest surface voxel + its value (Sdf3D uses a RANDOM subset of 1000
        surface voxels there -- non-deterministic upstream; only reached > 5 voxels
        away from the object, so it never creates a surface hit)."""
        c = np.asarray(coords, dtype=np.float64)
        shp = c.shape[:-1]
        c = c.reshape(-1, 3)
        out = np.full(len(c), np.nan)
        fin = np.isfinite(c).all(axis=1)
        oob = fin & (np.any(c < 0, axis=1) | np.any(c >= self.dims, axis=1))
        if oob.any():
            out[oob] = self._oob_values(c[oob])
        ib = fin & ~oob
        if ib.any():
            cb = np.clip(c[ib], 0, self.dims - 1)
            lo = np.floor(cb)
            acc = np.zeros(len(cb))
            for corner in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                           (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)):
                p = lo + np.array(corner)
                w = np.prod(1.0 - np.abs(p - cb), axis=1)
                pi = p.astype(np.int64)
                inside = np.all(pi < self.dims, axis=1)
                v = np.zeros(len(cb))
                q = pi[inside]
                v[inside] = self.data[q[:, 0], q[:, 1], q[:, 2]]
                acc += w * v
            out[ib] = acc
        return out.reshape(shp)

    def _oob_values(self, c):
        from scipy.spatial import cKDTree
        if self._surface_world is None:
            idx = np.argwhere(np.abs(self.data) < self.surface_thresh)
            self._surface_world = (cKDTree(idx * self.resolution + self.origin),
                                   self.data[idx[:, 0], idx[:, 1], idx[:, 2]])
        tree, sval = self._surface_world
        d, i = tree.query(c * self.resolution + self.origin)
        return d + sval[i]


def _quad_zero_crossing(x1, y1, x2, y2, x3, y3, eps=1.0):
    """Vectorised Sdf3D.find_zero_crossing_quadratic.  Returns (ok, x_zc)."""
    v = x2 - x1
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    nz = v != 0
    k = np.argmax(nz, axis=-1)                                   # first non-zero component
    vk = np.take_along_axis(v, k[..., None], -1)[..., 0]
    t2 = np.take_along_axis(x2 - x1, k[..., None], -1)[..., 0] / vk
    t3 = np.take_along_axis(x3 - x1, k[..., None], -1)[..., 0] / vk
    # solve [[0,0,1],[t2^2,t2,1],[t3^2,t3,1]] w = y
    c = y1
    den = t2 * t3 * (t2 - t3)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = ((y2 - c) * t3 - (y3 - c) * t2) / den
        b = ((y3 - c) * t2 * t2 - (y2 - c) * t3 * t3) / den
        disc = b * b - 4 * a * c
        sq = np.sqrt(np.where(disc >= 0, disc, 0.0))
        r1 = (-b + sq) / (2 * a)
        r2 = (-b - sq) / (2 * a)
    real = disc >= 0
    in1 = real & (r1 >= 0) & (r1 <= 10)
    in2 = real & (r2 >= 0) & (r2 <= 10)
    t_zc = np.where(in1, r1, np.where(in2, r2, np.nan))
    both = in1 & in2 & (r1 != r2)
    if np.any(both):                      # np.roots keeps the LAST valid root: ask it
        for idx in zip(*np.nonzero(both)):
            w = np.array([a[idx], b[idx], c[idx]])
            sel = None
            for r in np.roots(w):
                if 0 <= r <= 10 and not np.iscomplex(r):
                    sel = r
            t_zc[idx] = np.real(sel)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_zc = np.where(np.isnan(t_zc), -b / (2 * a), t_zc)
    with np.errstate(invalid="ignore"):
        ok = (np.abs(a) >= 1e-10) & np.isfinite(den) & (den != 0) & (t_zc >= -eps) & (t_zc <= eps)
        return ok, x1 + np.where(ok, t_zc, 0.0)[..., None] * v


def sdf_find_contacts(sdf: SdfGrid, centers, axes, widths, min_width=0.0):
    """Vectorised ParallelJawPtGrasp3D.close_fingers(check_approach=False) +
    find_contact + Contact3D._compute_normal on an ``SdfGrid``.

    Returns found (G,), points (G, 2, 3) world, normals (G, 2, 3) outward (world)."""
    c = np.asarray(centers, dtype=np.float64)
    a = np.asarray(axes, dtype=np.float64)
    w = np.asarray(widths, dtype=np.float64)
    G = len(c)
    num = np.maximum((2 * (w * sdf._inv_s) / 2).astype(np.int64), 3)   # samples_per_grid=2
    S = int(num.max()) if G else 3
    valid = np.arange(S)[None, :] < num[:, None]
    half = (w / 2 - min_width / 2)[:, None]
    # np.linspace(0, half, num): i * step, last sample exactly = half
    tt = np.arange(S)[None, :] * (half / (num - 1)[:, None])
    tt = np.where(np.arange(S)[None, :] == (num - 1)[:, None], half, tt)
    pts_out = np.full((G, 2, 3), np.nan)
    nrm_out = np.full((G, 2, 3), np.nan)
    ok_out = np.zeros((G, 2), dtype=bool)
    for j, sgn in ((0, 1.0), (1, -1.0)):
        g0 = c - sgn * (w / 2)[:, None] * a                             # endpoints
        d = sgn * a
        loa_w = g0[:, None, :] + tt[..., None] * d[:, None, :]
        L = sdf.world_to_grid(loa_w.reshape(-1, 3)).reshape(G, S, 3)
        sd = sdf.values(L)
        on = (np.abs(sd) < sdf.surface_thresh) & valid
        last = (num - 1)[:, None]
        idx = np.arange(S)[None, :]
        im1, ip1 = np.clip(idx - 1, 0, S - 1), np.clip(idx + 1, 0, S - 1)
        im2, ip2 = np.clip(idx - 2, 0, S - 1), np.clip(idx + 2, 0, S - 1)
        take = lambda arr, ii: np.take_along_axis(arr, np.broadcast_to(ii, (G, S))[..., None]
                                                  if arr.ndim == 3 else np.broadcast_to(ii, (G, S)),
                                                  axis=1)
        first = idx == 0
        at_last = idx == last
        # triple (x1, x2, x3) per case
        i1 = np.where(first, idx, np.where(at_last, im2, im1))
        i2 = np.where(first, ip1, np.where(at_last, im1, idx))
        i3 = np.where(first, ip2, np.where(at_last, idx, ip1))
        okq, zc = _quad_zero_crossing(take(L, i1), take(sd, i1), take(L, i2), take(sd, i2),
                                      take(L, i3), take(sd, i3))
        nxt = take(sd, ip1)
        cond = on & okq & (at_last | ~(np.abs(nxt) < np.abs(sd)))
        has = cond.any(axis=1)
        k = cond.argmax(axis=1)
        zc_k = np.where(has[:, None], zc[np.arange(G), k], L[:, 0])
        # Contact3D: point to world (float32), back to grid, on_surface + plane fit
        p_world = sdf.grid_to_world(zc_k)
        cg = sdf.world_to_grid(p_world)
        on_c = np.abs(sdf.values(cg)) < sdf.surface_thresh
        nrm_g = _sdf_surface_normals(sdf, cg)
        in_dir = sdf.dir_to_grid(d)
        flip = np.einsum("gi,gi->g", in_dir, nrm_g) > 0
        nrm_g = np.where(flip[:, None], -nrm_g, nrm_g)
        good = has & on_c & np.isfinite(nrm_g).all(axis=1)
        pts_out[:, j] = np.where(good[:, None], p_world, np.nan)
        nrm_out[:, j] = np.where(good[:, None], sdf.dir_to_world(nrm_g), np.nan)
        ok_out[:, j] = good
    return dict(found=ok_out.all(axis=1), points=pts_out, normals=nrm_out, jaw_found=ok_out)


def _sdf_surface_normals(sdf: SdfGrid, coords):
    """Sdf3D.surface_normal: plane fit (SVD) to the 27 offsets (radius 1.5 voxels)
    whose SDF is inside the surface band.  Sign is not reproduced (irrelevant)."""
    off = _sdf_offsets()
    X = coords[:, None, :] + off[None]                                   # (M, 27, 3)
    v = sdf.values(X)
    m = np.abs(v) < sdf.surface_thresh
    cnt = m.sum(axis=1)
    mean = (X * m[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
    A = (X - mean[:, None]) * m[..., None]
    cov = np.einsum("mki,mkj->mij", A, A)
    _, vec = np.linalg.eigh(cov)
    n = vec[:, :, 0]
    for i in np.nonzero(cnt < 3)[0]:        # degenerate: follow numpy's SVD exactly
        if cnt[i] == 0:
            n[i] = np.nan
            continue
        Xi = X[i][m[i]]
        U, _, _ = np.linalg.svd((Xi - Xi.mean(0)).T)
        n[i] = U[:, 2]
    return n


def orient_normals(points, normals, k=10):
    """Consistent outward orientation (Hoppe et al. 1992): propagate along a minimum
    spanning tree of the kNN graph weighted by 1 - |n_i . n_j|, seeded at the
    point with the largest x (normal forced to +x)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    from scipy.spatial import cKDTree
    P = np.asarray(points, dtype=np.float64)
    Nn = np.asarray(normals, dtype=np.float64).copy()
    k = min(k, len(P) - 1)
    _, idx = cKDTree(P).query(P, k=k + 1)
    rows = np.repeat(np.arange(len(P)), k)
    cols = idx[:, 1:].ravel()
    wts = 1.0 - np.abs(np.einsum("ij,ij->i", Nn[rows], Nn[cols])) + 1e-6
    W = coo_matrix((wts, (rows, cols)), shape=(len(P), len(P))).tocsr()
    W = W.maximum(W.T)
    T = minimum_spanning_tree(W)
    T = T + T.T
    seed = int(np.argmax(P[:, 0]))
    if Nn[seed, 0] < 0:
        Nn[seed] = -Nn[seed]
    order, pred = breadth_first_order(T, seed, directed=False, return_predecessors=True)
    for i in order[1:]:
        if Nn[i] @ Nn[pred[i]] < 0:
            Nn[i] = -Nn[i]
    return Nn


# ----------------------------------------------------------------------------- batched API
def score_grasps(grasps, object_points, object_normals=None, scene_points=None, *,
                 capture_radius=None, capture_factor=DEFAULT_CAPTURE_FACTOR,
                 normal_k=DEFAULT_NORMAL_K, normal_mode="first", spacing=None,
                 coefs=FRICTION_COEFS, crop_object_points=None, clip_width=True,
                 contact_model="geometric", sdf=None):
    """Score many grasps with the official GraspNet-1Billion criterion.

    grasps          ``Grasps`` or (G, 17) GraspGroup array (camera or object frame);
                    use ``Grasps.grasp_frame`` if the points are in the grasp frame.
    object_points   (N, 3) surface points of the grasped object (our reduced geometry);
                    used for contacts / force closure (dex-net uses the object SDF).
    object_normals  (N, 3) optional; PCA(k=normal_k) normals otherwise.
    scene_points    optional (M, 3) collision cloud (8 mm voxel-downsampled models +
                    table, as the evaluator uses); enables collision / empty.
    crop_object_points  optional model points whose AABB +- 5 cm crops the scene
                    (official workspace crop).  If None no crop is applied.

    Returns a dict of arrays (G,): ``mu`` (official get_grasp_score value, FC only),
    ``score`` (1.1 - mu or -1), ``fc`` (G, 6) per-mu force closure, ``alpha`` (G, 2)
    radians, ``found``, contact points / normals / indices and, with scene points,
    ``collision``, ``empty``, ``mu_final`` / ``score_final`` (-1 when colliding
    or empty, as in eval_grasp)."""
    if not isinstance(grasps, Grasps):
        grasps = Grasps.from_array(grasps, clip_width=clip_width)
    center, axis = grasps.dexnet_center_axis()
    if contact_model == "sdf":
        if sdf is None:
            if object_normals is None:
                object_normals = orient_normals(object_points,
                                                estimate_normals(object_points, k=normal_k))
            sdf = SdfGrid.from_points(object_points, object_normals)
        con = sdf_find_contacts(sdf, center, axis, grasps.width)
        extra = dict(sdf_resolution=sdf.resolution)
    elif contact_model == "geometric":
        P = np.asarray(object_points, dtype=np.float64)
        if object_normals is None:
            object_normals = estimate_normals(P, k=normal_k)
        if capture_radius is None:
            if spacing is None:
                spacing = point_spacing(P)
            capture_radius = capture_factor * spacing
        con = find_contacts(P, object_normals, center, axis, grasps.width, capture_radius,
                            normal_mode=normal_mode)
        extra = dict(contact_index=con["index"], contact_s=con["s"],
                     capture_radius=float(capture_radius))
    else:
        raise ValueError(contact_model)
    p1, p2 = con["points"][:, 0], con["points"][:, 1]
    n1, n2 = con["normals"][:, 0], con["normals"][:, 1]
    a1, a2, same = antipodal_angles(p1, n1, p2, n2)
    found = con["found"]
    fc = np.stack([antipodal_force_closure(a1, a2, same, mu, found) for mu in coefs], axis=1)
    mu = official_min_mu(fc, coefs)
    out = dict(mu=mu, score=score_from_mu(mu), fc=fc, alpha=np.stack([a1, a2], 1),
               found=found, same_point=same, contact_points=con["points"],
               contact_normals=con["normals"], **extra)
    if scene_points is not None:
        S = np.asarray(scene_points, dtype=np.float64)
        if crop_object_points is not None:
            S = crop_workspace(S, np.asarray(crop_object_points, dtype=np.float64))
        coll, empty, n_inner = collision_empty_masks(S, grasps, return_inner_count=True)
        bad = coll | empty
        out.update(collision=coll, empty=empty, inner_count=n_inner,
                   mu_final=np.where(bad, -1.0, mu),
                   score_final=np.where(bad, -1.0, out["score"]))
    return out


def score_grasp(R, t, width, depth, object_points, object_normals=None, scene_points=None,
                **kw):
    """Single-grasp convenience wrapper around ``score_grasps``."""
    g = Grasps(np.asarray(R, dtype=np.float64)[None], np.asarray(t, dtype=np.float64)[None],
               np.clip(np.atleast_1d(float(width)), 0, MAX_WIDTH),
               np.atleast_1d(float(depth)))
    res = score_grasps(g, object_points, object_normals, scene_points, **kw)
    return {k: (v[0] if isinstance(v, np.ndarray) and v.ndim and len(v) == 1 else v)
            for k, v in res.items()}


# ----------------------------------------------------------------------------- wrench-cone (diagnostic)
def dexnet_tangents(normal_out, max_samples=1000):
    """Contact3D.tangents(direction=None, align_axes=True): inward direction and the
    tangent pair aligned to the object x axis (discrete 1000-step search)."""
    direction = -np.asarray(normal_out, dtype=np.float64)
    U, _, _ = np.linalg.svd(direction.reshape(3, 1))
    x, y = U[:, 1], U[:, 2]
    if np.cross(x, y).dot(direction) < 0:
        y = -y
    theta = 2 * np.pi * np.arange(max_samples) / float(max_samples)
    ip = np.cos(theta) * x[0] + np.sin(theta) * y[0]
    # dex-net keeps the first strictly-larger value, starting from max_ip = 0
    max_theta = theta[int(np.argmax(ip))] if ip.max() > 0 else 0.0
    v = np.cos(max_theta) * x + np.sin(max_theta) * y
    w = np.cross(direction, v)
    return direction, v, w


def dexnet_friction_cone(normal_out, in_direction, mu, num_cone_faces=8):
    """Contact3D.friction_cone incl. the slip check; returns (ok, cone (3, F), n_mag)."""
    in_normal, t1, t2 = dexnet_tangents(normal_out)
    d = np.asarray(in_direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    n_mag = max(float(d.dot(-np.asarray(normal_out))), 0.0)          # normal_force_magnitude
    tan = math.sqrt(d.dot(t1) ** 2 + d.dot(t2) ** 2)
    if mu * n_mag < tan:
        return False, None, n_mag
    j = np.arange(num_cone_faces) / float(num_cone_faces)
    tv = np.outer(t1, np.cos(2 * np.pi * j)) + np.outer(t2, np.sin(2 * np.pi * j))
    return True, in_normal[:, None] + mu * tv, n_mag


def dexnet_grasp_matrix(contacts, normals_out, in_dirs, mu, center_of_mass,
                        num_cone_faces=8, soft_fingers=True, torque_scaling=0.01,
                        finger_radius=SOFT_FINGER_RADIUS):
    """grasp_quality's force/torque assembly + PointGraspMetrics3D.grasp_matrix.
    Returns None when a friction cone fails (all_contacts_required=1 -> quality 0)."""
    forces, torques, normals = [], [], []
    for p, n_out, d in zip(contacts, normals_out, in_dirs):
        ok, cone, n_mag = dexnet_friction_cone(n_out, d, mu, num_cone_faces)
        if not ok:
            return None
        arm = np.asarray(p) - np.asarray(center_of_mass)
        tq = np.cross(arm[None, :], cone.T).T
        forces.append(n_mag * cone)
        torques.append(n_mag * tq)
        normals.append(n_mag * -np.asarray(n_out)[:, None])
    F, T, Nn = np.hstack(forces), np.hstack(torques), np.hstack(normals)
    cols = [np.vstack([F, torque_scaling * T])]
    if soft_fingers:
        torsion = np.pi * finger_radius ** 2 * mu * Nn * torque_scaling
        cols += [np.vstack([np.zeros_like(torsion), torsion]),
                 np.vstack([np.zeros_like(torsion), -torsion])]
    return np.hstack(cols)


def min_norm_in_hull(G, wrench_regularizer=1e-10, penalty=1e4):
    """min ||G v|| s.t. v >= 0, sum v = 1 (min_norm_vector_in_facet), solved with an
    NNLS exact-penalty reformulation instead of cvxopt; v renormalised afterwards."""
    from scipy.optimize import nnls
    G = np.asarray(G, dtype=np.float64)
    m = G.shape[1]
    rho = penalty * max(1.0, float(np.abs(G).max()))
    A = np.vstack([G, math.sqrt(wrench_regularizer) * np.eye(m), rho * np.ones((1, m))])
    b = np.zeros(A.shape[0])
    b[-1] = rho
    v, _ = nnls(A, b, maxiter=50 * m)
    if v.sum() <= 0:
        return float("inf"), v
    v = v / v.sum()
    val = v @ (G.T @ G + wrench_regularizer * np.eye(m)) @ v
    return float(math.sqrt(max(val, 0.0))), v


def wrench_cone_force_closure(contacts, normals_out, in_dirs, mu, center_of_mass,
                              cfg=FORCE_CLOSURE_CONFIG):
    """Port of the force_closure_qp branch (8-face cone, soft fingers, torque scaling
    0.01, ||w||min < 1e-3).  NOT used by the official evaluator for 2-contact grasps;
    provided to quantify how different that stricter test would be."""
    G = dexnet_grasp_matrix(contacts, normals_out, in_dirs, mu, center_of_mass,
                            cfg["num_cone_faces"], bool(cfg["soft_fingers"]),
                            cfg["torque_scaling"])
    if G is None:
        return 0
    mn, _ = min_norm_in_hull(G, cfg["wrench_regularizer"])
    return int(mn < cfg["wrench_norm_thresh"])

"""Ours depthpc_v2 table preprocessing ported from the frozen PyBullet SI path.

Only observed depth points are used. The separate executor still sees the full
unfiltered scene. Constants are copied from SI OURS_TABLE_PLANE, not fitted here.
"""
import hashlib
import numpy as np

WORLD_FROM_MODEL_T=np.array([.36,-.15,-.0655])
PARAMS=dict(distance_threshold=.005,ransac_n=3,num_iterations=1000,seed=0,
            max_normal_angle_deg=10.,keep_above_plane_m=.005)

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def remove_table_plane(pts,fallback_z=.055):
    import open3d as o3d
    pts=np.asarray(pts,dtype=np.float64)
    if pts.ndim!=2 or pts.shape[1]!=3 or not np.isfinite(pts).all() or len(pts)<3:
        raise ValueError('Plane input requires at least three finite observed points')
    cloud=o3d.geometry.PointCloud()
    cloud.points=o3d.utility.Vector3dVector(pts)
    o3d.utility.random.seed(PARAMS['seed'])
    model,inliers=cloud.segment_plane(distance_threshold=PARAMS['distance_threshold'],
        ransac_n=PARAMS['ransac_n'],num_iterations=PARAMS['num_iterations'])
    abcd=np.asarray(model,dtype=np.float64)
    norm=np.linalg.norm(abcd[:3])
    if norm>0 and abcd[2]<0:abcd=-abcd
    angle=float(np.degrees(np.arccos(np.clip(abcd[2]/norm,-1,1)))) if norm>0 else 180.
    if norm>0 and angle<PARAMS['max_normal_angle_deg'] and len(inliers)>0:
        abcd=abcd/norm
        signed=pts@abcd[:3]+abcd[3]
        kept=np.ascontiguousarray(pts[signed>PARAMS['keep_above_plane_m']])
        zc=-(abcd[0]*.15+abcd[1]*.15+abcd[3])/abcd[2]
        return kept,dict(fit='plane',plane=abcd.tolist(),normal_angle_deg=angle,n_inliers=len(inliers),
                         plane_height_at_center_m=float(zc),n_points_after=len(kept))
    kept=np.ascontiguousarray(pts[pts[:,2]>=float(fallback_z)])
    return kept,dict(fit='fallback_fixed_z',plane=abcd.tolist(),normal_angle_deg=angle,
                     n_inliers=len(inliers),plane_height_at_center_m=None,n_points_after=len(kept))

def preprocess(points_world):
    raw=np.asarray(points_world,dtype=np.float64)
    pts=raw-WORLD_FROM_MODEL_T
    keep=(pts[:,0]>=0)&(pts[:,0]<=.3)&(pts[:,1]>=0)&(pts[:,1]<=.3)&(pts[:,2]>=.04)&(pts[:,2]<=.3)
    cropped=np.ascontiguousarray(pts[keep])
    filtered,plane=remove_table_plane(cropped)
    # NativeOurs applies the same world->model translation on entry. Preserve
    # exact filtered model coordinates separately for a checked direct handoff.
    return filtered,dict(schema='ours_si_plane_v2_input_v1',parameters=PARAMS,
        world_from_model_t=WORLD_FROM_MODEL_T.tolist(),raw_count=len(raw),cropped_count=len(cropped),
        filtered_count=len(filtered),raw_sha256=digest(raw),cropped_sha256=digest(cropped),
        filtered_sha256=digest(filtered),plane=plane,uses_ground_truth=False)

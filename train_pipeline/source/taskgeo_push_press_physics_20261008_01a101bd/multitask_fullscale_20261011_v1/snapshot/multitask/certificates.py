"""Nominated-query contact certificates under an explicitly limited model.

These certify sampled local contact geometry, not a full push/press dynamics
problem. Uniform density and a fixed planar support are stated assumptions.
No absolute applied force is learned. Invalid means this nominated query fails
a known constraint, never that no valid operation exists on the whole object.
"""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from .geometry import TaskQuery, hand_geometry, triangle_normals, hull_edge_margin
from .source_api import load_collision_source

MARGIN_NAMES=("contact", "friction", "coverage", "edge", "access", "task_alignment")
MARGIN_SCALES=(1., .4, 1., .005, .002, .01)


def margin_state(values, known):
    values=np.asarray(values,float); known=np.asarray(known,bool)
    if np.any(known & ~np.isfinite(values)):
        raise ValueError("Known certificate margin must be finite")
    if np.any(known & (values<0)):
        return "invalid"
    return "valid" if known.all() else "unknown"


def _sample_triangles(tri,n,rng):
    _,area=triangle_normals(tri)
    ids=rng.choice(len(area),n,p=area/area.sum())
    a=np.sqrt(rng.random(n)); b=rng.random(n)
    t=tri[ids]
    return (1-a)[:,None]*t[:,0]+(a*(1-b))[:,None]*t[:,1]+(a*b)[:,None]*t[:,2]


@lru_cache(maxsize=64)
def _hand_samples(jaw_span,n):
    rng=np.random.default_rng(93117)
    parts=[];names=[]
    for name,(v,f) in hand_geometry(jaw_span).items():
        count=max(12,n//3)
        p=_sample_triangles(v[f],count,rng)
        parts.append(p);names.extend([name]*len(p))
    return np.concatenate(parts),np.array(names)


def _first_progress(field,points,direction,length,step,table_z=None):
    """Ray scan plus bisection on implicit geometry; not an SDF approximation."""
    times=np.linspace(0,length,int(np.ceil(length/step))+1)
    prev=0.
    for t in times:
        p=points+t*direction
        values=field(p)
        if table_z is not None:
            values=np.minimum(values,p[:,2]-table_z)
        if np.any(values<=0):
            low,high=prev,float(t)
            for _ in range(10):
                mid=(low+high)/2
                q=points+mid*direction
                v=field(q)
                if table_z is not None:
                    v=np.minimum(v,q[:,2]-table_z)
                if np.any(v<=0): high=mid
                else: low=mid
            return high
        prev=float(t)
    return None


def predict_stop(field,query,config):
    """First collision of sampled real whole-hand meshes on prescribed approach.

    For data generation field is exact CSG. At inference callers must use an
    observed/predicted surface oracle; exact object field is never an input.
    Table is included. The finite mesh-sample / step scope is recorded.
    """
    band=float(config["contact_band_m"])
    local,names=_hand_samples(round(query.jaw_span,8),int(config["hand_samples"]))
    active=np.concatenate([face.sample(int(config["face_samples"]),np.random.default_rng(7711+i))
                           for i,face in enumerate(query.faces)])
    direction=query.direction
    start=query.tcp-direction*query.approach_m
    p=local@query.rotation.T+start
    a=active@query.rotation.T+start
    progress=_first_progress(field,p,direction,query.approach_m,float(config["access_step_m"]),query.table_z)
    active_progress=_first_progress(field,a,direction,query.approach_m,float(config["access_step_m"]),query.table_z)
    # Never continue through an earlier collision merely to reach a nice patch.
    stop=query.approach_m if progress is None else progress
    if active_progress is not None: stop=min(stop,active_progress)
    tcp=start+stop*direction
    table_values=(p+stop*direction)[:,2]-query.table_z
    contact_values=field(p+stop*direction)
    hit_idx=int(np.argmin(np.minimum(table_values,contact_values)))
    owner="table" if table_values[hit_idx]<contact_values[hit_idx] else str(names[hit_idx])
    margin=None if active_progress is None else band-abs(active_progress-stop)
    if query.task=="grasp":
        # As in the existing protected grasp approach, an initial boundary
        # contact is followed by closure at that actual stop pose. Palm contact
        # alone is not assumed to be failure. The later inner-face certificate
        # decides whether closure has two supported patches. Table contact and
        # initial penetration still fail this nominated operation.
        margin=band if owner!="table" and stop>0 else -band
    return {"tcp":tcp,"remaining_m":float(query.approach_m-stop),
            "first_component":owner,"progress_m":float(stop),
            "active_progress_m":active_progress,"access_margin_m":margin,
            "scope":"finite_triangle_samples_plus_exact_table_and_implicit_field"}


def _contact_layers(field,query,stop,config):
    faces=[];motions=[]
    for i,face in enumerate(query.faces):
        move=np.zeros(3)
        if query.task=="grasp":
            samples=face.sample(int(config["face_samples"]),np.random.default_rng(1823+i))
            world=samples@query.rotation.T+stop["tcp"]
            direction=query.rotation@face.normal
            length=max((query.jaw_span-.002)/2,0)
            progress=_first_progress(field,world,direction,length,float(config["access_step_m"]))
            if progress is None:
                faces.append(None);motions.append(None);continue
            move=face.normal*progress
        faces.append((face,move));motions.append(move.tolist())
    return faces,motions


def evaluate_certificate(field,reference_points,reference_normals,query,config,com=None,support_xy=None):
    """Continuous signed margins with explicit unknown mask and point evidence."""
    points=np.asarray(reference_points,float); normals=np.asarray(reference_normals,float)
    if points.shape!=normals.shape or len(points)<3:
        raise ValueError("Certificate reference surface/normals must be aligned")
    stop=predict_stop(field,query,config)
    layers,motions=_contact_layers(field,query,stop,config)
    pc=load_collision_source()
    local=(points-stop["tcp"])@query.rotation
    normals_local=normals@query.rotation
    band=float(config["contact_band_m"])
    uncertainty=float(config["uncertainty_m"])
    near=np.zeros(len(points),bool);contacts=np.zeros(len(points),bool)
    weights=np.zeros(len(points),np.float32);contact_per_face=[]
    m_contact=[];m_friction=[];m_coverage=[];m_edge=[]
    for layer in layers:
        if layer is None:
            contact_per_face.append([]);m_contact.append(-1.);m_friction.append(None)
            m_coverage.append(-1.);m_edge.append(None);continue
        face,move=layer
        shifted=local-move
        distance=pc.surface_distance(shifted,face.triangles.reshape(-1,3),
                                     np.arange(len(face.triangles)*3).reshape(-1,3))
        eligible=face.projected_inside(shifted,float(config["edge_allowance_m"]))
        opposite=-normals_local@face.normal
        layer_mask=eligible&(distance<=band)&(opposite>0)
        region=eligible&(distance<=band+uncertainty)
        near|=region;contacts|=layer_mask
        # Contact density is supervision, not a success score or absolute force.
        w=np.exp(-(distance/max(band,1e-8))**2)*np.clip(opposite,0,1)*eligible
        weights=np.maximum(weights,w.astype(np.float32))
        idx=np.flatnonzero(layer_mask);contact_per_face.append(idx.tolist())
        if not len(idx):
            m_contact.append(-1.);m_friction.append(None);m_coverage.append(-1.);m_edge.append(None);continue
        uv=(shifted[idx]-face.center)@np.column_stack((face.u,face.v))
        cell=float(config["contact_cell_m"])
        cells=len(np.unique(np.floor(uv/cell).astype(np.int32),axis=0))
        m_contact.append(cells/float(config["min_contact_cells"])-1.)
        aligned=float(np.quantile(opposite[idx],.1))
        required=np.sqrt(max(1-aligned**2,0))/max(aligned,1e-8)
        m_friction.append(query.mu-required)
        # Opposed grasp pads develop their resultant within the actual patch;
        # front/side tasks retain the nominated face-center application line.
        # Both must leave pose-uncertainty margin inside the contact hull.
        pressure_center=uv.mean(0) if query.task=="grasp" else np.zeros(2)
        hull=hull_edge_margin(uv,pressure_center)
        _,face_area=triangle_normals(face.triangles)
        if hull is None:
            m_coverage.append(-1.);m_edge.append(None)
        else:
            edge,area,_=hull
            m_coverage.append(area/max(face_area.sum()*float(config["min_area_fraction"]),1e-10)-1.)
            m_edge.append(edge-uncertainty)
    # Material causing premature inactive-mesh contact also matters; it may not
    # receive a positive contact weight, but must not disappear from task geometry.
    hand_samples,_=_hand_samples(round(query.jaw_span,8),int(config["hand_samples"]))
    block_distance=cKDTree(hand_samples).query(local,k=1)[0]
    blockers=(block_distance<=band+uncertainty)&~contacts
    relevant=near|blockers
    values=np.full(len(MARGIN_NAMES),np.nan);known=np.zeros(len(MARGIN_NAMES),bool)
    for j,arr in enumerate((m_contact,m_friction,m_coverage,m_edge)):
        finite=[x for x in arr if x is not None and np.isfinite(x)]
        if len(finite)==len(arr): values[j]=min(finite);known[j]=True
    access=stop["access_margin_m"]
    if access is not None:
        values[4]=access;known[4]=True
    else:
        # No active surface can be reached in the bounded approach: known failure.
        values[4]=-band;known[4]=True
    cp=points[contacts].mean(0) if contacts.any() else None
    alignment=None
    if cp is not None and com is not None:
        com=np.asarray(com,float)
        if query.task=="push":
            lateral=np.cross(np.array([0.,0.,1.]),query.direction)
            side=abs(float((cp-com)@lateral))
            alignment=min(float(config["push_max_lateral_m"])-side,
                          float(com[2]-cp[2])+uncertainty)
        elif query.task=="press" and support_xy is not None:
            hull=hull_edge_margin(support_xy,cp[:2])
            alignment=None if hull is None else hull[0]-uncertainty
        elif query.task=="grasp":
            alignment=float(config["grasp_max_com_offset_m"])-float(np.linalg.norm((cp-com)[:2]))
    if alignment is not None:
        values[5]=alignment;known[5]=True
    result={"state":margin_state(values,known),"margin_names":list(MARGIN_NAMES),
            "margins":[float(v) if k else None for v,k in zip(values,known)],
            "known":known.tolist(),"effective_tcp":stop["tcp"].tolist(),
            "first_contact":{k:v for k,v in stop.items() if k!="tcp"},
            "face_motion_local":motions,"contact_per_face":contact_per_face,
            "n_contact":int(contacts.sum()),"n_relevant":int(relevant.sum()),
            "assumptions":{"single_rigid_body":True,"low_speed":True,"uniform_density":com is not None,
                           "nominal_mu":query.mu,"table_planar":True,
                           "force_control":"shared_closed_loop_not_predicted"},
            "scope":"sampled_local_contact_geometry_and_stated_alignment_proxy",
            "not_computed":["full_pushing_limit_surface","dynamic_task_success","absolute_applied_force",
                            "material_compliance","robot_arm_IK"]}
    return result,{"keep":relevant,"contact":contacts,"contact_weight":weights,
                   "blocker":blockers,"normal":normals.astype(np.float32)}


def classify_intervention(before,after,config):
    """Accept an intervention label only after recomputing the same query."""
    k=np.asarray(before["known"],bool)&np.asarray(after["known"],bool)
    b=np.array([np.nan if v is None else v for v in before["margins"]]);a=np.array([np.nan if v is None else v for v in after["margins"]])
    scaled=(a-b)/np.asarray(MARGIN_SCALES)
    if not k.all():
        return "unverified_unknown"
    if before["state"]=="valid" and after["state"]=="invalid":
        return "verified_destructive"
    if np.min(scaled)<-float(config["intervention_drop_scaled"]):
        return "verified_degrading"
    displacement=np.linalg.norm(np.array(before["effective_tcp"])-np.array(after["effective_tcp"]))
    if before["state"]==after["state"] and np.max(np.abs(scaled))<=float(config["intervention_preserve_scaled"]) and displacement<=float(config["uncertainty_m"]):
        return "verified_preserving"
    return "changed_not_classified"

"""Portable RGI TaskGeo R planner; frozen neural and score formulas.

Panda hardware is replaced by the declared rectangular RGI reference proxy.
No VGN frame conversion and no robot commands occur in this package.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
import rgi_geometry as geo

ROOT = Path(__file__).resolve().parent
for folder in (ROOT, ROOT/'backend/repo', ROOT/'backend/repo/models'):
    sys.path.insert(0, str(folder))

from graspnet_bench.candidates import propose_candidates_single_view, voxel_downsample
from graspnet_bench.gripper import GripperParams
from graspnet_bench.direct_scorer import official_on_points, score_from_official, view_dir_in_grasp_frame
from graspnet_bench.visibility import build_visibility_index, occluded_fraction, apply_visibility
from denoise import denoise


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rigid(T):
    T = np.asarray(T, float)
    if T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]):
        raise ValueError('A finite homogeneous 4x4 camera transform is required')
    R = T[:3,:3]
    if not np.allclose(R.T@R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5):
        raise ValueError('Camera rotation must be proper orthonormal')
    return T


def finite_json(value):
    if isinstance(value, dict):
        return {str(k):finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [finite_json(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,(np.integer,)):
        return int(value)
    if isinstance(value,(np.bool_,)):
        return bool(value)
    return value


def crop_window(P, g, sign):
    """Generator protection window: closing sweep + approach, expanded 1.6x."""
    local = (P-g.tcp)@g.R
    gen = local*sign
    # Same source envelope geometry, in the actual generator orientation.
    clearance=geo.G.get('opening_clearance_mm',.5)/1000
    jaw=float(np.clip(g.info.get('jaw_span',g.width),geo.MIN_GAP,geo.MAX_GAP))
    open_w=min(geo.MAX_GAP,jaw+2*(geo.FINGER_THICKNESS+clearance))
    loz,hiz=-geo.PAD_DEPTH/2,geo.APPROACH+geo.FINGER_LENGTH
    half = np.array([open_w/2+geo.FINGER_THICKNESS,geo.PAD_WIDTH/2,(hiz-loz)/2])
    centre = np.array([0.,0.,(loz+hiz)/2])
    # Generator (old swept_fingers) has palm +z; explicit new frame can reverse.
    if np.array_equal(sign, np.ones(3)):
        centre[2] *= -1
    lo,hi=centre-half*1.6,centre+half*1.6
    return gen[np.all((gen>=lo)&(gen<=hi),axis=1)]


def prefilter(grasps, scene, budget):
    """Frozen bilateral minimum occupancy allocation with RGI length units."""
    counts=[]
    for g in grasps:
        L=(scene-g.tcp)@g.R
        mask=((np.abs(L[:,0])<=g.width/2+geo.FINGER_THICKNESS)&
              (np.abs(L[:,1])<=geo.PAD_WIDTH/2)&
              (L[:,2]>=geo.Z_LO)&(L[:,2]<=g.depth))
        span=g.info.get('jaw_span',g.width)
        left=(mask&(np.abs(L[:,0]+span/2)<.006*geo.SCALE)).sum()
        right=(mask&(np.abs(L[:,0]-span/2)<.006*geo.SCALE)).sum()
        counts.append(min(left,right))
    return [grasps[i] for i in sorted(range(len(grasps)),key=lambda i:(-counts[i],i))[:budget]]


class RGIPlanner:
    def __init__(self, checkpoint, device='cuda', model_batch=16, allow_reference_fixture=False):
        if geo.CONFIG.get('geometry_status') not in ('file_verified','design_specified') and not allow_reference_fixture:
            raise ValueError('File-verified or specified-design geometry required; reference fixture is not deployable')
        # Torch imported through the same Windows DLL setup as the frozen code.
        from rich_model import RichTaskGeoNet
        import torch
        from rich_inference import infer_rich_items
        from rich_contact import contacts_from_predictions, rich_patch_score
        from prob_patch import completion_points
        self.torch=torch
        if str(device).startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        self.device=torch.device(device)
        try:
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        except TypeError:
            saved=torch.load(checkpoint,map_location='cpu')
        self.cfg=saved['config']; geo.check_checkpoint_geometry(self.cfg)
        model_cfg=self.cfg['model']
        self.model=RichTaskGeoNet(k=model_cfg['k'],edge_dims=tuple(model_cfg['edge_dims']),
            q_k=model_cfg['q_k'],q_feat=model_cfg['q_feat'],local_geo=model_cfg['local_geo'],
            margin_scales=geo.MARGIN_SCALES).to(self.device)
        self.model.load_state_dict(saved['state_dict'],strict=True); self.model.eval()
        if not all(bool(torch.isfinite(v).all()) for v in self.model.state_dict().values()):
            raise ValueError('Checkpoint contains nonfinite tensors')
        self.sign=np.asarray(self.cfg.get('generator_frame_sign',[1.,-1.,-1.]),float)
        if self.sign.shape!=(3,) or not np.isin(self.sign,[-1,1]).all() or self.sign[0]!=1 or np.prod(self.sign)!=1:
            raise ValueError('Invalid explicit generator_frame_sign')
        self.checkpoint_sha=sha(checkpoint);self.model_batch=model_batch
        self.infer=infer_rich_items;self.contacts=contacts_from_predictions
        self.patch=rich_patch_score;self.completion=completion_points
        self.gripper=GripperParams(finger_height=geo.PAD_WIDTH,
            finger_thickness=geo.FINGER_THICKNESS,depth_base=-geo.Z_LO,
            max_width=geo.MAX_GAP,depth_bins=tuple(geo.CONFIG['planner']['depths_m']))

    def plan(self, points_base, T_base_camera, *, table_z_m=0., roi=None, return_candidates=False):
        start=time.perf_counter()
        P=np.asarray(points_base,float)
        if P.ndim!=2 or P.shape[1]!=3 or not np.isfinite(P).all():
            raise ValueError('points must be finite Nx3 metres')
        T=rigid(T_base_camera)
        if not np.isfinite(table_z_m):
            raise ValueError('table_z_m must be finite')
        if roi is not None:
            roi=np.asarray(roi,float).reshape(2,3)
            if not np.isfinite(roi).all() or not np.all(roi[1]>roi[0]):
                raise ValueError('ROI must be finite [lo_xyz,hi_xyz]')
            P=P[np.all((P>=roi[0])&(P<=roi[1]),axis=1)]
        camera=(P-T[:3,3])@T[:3,:3]
        objects=camera[P[:,2]>table_z_m+geo.CONFIG['planner']['object_point_margin_m']]
        diag={'checkpoint_sha256':self.checkpoint_sha,'geometry_sha256':geo.geometry_sha256(),
              'geometry':geo.G.get('name','configured_parallel_gripper'),'input_points':len(P),
              'geometry_status':geo.CONFIG.get('geometry_status'),
              'body_boxes_provided':bool(geo.CONFIG.get('body_boxes_m')),
              'generator_frame_sign':self.sign.tolist(),'validation_scope':'observed_proxy_geometry_only'}
        def none(reason):
            return dict(schema='rgi14_grasp_result_v1',no_grasp=True,reason=reason,
                        elapsed_s=time.perf_counter()-start,diagnostics=diag)
        if len(objects)<12:
            return none('insufficient_object_points')
        pcfg=geo.CONFIG['planner']
        batch=propose_candidates_single_view(objects,collision_points=camera,
            n_points=pcfg['n_points'],n_angles=pcfg['n_angles'],depths=pcfg['depths_m'],
            gripper=self.gripper,width_margin_m=pcfg['width_margin_m'],min_width=pcfg['min_width_m'],
            voxel_m=pcfg['voxel_m'],seed_voxel_m=pcfg['seed_voxel_m'],
            max_candidates=pcfg['max_candidates'],up=T[:3,:3].T@np.array([0.,0.,1.]),
            rng=np.random.default_rng(0))
        proposed=[g for g in batch.grasps if geo.MIN_GAP<=g.width<=geo.MAX_GAP]
        diag['n_proposed']=len(proposed)
        if not proposed:
            return none('no_candidates')
        grasps=prefilter(proposed,camera,pcfg['budget'])
        items=[];active=[]
        for g in grasps:
            win=crop_window(camera,g,self.sign)
            if len(win)>self.model.k:
                jaw=np.clip(g.info.get('jaw_span',g.width),geo.MIN_GAP,geo.MAX_GAP)
                items.append(dict(points_grasp=win,query12=geo.query12(jaw),
                    view_dir_grasp=view_dir_in_grasp_frame(g)*self.sign))
                active.append(g)
        diag['n_selected']=len(items)
        if not items:
            return none('no_resolved_windows')
        preds=self.infer(self.model,self.cfg,items,self.device,n_queries=2048,
            keep_thresh=.7,surf_thresh=.8,max_batch=self.model_batch)
        vtree,vranges=build_visibility_index(camera)
        ranked=[]
        for idx,(g,item,pred) in enumerate(zip(active,items,preds)):
            raw=item['points_grasp']*self.sign
            C=np.asarray(pred['observed_points'])*self.sign
            p=np.asarray(pred['keep_prob']);keep=p>=.7
            corrected=voxel_downsample(C[keep],pcfg['evidence_voxel_m'])
            if len(corrected)<12:
                continue
            # Frozen contact/antipodal routine; collision replaced by RGI proxy.
            res=official_on_points(corrected,None,g.width,g.depth,
                view_dir_in_grasp_frame(g))
            all_local=(camera-g.tcp)@g.R
            sweep=voxel_downsample(geo.collision_region(all_local,g.width),pcfg['evidence_voxel_m'])
            if len(sweep)>=12:
                sweep=denoise(sweep)
            coll=geo.collision_info(sweep,g.width)
            res.update(collision=coll['collision'],empty=coll['empty'])
            res=self.contacts(res,raw,C,p,np.asarray(pred['normal'])*self.sign,
                pred['contact_weight'],keep_thresh=.7)
            base=score_from_official(res)
            virtual=self.completion(pred,C[keep],p[keep],self.sign)
            base=self.patch(base,res,C[keep],p[keep],np.asarray(pred['contact_weight'])[keep],
                            pred['candidate_margin'],virtual)
            occ=occluded_fraction(g,vtree,vranges,gripper=self.gripper,margin_m=.005*geo.SCALE)
            base=apply_visibility(base,occ,'demote')
            pre=geo.collision_info(all_local,g.width,pregrasp=True)
            # Frozen qualification: raw collision changes the score tier;
            # only the separate observed pregrasp intrusion veto rejects output.
            if pre['collision']:
                continue
            if np.isfinite(base.score):
                ranked.append((float(base.score),-idx,g,base.info))
        diag['n_ranked']=len(ranked)
        if not ranked:
            return none('all_candidates_rejected')
        def proposal(row):
            score,neg_idx,g,info=row
            outT=np.eye(4);outT[:3,:3]=T[:3,:3]@g.R;outT[:3,3]=T[:3,:3]@g.tcp+T[:3,3]
            return dict(T_world_grasp=outT,T_base_grasp=outT,width_m=float(g.width),score=score,
                        score_details=info,selected_window_index=-neg_idx)
        result=dict(schema='rgi14_grasp_result_v1',no_grasp=False,
            **proposal(max(ranked,key=lambda row:(row[0],row[1]))),
            frame='x_closing_y_pad_z_palm_to_object_origin_pad_center',
            elapsed_s=time.perf_counter()-start,diagnostics=diag)
        if return_candidates:
            result['ranked_candidates']=[dict(model_rank=i+1,**proposal(row)) for i,row in
                enumerate(sorted(ranked,key=lambda row:(row[0],row[1]),reverse=True))]
        return finite_json(result)


# The historical class name is retained only for existing callers.
ParallelGripperPlanner = RGIPlanner

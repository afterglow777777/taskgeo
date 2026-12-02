"""Verify active imported sources and numerical query->mesh->execution agreement."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import hashlib
import importlib
import inspect
import json
import sys
import numpy as np

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
sys.path[:0]=[str(ROOT/'v2'),str(ROOT/'code')]
from common_v2 import install_paths,write_json
install_paths();sys.path.insert(0,str(ROOT/'code'))
from contact_frame_adapter import ContactAlignedOurs,contact_candidate_to_physical
model=ContactAlignedOurs()
from graspnet_bench.frames import graspnet_params_to_grasp
from vgn.utils.transform import Transform,Rotation
from panda_contact_origin import panda_contact_origin
import panda_contact as ct
import panda_collision_check as pc
from panda_hand import PGI_FROM_PANDA
from elfin_panda_frame import assert_native_geometry_chain

modules={}
for name in ['graspnet_bench.candidates','graspnet_bench.frames','graspnet_bench.taskgeo_scorer',
             'compact_patch_planner','inverse_pipeline']:
    m=importlib.import_module(name);p=Path(m.__file__)
    dest=ROOT/'source_audit'/('active_'+name.replace('.','_')+'.py')
    dest.write_bytes(p.read_bytes())
    modules[name]=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),copy=str(dest))

native=np.concatenate([t.reshape(-1,2) for t in ct._pad_triangles()])
old_z=[float(native[:,1].min()),float(native[:,1].max())]
results=[]
with panda_contact_origin(model.geometry) as audit:
    rebased=np.concatenate([t.reshape(-1,2) for t in ct._pad_triangles()])
    z_range=[float(rebased[:,1].min()),float(rebased[:,1].max())]
    assert z_range[0]<0<z_range[1]
    # The scorer includes proximal inward faces too, so the old *full* pad
    # footprint can cross zero. Verify the whole translation and independently
    # measure the distal flat-face centroid instead of assuming all z > 0.
    delta=float(model.geometry.contact_tcp_in_hand_m[2]-.062)
    np.testing.assert_allclose(native[:,1]-rebased[:,1],delta,atol=1e-12)
    rng=np.random.default_rng(431)
    for i in range(30):
        R=Rotation.random(random_state=rng).as_matrix();origin=rng.uniform(-.1,.1,3);depth=.01 if i%2 else .02
        g=graspnet_params_to_grasp(R,origin,.06,depth)
        expected=origin+depth*R[:,0]
        np.testing.assert_allclose(g.tcp,expected,atol=1e-12)
        world_cam=Transform(Rotation.random(random_state=rng),rng.uniform(-.1,.1,3))
        out=model.planner._to_vgn(g,world_cam)
        query=world_cam.rotation.apply(g.tcp)+world_cam.translation
        np.testing.assert_allclose(out.pose.translation,query,atol=1e-12)
        T=np.eye(4);T[:3,:3]=out.pose.rotation.as_matrix();T[:3,3]=out.pose.translation
        hand,contact,nominal=contact_candidate_to_physical(T,model.geometry)
        np.testing.assert_allclose(contact[:3,3],query,atol=1e-12)
        physical_audit=assert_native_geometry_chain(nominal,model.geometry)
        # A physical contact-frame mesh and the scoped native scorer's pad
        # vertices must coincide for every rotation, not merely one top view.
        RN=T[:3,:3]@PGI_FROM_PANDA.T
        p_native=query+np.column_stack([np.zeros(len(rebased)),rebased])@RN.T
        p_physical=contact[:3,3]+np.column_stack([np.zeros(len(rebased)),rebased])@contact[:3,:3].T
        err=float(np.max(np.abs(p_native-p_physical)))
        assert err<1e-12
        results.append(dict(index=i,query_contact_error_m=float(np.linalg.norm(query-contact[:3,3])),pad_error_m=err,
                            independent_physical_patch_midpoint_error_m=physical_audit['actual_mesh_midpoint_world_error_m']))
    audit_receipt=audit.as_dict()
assert pc.TCP_BODY_Z_M==ct.TCP_BODY_Z_M==.022
write_json(ROOT/'evidence/frame_contract.json',dict(passed=True,modules=modules,checks=results,
    source_query_origin='graspnet_params_to_grasp tcp=translation+depth*approach; _to_vgn applies only rigid transform',
    raw_native_pad_z_range_m=old_z,aligned_pad_z_range_m=z_range,scope_restored=True,
    audit=audit_receipt,identity=model.identity,physical_success_not_tested=True))
print(json.dumps(dict(passed=True,n_pose_checks=len(results),old_pad_z=old_z,aligned_pad_z=z_range,modules=modules)))

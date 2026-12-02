"""S8 exact GPU output evidence; distinct from any physical-success claim."""
from pathlib import Path
import numpy as np
from runtime.authorization import sha,write_new
from .ranking import learned_margins


def save(path,query,raw_local,view_local,query12,prediction,checkpoint_sha256,candidate_index):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() or path.with_suffix(".json").exists():raise RuntimeError("model evidence already exists")
    raw=np.asarray(raw_local,float);corrected=np.asarray(prediction["observed_points"],float)
    normal=np.asarray(prediction["normal"],float)
    margins,known=learned_margins(prediction)
    arrays=dict(raw_points_grasp=raw,raw_points_world=raw@query.rotation.T+query.tcp,
        query12=np.asarray(query12,np.float32),view_dir_grasp=np.asarray(view_local,float),
        effective_tcp_world=query.tcp,rotation_world=query.rotation,
        observed_points_grasp=corrected,observed_points_world=corrected@query.rotation.T+query.tcp,
        keep_prob=np.asarray(prediction["keep_prob"],float),normal_grasp=normal,normal_world=normal@query.rotation.T,
        contact_weight=np.asarray(prediction["contact_weight"],float),
        points_grasp=np.asarray(prediction["points"],float),source=np.asarray(prediction["source"],float),
        conf=np.asarray(prediction["conf"],float),candidate_margin=margins,
        margin_known=known)
    with path.open("xb") as output:np.savez_compressed(output,**arrays)
    value=dict(schema="paradigm_actual_GPU_model_evidence_v1",npz_path=str(path),npz_sha256=sha(path),
        checkpoint_sha256=checkpoint_sha256,candidate_index=int(candidate_index),method="taskgeo",
        task=query.task,input_mode=2,fields={key:list(np.asarray(value).shape) for key,value in arrays.items()},
        physical_result_role="separate_native_episode_receipt",physical_success_claim=False,
        original_observed_order_preserved=True,completion_rule="points_grasp with source>=.5; confidence=conf")
    write_new(path.with_suffix(".json"),value);return value

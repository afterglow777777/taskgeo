"""Shared nominal pool, one GPU batch, and identical TG/direct parser calls."""
from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree
from .frozen import contract, nomination
from .global_geometry import observation_global, validate_observation
from . import push, press, push_solver

ATTEMPTS_PER_SCENE = 3  # S6: truth top3 and identical budget for all methods.


def _normal_cloud(points, view):
    config = nomination().CONFIG
    if len(points) < config["minimum_normal_neighbors"]:
        return np.zeros_like(points)  # unknown; weighted local plane may still fit
    neighbors = cKDTree(points).query(points,k=min(config["normal_neighbors"],len(points)))[1]
    normals = np.empty_like(points)
    for i, ids in enumerate(neighbors):
        P=points[np.atleast_1d(ids)]
        vectors=np.linalg.eigh(np.cov((P-P.mean(0)).T))[1]
        normal=vectors[:,0]
        normals[i]=-normal if normal@view<0 else normal
    return normals


def _query_pool(sites, normals, table_z, task, direction, raw_points, prequalify=True,
                nominal_site_world=None,window_bounds=None,normal_estimate=False):
    source=nomination();tools=contract("tools")
    d=np.asarray(direction,float)
    if d.shape!=(3,) or not np.isfinite(d).all() or not np.isclose(np.linalg.norm(d),1.,atol=1e-8):
        raise ValueError("declared unit world direction required")
    if task=="push":
        if abs(d[2])>1e-12:raise ValueError("push direction must be horizontal")
        variants=(0.,);name="D_push_roll0"
    elif task=="press":
        if not np.allclose(d,[0.,0.,-1.],rtol=0,atol=1e-12):raise ValueError("press direction must be world down")
        variants=(0.,90.);name="B_press_down"
        if nominal_site_world is None or window_bounds is None:
            raise ValueError("press needs preregistered lateral nominal_site and D6 window")
        anchor=np.asarray(nominal_site_world,float)
        if anchor.shape!=(3,) or not np.isfinite(anchor).all():raise ValueError("finite nominal site required")
        bounds=np.asarray(window_bounds,float).reshape(2,3)
    else:raise ValueError(task)
    # Nomination is not the local friction test. Visible PCA uses the frozen
    # nomination CONFIG's 10-degree estimation tolerance; true normals retain
    # the exact cone. Each method's own local parser still tests mu=.4.
    aligned=-(normals@d)
    threshold=1./np.sqrt(1.+.4**2)
    if normal_estimate:
        threshold=np.cos(np.arctan(.4)+np.deg2rad(source.CONFIG["normal_error_deg"]))
    good=np.flatnonzero(aligned>=threshold-1e-12)
    queries=[]
    for i in good:
        for variant in variants:
            q=tools.make_query(name,sites[i],variant,table_z,push_direction=d if task=="push" else None)
            if task=="press":
                # Only lateral target coordinates constrain the candidate pool.
                # True nominal z never determines the observed stop or model input.
                lateral=np.r_[sites[i,:2]-anchor[:2],0.]@q.rotation
                if not np.all((lateral[:2]>=bounds[0,:2])&(lateral[:2]<=bounds[1,:2])):
                    continue
            if not prequalify or not source.prequalify(q,raw_points)["reject"]:
                queries.append(q)
    if len(queries)>source.CONFIG["max_candidates_per_task"]:
        features=np.asarray([np.r_[q.tcp,q.rotation.reshape(-1)*source.CONFIG["coverage_pose_weight_m"]] for q in queries])
        classes=[None if task=="push" else q.variant for q in queries]
        selected=source.stratified_spread(classes,features,np.ones(len(queries)),source.CONFIG["max_candidates_per_task"])
        queries=[queries[i] for i in selected]
    return queries


def nominate_observed(observation,table_z,task,direction,nominal_site_world=None,window_bounds=None):
    points,view=validate_observation(observation)
    sites=nomination().visible_sites(points,view,table_z)
    if sites is None:return []
    return _query_pool(sites["sites"],sites["normal"],table_z,task,direction,points,
                       nominal_site_world=nominal_site_world,window_bounds=window_bounds,normal_estimate=True)


def _local_window(points,normals,query,bounds):
    local=(points-query.tcp)@query.rotation
    lo,hi=np.asarray(bounds,float).reshape(2,3)
    if np.any(lo>=hi):raise ValueError("frozen protect_region window bounds required")
    ids=np.flatnonzero(np.all((local>=lo)&(local<=hi),axis=1))
    return ids,local[ids],normals[ids]@query.rotation


def _action(nominal,effective,stop):
    return dict(nominal_tcp_world=nominal.tcp.tolist(),effective_tcp_world=effective.tcp.tolist(),
                rotation_world=nominal.rotation.tolist(),direction_world=nominal.direction.tolist(),
                s_tool_m=float(stop["s_tool"]))


def _plain(value):
    if isinstance(value,np.ndarray):return _plain(value.tolist())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v) for v in value]
    return value


def global_coverage_diagnostics(rows):
    """Recorded parser calculations, not another method/physical experiment.

    The 'before' view removes global terms analytically from the same actual
    decisions. The legacy hard-tip/CoP view is a diagnostic counterfactual;
    neither view selects a different candidate for native execution.
    """
    decisions=[row["decision"] for row in rows]
    available=[d for d in decisions if "rankable_before_global" in d]
    before=sum(bool(d["rankable_before_global"]) for d in available)
    after=sum(bool(d.get("rankable")) for d in decisions)
    computed_after=sum(bool(d.get("rankable")) for d in available)
    legacy=sum(bool(d.get("rankable")) and not any(k in ("tip","cop") for k in d.get("global_soft_negative",[]))
               for d in available)
    return dict(scope="actual_parser_planning_diagnostics_not_physical_effect_or_new_ablation",
        declared_candidate_rows=len(rows),computed_candidate_rows=len(available),
        uncomputed_or_unknown_candidate_rows=len(rows)-len(available),
        rankable_before_global=before,rankable_after_global=after,
        top3_available_before_global=min(ATTEMPTS_PER_SCENE,before),
        top3_available_after_global=min(ATTEMPTS_PER_SCENE,after),
        global_hard_veto_count=sum(bool(d["rankable_before_global"]) and not d["rankable"] for d in available),
        score_lowered_by_global=sum(bool(d["rankable"]) and d["score"]<d["score_before_global"] for d in available),
        global_unknown_count=sum(bool(d.get("global_unknown")) for d in available),
        observed_tip_cop_negative_count=sum(bool(d.get("global_is_estimate")) and bool(d.get("global_soft_negative")) for d in available),
        counterfactual_legacy_tip_cop_hard_rankable=legacy,
        counterfactual_legacy_tip_cop_extra_veto_count=computed_after-legacy,
        actual_candidates_and_execution_budget_unchanged=True)


def _finish(rows,method,task=None):
    if task=="push":
        # 2026-10-16 (user): packaged push solver, same ordering for every method.
        ranked,rule=push_solver.order(rows),push_solver.RULE
    else:
        ranked=sorted([i for i,row in enumerate(rows) if row["decision"]["rankable"]],
                      key=lambda i:(-rows[i]["decision"]["score"],i))
        rule="frozen_score"
    return _plain(dict(method=method,candidates=rows,ranked_indices=ranked,ranking_rule=rule,
                       selected_indices=ranked[:ATTEMPTS_PER_SCENE],attempt_budget=ATTEMPTS_PER_SCENE,
                       global_coverage_diagnostics=global_coverage_diagnostics(rows),
                       scope="planning_only_no_physical_outcome"))


def plan_both(observation,task,direction,table_z,geometry,predictor,query12,window_bounds,nominal_site_world=None,evidence_directory=None):
    """query12 is only a local tool-description (12,); never a world query.

    Predictor is inference.predictor.ParadigmPredictor; all usable candidate
    items go to one predict_batch call. Its device must actually be CUDA.
    """
    points,view=validate_observation(observation)
    q12=np.asarray(query12,np.float32)
    if q12.shape!=(12,) or not np.isfinite(q12).all() or q12[-1]!=2:
        raise ValueError("mode2 finite query12 required")
    if not str(getattr(predictor,"device","")).startswith("cuda"):
        raise RuntimeError("TaskGeo public planning requires actual GPU batched inference")
    global_context=observation_global(observation,table_z)
    raw_normals=_normal_cloud(points,view)
    nominal=nominate_observed(observation,table_z,task,direction,nominal_site_world,window_bounds)
    prepared,items=[],[]
    for query in nominal:
        # Sweep of the ENTIRE original raw cloud, real fingers+palm+table.
        stop=nomination().observed_stop(query,points)
        if stop.get("s_tool") is None:
            prepared.append((query,None,stop,None,None,None))
            continue
        effective=replace(query,tcp=query.tcp+query.direction*(float(stop["s_tool"])-query.approach_m))
        ids,local,normals=_local_window(points,raw_normals,effective,window_bounds)
        if not len(local):
            prepared.append((query,effective,stop,local,normals,None));continue
        item=dict(points_grasp=local,query12=q12.copy(),view_dir_grasp=view@query.rotation)
        prepared.append((query,effective,stop,local,normals,len(items)))
        items.append(item)
    predictions=predictor.predict_batch(items) if items else []
    if len(predictions)!=len(items):raise RuntimeError("GPU batch did not return one item per candidate")
    parser=push.parse if task=="push" else press.parse
    rows={"taskgeo":[],"direct":[]}
    for query,effective,stop,local,normals,index in prepared:
        for method in rows:
            if effective is None or index is None:
                result=dict(rejected=False,rankable=False,score=None,unknown=["visible_contact"],scope="no_observed_contact")
                action=None
            else:
                result=parser(effective,local,normals,geometry,stop,global_context,
                              predictions[index] if method=="taskgeo" else None)
                action=_action(query,effective,stop)
            rows[method].append(dict(nominal_query=query.as_dict(),raw_stop=stop,decision=result,world_action=action))
    result={method:_finish(values,method,task) for method,values in rows.items()}
    if evidence_directory is not None:
        from pathlib import Path
        from .model_evidence import save
        for candidate_index in result["taskgeo"]["selected_indices"]:
            query,effective,stop,local,normals,index=prepared[candidate_index]
            evidence=save(Path(evidence_directory)/f"candidate_{candidate_index:03d}.npz",effective,local,
                view@effective.rotation,q12,predictions[index],predictor.checkpoint_sha256,candidate_index)
            result["taskgeo"]["candidates"][candidate_index]["model_evidence"]=evidence
    return result


def plan_truth(scene,task,direction,geometry,window_bounds,nominal_site_world=None):
    """Identical parser on complete true geometry; no old certificate/line gate."""
    points=np.asarray(scene.points,float);normals=np.asarray(scene.normals,float)
    config=nomination().CONFIG
    _,first=np.unique(np.floor(points/config["site_voxel_m"]).astype(np.int64),axis=0,return_index=True)
    first=np.sort(first)
    queries=_query_pool(points[first],normals[first],scene.table_z,task,direction,points,prequalify=False,
                        nominal_site_world=nominal_site_world,window_bounds=window_bounds)
    context=dict(com=scene.com,support_hull=scene.support_hull,note=None,source="upperbound_only_complete_geometry")
    parser=push.parse if task=="push" else press.parse
    rows=[]
    for query in queries:
        sweep=contract("sweep").sweep(query,scene)
        tool=sweep["s_tool"]
        others=[(value,component) for value,component in ((sweep["s_nontool"],sweep["nontool_component"]),(sweep["s_table"],"table")) if value is not None]
        other,component=min(others,default=(sweep["search_m"],None))
        stop=dict(s_tool=tool,s_other=other,other=component,m_access=None if tool is None else other-tool-.001,
                  status="no_visible_tool_contact" if tool is None else ("nontool_first" if other<=tool else "tool_first"))
        if tool is None:
            result=dict(rankable=False,rejected=False,score=None,unknown=["true_contact"]);action=None
        else:
            effective=replace(query,tcp=query.tcp+query.direction*(tool-query.approach_m))
            _,local,local_normals=_local_window(points,normals,effective,window_bounds)
            result=parser(effective,local,local_normals,geometry,stop,context)
            action=_action(query,effective,stop)
        rows.append(dict(nominal_query=query.as_dict(),raw_stop=stop,decision=result,world_action=action))
    return _finish(rows,"truth",task)

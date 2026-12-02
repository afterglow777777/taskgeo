"""Original two-stage GPU inference; only fingertip normal sign merging differs.

All neural layers, normalization, query sampling, visibility and bounded
offsets are imported. Grasp items are delegated intact to infer_rich_items.
"""
from __future__ import annotations

import math
import numpy as np

KEEP_THRESHOLD = 0.7       # frozen CompactPlanner actual formal call, line 127
SURFACE_THRESHOLD = 0.8
N_QUERIES = 2048
MAX_BATCH = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_tip_normals(normal):
    """Signless normals align along tool +z, including deterministic tangent ties."""
    normal = np.asarray(normal)
    require(normal.ndim >= 2 and normal.shape[-1] == 3 and np.isfinite(normal).all(), "invalid predicted normal")
    axis = normal[..., 2]
    dominant = np.take_along_axis(normal, np.abs(normal).argmax(axis=-1)[..., None], axis=-1)[..., 0]
    component = np.where(axis != 0, axis, dominant)
    return normal * np.where(component < 0, -1.0, 1.0)[..., None]


def parser_fields(result, mode):
    """Expose virtual evidence separately; it must never enter collision checks."""
    result = dict(result)
    virtual = np.asarray(result["source"]) == 1
    result["completion_points"] = np.asarray(result["points"])[virtual]
    result["completion_conf"] = np.asarray(result["conf"])[virtual]
    margins = result.get("candidate_margin")
    known = np.zeros(5, bool) if margins is None else np.isfinite(np.asarray(margins).reshape(5))
    if mode == 2:
        known[3:] = False
    result["margin_known"] = known
    return result


def dispatch(model, cfg, items, device, api):
    groups = {"grasp": [], "tip": []}
    for idx, item in enumerate(items):
        require(set(item) <= {"points_grasp", "query12", "view_dir_grasp", "vis_state", "obs_spacing", "seed"},
                "inference input metadata/global fields forbidden")
        query = np.asarray(item["query12"])
        require(query.shape == (12,) and np.isfinite(query).all() and query[11] in (0, 1, 2), "local query12/mode invalid")
        require(np.asarray(item["points_grasp"]).ndim == 2
                and np.asarray(item["points_grasp"]).shape[1] == 3
                and np.isfinite(item["points_grasp"]).all(), "finite local points required")
        require(np.asarray(item["view_dir_grasp"]).shape == (3,) and np.isfinite(item["view_dir_grasp"]).all(), "view direction invalid")
        groups["tip" if query[11] == 2 else "grasp"].append((idx, item))
    output = [None] * len(items)
    for name, jobs in groups.items():
        if not jobs:
            continue
        function = infer_tip_items if name == "tip" else api["rich_inference"].infer_rich_items
        kwargs = dict(n_queries=N_QUERIES, keep_thresh=KEEP_THRESHOLD,
                      surf_thresh=SURFACE_THRESHOLD, max_batch=MAX_BATCH)
        if name == "tip":
            kwargs["api"] = api
        values = function(model, cfg, [item for _, item in jobs], device, **kwargs)
        require(len(values) == len(jobs), "inference lost denominator/order")
        for (idx, item), value in zip(jobs, values):
            output[idx] = parser_fields(value, int(item["query12"][11]))
    return output


def infer_tip_items(model, cfg, items, device, *, api, n_queries=N_QUERIES,
                    keep_thresh=KEEP_THRESHOLD, surf_thresh=SURFACE_THRESHOLD,
                    max_batch=MAX_BATCH, seed=0):
    import torch
    module = api["taskgeo"]
    require(hasattr(model, "observed_rich"), "fingertip parser requires complete rich model")
    model.eval()
    rules, ns = cfg["scale_rules"], float(cfg["norm_scale"])
    n_input = int(cfg["n_input"])
    prepared = []
    for index, item in enumerate(items):
        points = np.asarray(item["points_grasp"], np.float64).reshape(-1, 3)
        query = np.asarray(item["query12"], np.float64).reshape(12)
        view = np.asarray(item["view_dir_grasp"], np.float64).reshape(3)
        require(query[11] == 2, "grasp items must follow frozen delegate")
        rng = np.random.default_rng(item.get("seed", seed + index))
        params = module.scale_params(points, query, rules, obs_spacing=item.get("obs_spacing"))
        vis = item.get("vis_state")
        if vis is None:
            context = module.build_visibility_context(points, view, params["r"], params["m"])
            vis = lambda values, context=context: module.visibility_state_from_context(values, context)
        chunks = module._chunk_indices(len(points), n_input, rng) if len(points) > model.k else []
        prepared.append(dict(P=points, q=query, vd=view, rng=rng, prm=params, vis=vis, chunks=chunks,
            x=module.normalize_inputs(points, query, view, ns) if len(points) else None,
            keep_sum=np.zeros(len(points)), offset_sum=np.zeros((len(points), 3)), count=np.zeros(len(points)),
            normal_sum=np.zeros((len(points), 3)), contact_sum=np.zeros((len(points), 2)),
            margin_sum=np.zeros(5), margin_count=0, virtual=[]))
    jobs = [(idx, chunk) for idx, item in enumerate(prepared) for chunk in range(len(item["chunks"]))]
    encoded = {}
    with torch.no_grad():
        for start in range(0, len(jobs), max_batch):
            current = jobs[start:start + max_batch]
            x = torch.from_numpy(np.stack([prepared[i]["x"][prepared[i]["chunks"][j]] for i, j in current])).to(device)
            dmax = torch.tensor([prepared[i]["prm"]["d_max"] / ns for i, _ in current], dtype=torch.float32, device=device)
            cat, global_feature, neighbor = model.encode(x)
            keep_logit, offset = model.observed(x[..., :3], neighbor, cat, global_feature, dmax)
            normal, contact_logit = model.observed_rich(x[..., :3], neighbor, cat, global_feature, dmax, x=x)
            latent = model._candidate_latent(cat, global_feature).cpu().numpy()
            keep = torch.sigmoid(keep_logit).cpu().numpy()
            offsets = offset.cpu().numpy() * ns
            normals = canonical_tip_normals(normal.cpu().numpy())
            contact = torch.sigmoid(contact_logit).cpu().numpy()
            for b, (i, j) in enumerate(current):
                item, selection = prepared[i], prepared[i]["chunks"][j]
                for key, values in (("keep_sum", keep[b]), ("offset_sum", offsets[b]),
                                    ("normal_sum", normals[b]), ("contact_sum", contact[b])):
                    np.add.at(item[key], selection, values)
                np.add.at(item["count"], selection, 1.0)
                item["margin_sum"] += latent[b]
                item["margin_count"] += 1
                if j == 0:
                    encoded[i] = (x[b, :, :3].clone(), cat[b].clone(), global_feature[b].clone(), dmax[b].clone())

        def run_queries(query_jobs):
            result = []
            for start in range(0, len(query_jobs), max_batch):
                current = query_jobs[start:start + max_batch]
                pos = torch.stack([encoded[i][0] for i, _ in current])
                cat = torch.stack([encoded[i][1] for i, _ in current])
                global_feature = torch.stack([encoded[i][2] for i, _ in current])
                dmax = torch.stack([encoded[i][3] for i, _ in current])
                queries = torch.from_numpy(np.stack([q / ns for _, q in current]).astype(np.float32)).to(device)
                logit, offset = model.query(pos, cat, global_feature, queries, dmax)
                probability, displacement = torch.sigmoid(logit).cpu().numpy(), offset.cpu().numpy() * ns
                for b, (i, q) in enumerate(current):
                    probability[b] = np.where(np.asarray(prepared[i]["vis"](q)) == module.VIS_UNKNOWN, probability[b], 0.0)
                    result.append((probability[b], displacement[b]))
            return result

        first = []
        for i, item in enumerate(prepared):
            if i in encoded:
                queries = module.sample_inference_queries(item["P"], item["q"], item["vd"], n_queries,
                                                           item["prm"], item["rng"], rules)
                if len(queries):
                    first.append((i, queries))
        first_results = run_queries(first)
        second = []
        for (i, queries), (probability, offset) in zip(first, first_results):
            item = prepared[i]
            item["virtual"].append((queries, probability, offset))
            hits, n = np.flatnonzero(probability >= 0.5 * surf_thresh), n_queries // 2
            if len(hits) and n:
                seeds = queries[hits[item["rng"].integers(0, len(hits), n)]]
                refined = seeds + item["rng"].normal(0.0, 0.5 * item["prm"]["r"], size=seeds.shape)
                second.append((i, refined))
        for (i, queries), (probability, offset) in zip(second, run_queries(second)):
            prepared[i]["virtual"].append((queries, probability, offset))

    output = []
    for item in prepared:
        counts = np.maximum(item["count"], 1.0)
        keep = item["keep_sum"] / counts
        offset = item["offset_sum"] / counts[:, None]
        selected = keep >= keep_thresh
        observed = item["P"] + offset
        normal = item["normal_sum"] / counts[:, None]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        virtual, confidence = [np.zeros((0, 3))], [np.zeros(0)]
        for queries, probability, displacement in item["virtual"]:
            use = probability >= surf_thresh
            if use.any():
                values = queries[use] + displacement[use]
                allowed = np.asarray(item["vis"](values)) != module.VIS_FREE
                virtual.append(values[allowed])
                confidence.append(probability[use][allowed])
        virtual, confidence = np.concatenate(virtual), np.concatenate(confidence)
        margins = (np.sinh(np.clip(item["margin_sum"] / item["margin_count"], -10, 10))
                   * np.asarray(model.margin_scales)) if item["margin_count"] else None
        output.append(dict(points=np.concatenate((observed[selected], virtual)).astype(np.float32),
            source=np.concatenate((np.zeros(selected.sum(), np.int8), np.ones(len(virtual), np.int8))),
            conf=np.concatenate((keep[selected], confidence)).astype(np.float32), keep_prob=keep.astype(np.float32),
            obs_off=offset.astype(np.float32), observed_points=observed.astype(np.float32),
            normal=normal.astype(np.float32), contact_weight=(item["contact_sum"] / counts[:, None]).astype(np.float32),
            candidate_margin=margins, n_virtual=len(virtual), params={k: float(v) for k, v in item["prm"].items()}))
    return output

"""O1/O2: the real clutter_oneclick front end ported to the Panda hand (CPU only).

Pure functions are extracted from the sha-locked real sources by AST, exactly as v1
realchain_frontend did for grasp_oneclick, and executed with Panda geometry:

* grasp_oneclick: backproject, fit_plane, workspace_frame, voxel_down, gripper_axes,
  box_corners, generate_candidates, nms
* clutter_oneclick: segment_scene, object_table, assign_object, LAYER_M, PURITY_MIN

Two source-level edits are applied to generate_candidates, both asserted by AST:

1. (v1 port, unchanged) the candidate payload also records source_id, surface_w and
   depth_m (engagement depth along the approach) for the native Panda scorer.
2. (O2) the TCP drop below the top-surface seed ``for dz in (0.006, 0.014)`` becomes
   ``(0.006 + DZ_SHIFT_M, 0.014 + DZ_SHIFT_M)`` with
   DZ_SHIFT_M = G_PGI.finger_z[1] - G_Panda.finger_z[1].
   The real generator places the TCP (pad centre) 6/14 mm below the seed; on the PGI the
   fingertip is 15 mm ahead of the TCP (real G finger_z=(-0.045, 0.015)), so the tip
   reaches 21/29 mm below the top.  The Panda tip is only G_Panda.finger_z[1] ahead of
   its TCP (measured from the collision mesh, ~6.47 mm), so the TCP drop is increased by
   the tip-offset difference to keep the *tip depth below the top* identical to the
   real robot.  Both 15.0 mm and 6.47 mm are read from their sources, never typed in.
   z_low (table limit) is already written in terms of the fingertip and is unchanged.

Scoring is not done here: candidates go to the Panda full-flow scorer
(realchain_fullflow.RealChainFullFlow, r60c bf32e48e) and :func:`clutter_order`
reproduces the real removal order on top of those scores.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from common_v2 import (CLUTTER_ARGS, NATIVE_TOP_K, REAL_CLUTTER_ONECLICK, REAL_CLUTTER_ONECLICK_SHA256,
                       REAL_GRASP_ONECLICK, REAL_GRASP_ONECLICK_SHA256, checked_text)

_GRASP_FUNCS = ("backproject", "fit_plane", "workspace_frame", "voxel_down", "gripper_axes",
                "box_corners", "generate_candidates", "nms")
_CLUTTER_FUNCS = ("segment_scene", "object_table", "assign_object")
_CLUTTER_CONSTS = ("LAYER_M", "PURITY_MIN")


def _real_pgi_G(tree) -> dict:
    """Literal G dict of grasp_oneclick (PGI-140-80 geometry used by the real robot)."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                isinstance(node.targets[0], ast.Name) and node.targets[0].id == "G":
            call = node.value
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "dict"):
                raise ValueError("real G is no longer a dict(...) literal")
            return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    raise ValueError("real G definition not found")


def _patch_generator(fn: ast.FunctionDef):
    # (1) payload extension, identical to v1 realchain_frontend
    sites = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "out" and n.func.attr == "append"]
    if len(sites) != 1 or sites[0].lineno != 299:
        raise ValueError("locked candidate append site changed")
    payload = sites[0].args[0]
    if not (isinstance(payload, ast.Call) and isinstance(payload.func, ast.Name) and payload.func.id == "dict"):
        raise ValueError("locked candidate payload changed")
    for name, expression in (("source_id", "len(out)"), ("surface_w", "s.copy()"),
                             ("depth_m", "float((tcp - s) @ R[:, 2])")):
        payload.keywords.append(ast.keyword(arg=name, value=ast.parse(expression, mode="eval").body))
    # (2) O2 depth shift on the single `for dz in (0.006, 0.014)` tuple
    hits = []
    for n in ast.walk(fn):
        if isinstance(n, ast.comprehension) and isinstance(n.target, ast.Name) and n.target.id == "dz":
            hits.append(n)
    if len(hits) != 1:
        raise ValueError("expected exactly one `for dz in (...)` in generate_candidates")
    it = hits[0].iter
    if not (isinstance(it, ast.Tuple) and [ast.literal_eval(e) for e in it.elts] == [0.006, 0.014]):
        raise ValueError("real dz tuple is no longer (0.006, 0.014)")
    it.elts = [ast.BinOp(left=ast.Constant(v), op=ast.Add(), right=ast.Name(id="DZ_SHIFT_M", ctx=ast.Load()))
               for v in (0.006, 0.014)]


def _extract(tree, names):
    found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}
    if set(found) != set(names):
        raise ValueError(f"locked real source is missing {set(names) - set(found)}")
    return [found[n] for n in names]


def _consts(tree, names):
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in names:
            out[node.targets[0].id] = ast.literal_eval(node.value)
    if set(out) != set(names):
        raise ValueError("clutter constants changed")
    return out


class ClutterFrontend:
    """Real clutter perception + candidate generation with Panda mesh geometry.

    Coordinates: camera metres for inputs/outputs; workspace frame as in the real code.
    Output candidate axes: closing +x, pad +y, approach +z, origin at the Panda contact TCP.
    """

    def __init__(self):
        # Panda geometry G, MIN/MAX_JAW and mesh collision boxes come from the v1 frontend,
        # which derives them from the asset-locked Panda collision mesh.
        from realchain_frontend import RealchainFrontend
        self.v1 = RealchainFrontend()
        self.panda = self.v1.panda
        self.G = dict(self.v1.G)
        g_tree = ast.parse(checked_text(REAL_GRASP_ONECLICK, REAL_GRASP_ONECLICK_SHA256))
        c_tree = ast.parse(checked_text(REAL_CLUTTER_ONECLICK, REAL_CLUTTER_ONECLICK_SHA256))
        self.G_pgi = _real_pgi_G(g_tree)
        self.dz_shift_m = float(self.G_pgi["finger_z"][1]) - float(self.G["finger_z"][1])
        gfuncs = _extract(g_tree, _GRASP_FUNCS)
        _patch_generator(gfuncs[_GRASP_FUNCS.index("generate_candidates")])
        cfuncs = _extract(c_tree, _CLUTTER_FUNCS)
        consts = _consts(c_tree, _CLUTTER_CONSTS)
        scope = {"np": np, "cv2": cv2, "math": math, "cKDTree": cKDTree,
                 "maximum_filter": maximum_filter, "minimum_filter": minimum_filter,
                 "G": self.G, "MIN_JAW": 0.0, "MAX_JAW": float(self.panda.max_effective_opening_m),
                 "DZ_SHIFT_M": self.dz_shift_m,
                 "gripper_boxes": lambda w: tuple(self.v1._mesh_boxes(w)[n] for n in ("left", "right", "hand")),
                 **consts}
        module = ast.fix_missing_locations(ast.Module(body=gfuncs + cfuncs, type_ignores=[]))
        exec(compile(module, "real_oneclick_locked", "exec"), scope)
        self.real = scope
        self.LAYER_M = consts["LAYER_M"]
        self.PURITY_MIN = consts["PURITY_MIN"]

    def describe(self) -> dict:
        return dict(real_grasp_oneclick_sha256=REAL_GRASP_ONECLICK_SHA256,
                    real_clutter_oneclick_sha256=REAL_CLUTTER_ONECLICK_SHA256,
                    pgi_finger_tip_ahead_of_tcp_m=float(self.G_pgi["finger_z"][1]),
                    panda_finger_tip_ahead_of_tcp_m=float(self.G["finger_z"][1]),
                    dz_shift_m=self.dz_shift_m,
                    tcp_drop_below_seed_m=[0.006 + self.dz_shift_m, 0.014 + self.dz_shift_m],
                    fingertip_depth_below_seed_m=[0.006 + float(self.G_pgi["finger_z"][1]),
                                                  0.014 + float(self.G_pgi["finger_z"][1])],
                    panda_G=self.G, min_jaw_m=0.0, max_jaw_m=float(self.panda.max_effective_opening_m),
                    clutter_args=CLUTTER_ARGS, purity_min=self.PURITY_MIN, layer_m=self.LAYER_M)

    def generate(self, depth_m, K: dict, color_bgr, seed: int, args: dict = CLUTTER_ARGS) -> dict:
        """segment_scene -> workspace -> generate_candidates -> assign_object -> per-object cap.

        Returns ``None`` scene when the table is empty (real status 'clear').
        """
        depth = np.asarray(depth_m, dtype=np.float64)
        depth = np.where(np.isfinite(depth), depth, 0.0)
        color = np.ascontiguousarray(np.asarray(color_bgr, dtype=np.uint8))
        if color.shape != (*depth.shape, 3):
            raise ValueError("colour must be HxWx3 uint8 BGR")
        K = {k: float(K[k]) for k in ("fx", "fy", "cx", "cy")}
        rng = np.random.default_rng(seed)
        R = self.real
        scene, plane = R["segment_scene"](color, depth, K, rng)
        valid = (depth > 0.15) & (depth < 1.5)
        scene_points = R["backproject"](depth, K)[valid]
        result = dict(plane=plane, scene_points_camera=scene_points, scene=scene, candidates=[],
                      objects=[], counts=dict(geometric=0, single_object=0, sent_to_model=0))
        if scene is None:
            result["status"] = "clear"
            return result
        n, d = np.asarray(plane["n"], float), float(plane["d"])
        O, Rw = R["workspace_frame"](scene["pts"], n, d)
        Pw = (scene["pts"] - O) @ Rw
        cam_w = (np.zeros(3) - O) @ Rw
        objs = R["object_table"](Pw, scene["label"], scene["obj_img"], K)
        gargs = SimpleNamespace(max_seeds=args["max_seeds"], tilt_deg=args["tilt_deg"],
                                table_clear=args["table_clear"], width_pad=args["width_pad"],
                                max_candidates=args["max_candidates"], n_geometric=0)
        cands = R["generate_candidates"](Pw, cam_w, rng, gargs)
        kept = []
        for c in cands:
            c["obj"], c["purity"] = R["assign_object"](Pw, scene["label"], c)
            if c["obj"] > 0 and c["purity"] >= self.PURITY_MIN:
                kept.append(c)
        n_single = len(kept)
        by_obj = {}
        for c in kept:
            by_obj.setdefault(c["obj"], []).append(c)
        kept = []
        for o, lst in sorted(by_obj.items()):
            if len(lst) > args["max_per_object"]:
                lst = [lst[i] for i in rng.choice(len(lst), args["max_per_object"], replace=False)]
            kept += lst
        out = []
        for index, c in enumerate(kept):
            Rc = Rw @ c["R_w"]
            tcp = O + Rw @ c["tcp_w"]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Rc, tcp
            out.append(dict(candidate_id=index, source_candidate_id=int(c["source_id"]),
                            camera_from_contact=T, width_m=float(c["width"]),
                            engagement_depth_m=float(c["depth_m"]), depth_m=float(c["depth_m"]),
                            theta_rad=float(c["theta"]), tilt_rad=float(c["tilt"]),
                            obj=int(c["obj"]), purity=float(c["purity"]),
                            tcp_w=np.asarray(c["tcp_w"], float), R_w=np.asarray(c["R_w"], float)))
        result.update(status="ok" if out else "no_candidates", candidates=out,
                      objects=[dict(o, centre_w=np.asarray(o["centre_w"]).tolist()) for o in objs],
                      workspace=dict(O=O, Rw=Rw, cam_w=cam_w),
                      counts=dict(geometric=int(gargs.n_geometric), single_object=n_single,
                                  sent_to_model=len(out)))
        return result


def _finite(x):
    x = float(x)
    return x if np.isfinite(x) else -np.inf


# compact_patch_planner score bands: tier 1 (official force closure) = 3 + quality,
# tiers 2-4 < 2.9.  The full-flow `valid` flag is true for every tier, so it carries
# no graspability information; tier 1 plays the role of the real VALID_RULE.
TIER1_MIN_SCORE = 3.0
# taskgeo_grasp_demo.py (westb Isaac demo whose PGI results matched the real-robot
# logs): within 0.15 of the best score, take the candidate nearest the cluster centroid.
SCORE_BAND = 0.15


def tier1_valid(scores, valid):
    return [bool(v) and _finite(s) >= TIER1_MIN_SCORE for s, v in zip(scores, valid)]


def clutter_order(candidates, objects, scores, valid, *, layer_m: float):
    """Real clutter_oneclick.run_step step 5, on Panda full-flow scores.

    Object order key (descending): (not border, has a valid grasp, -layer, best score).
    Candidate order key (descending): (valid, -object removal order, inside the
    object's score band, then nearest-to-centroid inside the band / score outside).
    ``valid`` is the tier-1 flag (see ``tier1_valid``).
    Returns (sorted candidate indices, object rows with order/layer/n_valid/best_score).
    Non-finite scores sort last; this only matters for candidates the scorer rejected.
    """
    used = list(range(len(candidates)))
    objs = [dict(o) for o in objects]
    if not objs:
        return [], objs
    top_max = max(o["top_mm"] for o in objs)
    for o in objs:
        mine = [i for i in used if candidates[i]["obj"] == o["id"]]
        o["n_feasible"] = len(mine)
        o["n_valid"] = int(sum(bool(valid[i]) for i in mine))
        vs = [_finite(scores[i]) for i in mine if valid[i]]
        al = [_finite(scores[i]) for i in mine]
        o["best_score"] = max(vs or al or [float("nan")])
        o["layer"] = int((top_max - o["top_mm"]) // (layer_m * 1000))
    ranked = sorted([o for o in objs if o["n_feasible"]],
                    key=lambda o: (not o["border"], o["n_valid"] > 0, -o["layer"], o["best_score"]),
                    reverse=True)
    for i, o in enumerate(ranked):
        o["order"] = i + 1
    rank_of = {o["id"]: o["order"] for o in ranked}
    by_id = {o["id"]: o for o in objs}

    def band_key(i):
        o = by_id.get(candidates[i]["obj"])
        if o is None or not valid[i] or _finite(scores[i]) < o["best_score"] - SCORE_BAND:
            return (False, _finite(scores[i]))
        # Horizontal offset in the workspace frame: TCP height is set by the depth rule.
        offset = np.linalg.norm(np.asarray(candidates[i]["tcp_w"], float)[:2]
                                - np.asarray(o["centre_w"], float)[:2])
        return (True, -float(offset))

    used.sort(key=lambda i: (bool(valid[i]), -rank_of.get(candidates[i]["obj"], 99), *band_key(i)),
              reverse=True)
    return used, objs


def nms_walk(order, candidates, nms_fn, vetoed, top_k: int = NATIVE_TOP_K):
    """Walk the clutter order, skip native-pregrasp-vetoed rows, apply the real NMS.

    ``vetoed(i)`` is evaluated lazily in walk order.  The real nms(cands, k) keeps a
    candidate unless it is within 12 mm / 25 deg of an already picked one; picking stops
    at ``top_k``.  Returns picked indices and the veto decisions consumed.
    """
    picked, decisions = [], {}
    for i in order:
        decisions[i] = bool(vetoed(i))
        if decisions[i]:
            continue
        if nms_fn([candidates[j] for j in picked] + [candidates[i]], len(picked) + 1)[-1] is candidates[i]:
            picked.append(i)
        if len(picked) >= top_k:
            break
    return picked, decisions

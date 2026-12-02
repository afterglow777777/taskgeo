"""Generalised verify_params.py: check config / data / model of a workspace against the spec.

The expected values come from the drawing table in the spec when one is given (typed separately
from the physical fields, so a wrong value has to be wrong twice to pass), otherwise from the spec
fields themselves. Run inside a subprocess: `python -m taskgeo_train verify WS config|data|model`.
"""
from __future__ import annotations

import glob
import json
import random
import sys
from pathlib import Path

from .config import TrainConfig
from .spec import PGI_MARGIN_SCALES, PGI_MAX_GAP_MM, GripperSpec


def read(p):
    return json.loads(Path(p).read_bytes().decode("utf-8-sig"))


def table(spec: GripperSpec) -> dict:
    if spec.drawing_table:
        return dict(spec.drawing_table, basis="drawing_table")
    return dict(basis="spec_fields", min_open=spec.min_gap_mm, max_open=spec.max_gap_mm,
                total_stroke=spec.mechanical_total_stroke_mm or spec.max_gap_mm - spec.min_gap_mm,
                pad_w=spec.pad_width_mm, pad_d=spec.pad_depth_mm, finger_total=spec.finger_thickness_mm,
                finger_w=spec.finger_width_mm, z_lo=-spec.finger_length_mm, z_hi=spec.pad_depth_mm / 2,
                approach=spec.approach_distance_mm, mu=spec.friction_coefficient,
                force=spec.normal_force_per_finger_N,
                body_box_sizes=[[h - l for l, h in zip(b[0], b[1])] for b in spec.body_boxes_mm])


class Checker:
    def __init__(self, ws):
        import numpy as np
        self.np = np
        self.ws = Path(ws)
        self.rec = read(self.ws / "WORKSPACE.json")
        self.spec = GripperSpec.from_json(self.rec["spec"])
        self.cfg = TrainConfig.from_json(self.rec["config"])
        self.GR, self.ME = self.ws / self.rec["grasp_dir"], self.ws / self.rec["merged_dir"]
        self.D = table(self.spec)
        self.checks = []

    def need(self, name, got, want, tol=1e-9):
        np = self.np
        if isinstance(want, (list, tuple, np.ndarray)):
            ok = len(got) == len(want) and all(abs(float(a) - float(b)) <= tol for a, b in zip(got, want))
        else:
            ok = abs(float(got) - float(want)) <= tol
        self.checks.append(dict(name=name, ok=bool(ok), got=np.asarray(got).tolist(), want=np.asarray(want).tolist()))

    def expected_query(self):
        D = self.D
        return [D["min_open"] / 1e3, D["max_open"] / 1e3, D["pad_w"] / 1e3, D["pad_d"] / 1e3, D["finger_total"] / 1e3,
                -D["z_lo"] / 1e3, D["approach"] / 1e3, D["pad_w"] / 4e3, D["mu"], D["force"]]

    # ------------------------------------------------------------------ config
    def config(self):
        np, D, cfg, need = self.np, self.D, self.cfg, self.need
        GR, ME = self.GR, self.ME
        g = read(ME / "gripper.json")
        assert (ME / "gripper.json").read_bytes() == (GR / "gripper.json").read_bytes(), "two gripper.json differ"
        q, p = g["gripper"], g["physics"]
        need("min_open", q["min_gap_mm"], D["min_open"])
        need("max_open", q["max_gap_mm"], D["max_open"])
        need("stroke schema", q["stroke_mm"], D["max_open"] - D["min_open"])
        need("mech stroke", q["mechanical_total_stroke_mm"], D["total_stroke"])
        if "single_finger_stroke" in D:
            need("mech stroke = 2 x single", 2 * D["single_finger_stroke"], D["total_stroke"])
        need("pad_w", q["pad_width_mm"], D["pad_w"])
        need("pad_d", q["pad_depth_mm"], D["pad_d"])
        need("finger_w", q["finger_width_mm"], D["finger_w"])
        need("finger thickness", q["finger_thickness_mm"], D["finger_total"])
        if "pad_t" in D and "finger_body" in D:
            need("pad + body = total", D["pad_t"] + D["finger_body"], D["finger_total"])
        need("finger_length", q["finger_length_mm"], -D["z_lo"])
        need("finger z bounds", g["finger_z_bounds_m"], (D["z_lo"] / 1e3, D["z_hi"] / 1e3))
        need("pad centred on tcp", g["finger_z_bounds_m"][1], D["pad_d"] / 2e3)
        need("approach", q["approach_distance_mm"], D["approach"])
        need("mu", p["friction_coefficient"], D["mu"])
        need("normal force", p["normal_force_per_finger_N"], D["force"])
        boxes = g["body_boxes_m"]
        need("body box count", len(boxes), len(D["body_box_sizes"]))
        for i, (b, want) in enumerate(zip(boxes, D["body_box_sizes"])):
            need("body box %d size" % i, np.subtract(b[1], b[0]) * 1e3, want, 1e-6)
        need("body top touches finger root", max(b[1][2] for b in boxes), D["z_lo"] / 1e3)
        s = D["max_open"] / PGI_MAX_GAP_MM
        pgi = PGI_MARGIN_SCALES
        need("margin scales rule", g["margin_scales"], [D["mu"], 1., pgi[2] * s, 1., pgi[4] * s], 1e-12)
        e = read(ME / "E60_CONFIG.json")
        need("norm_scale = 3 x max gap", e["norm_scale"], 3 * D["max_open"] / 1e3, 1e-12)
        need("E60 margin scales", e["margin_scales"], g["margin_scales"], 0)
        assert e["gripper"] == q, "E60 gripper differs"
        sc = read(ME / "SOURCE_GENERATOR_CONFIG.json")
        assert sc["config"]["gripper"] == q, "tip generator gripper differs"
        need("tip mu", sc["config"]["physics"]["friction_coefficient"], D["mu"])
        need("tip force", sc["config"]["physics"]["normal_force_per_finger_N"], D["force"])
        sys.path.insert(0, str(ME))
        import training.contract as c
        need("contract margin scales", c.MARGIN_SCALES, g["margin_scales"], 0)
        need("batch", c.BATCH_CANDIDATES[0], cfg.batch_size)
        r = c.recipe_for_batch(cfg.batch_size)["rich30"]
        need("peak lr", r["backbone_lr"], cfg.lr, 1e-15)
        need("epochs", r["epochs"], cfg.epochs)
        need("workers", r["num_workers"], cfg.num_workers)
        need("seed", r["seed"], cfg.seed)
        need("warmup", r["warmup_epochs"], cfg.warmup_epochs)
        need("floor", r["min_lr_ratio"], cfg.min_lr_ratio)
        assert c.LOSS_WEIGHTS == dict.fromkeys(("keep", "obs_off", "surf", "q_off", "normal", "contact", "candidate"), 1.0)
        assert c.SHARED["n_queries"] == 1024 and c.SHARED["weight_decay"] == 1e-4 and c.SHARED["gradient_clip_norm"] == 5.0
        from generation.pgi_geometry import design_meshes, load_config
        m = design_meshes(load_config())
        for name in ("left_finger", "right_finger"):
            v = m[name][0]
            need(name + " z", (v[:, 2].min(), v[:, 2].max()), (D["z_lo"] / 1e3, D["z_hi"] / 1e3))
            need(name + " y", (v[:, 1].min(), v[:, 1].max()), (-D["finger_w"] / 2e3, D["finger_w"] / 2e3))
            need(name + " thickness", np.ptp(v[:, 0]), D["finger_total"] / 1e3)
        from generation.geometry import MU, load_tip_geometry
        need("tip MU constant", MU, D["mu"])
        tg = load_tip_geometry().query12()
        need("tip query12", np.asarray(tg, float)[1:11], self.expected_query(), 1e-6)
        gpu = [(d / "solid_growth.py.gpu").exists() for d in (GR / "generator", ME / "reference_snapshot/generator")]
        need("gpu field switch", [float(x) for x in gpu], [float(cfg.gpu_field)] * 2)

    # ------------------------------------------------------------------ data
    def data(self):
        np, D, cfg, need = self.np, self.D, self.cfg, self.need
        GR, ME = self.GR, self.ME
        c = read(GR / "data/train/config_used.json")
        g = read(GR / "gripper.json")
        assert c["config"]["gripper"] == g["gripper"], "grasp data used another gripper"
        for k, v in g["physics"].items():
            assert c["config"]["physics"].get(k) == v, "grasp physics differ: " + k
        a = c["args"]
        s = D["max_open"] / 80
        need("pitch rule", a["pitch_mm"], .75 * s, 1e-12)
        need("extent rule", a["extent_mm"], 100 * s, 1e-12)
        need("blend cap", a["blend_mm"], min(1.5 * s, 1.5), 1e-12)
        need("legacy mix", a.get("legacy_mix_prob", 0.0), cfg.legacy_mix_prob if cfg.diversity_patch else 0.0)
        if "variants" in a:
            need("variants", a["variants"], cfg.variants)
        need("steps", a["steps"], 12)
        need("seed", a["seed"], 15)
        need("views", a["views"], 3)
        need("queries", a["query_count"], 4)
        files = sorted(glob.glob(str(GR / "data/train/pairs/*.npz")))
        assert files, "no grasp pairs"
        random.seed(0)
        jaws = []
        for f in random.sample(files, min(400, len(files))):
            with np.load(f, allow_pickle=False) as z:
                q = np.asarray(z["query"], float).reshape(12)
                assert z["input_points"].shape == (2048, 3)
            assert np.allclose(q[1:11], self.expected_query(), atol=1e-6) and q[11] in (0, 1), ("wrong query", f, q.tolist())
            jaws.append(q[0])
        need("jaw within opening", (float(min(jaws) >= D["min_open"] / 1e3 - 1e-12),
                                    float(max(jaws) <= D["max_open"] / 1e3 + 1e-12)), (1, 1))
        print("jaw mm percentiles", np.percentile(np.asarray(jaws) * 1e3, [1, 50, 99]).round(1).tolist())
        done = GR / "evidence/grasp_stage_complete.json"
        if done.exists():
            sp = read(ME / "BASE_SPLITS.json")
            need("train bases", len(sp["train"]), cfg.train_bases)
            need("heldout bases", len(sp["val"]), cfg.heldout_bases)
        tips = sorted(glob.glob(str(ME / "tip_bases/*/pairs/*.npz")))
        for f in random.sample(tips, min(200, len(tips))):
            with np.load(f, allow_pickle=False) as z:
                q = np.asarray(z["query"], float).reshape(12)
            assert np.allclose(q[1:11], self.expected_query(), atol=1e-6) and q[11] == 2, ("wrong tip query", f, q.tolist())
        print("tip files", len(tips))

    # ------------------------------------------------------------------ model
    def model(self):
        import torch
        cfg, need, ME = self.cfg, self.need, self.ME
        plan = read(ME / "TRAIN_PLAN.json")
        ck = torch.load(ME / "training_run/rich30/final.pt", map_location="cpu", weights_only=False)
        c = ck["config"]
        g = read(ME / "gripper.json")
        need("final norm_scale", c["norm_scale"], 3 * self.D["max_open"] / 1e3, 1e-12)
        need("final margin scales", ck.get("margin_scales", c.get("margin_scales")), g["margin_scales"], 0)
        assert c["gripper"] == g["gripper"], "checkpoint gripper differs"
        need("final epoch", ck["epoch"], cfg.epochs)
        need("plan batch", plan["recipes"]["rich30"]["batch_size"], cfg.batch_size)
        need("plan lr", plan["recipes"]["rich30"]["backbone_lr"], cfg.lr, 1e-15)
        need("model k", c["model"]["k"], 16)
        need("channels", c["model"]["in_channels"], 18)


def main(ws, stage):
    ch = Checker(ws)
    getattr(ch, stage)()
    bad = [c for c in ch.checks if not c["ok"]]
    out = ch.ws / ("VERIFY_%s.json" % stage)
    out.write_text(json.dumps(dict(stage=stage, passed=not bad, n=len(ch.checks), failed=bad, basis=ch.D,
                                   checks=ch.checks), indent=1, ensure_ascii=False), encoding="utf-8")
    print(stage, "passed" if not bad else "FAILED", len(ch.checks) - len(bad), "/", len(ch.checks))
    for c in bad:
        print("  FAIL", c["name"], c["got"], c["want"])
    return 0 if not bad else 1

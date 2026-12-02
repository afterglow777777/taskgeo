"""python -m taskgeo_train init|build|run|verify|status"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HELP_SPEC = {
    "name": "Gripper name written to gripper.json. Set tag separately for names with punctuation.",
    "tag": "Directory and version identifier. Start with a letter and use letters, digits and underscores. Null uses name.",
    "min_gap_mm / max_gap_mm": "Distance between the inner pad faces across the operating range, in mm.",
    "mechanical_total_stroke_mm": "Recorded mechanical stroke. Null uses max gap minus min gap.",
    "pad_width_mm / pad_depth_mm": "Contact pad width along y and depth along the z approach axis, in mm.",
    "finger_thickness_mm": "Total finger thickness along x, including the pad.",
    "finger_width_mm": "Finger width along y.",
    "finger_length_mm": "Distance along z from pad center to finger root, which has negative z.",
    "body_boxes_mm": "Collision boxes [[x0,y0,z0],[x1,y1,z1]], in the TCP frame at the pad center with z toward the object.",
    "approach_distance_mm": "Pregrasp approach distance.",
    "friction_coefficient": "Nominal pad-to-object friction coefficient.",
    "normal_force_per_finger_N": "Per-finger normal grip force used by the certificate.",
    "max_normal_force_per_finger_N": "Recorded maximum normal force per finger. Null uses the certificate force.",
    "drawing_table": "Optional reference measurements transcribed from the drawing for validation.",
    "Other fields": "Opening clearance, compliance, protection margins and masses have defaults. Device, drawing, notes and extra sections are descriptive.",
}
HELP_CFG = {
    "epochs": "Complete passes through the training set.",
    "batch_size": "Even batch size. Values above 192 need more accelerator memory.",
    "lr_rule": "sqrt scales the PGI peak by sqrt(batch/128). fixed uses peak_lr.",
    "warmup_epochs / min_lr_ratio": "Linear warmup epochs and cosine schedule floor ratio.",
    "seed": "Training random seed.",
    "num_workers": "Data loader worker processes.",
    "train_bases / heldout_bases": "Counts of training and held-out bases.",
    "variants": "Generated variants per base.",
    "diversity_patch / legacy_mix_prob": "Enable the diversity patch and set per-step lobe or fin growth probability.",
    "gpu_field": "Evaluate the implicit field on the GPU. Verified against NumPy arrays on tested bases.",
    "min_free_gb": "Null estimates storage from the number of bases plus 20 percent. A number overrides the estimate.",
    "retries": "Number of generation retries after failure.",
}


def _load_spec(path):
    from .spec import GripperSpec
    return GripperSpec.from_json(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def _load_cfg(path):
    from .config import TrainConfig
    return TrainConfig.from_json(json.loads(Path(path).read_text(encoding="utf-8-sig"))) if path else TrainConfig()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m taskgeo_train")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init", help="write gripper_spec.json and train_config.json templates (gripper_cheap values)")
    a.add_argument("dir", nargs="?", default=".")
    b = sub.add_parser("build", help="create a workspace from a spec")
    b.add_argument("--spec", required=True)
    b.add_argument("--config", default=None)
    b.add_argument("--out", required=True, help="new directory on the persistent disk, e.g. ./run-workspace")
    b.add_argument("--source", default=None, help="PGI source bundle (.tgz or dir); default source/")
    b.add_argument("--gripper-json", default=None, help="adopt a hand-written gripper.json after a field check")
    r = sub.add_parser("run", help="run the selected pipeline stage (resumable)")
    r.add_argument("ws")
    r.add_argument("--stage", choices=["all", "generate", "train"], default="all",
                   help="generate data, train from verified data, or run both")
    r.add_argument("--foreground", action="store_true", help="stay attached (default: detach and keep running)")
    r.add_argument("--python", default=None, help="interpreter for the stages (default: this one)")
    r.add_argument("--allow-nonpersistent", action="store_true")
    r.add_argument("--skip-env-check", action="store_true")
    v = sub.add_parser("verify", help="check config|data|model against the spec")
    v.add_argument("ws")
    v.add_argument("stage", choices=["config", "data", "model"])
    s = sub.add_parser("status", help="show progress")
    s.add_argument("ws")
    d = sub.add_parser("derive", help="print gripper.json derived from a spec")
    d.add_argument("--spec", required=True)
    d.add_argument("--no-diversity", action="store_true")
    x = ap.parse_args(argv)

    if x.cmd == "init":
        from .config import TrainConfig
        from .examples import gripper_cheap
        out = Path(x.dir)
        out.mkdir(parents=True, exist_ok=True)
        sp, cf = out / "gripper_spec.json", out / "train_config.json"
        for p in (sp, cf):
            if p.exists():
                sys.exit("%s exists; not overwritten" % p)
        spec = gripper_cheap(with_text=False).to_json()
        spec["drawing_table"] = None
        spec = dict(**{"_description": HELP_SPEC}, **spec)
        sp.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cf.write_text(json.dumps(dict(**{"_description": HELP_CFG}, **TrainConfig().to_json()), ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
        print("wrote %s and %s (gripper_cheap values; edit them, keys starting with _ are ignored)" % (sp, cf))
        print("next: python -m taskgeo_train build --spec %s --config %s --out ./run-workspace" % (sp, cf))
    elif x.cmd == "build":
        from .workspace import build_workspace
        ws = build_workspace(_load_spec(x.spec), _load_cfg(x.config), x.out, x.source, x.gripper_json)
        print("next: python -m taskgeo_train run %s" % ws)
    elif x.cmd == "run":
        from .runner import run
        run(x.ws, x.python, background=not x.foreground, allow_nonpersistent=x.allow_nonpersistent,
            skip_env_check=x.skip_env_check, stage=x.stage)
    elif x.cmd == "verify":
        from .verify import main as vmain
        sys.exit(vmain(x.ws, x.stage))
    elif x.cmd == "status":
        from .runner import status
        status(x.ws)
    elif x.cmd == "derive":
        from .spec import derive_gripper_json
        print(json.dumps(derive_gripper_json(_load_spec(x.spec), diversity=not x.no_diversity), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

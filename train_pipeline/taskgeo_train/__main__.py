"""python -m taskgeo_train init|build|run|verify|status"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HELP_SPEC = {
    "name": "夹爪名字，写进 gripper.json；如含非字母数字字符，另填 tag",
    "tag": "目录名和版本名用的标识（字母开头，字母数字下划线）；null 表示用 name",
    "min_gap_mm / max_gap_mm": "工作开口范围（两指垫内表面距离），mm",
    "mechanical_total_stroke_mm": "机械总行程，仅记录；null 表示 max-min",
    "pad_width_mm / pad_depth_mm": "指垫接触面：宽（y，沿指宽）和深（z，沿接近方向），mm",
    "finger_thickness_mm": "单指 x 向总厚度（含指垫）",
    "finger_width_mm": "单指 y 向宽度",
    "finger_length_mm": "从指垫中心到指根的 z 距离（指根在 z=-finger_length）",
    "body_boxes_mm": "本体碰撞盒列表，每个 [[x0,y0,z0],[x1,y1,z1]]，坐标原点在指垫中心（TCP），z 指向物体",
    "approach_distance_mm": "预抓取接近距离",
    "friction_coefficient": "指垫-物体摩擦系数（标称值）",
    "normal_force_per_finger_N": "每指法向夹持力（证书用值）",
    "max_normal_force_per_finger_N": "每指最大法向力（仅记录）；null 表示等于上面的力",
    "drawing_table": "可选：照图纸另抄一遍的核对表（键见 README），核对时以它为准",
    "其他": "opening_clearance_mm / pad_compliance_mm / protection_margin_mm / *_mass_kg 有默认值；"
            "device / drawing / *_note / extra_sections 是说明文字，不参与计算",
}
HELP_CFG = {
    "epochs": "训练轮数（完整遍历全部数据）", "batch_size": "批大小（偶数；>192 需更大显存）",
    "lr_rule": "'sqrt'：PGI 峰值学习率按 sqrt(batch/128) 缩放；'fixed'：用 peak_lr",
    "warmup_epochs / min_lr_ratio": "线性预热轮数 / 余弦退火下限比例", "seed": "训练随机种子",
    "num_workers": "数据加载进程数", "train_bases / heldout_bases": "训练 / 留出基体数",
    "variants": "每个基体的生成变体数", "diversity_patch / legacy_mix_prob": "生成器多样性补丁 v1 开关 / 每步瘤状生长概率",
    "gpu_field": "GPU 隐式场（结果与 numpy 逐数组相同，抓取生成快约 6 倍）",
    "min_free_gb": "null：按基体数估算所需磁盘（每 100 基体 抓取 2.6 + 推压 1.9 + 标签 1.2 GB，再 +20%）；填数字则直接用它",
    "retries": "生成阶段失败重试次数",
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
    r = sub.add_parser("run", help="run the whole chain (resumable)")
    r.add_argument("ws")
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
        spec = dict(_说明=HELP_SPEC, **spec)
        sp.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cf.write_text(json.dumps(dict(_说明=HELP_CFG, **TrainConfig().to_json()), ensure_ascii=False, indent=2) + "\n",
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
            skip_env_check=x.skip_env_check)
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

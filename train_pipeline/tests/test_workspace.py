"""Workspace regression, file by file.

A. build_workspace(gripper_cheap) == output of the original build_deploy.py (run on a temporary copy),
   except the declared files.
B. build_workspace(gripper_cheap) == local gripper_cheap_20261107/deploy plus the known later changes
   (14 loader workers, GPU field hook; the generate_full_cpu resume edit is already in deploy/).
C. Writing the derived gripper.json instead of adopting the hand-written one changes only that file
   and the hashes of it.
D. Non-default settings and another gripper: every conditional replacement matches exactly once.

Windows: the source tree has deep paths; set TASKGEO_TEST_TMP to a short directory (e.g. a short path near your drive root).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from taskgeo_train import TrainConfig, build_workspace
from taskgeo_train.examples import gripper_cheap, pgi14080
from taskgeo_train import tip_fast
from taskgeo_train.patches import GPU_HOOK
from taskgeo_train.spec import GripperSpec, derive_gripper_json, numeric_diff
from taskgeo_train.workspace import TEMPLATES, sha

ROOT = Path(__file__).resolve().parents[1]
GC = Path(os.environ.get("GRIPPER_CHEAP_DIR", ROOT / "profiles"))
TMP = None
WS = {}


def tree(d):
    d = Path(d)
    return {p.relative_to(d).as_posix(): p for p in d.rglob("*") if p.is_file()}


def compare(a, b):
    ta, tb = tree(a), tree(b)
    return (sorted(set(ta) - set(tb)), sorted(set(tb) - set(ta)),
            sorted(k for k in set(ta) & set(tb) if ta[k].read_bytes() != tb[k].read_bytes()))


def ws(name, *args, **kw):
    if name not in WS:
        WS[name] = build_workspace(*args, out_dir=TMP / name, verbose=False, **kw)
    return WS[name]


def setUpModule():
    global TMP
    base = os.environ.get("TASKGEO_TEST_TMP")
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    TMP = Path(tempfile.mkdtemp(prefix="tg", dir=base))


def tearDownModule():
    if TMP and not os.environ.get("TASKGEO_KEEP_TMP"):
        shutil.rmtree(TMP, ignore_errors=True)


def cheap():
    return ws("cheap", gripper_cheap(), TrainConfig(), gripper_json=GC / "gripper.json")


@unittest.skipUnless((GC / "build_deploy.py").exists(), "gripper_cheap_20261107 not available")
class TestGripperCheapRegression(unittest.TestCase):
    def test_A_identical_to_build_deploy(self):
        w = TMP / "refW"
        shutil.copytree(GC / "tree", w / "tree")
        for n in ("build_deploy.py", "gripper.json", "grasp_stage.py", "gpu_field.py", "S7_unified_r60c_TRAIN_PLAN.json",
                  "run_all.sh", "verify_params.py", "env_setup.sh"):
            shutil.copyfile(GC / n, w / n)
        subprocess.run([sys.executable, "-B", str(w / "build_deploy.py")], check=True, capture_output=True)
        only_ref, only_new, changed = compare(w / "deploy", cheap())
        self.assertEqual(only_ref, ["run_all.sh", "verify_params.py"])   # replaced by taskgeo_train run / verify
        self.assertEqual(only_new, ["WORKSPACE.json"])                   # build record
        tip = "gripper_cheap_merged/generation/tip.py"
        self.assertEqual(changed, ["env_setup.sh", tip])                 # + warp-lang install; tip_fast v1
        old, new = (w / "deploy/env_setup.sh").read_bytes(), (cheap() / "env_setup.sh").read_bytes()
        self.assertTrue(new.startswith(old) and b"warp-lang" in new[len(old):])
        self.assertEqual(tip_fast.patch_text((w / "deploy" / tip).read_text(encoding="utf-8")),
                         (cheap() / tip).read_text(encoding="utf-8"))

    def test_B_local_deploy_plus_known_changes(self):
        d, n = GC / "deploy", cheap()
        only_old, only_new, changed = compare(d, n)
        tip = "gripper_cheap_merged/generation/tip.py"
        backup = tip + ".orig_20261108"          # deploy/ tip.py was synced to tip_fast v1 on 2026-11-08
        self.assertEqual([f for f in only_old if f != backup], ["VERIFY_config.json", "run_all.sh", "verify_params.py"])
        original = (d / backup) if (d / backup).exists() else (d / tip)
        self.assertEqual(tip_fast.patch_text(original.read_text(encoding="utf-8")), (n / tip).read_text(encoding="utf-8"))
        changed = [f for f in changed if f != tip]
        gens = ["gripper_cheap_grasp/generator/", "gripper_cheap_merged/reference_snapshot/generator/"]
        self.assertEqual(only_new, sorted(["WORKSPACE.json"] + [g + f for g in gens for f in ("gpu_field.py", "solid_growth.py.gpu")]))
        known = {
            "gripper_cheap_merged/training/contract.py": [("num_workers=8, seed=20261004", "num_workers=14, seed=20261004")],
            "gripper_cheap_merged/ops/train_only.py": [
                ("for key in ('num_workers','seed','warmup_epochs','min_lr_ratio'):", "for key in ('seed','warmup_epochs','min_lr_ratio'):"),
                ("'scale_rules','workers','seed',", "'scale_rules','seed',"),
                ("user_changes=['gripper_cheap geometry and data',", "user_changes=['14 loader workers for speed; per-sample "
                 "seeds and epoch order do not depend on worker count','gripper_cheap geometry and data',")],
        }
        old_sg = sha(d / gens[0] / "solid_growth.py")
        new_sg = sha(n / gens[0] / "solid_growth.py")
        for f in ("gripper_cheap_merged/SOURCE_LOCK.json", "gripper_cheap_merged/reference_snapshot/GENERATOR_REFERENCE.json"):
            known[f] = [(old_sg, new_sg)]
        self.assertEqual(changed, sorted(list(known) + [g + "solid_growth.py" for g in gens] + ["env_setup.sh"]))
        for f, reps in known.items():
            s = (d / f).read_text(encoding="utf-8")
            for a, b in reps:
                self.assertEqual(s.count(a), 1, (f, a))
                s = s.replace(a, b)
            self.assertEqual(s, (n / f).read_text(encoding="utf-8"), f)
        for g in gens:
            self.assertEqual((d / g / "solid_growth.py").read_bytes() + GPU_HOOK, (n / g / "solid_growth.py").read_bytes())
            self.assertEqual((n / g / "gpu_field.py").read_bytes(), (GC / "gpu_field.py").read_bytes())
        # the resume edit of generate_full_cpu.py is already in deploy/
        self.assertIn("marker.exists():continue", (d / "gripper_cheap_merged/ops/generate_full_cpu.py").read_text())

    def test_C_derived_gripper_json(self):
        a = cheap()
        b = ws("cheap_derived", gripper_cheap(), TrainConfig())
        _, _, changed = compare(a, b)
        self.assertEqual(changed, sorted(["WORKSPACE.json", "gripper_cheap_grasp/gripper.json", "gripper_cheap_merged/gripper.json",
                                          "gripper_cheap_merged/DERIVATION.json", "gripper_cheap_merged/E60_CONFIG.json",
                                          "gripper_cheap_merged/training/dataset.py"]))
        ga, gb = sha(a / "gripper_cheap_merged/gripper.json"), sha(b / "gripper_cheap_merged/gripper.json")
        for f in ("DERIVATION.json", "E60_CONFIG.json", "training/dataset.py"):
            self.assertEqual((a / "gripper_cheap_merged" / f).read_text(encoding="utf-8").replace(ga, gb),
                             (b / "gripper_cheap_merged" / f).read_text(encoding="utf-8"), f)
        self.assertEqual(numeric_diff(json.loads((b / "gripper_cheap_merged/gripper.json").read_text(encoding="utf-8")),
                                      json.loads((GC / "gripper.json").read_bytes().decode("utf-8-sig"))), [])

    def test_wrong_gripper_json_refused(self):
        spec = gripper_cheap()
        spec.friction_coefficient = 0.5
        with self.assertRaises(ValueError):
            build_workspace(spec, TrainConfig(), TMP / "wrong", gripper_json=GC / "gripper.json", verbose=False)
        self.assertFalse((TMP / "wrong").exists() or (TMP / "wrong.building").exists())
        bad = gripper_cheap()
        bad.min_gap_mm = 4  # a failed build (here: missing source) must leave nothing behind
        with self.assertRaises(FileNotFoundError):
            build_workspace(bad, TrainConfig(), TMP / "nosrc", source=TMP / "missing.tgz", verbose=False)
        self.assertFalse((TMP / "nosrc.building").exists())


class TestOtherSettings(unittest.TestCase):
    def test_D_smoke_config(self):
        cfg = TrainConfig(train_bases=3, heldout_bases=1, epochs=2)
        w = ws("smoke", gripper_cheap(), cfg)
        gs = (w / "gripper_cheap_grasp/ops/grasp_stage.py").read_text()
        self.assertIn("TRAIN, VAL, BOUND = 3, 1, 768", gs)
        to = (w / "gripper_cheap_merged/ops/train_only.py").read_text()
        for t in ("new['epochs']==2", "checkpoint['epoch']==2", "total_updates=steps*2", "'first2 epochs'",
                  "taskgeo_train: epochs=2 (formal run 30)"):
            self.assertIn(t, to)
        self.assertIn("epochs=2, start_epoch=0", (w / "gripper_cheap_merged/training/contract.py").read_text())
        self.assertIn("parameters['epochs'] == 2", (w / "gripper_cheap_merged/ops/batch_probe.py").read_text())
        rec = json.loads((w / "WORKSPACE.json").read_text(encoding="utf-8"))
        self.assertEqual(set(rec["config_changes_from_default"]), {"train_bases", "heldout_bases", "epochs"})
        self.assertEqual(rec["derived"]["disk_need_gb"], 1.0)
        from taskgeo_train.runner import Chain
        self.assertEqual(Chain(w).check_disk()["required_gb"], 1.0)  # same estimate inside run's disk check

    def test_D_pgi_everything_changed(self):
        cfg = TrainConfig(diversity_patch=False, gpu_field=False, lr_rule="fixed", peak_lr=1e-3, seed=7,
                          warmup_epochs=2.0, min_lr_ratio=0.02, num_workers=8, variants=3, batch_size=128)
        w = ws("pgi", pgi14080(), cfg)
        ME, GR = w / "pgi14080_merged", w / "pgi14080_grasp"
        self.assertEqual(numeric_diff(json.loads((ME / "gripper.json").read_text(encoding="utf-8")),
                                      derive_gripper_json(pgi14080(), diversity=False)), [])
        self.assertFalse(list(w.rglob("gpu_field.py")))
        self.assertNotIn("curved", (GR / "generator/contact_core.py").read_text())
        self.assertNotIn("--legacy-mix-prob", (GR / "ops/pipeline.py").read_text())
        self.assertIn("'--variants','3'", (GR / "ops/pipeline.py").read_text())
        self.assertIn("np.isclose(q[2],.070)", (GR / "ops/pipeline.py").read_text())
        to = (ME / "ops/train_only.py").read_text()
        self.assertIn("for key in ('num_workers',):", to)
        self.assertIn("'sampling_noise','scale_rules','workers','full_epochs']", to)
        self.assertIn("assert new['backbone_lr']==0.001", to)
        c = (ME / "training/contract.py").read_text()
        self.assertIn("lr = 0.001  #", c)
        self.assertIn("num_workers=8, seed=7", c)
        sc = json.loads((ME / "SOURCE_GENERATOR_CONFIG.json").read_text(encoding="utf-8"))
        self.assertEqual(sc["args"]["variants"], 3)
        self.assertNotIn("legacy_mix_prob", sc["args"])
        d = json.loads((ME / "DERIVATION.json").read_text(encoding="utf-8"))
        self.assertIn("args.variants", d["allowed_generation_changes"])

    def test_D_new_gripper(self):
        d = gripper_cheap(with_text=False).to_json()
        d.update(name="test_jaw", min_gap_mm=6, max_gap_mm=110, approach_distance_mm=60, friction_coefficient=0.5,
                 normal_force_per_finger_N=30, max_normal_force_per_finger_N=None, mechanical_total_stroke_mm=None,
                 drawing_table=None)
        w = ws("newjaw", GripperSpec.from_json(d), TrainConfig())
        ME, GR = w / "test_jaw_merged", w / "test_jaw_grasp"
        p = (GR / "ops/pipeline.py").read_text()
        self.assertIn("np.isclose(q[1],.006) and np.isclose(q[2],.110)", p)
        self.assertIn("JAW_M = 0.006\n", (ME / "generation/pgi_geometry.py").read_text())
        self.assertIn("APPROACH_M = 0.06\n", (ME / "generation/tip.py").read_text())
        self.assertIn("ME = R.parent / 'test_jaw_merged'", (GR / "ops/grasp_stage.py").read_text())
        e = json.loads((ME / "E60_CONFIG.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(e["norm_scale"], 0.33, places=15)
        self.assertEqual(e["margin_scales"], [0.5, 1.0, 0.00275, 1.0, 0.01375])


class TestVerifyConfig(unittest.TestCase):
    """verify config imports the workspace's own contract and geometry modules (numpy, trimesh)."""

    def run_verify(self, w):
        p = subprocess.run([sys.executable, "-B", "-m", "taskgeo_train", "verify", str(w), "config"], cwd=str(ROOT),
                           capture_output=True, text=True)
        if "ModuleNotFoundError" in p.stderr:
            self.skipTest(p.stderr.strip().splitlines()[-1])
        return p

    def test_cheap(self):
        if not (GC / "gripper.json").exists():
            self.skipTest("gripper_cheap not available")
        p = self.run_verify(cheap())
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        r = json.loads((cheap() / "VERIFY_config.json").read_text(encoding="utf-8"))
        self.assertEqual(r["basis"]["basis"], "drawing_table")

    def test_new_gripper(self):
        d = gripper_cheap(with_text=False).to_json()
        d.update(name="test_jaw2", min_gap_mm=6, max_gap_mm=110, approach_distance_mm=60, friction_coefficient=0.5,
                 normal_force_per_finger_N=30, max_normal_force_per_finger_N=None, mechanical_total_stroke_mm=None,
                 drawing_table=None)
        w = ws("newjaw2", GripperSpec.from_json(d), TrainConfig())
        p = self.run_verify(w)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()

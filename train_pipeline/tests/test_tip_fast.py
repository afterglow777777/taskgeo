"""tip_fast v1: patch mechanics, and loop vs batched equality under a deliberately wrong fake GPU field."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from taskgeo_train import TrainConfig, build_workspace, tip_fast
from taskgeo_train.examples import gripper_cheap

HERE = Path(__file__).resolve().parent


class TestTipFast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = os.environ.get("TASKGEO_TEST_TMP")
        if base:
            Path(base).mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix="tf", dir=base))
        # no Warp locally: GPU field off; the check installs its own fake gpu_field module
        cls.ws = build_workspace(gripper_cheap(), TrainConfig(gpu_field=False), cls.tmp / "w", verbose=False)
        cls.tip = cls.ws / "gripper_cheap_merged/generation/tip.py"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_patch_once_and_keeps_loops(self):
        s = self.tip.read_text(encoding="utf-8")
        self.assertIn("def _field_heightmap_loop(", s)
        self.assertIn("def _sweep_check_loop(", s)
        self.assertEqual(s.count("\ndef field_heightmap("), 1)
        self.assertEqual(s.count("\ndef sweep_check("), 1)
        with self.assertRaises(AssertionError):
            tip_fast.patch_text(s)

    def test_off_leaves_original(self):
        w = build_workspace(gripper_cheap(), TrainConfig(gpu_field=False, tip_fast=False), self.tmp / "w0", verbose=False)
        self.assertNotIn(tip_fast.MARK, (w / "gripper_cheap_merged/generation/tip.py").read_text(encoding="utf-8"))

    def test_equal_under_wrong_fake_gpu(self):
        p = subprocess.run([sys.executable, "-B", str(HERE / "tip_equiv_check.py"), "2"], cwd=str(self.ws / "gripper_cheap_merged"),
                           capture_output=True, text=True)
        if "ModuleNotFoundError" in p.stderr:
            self.skipTest(p.stderr.strip().splitlines()[-1])
        r = json.loads(p.stdout[p.stdout.index("{"):])
        self.assertTrue(r["passed"], p.stdout[-2000:])
        self.assertGreater(r["stats"]["fast_heightmaps"], 0)
        for row in r["rows"]:  # fewer field calls than the loop in every routing setting
            if row["min_points"] == 512:
                self.assertLess(row["fast_calls"]["gpu"], row["loop_calls"]["gpu"] + row["loop_calls"]["cpu"])


if __name__ == "__main__":
    unittest.main()

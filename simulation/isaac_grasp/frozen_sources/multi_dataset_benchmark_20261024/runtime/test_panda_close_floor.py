"""Panda joint zero crosses the inner pads; commanded closure must stop at gap zero."""

import ast
from pathlib import Path
import sys
import textwrap
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
COMPAT = ROOT / "legacy_isaac_reproduction_20261023/compat"
sys.path.insert(0, str(COMPAT))
sys.path.insert(0, str(ROOT / "benchmark_object_sets_20261024/compat"))
from panda_hand import PandaContactFrame  # noqa: E402
from install_execution_guard import _Installation  # noqa: E402


class PandaCloseFloorTests(unittest.TestCase):
    def test_commanded_joint_floor_matches_zero_inner_pad_gap(self):
        panda = COMPAT / "assets/panda_urdf"
        geometry = PandaContactFrame.from_assets(
            panda / "hand.urdf", panda / "meshes/collision/hand.obj",
            panda / "meshes/collision/finger.obj")
        inner_y = float(geometry.inner_patch_centroid_finger_m[1])
        self.assertLess(2 * inner_y, 0.)  # joint zero would be invalid pad overlap
        floor = geometry.opening_to_joint(0.)
        self.assertGreater(floor, 0.)
        self.assertAlmostEqual(2 * (floor + inner_y), 0., places=12)

        worker = ast.parse(Path(__file__).with_name("shard_worker.py").read_text(encoding="utf-8"))
        close_strings = [ast.literal_eval(n.value) for n in ast.walk(worker)
                         if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                         and t.id == "new_close" for t in n.targets)]
        self.assertEqual(len(close_strings), 1)
        try:
            import torch
        except (ImportError, OSError) as exc:
            self.skipTest(f"CPU torch unavailable: {exc}")

        raw_float32_floor = np.float32(floor)
        self.assertLess(2 * (float(raw_float32_floor) + inner_y), 0.)

        installation = object.__new__(_Installation)
        installation.geometry = geometry

        class Controller:
            def __init__(self):
                self.f = torch.tensor([.04, .04], dtype=torch.float32)
                self.gaps = []

            def step(self, n=1):
                for _ in range(n):
                    self.gaps.append(installation._gap_command())

        controller = Controller()
        installation.c = controller
        exec(textwrap.dedent(close_strings[0]),
             {"c": controller, "torch": torch, "geometry": geometry, "DT_ENV": .05})
        self.assertEqual(len(controller.gaps), 55)
        self.assertGreater(controller.gaps[-1], 0.)
        self.assertLess(controller.gaps[-1], 1e-10)  # one float32 ULP, not a physical margin
        self.assertTrue(all(g >= 0. for g in controller.gaps))


if __name__ == "__main__":
    unittest.main()

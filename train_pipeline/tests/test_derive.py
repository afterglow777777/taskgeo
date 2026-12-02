"""Derivation rules: gripper_cheap and PGI-140-80 gripper.json must be reproduced field by field."""
import importlib.util
import json
import os
import unittest
from pathlib import Path

from taskgeo_train.examples import gripper_cheap, pgi14080
from taskgeo_train.spec import GripperSpec, derive_gripper_json, margin_scales, numeric_diff

ROOT = Path(__file__).resolve().parents[1]
GC = ROOT / "profiles"


def load(p):
    return json.loads(Path(p).read_bytes().decode("utf-8-sig"))


@unittest.skipUnless(GC.exists(), "gripper_cheap_20261107 not available")
class TestDerive(unittest.TestCase):
    def test_gripper_cheap_field_by_field(self):
        ref = load(GC / "gripper.json")
        got = derive_gripper_json(gripper_cheap())
        self.assertEqual(numeric_diff(got, ref), [])

    def test_gripper_cheap_numbers_without_text(self):
        """Only the physical fields: every number in gripper.json must come from the rules."""
        ref = load(GC / "gripper.json")
        got = derive_gripper_json(gripper_cheap(with_text=False))
        diff = numeric_diff(got, ref)
        self.assertTrue(diff and all("only in reference" in d for d in diff), diff)

    def test_pgi_without_diversity_is_exact(self):
        ref = load(ROOT / "source/pgi14080_real_grasp_20261015/gripper.json")
        self.assertEqual(numeric_diff(derive_gripper_json(pgi14080(), diversity=False), ref), [])

    def test_pgi_with_diversity_adds_two_sampling_keys(self):
        ref = load(ROOT / "source/pgi14080_real_grasp_20261015/gripper.json")
        diff = numeric_diff(derive_gripper_json(pgi14080(), diversity=True), ref)
        self.assertEqual(diff, ["/sampling/seed_b_max_pad_width_ratio only in derived",
                                "/sampling/step_bin_cycle only in derived"])


class TestRules(unittest.TestCase):
    def test_margin_rule_reduces_to_pgi_at_70(self):
        self.assertEqual(margin_scales(pgi14080()), [0.4, 1.0, 0.00175, 1.0, 0.00875])
        self.assertEqual(margin_scales(gripper_cheap()), [0.6, 1.0, 0.00225, 1.0, 0.01125])

    def test_example_script_matches_canonical_spec(self):
        spec = importlib.util.spec_from_file_location("example_gripper_cheap", ROOT / "example_gripper_cheap.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        self.assertEqual(m.make_spec().to_json(), gripper_cheap().to_json())

    def test_json_roundtrip(self):
        s = gripper_cheap()
        self.assertEqual(GripperSpec.from_json(json.loads(json.dumps(s.to_json()))), s)

    def test_invalid(self):
        d = gripper_cheap(with_text=False).to_json()
        for k, v in (("min_gap_mm", 95), ("friction_coefficient", 0), ("tag", "bad name"),
                     ("body_boxes_mm", [[[0, 0, 0], [0, 1, 1]]])):
            with self.subTest(k=k), self.assertRaises(ValueError):
                GripperSpec.from_json(dict(d, **{k: v})).validate()

    def test_warnings_for_untested_paths(self):
        d = gripper_cheap(with_text=False).to_json()
        w = GripperSpec.from_json(dict(d, min_gap_mm=6, approach_distance_mm=60, pad_depth_mm=24)).validate()
        self.assertEqual(len(w), 2)
        self.assertEqual(gripper_cheap().validate(), [])


if __name__ == "__main__":
    unittest.main()

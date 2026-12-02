import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
from skimage.transform import resize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import EpisodeState, apply_dex_noise, stream_seed
from prepared_scene_replay import load_snapshot, install_prepared_pool


class TestProtocol(unittest.TestCase):
    def test_dex_matches_official_draw_for_valid_pixels_without_global_rng_leak(self):
        seed = stream_seed(41, "gso/packed/007", 0, "noise")
        image = np.full((12, 16), .55, dtype=np.float64)
        global_state = np.random.get_state()
        try:
            np.random.seed(seed)
            gamma = float(np.random.gamma(1000, .001))
            expected = image * gamma
            gp_applied = bool(np.random.rand() < .5)
            if gp_applied:
                field = np.random.randn(3, 4) * .005
                expected += resize(field, image.shape, order=1,
                                   anti_aliasing=False, mode="constant")
        finally:
            np.random.set_state(global_state)
        before = np.random.get_state()
        actual, meta = apply_dex_noise(image, base_seed=41, scene_id="gso/packed/007",
                                       observation_index=0)
        after = np.random.get_state()
        self.assertTrue(np.allclose(actual, expected.astype(np.float32), atol=0, rtol=0))
        self.assertEqual(before[2:], after[2:])
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertEqual(meta["seed"], seed)
        self.assertEqual(meta["gamma_draw"], gamma)
        self.assertEqual(meta["gp_applied"], gp_applied)
        self.assertNotEqual(seed, stream_seed(41, "gso/packed/007", 0, "method", "ours"))
        self.assertNotEqual(stream_seed(41, "gso/packed/007", 0, "method", "ours"),
                            stream_seed(41, "gso/packed/007", 0, "method", "vgn"))

    def test_dex_invalid_mask_remains_invalid(self):
        image = np.full((12, 16), .2)
        image[:, :3] = 0
        result, meta = apply_dex_noise(image, base_seed=8, scene_id="egad/pile/3",
                                       observation_index=0)
        self.assertTrue((result[:, :3] == 0).all())
        self.assertEqual(meta["valid_before"], meta["valid_after"])

    def test_stop_reasons_reset_and_invalid_distinct_from_no_candidate(self):
        state = EpisodeState("scene0", "ours")
        self.assertIsNone(state.record("physical_failure", remaining=5))
        self.assertIsNone(state.record("physical_success", remaining=4))
        self.assertIsNone(state.record("physical_failure", remaining=4))
        self.assertEqual(state.record("physical_failure", remaining=4),
                         "two_consecutive_physical_failures")
        self.assertEqual(state.consecutive_physical_failures, 2)
        with self.assertRaises(RuntimeError):
            state.record("physical_success", remaining=3)
        self.assertEqual(EpisodeState("scene1", "vgn").record("no_candidate", remaining=5),
                         "no_candidate")
        bad = EpisodeState("scene2", "graspnet")
        self.assertEqual(bad.record("model_error", remaining=5), "invalid_halt")
        self.assertFalse(bad.valid)
        self.assertEqual(EpisodeState("scene3", "ours").record("physical_success", remaining=0),
                         "cleared")

    def test_scene_snapshot_seal_assets_and_direct_slot_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            objects = []
            for i in range(5):
                directory = root / "prepared" / "set" / f"item{i}"
                directory.mkdir(parents=True)
                usd = directory / "object.usda"
                usd.write_text("#usda 1.0\n", encoding="utf-8")
                digest = hashlib.sha256(usd.read_bytes()).hexdigest()
                (directory / "geometry.json").write_text(json.dumps({
                    "schema": "panda_adapted_geometry_v1", "object_id": f"item{i}",
                    "dataset": "set", "output_sha256": {"object.usda": digest},
                    "prepared_visual_bounds_m": [[-.02, -.01, -.015], [.02, .01, .015]],
                    "mass_kg": .05}), encoding="utf-8")
                objects.append(dict(runtime_name=f"bank_{i:02d}", object_id=f"item{i}",
                                    prepared_dataset="set", usd_path=str(usd),
                                    asset_sha256=digest,
                                    prim_path=f"/World/envs/env_0/o_bank_{i:02d}",
                                    root_state_robot_frame_wxyz=[.45, 0, .02, 1, 0, 0, 0,
                                                                  0, 0, 0, 0, 0, 0]))
            bank = {"schema": "scene_bank_snapshot_v1", "dataset": "set",
                    "layout": "packed", "scene_index": 0,
                    "workspace": {"x": [.36, .66], "y": [-.15, .15]},
                    "table_top_z": -.0155, "objects": objects}
            snapshot = root / "scene000.json"
            snapshot.write_text(json.dumps(bank), encoding="utf-8")
            Path(str(snapshot) + ".sha256").write_text(
                hashlib.sha256(snapshot.read_bytes()).hexdigest(), encoding="ascii")
            loaded = load_snapshot(snapshot)
            scene = types.SimpleNamespace(POOL={}, slot_name=lambda name: "o_" + name)
            assets = install_prepared_pool({"ycb_scene": scene}, loaded)
            self.assertEqual(len(scene.POOL), 5)
            self.assertEqual(scene.wrapper_path(None, "bank_00"),
                             assets["bank_00"] / "object.usda")
            snapshot.write_text(snapshot.read_text() + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seal mismatch"):
                load_snapshot(snapshot)


if __name__ == "__main__":
    unittest.main()

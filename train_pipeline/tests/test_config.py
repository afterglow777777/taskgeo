import unittest

from taskgeo_train.config import TrainConfig


class TestConfig(unittest.TestCase):
    def test_defaults_are_the_formal_run(self):
        c = TrainConfig()
        self.assertEqual((c.epochs, c.batch_size, c.num_workers, c.seed, c.warmup_epochs, c.min_lr_ratio),
                         (30, 192, 14, 20261004, 1.0, 0.01))
        self.assertEqual((c.train_bases, c.heldout_bases, c.bound, c.variants), (310, 32, 768, 2))
        self.assertTrue(c.diversity_patch and c.gpu_field and c.legacy_mix_prob == 0.3)
        self.assertEqual(c.lr, 0.0015937325748968726)  # verify_params.py value, bit for bit
        self.assertEqual(c.changes_from_default(), {})

    def test_sqrt_rule(self):
        self.assertAlmostEqual(TrainConfig(batch_size=128).lr * (192 / 128) ** .5, TrainConfig().lr, places=15)

    def test_changes_recorded(self):
        c = TrainConfig(epochs=2, seed=1)
        self.assertEqual(c.changes_from_default(), dict(epochs=dict(default=30, value=2), seed=dict(default=20261004, value=1)))

    def test_invalid(self):
        for kw in (dict(batch_size=191), dict(lr_rule="fixed"), dict(peak_lr=1e-3), dict(epochs=0), dict(legacy_mix_prob=2)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                TrainConfig(**kw).validate()

    def test_disk_estimate(self):
        c = TrainConfig()
        self.assertAlmostEqual(c.disk_need_gb(), 1.2 * 3.42 * (2.6 + 1.9 + 1.2), places=9)   # ~23.4 GB < 50 GB quota
        self.assertAlmostEqual(c.disk_need_gb(grasp_done=True), 1.2 * 3.42 * 1.9, places=9)
        self.assertEqual(c.disk_need_gb(grasp_done=True, tip_done=True), 1.0)
        self.assertAlmostEqual(TrainConfig(variants=4).disk_need_gb(), 2 * c.disk_need_gb(), places=9)
        self.assertEqual(TrainConfig(train_bases=3, heldout_bases=1).disk_need_gb(), 1.0)
        self.assertEqual(TrainConfig(min_free_gb=7).disk_need_gb(), 7.0)

    def test_bound_scales(self):
        self.assertEqual(TrainConfig(train_bases=3, heldout_bases=1).bound, 768)
        self.assertEqual(TrainConfig(train_bases=620, heldout_bases=64).bound, 1536)


if __name__ == "__main__":
    unittest.main()

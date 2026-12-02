"""A forced shutdown may claim success only for persisted legal outcomes."""

import json
from pathlib import Path
import tempfile
import unittest

from shard_worker import completed_episode_artifacts


class ShutdownReceiptTests(unittest.TestCase):
    def test_video_required_only_for_real_physical_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = dict(schema="paired_panda_episode_v1", valid=True,
                           stop_reason="two_consecutive_physical_failures",
                           attempts=[dict(index=0, outcome="physical_failure"),
                                     dict(index=1, outcome="physical_failure")])
            (root / "paired_episode.json").write_text(json.dumps(episode), encoding="utf-8")
            self.assertFalse(completed_episode_artifacts(root, True))
            (root / "scene0_a0.mp4").write_bytes(b"video")
            self.assertFalse(completed_episode_artifacts(root, True))
            (root / "scene0_a1.mp4").write_bytes(b"video")
            self.assertTrue(completed_episode_artifacts(root, True))
            episode["valid"] = False
            (root / "paired_episode.json").write_text(json.dumps(episode), encoding="utf-8")
            self.assertFalse(completed_episode_artifacts(root, True))

    def test_no_candidate_is_complete_without_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = dict(schema="paired_panda_episode_v1", valid=True,
                           stop_reason="no_candidate",
                           attempts=[dict(index=0, outcome="no_candidate")])
            (root / "paired_episode.json").write_text(json.dumps(episode), encoding="utf-8")
            self.assertTrue(completed_episode_artifacts(root, True))


if __name__ == "__main__":
    unittest.main()

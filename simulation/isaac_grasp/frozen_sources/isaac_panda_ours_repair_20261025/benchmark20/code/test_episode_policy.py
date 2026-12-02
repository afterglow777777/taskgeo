import unittest
from episode_policy import EpisodePolicy


class ThreeFailurePolicyTest(unittest.TestCase):
    def test_success_resets_failures(self):
        s = EpisodePolicy()
        for kind in ['physical_failure', 'no_candidate']:
            self.assertIsNone(s.record(kind, 5))
        s.record('physical_success', 4)
        self.assertEqual(s.consecutive_failures, 0)
        self.assertIsNone(s.record('physical_failure', 4))
        self.assertIsNone(s.record('no_candidate', 4))
        self.assertEqual(s.record('physical_failure', 4), 'three_consecutive_failures')

    def test_no_candidate_has_three_decisions(self):
        s = EpisodePolicy()
        for _ in range(2):
            self.assertIsNone(s.record('no_candidate', 5))
        self.assertEqual(s.record('no_candidate', 5), 'three_consecutive_failures')
        self.assertEqual(len(s.attempts), 3)

    def test_all_five_objects_can_be_cleared_at_maximum_valid_length(self):
        s = EpisodePolicy()
        for remaining in range(4, -1, -1):
            s.record('physical_failure', remaining + 1)
            s.record('no_candidate', remaining + 1)
            s.record('physical_success', remaining)
        self.assertEqual(s.stop_reason, 'cleared')
        self.assertEqual(len(s.attempts), 15)

    def test_no_success_without_progress_and_no_scored_infrastructure_error(self):
        for kind in ['physical_success', 'model_error', 'interface_error']:
            with self.assertRaises(ValueError):
                EpisodePolicy().record(kind, 5)


if __name__ == '__main__':
    unittest.main()

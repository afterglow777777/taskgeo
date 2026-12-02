"""The carry preflight must retain the grasp-time object attachment."""

import types
import unittest

import numpy as np

from multi_dataset_benchmark_20261024.runtime.candidate_preflight import preflight_candidate


class CandidatePreflightTests(unittest.TestCase):
    def test_carry_anchors_target_at_grasp_not_lift_endpoint(self):
        q_grasp = np.array([.1, 0., 0., 0., 0., 0.])
        q_lift = np.array([.2, 0., 0., 0., 0., 0.])
        calls = []

        class Gate:
            def check_closure(self, *args, **kwargs):
                return {"allowed": True}

            def check_follow(self, *args, **kwargs):
                return {"allowed": True}

            def check_move(self, *args, **kwargs):
                calls.append((args, kwargs))
                return {"allowed": True}

        demo = types.SimpleNamespace(
            rand=types.SimpleNamespace(poses=lambda names: {
                "target": ((0., 0., 0.), (1., 0., 0., 0.), 0.),
                "other": ((1., 0., 0.), (1., 0., 0., 0.), 0.)}),
            ctl=types.SimpleNamespace(q_now=lambda: np.zeros(6)),
            q_park=np.array([.4, 0., 0., 0., 0., 0.]))
        installation = types.SimpleNamespace(guard=Gate(), _gap_now=lambda: .04)
        gp = types.SimpleNamespace(q_pre_high=np.zeros(6), descend=[q_grasp],
                                   lift=[q_lift])
        T = np.eye(4)
        decision = preflight_candidate(demo, ["target", "other"],
                                       (T, {"width": .04}, gp, None),
                                       installation, .079)
        self.assertTrue(decision["allowed"])
        carry = next((args, kwargs) for args, kwargs in calls
                     if kwargs.get("phase") == "carry")
        np.testing.assert_array_equal(carry[0][0], q_lift)
        np.testing.assert_array_equal(carry[1]["attachment_anchor_q"], q_grasp)


if __name__ == "__main__":
    unittest.main()

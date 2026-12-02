"""Candidate path filtering must cover both native post-grasp branches without motion."""

from types import SimpleNamespace
import unittest

import numpy as np

from candidate_preflight import preflight_candidate


class FakeGate:
    def __init__(self, blocked=None):
        self.calls = []
        self.blocked = blocked

    def _decision(self, kind, phase, target):
        self.calls.append((kind, phase, target))
        return dict(allowed=(kind, phase) != self.blocked)

    def check_closure(self, *args, phase, target):
        return self._decision("closure", phase, target)

    def check_move(self, *args, phase, target, **kwargs):
        return self._decision("move", phase, target)

    def check_follow(self, *args, phase, target, **kwargs):
        return self._decision("follow", phase, target)


class PreflightTests(unittest.TestCase):
    def setup_case(self, blocked=None):
        gate = FakeGate(blocked)
        ctl = SimpleNamespace(q_now=lambda: np.zeros(6))
        names = [f"bank_{i:02d}" for i in range(5)]
        poses = {name: ([.5 + i * .1, 0, .04], [1, 0, 0, 0], 0)
                 for i, name in enumerate(names)}
        demo = SimpleNamespace(ctl=ctl, q_park=np.zeros(6),
                               rand=SimpleNamespace(poses=lambda selected: {
                                   name: poses[name] for name in selected}))
        install = SimpleNamespace(guard=gate, _gap_now=lambda: .07)
        T = np.eye(4)
        T[:3, 3] = [.5, 0, .04]
        gp = SimpleNamespace(q_pre_high=np.full(6, .1),
            descend=[np.full(6, v) for v in (.11, .12, .13)],
            lift=[np.full(6, v) for v in (.14, .15)])
        return demo, names, (T, dict(width=.04), gp, None), install, gate

    def test_preflight_covers_carry_and_failed_retreat_without_motion(self):
        demo, names, grasp, install, gate = self.setup_case()
        decision = preflight_candidate(demo, names, grasp, install, .079842)
        self.assertTrue(decision["allowed"])
        self.assertIn(("move", "carry", "bank_00"), gate.calls)
        self.assertIn(("follow", "retreat", "bank_00"), gate.calls)
        self.assertIn(("move", "return", "bank_00"), gate.calls)
        self.assertIn(("closure", "close", "bank_00"), gate.calls)
        self.assertEqual(decision["contact_waypoint_count"], 3)
        self.assertEqual([phase for kind, phase, _ in gate.calls if kind == "follow"],
                         ["contact", "lift", "retreat"])

    def test_preflight_rejects_non_target_path_before_execution(self):
        demo, names, grasp, install, gate = self.setup_case(("follow", "contact"))
        decision = preflight_candidate(demo, names, grasp, install, .079842)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["stage"], "contact")
        self.assertNotIn(("closure", "close", "bank_00"), gate.calls)


if __name__ == "__main__":
    unittest.main()

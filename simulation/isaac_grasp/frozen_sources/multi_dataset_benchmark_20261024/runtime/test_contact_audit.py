"""A speculative PhysX manifold must not become a reported physical collision."""

import unittest
from types import SimpleNamespace

import numpy as np

from .contact_audit import AUDIT_POLICY, BODIES, classify_contact, install_contact_audit


class FakeView:
    filter_count = 5

    def __init__(self, contacts=()):
        self.contacts = contacts

    def get_contact_data(self, dt):
        assert dt == .01
        n = max(1, len(self.contacts))
        forces = np.zeros((n, 1), dtype=np.float32)
        points = np.zeros((n, 3), dtype=np.float32)
        normals = np.zeros((n, 3), dtype=np.float32)
        separations = np.zeros((n, 1), dtype=np.float32)
        counts = np.zeros((1, 5), dtype=np.int32)
        starts = np.zeros((1, 5), dtype=np.int32)
        counts[0, 1] = len(self.contacts)
        for i, (force, point, normal, separation) in enumerate(self.contacts):
            forces[i, 0], points[i], normals[i], separations[i, 0] = (
                force, point, normal, separation)
        return forces, points, normals, separations, counts, starts


def fake_demo(label, contacts):
    sensors = {}
    for body, relative in BODIES.items():
        sensors['benchmark_contact_' + body] = SimpleNamespace(
            body_names=[relative.rsplit('/', 1)[1]],
            contact_physx_view=FakeView(contacts if body == label else ()),
            _sim_physics_dt=.01)
    return SimpleNamespace(u=SimpleNamespace(scene=SimpleNamespace(sensors=sensors)))


class ContactAuditTests(unittest.TestCase):
    def test_positive_separation_zero_point_force_is_logged_near_not_forbidden(self):
        self.assertEqual(AUDIT_POLICY, 'per_point_separation_and_force_v9')
        demo = fake_demo('hand', [(0., (.45, .0, .03), (0., 0., 1.), .002)])
        result = install_contact_audit(demo)(demo, 'close', 'bank_01', ())
        self.assertEqual(result['forbidden_contacts'], [])
        self.assertEqual(result['audit_policy'], AUDIT_POLICY)
        self.assertEqual(result['contacts'], [])
        self.assertEqual(len(result['proximity_contacts']), 1)
        row = result['proximity_contacts'][0]
        self.assertEqual(row['classification'], 'near_contact')
        self.assertEqual(row['point_normal_forces_N'], [0.])
        self.assertAlmostEqual(row['point_separations_m'][0], .002, places=9)
        self.assertEqual((row['pair_contact_count'], row['pair_contact_start_index']), (1, 0))

    def test_zero_force_with_penetration_is_forbidden_for_palm(self):
        demo = fake_demo('hand', [(0., (.45, .0, .03), (0., 0., 1.), -.0001)])
        result = install_contact_audit(demo)(demo, 'close', 'bank_01', ())
        self.assertEqual(len(result['forbidden_contacts']), 1)
        self.assertEqual(result['forbidden_contacts'][0]['classification'], 'contact')

    def test_opposing_point_forces_cannot_cancel_into_a_false_clearance(self):
        contacts = [(1., (.45, .0, .03), (1., 0., 0.), .001),
                    (1., (.46, .0, .03), (-1., 0., 0.), .001)]
        demo = fake_demo('hand', contacts)
        result = install_contact_audit(demo)(demo, 'close', 'bank_01', ())
        row = result['forbidden_contacts'][0]
        self.assertEqual(row['force_world_N'], [0., 0., 0.])
        self.assertEqual(row['point_normal_forces_N'], [1., 1.])
        self.assertEqual(row['pair_contact_count'], 2)

    def test_pair_force_sum_over_threshold_remains_contact(self):
        contacts = [(0.7e-5, (.45, .0, .03), (1., 0., 0.), .001),
                    (0.7e-5, (.46, .0, .03), (1., 0., 0.), .001)]
        demo = fake_demo('hand', contacts)
        result = install_contact_audit(demo)(demo, 'close', 'bank_01', ())
        self.assertEqual(len(result['forbidden_contacts']), 1)
        self.assertEqual(result['proximity_contacts'], [])

    def test_target_finger_contact_remains_allowed(self):
        demo = fake_demo('left', [(1., (.45, .0, .03), (0., 1., 0.), -.001)])
        result = install_contact_audit(demo)(demo, 'close', 'bank_01', ())
        self.assertEqual(result['forbidden_contacts'], [])
        self.assertTrue(result['contacts'][0]['allowed_target_finger_contact'])

    def test_missing_or_malformed_raw_buffers_fail_closed(self):
        demo = fake_demo('hand', ())
        view = demo.u.scene.sensors['benchmark_contact_hand'].contact_physx_view
        view.get_contact_data = lambda dt: None
        with self.assertRaisesRegex(RuntimeError, 'six arrays'):
            install_contact_audit(demo)
        view.get_contact_data = lambda dt: (
            np.zeros((1, 1)), np.zeros((1, 3)), np.zeros((1, 3)),
            np.zeros((1, 1)), np.array([[2, 0, 0, 0, 0]]), np.zeros((1, 5)))
        with self.assertRaisesRegex(RuntimeError, 'shape/count/start'):
            install_contact_audit(demo)


if __name__ == '__main__':
    unittest.main()

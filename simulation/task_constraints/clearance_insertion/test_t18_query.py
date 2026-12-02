"""Pure analytic/contract tests; these tests launch zero physics clients."""
from copy import deepcopy
from collections import Counter
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from task_params import apply, translate
from t18_tasks import annulus_geometry, build_tasks, lock_capacity_demand
from t18_query import evaluate_declared_goal, query_all


def constants():
    return {'angle_step_rad': math.pi/180, 'translation_step_m': .002,
            'slot_single_finger_thickness_m': .026536043,
            'slot_wall_thickness_m': .02, 'hand_max_radius_from_tcp_m': .128104018782,
            'native_pregrasp_retreat_m': .05, 'lift_m': .1, 'table_z_m': .05,
            'gravity_m_s2': 9.81}


def context():
    points = np.array([[x, y, z] for x in (-.02, .02) for y in (-.015, .015)
                       for z in (0., .18)])+np.array([.15, .15, .054])
    return {'common_points_world': points, 'com_world': points.mean(axis=0),
            'object_pose0_world': np.eye(4), 'observed_object_points_world': points,
            'mass_known_kg': .1}


def scene():
    return {'base_geometry': {'name': 'base', 'type': 'box', 'pose': np.eye(4).tolist(),
                             'min': [.11, .11, .05], 'max': [.19, .19, .054],
                             'collision_margin_m': .001}}


class T18GeometryTests(unittest.TestCase):
    def test_annulus_is_closed_and_has_hole_with_exact_minimum_diameter(self):
        geometry = annulus_geometry([0., 0., .05], .03, .02, .12, constants())
        vertices = np.asarray(geometry['vertices_local'])
        triangles = np.asarray(geometry['triangles'])
        counts = Counter(tuple(sorted(edge)) for tri in triangles
                         for edge in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])))
        self.assertTrue(all(count == 2 for count in counts.values()))
        n = geometry['polygon_sides']
        inner = vertices[n:2*n, :2]
        first, second = inner[0], inner[1]
        apothem = abs(np.cross(first, second))/np.linalg.norm(second-first)
        self.assertAlmostEqual(apothem, .03, places=14)
        self.assertTrue(np.all(np.linalg.norm(vertices[:, :2], axis=1) >= .03))
        self.assertEqual(geometry['collision_margin_m'], 0.)

    def test_annulus_winding_is_outward_for_all_four_surfaces(self):
        geometry = annulus_geometry([0., 0., 0.], .03, .02, .12, constants())
        vertices = np.asarray(geometry['vertices_local'])
        faces = np.asarray(geometry['triangles'])[:8]
        for index, face in enumerate(faces):
            a, b, c = vertices[face]
            normal = np.cross(b-a, c-a)
            center = (a+b+c)/3
            if index < 2:
                self.assertGreater(normal[:2] @ center[:2], 0.)
            elif index < 4:
                self.assertLess(normal[:2] @ center[:2], 0.)
            elif index < 6:
                self.assertGreater(normal[2], 0.)
            else:
                self.assertLess(normal[2], 0.)

    def test_deterministic_tasks_keep_held_goal_and_release_only_after_insertion(self):
        result = build_tasks(scene(), context(), constants())
        repeat = build_tasks(scene(), context(), constants())
        self.assertEqual(result, repeat)
        first, second, third = [entry['theta'] for entry in result['tasks']]
        self.assertFalse(first['native_lift'])
        self.assertTrue(first['segments'][0]['allow_support_contact'])
        self.assertNotIn('support_plane', second['goal'])
        self.assertNotIn('open', [segment['kind'] for segment in second['segments']])
        self.assertEqual([segment['kind'] for segment in third['segments']][-3:],
                         ['contact_stop', 'open', 'retreat'])
        self.assertEqual(second['environment'][1]['applies_to'], ['hand'])
        # The hollow fixture's complete physical footprint is beyond R7.
        wall = result['scene_geometry']['cylinder_geometry']
        world = apply(wall['pose'], wall['vertices_local'])
        union_high = result['scene_geometry']['R7_initial_union_aabb_world'][1][0]
        self.assertGreaterEqual(world[:, 0].min()-union_high,
                                result['scene_geometry']['R7_nearest_clearance_m']-1e-15)

    def test_rotation_keyframes_follow_fixed_axis_not_linear_translation(self):
        result = build_tasks(scene(), context(), constants())
        first = result['tasks'][0]['theta']
        pivot = first['constraints'][1]['pivot_world']
        for delta in first['segments'][0]['deltas']:
            np.testing.assert_allclose(apply(delta, pivot), pivot, rtol=0, atol=1e-14)
        second = result['tasks'][1]['theta']
        final = np.asarray(second['segments'][2]['deltas'][-1])
        actual_top_direction = final[:3, :3] @ np.array([0., 0., 1.])
        np.testing.assert_allclose(actual_top_direction, [0., 1., 0.], atol=1e-14)

    def test_median_converts_dimensionless_multiplier_to_physical_torque(self):
        theta = build_tasks(scene(), context(), constants())['tasks'][0]['theta']
        before = deepcopy(theta)
        locked, proof = lock_capacity_demand(theta, {0: .4, 1: 1., 2: 2.}, [0, 1, 2])
        self.assertEqual(theta, before)
        self.assertEqual(proof['required_multiplier'], 1.)
        self.assertEqual(proof['required_torque_Nm'], proof['reference_torque_Nm'])
        self.assertEqual(locked['constraints'][1]['resistance_Nm'], proof['required_torque_Nm'])

    def test_full_orientation_cannot_accept_three_small_wrong_components(self):
        target = np.eye(4)
        actual = target.copy()
        actual[:3, :3] = Rotation.from_rotvec(np.ones(3)/math.sqrt(3)*math.radians(25.)).as_matrix()
        goal = {'pose': target, 'rotation_axes': [], 'angle_tolerances_rad': [],
                'translation_axes': [], 'position_tolerances_m': [],
                'orientation_tolerance_rad': math.radians(15.)}
        acceptance = evaluate_declared_goal(actual, context()['common_points_world'], goal, target)
        self.assertFalse(acceptance['success'])
        self.assertAlmostEqual(acceptance['orientation']['error_rad'], math.radians(25.))

    def test_circular_region_rejects_diagonal_box_corner(self):
        goal = {'pose': np.eye(4), 'rotation_axes': [], 'angle_tolerances_rad': [],
                'translation_axes': [], 'position_tolerances_m': [],
                'region_cylinder': {'pose': np.eye(4), 'radius_m': .03}}
        acceptance = evaluate_declared_goal(np.eye(4), np.array([[.025, .025, .1]]), goal, np.eye(4))
        self.assertFalse(acceptance['success'])
        self.assertGreater(acceptance['cylinder_region']['maximum_radius_m'], .03)


class T18RankingTests(unittest.TestCase):
    def setUp(self):
        self.cache = {'A_index': 0, 'candidates': [
            {'index': i, 'proposal_id': i, 'tier': 1, 'valid': True,
             'pregrasp': {'reject': False}, 'stable_score': score}
            for i, score in enumerate((.99, .98, .97))]}

    def test_empty_theta_preserves_original_records_object(self):
        output = query_all(self.cache, {}, {}, {}, {})
        self.assertEqual(output['selected_index'], 0)
        self.assertIs(output['records'], self.cache['candidates'])

    def _run(self, motion_flags):
        class FakeGeometry:
            def __init__(self, *args):
                pass
            def close(self):
                pass
        task = build_tasks(scene(), context(), constants())['tasks'][0]['theta']
        stop = {'T_world_stop': np.eye(4).tolist()}
        def contact(candidate, *args):
            return {'points_world': np.array([[candidate['index'], 0., 0.]]),
                    'closed_width_m': .04, 'diagnostics': {}}
        def motion(grasp, width, theta, ctx, constants, oracle, stop):
            index = int(ctx['object_points_world'][-1, 0])
            return {'feasible': motion_flags[index], 'reasons': [], 'min_clearance_m': .01,
                    'goal_result': None}
        def capacity(geometry, constraint, context, constants):
            rho = float(geometry['points_world'][0, 0])
            return {'rho': rho, 'torque_capacity_Nm': rho*constraint['reference_torque_Nm']}
        def completion(observed, candidate, arrays):
            return np.array([[candidate['index'], 0., 0.]])
        with patch('t18_query.ExactGeometry', FakeGeometry), \
             patch('t18_query.predict_native_stop', return_value=stop), \
             patch('general_contacts.contact_patch', side_effect=contact), \
             patch('candidate_geometry.completed_object_points_world', side_effect=completion), \
             patch('t18_query.motion_query', side_effect=motion), \
             patch('t18_query._capacity', side_effect=capacity):
            return query_all(self.cache, {}, task, context(), constants())

    def test_threshold_then_stable_order_does_not_maximize_rho(self):
        original = deepcopy(self.cache)
        output = self._run([True, True, True])
        self.assertEqual(output['selected_index'], 1)
        self.assertEqual(output['order'], [1, 2])
        self.assertEqual(output['capacity_demand_lock']['required_multiplier'], 1.)
        self.assertEqual(self.cache, original)

    def test_quantile_pool_includes_motion_infeasible_eligible_candidate(self):
        output = self._run([True, True, False])
        self.assertEqual(output['capacity_demand_lock']['pool_rho'], [0., 1., 2.])
        self.assertEqual(output['capacity_demand_lock']['required_multiplier'], 1.)
        self.assertEqual(output['order'], [1])

    def test_no_feasible_candidate_executes_A_with_fallback(self):
        output = self._run([True, False, False])
        self.assertEqual(output['selected_index'], 0)
        self.assertTrue(output['fallback'])
        self.assertEqual(output['order'], [])


if __name__ == '__main__':
    unittest.main()

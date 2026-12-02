"""CPU intent tests for the common candidate-to-execution boundary."""

import unittest

import numpy as np

from candidate_bridge import (ObservedGeometryInputError, choose_executable,
                              estimate_observed_table_z, summarize_candidate_gates,
                              valid_observed_points)


class _Path:
    def __init__(self, table_z):
        self.table_z = table_z
        self.calls = []

    def plan(self, R, t, q, *, gap_open_m):
        self.calls.append((R.copy(), t.copy(), gap_open_m))
        return object()


class _Kin:
    def __init__(self):
        self.path = None

    def GraspPathPlanner(self, table_z):
        self.path = _Path(table_z)
        return self.path


def _response(*poses):
    return dict(ok=True, frame="panda_contact_patch_v1",
                candidates=[dict(R=np.eye(3), t=p, width=.04, score=1.0) for p in poses])


def _native_table_estimate(points):
    """The frozen Demo's ROI, bins, peak and 2-mm median rule."""
    selected = points[(points[:, 0] > .30) & (points[:, 0] < .70) &
                      (np.abs(points[:, 1]) < .25) &
                      (points[:, 2] > -.06) & (points[:, 2] < .02)]
    hist, edges = np.histogram(selected[:, 2], bins=np.arange(-.06, .02, .0005))
    center = edges[np.argmax(hist)] + .00025
    return float(np.median(selected[np.abs(selected[:, 2] - center) < .002, 2]))


class CandidateBridgeTests(unittest.TestCase):
    def test_table_estimate_preserves_native_finite_result(self):
        points = np.array([[.45, 0., -.0155], [.46, 0., -.0154],
                           [.47, 0., -.0156]])
        expected = _native_table_estimate(points)
        height, receipt = estimate_observed_table_z(points, _native_table_estimate)
        self.assertEqual(height, expected)
        self.assertFalse(receipt["old_nan"])
        self.assertIsNone(receipt["fallback_bounds_m"])

    def test_noisy_observed_table_outside_native_window_uses_same_histogram_rule(self):
        # Pure DEX gamma shifts a visible table above the frozen +20-mm bound.
        # The fallback sees only the observed point cloud, not gamma or truth.
        xs, ys = np.meshgrid(np.linspace(.36, .66, 31), np.linspace(-.15, .15, 31))
        clean = np.stack((xs.ravel(), ys.ravel(), np.full(xs.size, -.012625)), axis=1)
        eye = np.array([.7530020576044574, 0., .4508919101146992])
        gamma = .9135459855392631
        noisy = eye + gamma * (clean - eye)
        self.assertGreater(noisy[0, 2], .02)
        self.assertTrue(np.isnan(_native_table_estimate(noisy)))
        height, receipt = estimate_observed_table_z(noisy, _native_table_estimate)
        self.assertAlmostEqual(height, noisy[0, 2], places=12)
        self.assertTrue(receipt["old_nan"])
        self.assertEqual(receipt["finite_points"], len(noisy))
        self.assertGreater(receipt["roi_finite_points"], 0)
        self.assertLessEqual(receipt["fallback_bounds_m"][0], height)
        self.assertGreater(receipt["fallback_bounds_m"][1], height)
        self.assertEqual(receipt["table_z_m"], height)

    def test_valid_depth_mask_drops_only_invalid_pixels(self):
        depth = np.array([[.3, 0.], [.4, .5]], dtype=np.float32)
        points = np.array([[.3, 0., 0.], [np.nan, np.nan, np.nan],
                           [.4, 0., 0.], [.5, 0., 0.]])
        np.testing.assert_array_equal(valid_observed_points(points, depth),
                                      points[[0, 2, 3]])
        all_valid = np.ones((2, 2), dtype=np.float32)
        finite = np.arange(12, dtype=np.float64).reshape(4, 3)
        np.testing.assert_array_equal(valid_observed_points(finite, all_valid), finite)
        with self.assertRaisesRegex(ObservedGeometryInputError, "no valid pixels"):
            valid_observed_points(points, np.zeros_like(depth))
        with self.assertRaisesRegex(ObservedGeometryInputError, "nonfinite points"):
            valid_observed_points(points, np.ones_like(depth))
        with self.assertRaisesRegex(ObservedGeometryInputError, "nonempty finite"):
            estimate_observed_table_z(np.zeros((0, 3)), _native_table_estimate)

    def test_nonfinite_table_is_interface_error_before_ik(self):
        with self.assertRaisesRegex(ObservedGeometryInputError, "table height"):
            choose_executable(_response([.5, 0, .04]), np.zeros((0, 3)),
                              float("nan"), np.zeros(6), kin=_Kin(),
                              hand_hits=lambda *_: 0, max_open=.079842)

    def test_cloud_gate_is_skipped_while_ik_uses_world_pose(self):
        kin = _Kin()
        observed = np.array([[.5, 0, -.01], [.5, 0, .02]])

        def hand_hits(points, pose, gap, width):
            raise AssertionError("execution cloud filter must be disabled")

        grasp, tried = choose_executable(_response([.5, 0, .04]), observed, -.0155,
                                         np.zeros(6), kin=kin, hand_hits=hand_hits,
                                         max_open=.079842)
        self.assertAlmostEqual(kin.path.calls[0][1][2], .04)
        self.assertAlmostEqual(grasp[1]["T"][2, 3], .0555)
        self.assertEqual(tried[0]["status"], "chosen")
        self.assertEqual(tried[0]["t_root_m"], [.5, 0, .04])
        self.assertEqual(tried[0]["R_root"], np.eye(3).tolist())
        self.assertEqual(grasp[1]["width"], .04)

    def test_observed_cloud_overlap_cannot_veto_candidate_before_ik(self):
        kin = _Kin()
        grasp, tried = choose_executable(_response([.5, 0, .04]), np.zeros((0, 3)),
                                         -.0155, np.zeros(6), kin=kin,
                                         hand_hits=lambda *_: 4, max_open=.079842)
        self.assertIsNotNone(grasp)
        self.assertEqual(tried[0]["status"], "chosen")
        self.assertEqual(len(kin.path.calls), 1)

    def test_malformed_rpc_is_error_not_empty_candidates(self):
        with self.assertRaises(ValueError):
            choose_executable(dict(ok=False, candidates=[]), np.zeros((0, 3)),
                              -.0155, np.zeros(6), kin=_Kin(),
                              hand_hits=lambda *_: 0, max_open=.079842)

    def test_full_scene_veto_skips_first_candidate_before_any_execution(self):
        checked = []
        def preflight(grasp):
            checked.append(float(grasp[0][0, 3]))
            return dict(allowed=len(checked) == 2, stage="approach")
        grasp, tried = choose_executable(_response([.5, 0, .04], [.6, 0, .04]),
            np.zeros((0, 3)), -.0155, np.zeros(6), kin=_Kin(),
            hand_hits=lambda *_: 0, max_open=.079842, preflight=preflight)
        self.assertEqual(checked, [.5, .6])
        self.assertEqual([x["status"] for x in tried], ["full_scene_path_veto", "chosen"])
        self.assertAlmostEqual(grasp[0][0, 3], .6)

    def test_gate_summary_preserves_width_cloud_ik_path_and_unexamined_budget(self):
        response = _response(*([[.5, 0, .04]] * 5))
        response["candidate_filter_counts"] = dict(input=7, over_max_opening=2, retained=5)
        tried = [dict(status="ik_or_path_veto", reason="ik", ik_s=.2),
                 dict(status="ik_or_path_veto", reason="clearance", ik_s=.3),
                 dict(status="full_scene_path_veto", preflight_s=.4,
                      decision=dict(stage="approach_low", guard=dict(reason="gjk_within_margin")))]
        summary = summarize_candidate_gates(response, tried)
        self.assertEqual([summary[k] for k in
                          ("native_input", "width_over_max_opening", "retained", "examined",
                           "unexamined", "ik_no_solution",
                           "path_kinematic_or_table", "path_full_scene", "chosen")],
                         [7, 2, 5, 3, 2, 1, 1, 1, 0])
        self.assertTrue(summary["cloud_filter_disabled"])
        self.assertEqual(summary["full_scene_reason_counts"], {"gjk_within_margin": 1})
        self.assertAlmostEqual(summary["measured_gate_seconds"]["ik_s"], .5)


if __name__ == "__main__":
    unittest.main()

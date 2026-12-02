"""CPU contract for the pivot LP and its evaluate_tasks wiring; synthetic data, no model/Isaac.

Run: python -s test_pivot_cpu.py
"""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pivot_load  # noqa: E402
import rerank_native as rr  # noqa: E402
from test_rerank_native_cpu import Planner  # noqa: E402

AXIS, ORIGIN, MU = np.array([1., 0., 0.]), np.array([.5, -.065, .0845]), .75


def symmetric(d, half_width=.007):
    points = ORIGIN + np.array([[-half_width, d, 0.], [half_width, d, 0.]])
    normals = np.array([[1., 0., 0.], [-1., 0., 0.]])   # force directions into the object
    return points, normals, np.array([0, 1])


def test_symmetric_analytic():
    for d in (.0, .01, .05, .06, .12):
        out = pivot_load.solve_pivot_capacity(*symmetric(d), ORIGIN, AXIS, 0., 1.5, MU)
        assert out["lp_status"] == "optimal"
        assert abs(out["capacity_Nm"] - MU * 40 * d) < 1e-6, (d, out["capacity_Nm"])
        assert np.allclose(out["jaw_normal_force_N"], [20., 20.], atol=1e-6)


def test_gravity_moment():
    spec = json.loads((HERE.parent / "scene_spec.json").read_text(encoding="utf-8"))
    com_pivot = np.asarray(spec["asset"]["com_in_base_frame_m"])
    mass = spec["asset"]["mass_kg"]
    g = pivot_load.gravity_moment(ORIGIN + com_pivot, mass, ORIGIN, AXIS)
    assert np.isclose(g, -mass * 9.81 * com_pivot[1], atol=1e-12) and g < 0   # weight lowers the tip (-x)
    assert np.isclose(g, -.18 * 9.81 * .075, atol=1e-9)   # V3: about -0.132 N*m
    assert np.isclose(pivot_load.gravity_moment(ORIGIN + [0., 0., .05], mass, ORIGIN, AXIS), 0.)
    # External torque (+x) raises the tip, gravity opposes it: capacity = mu*40*d - g.
    d = .08
    out = pivot_load.solve_pivot_capacity(*symmetric(d), ORIGIN, AXIS, g, 1.5, MU)
    assert abs(out["capacity_Nm"] - (MU * 40 * d - g)) < 1e-6
    # Frictionless grip at d = 0: the external torque only cancels gravity (tau = -g).
    zero = pivot_load.solve_pivot_capacity(*symmetric(0.), ORIGIN, AXIS, g, 1.5, 0.)
    assert zero["lp_status"] == "optimal" and abs(zero["capacity_Nm"] + g) < 1e-9
    # A moment the hand cannot resist at rho = 0 is infeasible.
    assert pivot_load.solve_pivot_capacity(*symmetric(0.), ORIGIN, AXIS, .05, 1.5, 0.)["lp_status"] == "infeasible"


def test_per_jaw_normal_and_other_components_ignored():
    # Closing along z on the bar at y = d: normal moments cancel; only friction about x counts.
    d = .1
    points = ORIGIN + np.array([[0., d, -.01], [0., d, .01]])
    normals = np.array([[0., 0., 1.], [0., 0., -1.]])
    out = pivot_load.solve_pivot_capacity(points, normals, [0, 1], ORIGIN, AXIS, 0., 1.5, MU)
    assert np.allclose(out["jaw_normal_force_N"], [20., 20.], atol=1e-6)
    # friction along y at |z| = .01 is the only moment about x: 40 * mu * .01 (cone edge along y exists)
    assert abs(out["capacity_Nm"] - MU * 40 * .01) < 1e-6
    # One jaw missing -> no LP.
    one = pivot_load.solve_pivot_capacity(points[:1], normals[:1], [0], ORIGIN, AXIS, 0., 1.5, MU)
    assert one["lp_status"] == "missing_bilateral_patch" and one["capacity_Nm"] is None


def test_evaluate_tasks_pivot_branch():
    T_native = np.eye(4); T_native[:3, 3] = [.15, .15, .05]
    Rz = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    T_contact = np.eye(4); T_contact[:3, :3] = Rz
    raw = [{"model_rank": 1, "proposal_id": 7, "score": 2.5, "width_m": .044,
            "native_vgn_pose_workspace": T_native.tolist(),
            "native_vgn_pose_frame": "contact-centred C, not legacy nominal N",
            "T_world_grasp": T_contact.tolist()}]
    sim = SimpleNamespace(sim_to_ours=lambda rot, tcp, width: SimpleNamespace(R=Rz, tcp=tcp))
    cpp = SimpleNamespace(generator_frame_sign=lambda cfg: 1., sim_frames=sim)
    d = .1
    pts, nrm, jaws = symmetric(d)
    patch = {"points_world": pts, "normals_world": nrm, "jaw_ids": jaws,
             "diagnostics": {"both_jaws_with_patches": True}}

    @contextmanager
    def origin(_):
        yield

    def forbidden(*a, **k):
        raise AssertionError("6-D general_load must not be used for the pivot task")

    original = rr._locked
    previous = sys.modules.get("panda_contact_origin")
    rr._locked = lambda name: {"compact_patch_planner": cpp,
                               "general_contacts": SimpleNamespace(contact_patch=lambda *a: patch),
                               "general_load": SimpleNamespace(solve_capacity=forbidden)}.get(name)
    sys.modules["panda_contact_origin"] = SimpleNamespace(panda_contact_origin=origin)
    query = {"status": "validated", "normal_budget_query_N": 40.,
             "normal_budget_query_provenance": "frozen_native_query_20N_per_finger_not_measured_actuator_force",
             "friction_source": "composed_physx", "effective_mu": MU}
    com_pivot = np.array([0., .036658767772511855, 0.])
    T_obj = np.eye(4); T_obj[:3, 3] = ORIGIN + com_pivot
    task = dict(id="pivot_turn", pivot_axis_world=[1., 0., 0.], pivot_point_com_frame_m=(-com_pivot).tolist(),
                required_torque_Nm=1.5, safety_factor_B=1.2, per_jaw_normal_N=20., force_world_N=[0, 0, 0],
                mass_kg=.15)
    try:
        sink = {}
        answer = rr.evaluate_tasks(Planner(), raw, [0., 0., 0.], np.eye(4), T_obj, [task], query,
                                   {"rows": [{"rank": 1, "reachable": True}], "A_rank": 1,
                                    "visible_centroid_xy_root": [0, 0], "score_band": .15},
                                   object(), patch_sink=sink)
    finally:
        rr._locked = original
        if previous is None:
            del sys.modules["panda_contact_origin"]
        else:
            sys.modules["panda_contact_origin"] = previous
    row = answer["pivot_turn"]["rows"][0]
    g = -.15 * 9.81 * com_pivot[1]
    assert abs(row["predicted_torque_capacity_Nm"] - (MU * 40 * d - g)) < 1e-6
    assert row["load_feasible"] and np.isclose(row["B_threshold_Nm"], 1.8) and row["pivot_lp"]["lp_status"] == "optimal"
    assert np.allclose(answer["pivot_turn"]["pivot"]["point_world"], ORIGIN)
    assert set(sink) == {("pivot_turn", 7)}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("PIVOT_CPU_CONTRACT_PASS; synthetic only; no model/Isaac")

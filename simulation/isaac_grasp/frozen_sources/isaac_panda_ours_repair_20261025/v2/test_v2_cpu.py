"""CPU unit tests for v2: depth conversion (O2), clutter segmentation + purity (O1),
E1 per-step abort logic, E2 target identification.  Run: python test_v2_cpu.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import install_paths
install_paths()
import numpy as np

H_CAM = 0.60
K = dict(fx=615.0, fy=615.0, cx=320.0, cy=240.0)


def render(boxes, shape=(480, 640)):
    """Straight-down pinhole: camera at height H_CAM looking at -z; boxes = (x0,x1,y0,y1,h,bgr)."""
    v, u = np.indices(shape)
    x = (u - K["cx"]) / K["fx"]; y = (v - K["cy"]) / K["fy"]
    depth = np.full(shape, H_CAM); colour = np.full((*shape, 3), 51, np.uint8)
    for x0, x1, y0, y1, h, bgr in boxes:
        d = H_CAM - h
        hit = (x * d >= x0) & (x * d <= x1) & (y * d >= y0) & (y * d <= y1) & (d < depth)
        depth[hit] = d; colour[hit] = bgr
    return depth, colour


def test_o2_depth_shift(fe):
    assert abs(fe.G_pgi["finger_z"][1] - 0.015) < 1e-12
    assert abs(fe.dz_shift_m - (0.015 - fe.G["finger_z"][1])) < 1e-12
    assert 0.0084 < fe.dz_shift_m < 0.0087, fe.dz_shift_m
    from types import SimpleNamespace
    # box 40 x 60 x 60 mm in the workspace frame, all faces but the bottom, 2 mm grid
    g = np.arange(-0.02, 0.0201, 0.002); h = np.arange(-0.03, 0.0301, 0.002); z = np.arange(0, 0.0601, 0.002)
    pts = [np.c_[a.ravel(), b.ravel(), np.full(a.size, 0.06)] for a, b in [np.meshgrid(g, h)]]
    pts += [np.c_[np.full(a.size, s), a.ravel(), b.ravel()] for s in (-0.02, 0.02) for a, b in [np.meshgrid(h, z)]]
    pts += [np.c_[a.ravel(), np.full(a.size, s), b.ravel()] for s in (-0.03, 0.03) for a, b in [np.meshgrid(g, z)]]
    Pw = np.unique(np.round(np.concatenate(pts), 6), axis=0)
    args = SimpleNamespace(max_seeds=250, tilt_deg=20.0, table_clear=0.002, width_pad=0.001, max_candidates=6000, n_geometric=0)
    cands = fe.real["generate_candidates"](Pw, np.array([0.0, -0.3, 0.5]), np.random.default_rng(1), args)
    assert cands
    z_low = 0.002 + fe.G["finger_z"][1] + 0.0005
    vert = [c for c in cands if abs(c["tilt"]) < 1e-9]
    assert vert
    for c in vert:
        c["engagement_depth_m"] = c["depth_m"]; c["tcp_w"] = c["tcp_w"]
    drops = sorted({round(c["engagement_depth_m"], 4) for c in vert})
    expect = {round(0.006 + fe.dz_shift_m, 4), round(0.014 + fe.dz_shift_m, 4)}
    assert set(drops) <= expect | {round(0.06 - z_low, 4)}, drops
    assert expect <= set(drops), (drops, expect)
    # fingertip depth below the top surface equals the real robot's 21 / 29 mm
    for c in vert:
        tip_below_top = c["engagement_depth_m"] + fe.G["finger_z"][1]
        assert min(abs(tip_below_top - 0.021), abs(tip_below_top - 0.029)) < 6e-4 or c["tcp_w"][2] <= z_low + 1e-4
    print("O2 ok: dz shift %.5f m, TCP drops %s m" % (fe.dz_shift_m, drops))


def test_o1_segmentation_and_purity(fe):
    R = fe.real
    a = (-0.045, -0.005, -0.03, 0.03, 0.05, (165, 165, 165))
    b = (-0.005, 0.035, -0.03, 0.03, 0.03, (60, 120, 200))
    depth, colour = render([a, b])
    scene, plane = R["segment_scene"](colour, depth, K, np.random.default_rng(0))
    assert scene is not None and scene["label"].max() == 2, "depth jump + colour difference must split"
    same = (b[0], b[1], b[2], b[3], b[4], (165, 165, 165))
    depth2, colour2 = render([a, same])
    scene2, _ = R["segment_scene"](colour2, depth2, K, np.random.default_rng(0))
    assert scene2["label"].max() == 1, "real rule: touching blocks of equal colour are merged"
    # purity: a candidate straddling both objects has purity < 0.85; one inside object 1 has 1.0
    n, d = np.asarray(plane["n"]), plane["d"]
    O, Rw = R["workspace_frame"](scene["pts"], n, d)
    Pw = (scene["pts"] - O) @ Rw
    lab = scene["label"]
    c1 = Pw[lab == 1].mean(0); c2 = Pw[lab == 2].mean(0)
    Rg = R["gripper_axes"](0.0, 0.0)
    straddle = dict(tcp_w=np.r_[(c1[:2] + c2[:2]) / 2, 0.04], R_w=Rg, width=0.07)
    o, pur = R["assign_object"](Pw, lab, straddle)
    assert pur < fe.PURITY_MIN, pur
    inside = dict(tcp_w=np.r_[c1[:2], 0.045], R_w=R["gripper_axes"](np.pi / 2, 0.0), width=0.03)
    o, pur = R["assign_object"](Pw, lab, inside)
    assert pur >= fe.PURITY_MIN, pur
    print("O1 ok: split=2 objects, equal-colour merge=1, straddle purity %.2f" % R["assign_object"](Pw, lab, straddle)[1])


def test_e1_step_verdict():
    from executor_v2 import step_verdict
    f = lambda body, obj, F: dict(body=body, object=obj, force_world_N=list(F))
    # squeeze: opposite 30 N finger forces cancel -> no abort in close or lift
    sq = [f("left", "A", (30, 0, 0)), f("right", "A", (-30, 0, 0))]
    assert step_verdict("close", sq, 0.01, "A") is None
    assert step_verdict("lift", sq, 0.01, "A") is None
    assert step_verdict("pre_to_contact", [f("left", "A", (0, 0, 25))], 0.01, "A")[0] == "force_limit"
    assert step_verdict("hover_to_pre", [f("hand", "A", (0, 0, 21))], 0.05, "A")[0] == "force_limit"
    # v2.1: close/lift/carry judged by outcome only (wedge reactions are not aborts)
    assert step_verdict("close", [f("left", "A", (0, 0, 35))], 0.01, "A") is None
    assert step_verdict("lift", [f("left", "A", (0, 0, 26))], 0.01, "A") is None
    assert step_verdict("carry", [f("hand", "B", (0, 0, 21))], 0.5, "A") is None
    assert step_verdict("pre_to_contact", [f("left", "A", (0, 0, 15))], 0.01, "A") is None   # target touch allowed
    assert step_verdict("hover_to_pre", [f("hand", "A", (0, 0, 5))], 0.01, "A") is None  # palm on target
    assert step_verdict("hover_to_pre", [f("right", "B", (0, 0, 1))], 0.01, "A")[0] == "nontarget_contact"
    assert step_verdict("close", [f("left", "B", (0, 0, 1))], 0.01, "A")[0] == "nontarget_contact"
    assert step_verdict("lift", [f("left", "B", (0, 0, 1))], 0.01, "A") is None
    assert step_verdict("close", [], 0.0015, "A")[0] == "table_clearance"
    assert step_verdict("lift", [], 0.0015, "A")[0] == "table_clearance"   # v2.1: every phase
    assert step_verdict("lift", [], 0.0025, "A") is None
    assert step_verdict("pre_to_contact", [f("left", "A", (0, 0, 1))], 0.01, None)[0] == "nontarget_contact"
    print("E1 ok")


def test_e2_target():
    import target_v2
    from ours_scorer_v2 import panda_geometry
    g = panda_geometry()
    region = target_v2.pad_region_contact_frame(g)
    assert region[0] < 0 < region[1] and region[2] < 0 < region[3]
    assert abs((region[1] - region[0]) - 0.0174) < 0.001 and abs((region[3] - region[2]) - 0.0175) < 0.001, region
    T = np.eye(4); T[:3, :3] = np.diag([1., -1., -1.]); T[:3, 3] = (0.5, 0., 0.05)   # approach -z
    rng = np.random.default_rng(0)
    box = lambda c, s, n: c + (rng.random((n, 3)) - .5) * s
    samples = {"A": box(np.array([0.5, 0, 0.05]), np.array([0.03, 0.03, 0.03]), 4000),
               "B": box(np.array([0.56, 0, 0.05]), np.array([0.03, 0.03, 0.03]), 4000)}
    counts = target_v2.pad_counts(T, 0.05, samples, region)
    assert counts["A"] > 0 and counts["B"] == 0 and target_v2.pick_target(counts) == "A"
    counts = target_v2.pad_counts(T, 0.05, {"B": samples["B"]}, region)
    assert target_v2.pick_target(counts) is None
    # wider opening reaching into B: A still dominates
    counts = target_v2.pad_counts(T, 0.079, samples, region)
    assert target_v2.pick_target(counts) == "A", counts
    print("E2 ok: region", [round(x, 4) for x in region])


if __name__ == "__main__":
    from ours_clutter_v2 import ClutterFrontend
    fe = ClutterFrontend()
    test_o2_depth_shift(fe)
    test_o1_segmentation_and_purity(fe)
    test_e1_step_verdict()
    test_e2_target()
    print("ALL CPU TESTS PASSED")

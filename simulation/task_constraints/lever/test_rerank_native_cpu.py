"""CPU contract: same-call rich extraction and fail-closed missing material.

Synthetic frame data only; this is not a native model or Isaac validation.
"""

from types import SimpleNamespace
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

import rerank_native as rr
from selection import select_public


class Planner:
    def __init__(self):
        pred = {"observed_points": np.array([[.01, 0., 0.], [.02, 0., 0.]]),
                "keep_prob": np.array([.8, .6]),
                "normal": np.array([[1., 0., 0.], [1., 0., 0.]]),
                "contact_weight": np.ones((2, 2))}
        self.analysis_grasps = [object()]
        self.last_rows = [{"raw": pred["observed_points"].copy(),
                           "corrected": pred["observed_points"][:1].copy(),
                           "pred": pred, "res": {"panda_capture_radius": .002}}]
        self.primary_scores = [SimpleNamespace(valid=True, score=2.5)]
        self.scorer = SimpleNamespace(cfg={}, keep_thresh=.7)

    def _order(self, scores):
        return [0]


def main():
    root = Path(__file__).resolve().parents[1].parent
    native = root / "taskgeo_task_rerank_20261009/reference/taskgeo_rich_contact_full_20261004_01a101bd"
    sources = {
        "compact_patch_planner": native / "backend/compact_patch_planner.py",
        "panda_contact": native / "backend/panda_contact.py",
        "prob_patch": native / "backend/prob_patch.py",
        "rich_contact": native / "rich_contact.py",
        "candidate_geometry": rr.SNAPSHOT / "candidate_geometry.py",
        "general_contacts": rr.SNAPSHOT / "general_contacts.py",
        "general_load": rr.SNAPSHOT / "general_load.py",
    }
    for name, path in sources.items():
        assert len(rr.LOCKS[name]) == 64
        assert sha256(path.read_bytes()).hexdigest() == rr.LOCKS[name], name
    finger = root / "legacy_isaac_reproduction_20261023/compat/assets/panda_urdf/meshes/collision/finger.obj"
    assert len(rr.PANDA_FINGER_COLLISION_SHA256) == 64
    assert sha256(finger.read_bytes()).hexdigest() == rr.PANDA_FINGER_COLLISION_SHA256
    manifest = json.loads((rr.SNAPSHOT / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files_sha256"].items():
        assert sha256((rr.SNAPSHOT / name).read_bytes()).hexdigest() == expected
    query = {"status": "validated", "normal_budget_query_N": 40.,
             "normal_budget_query_provenance": "frozen_native_query_20N_per_finger_not_measured_actuator_force",
             "friction_source": "composed_physx", "effective_mu": .7}
    assert rr._material_parameters(query) == (40., .7)
    assert rr._material_parameters({**query, "normal_budget_query_provenance": "measured_contact"}) is None
    assert rr._material_parameters({k: v for k, v in query.items() if k != "normal_budget_query_provenance"}) is None
    assert rr._material_parameters({**query, "measured_normal_budget_N": 5.}) == (40., .7)
    tie = select_public([
        {"proposal_id": 1, "score": 3., "reachable": True, "com_offset_m": .10},
        {"proposal_id": 2, "score": 2., "reachable": True, "com_offset_m": .01},
    ], 3., score_band=.15, feasible_proposals={2})
    assert tie["selected_proposal_id"] == 2  # public first reachable below band
    original = rr._locked
    R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    sim = SimpleNamespace(sim_to_ours=lambda rot, tcp, width: SimpleNamespace(R=R, tcp=tcp))
    cpp = SimpleNamespace(generator_frame_sign=lambda cfg: 1., sim_frames=sim)
    rr._locked = lambda name: cpp if name == "compact_patch_planner" else None
    try:
        T_native = np.eye(4)
        T_native[:3, 3] = [.15, .15, .05]
        T_contact = np.eye(4)
        T_contact[:3, :3] = R
        raw = [{"model_rank": 1, "proposal_id": 42, "score": 2.5,
                "width_m": .04, "native_vgn_pose_workspace": T_native.tolist(),
                 "native_vgn_pose_frame": "contact-centred C, not legacy nominal N",
                "T_world_grasp": T_contact.tolist()}]
        planner = Planner()
        items = rr.extract_full_predictions(planner, raw, [0., 0., 0.])
        assert len(items) == 1 and items[0]["proposal_id"] == 42
        np.testing.assert_allclose(items[0]["T_root_canonical"], items[0]["T_root_contact"])
        np.testing.assert_allclose(items[0]["T_root_canonical"], np.eye(4) @
                                   np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
        assert items[0]["full"]["full_normals_local"].shape == (2, 3)
        answer = rr.evaluate_tasks(planner, raw, [0., 0., 0.], np.eye(4), np.eye(4),
                                   [{"id": "L", "load_point_com_frame_m": [0, -.09, 0],
                                     "force_world_N": [0, 0, -10], "mass_kg": .18}],
                                   {}, {"rows": [{"rank": 1, "reachable": True}],
                                        "A_rank": 1, "visible_centroid_xy_root": [0, 0],
                                         "score_band": .15}, object())
        assert answer["L"]["status"] == "not_evaluated"
        assert answer["L"]["reason"] == "physx_material_or_frozen_query_budget_missing"
        wrong_A = rr.evaluate_tasks(planner, raw, [0., 0., 0.], np.eye(4), np.eye(4),
                                    [{"id": "L", "load_point_com_frame_m": [0, -.09, 0],
                                      "force_world_N": [0, 0, -10], "mass_kg": .18}],
                                    query, {"rows": [{"rank": 1, "reachable": True}],
                                            "A_rank": None, "visible_centroid_xy_root": [0, 0],
                                             "score_band": .15}, object())
        assert wrong_A["L"]["reason"] == "public_gate_incomplete"
        old_frame = raw[0]["native_vgn_pose_frame"]
        raw[0]["native_vgn_pose_frame"] = "legacy nominal N"
        try:
            rr.extract_full_predictions(planner, raw, [0., 0., 0.])
        except RuntimeError as exc:
            assert "contact-centre frame C" in str(exc)
        else:
            raise AssertionError("Legacy nominal pose must be rejected")
        raw[0]["native_vgn_pose_frame"] = old_frame
        active = []
        geometry = object()
        @contextmanager
        def contact_origin(received):
            assert received is geometry
            active.append(True)
            try:
                yield
            finally:
                active.pop()
        def contact_patch(*args):
            assert active, "pad masks must run inside Panda contact-origin scope"
            return {"points_world": np.array([[0., -.01, 0.], [0., .01, 0.]]),
                    "normals_world": np.array([[0., 1., 0.], [0., -1., 0.]]),
                    "jaw_ids": np.array([0, 1]),
                    "diagnostics": {"both_jaws_with_patches": True}}
        contacts = SimpleNamespace(contact_patch=contact_patch)
        load = SimpleNamespace(solve_capacity=lambda *a, **kw:
                               {"rho": 2., "gravity_feasible": True, "lp_status": "optimal"})
        rr._locked = lambda name: {"compact_patch_planner": cpp,
                                   "general_contacts": contacts, "general_load": load}.get(name)
        previous = sys.modules.get("panda_contact_origin")
        sys.modules["panda_contact_origin"] = SimpleNamespace(panda_contact_origin=contact_origin)
        try:
            evaluated = rr.evaluate_tasks(planner, raw, [0., 0., 0.], np.eye(4), np.eye(4),
                                          [{"id": "L", "load_point_com_frame_m": [0, -.09, 0],
                                            "force_world_N": [0, 0, -10], "mass_kg": .18}],
                                          query, {"rows": [{"rank": 1, "reachable": True}],
                                                  "A_rank": 1, "visible_centroid_xy_root": [0, 0],
                                                  "score_band": .15}, geometry)
            assert evaluated["L"]["status"] == "evaluated"
            assert evaluated["L"]["B_proposal_id"] == 42
            assert not active, "contact-origin context must restore after patch extraction"
        finally:
            if previous is None:
                del sys.modules["panda_contact_origin"]
            else:
                sys.modules["panda_contact_origin"] = previous
        planner.last_rows[0]["pred"].pop("normal")
        try:
            rr.extract_full_predictions(planner, raw, [0., 0., 0.])
        except KeyError:
            pass
        else:
            raise AssertionError("Missing native normal must fail closed")
    finally:
        rr._locked = original
    print("CPU_CONTRACT_PASS; source hashes checked; no model/Isaac")


if __name__ == "__main__":
    main()

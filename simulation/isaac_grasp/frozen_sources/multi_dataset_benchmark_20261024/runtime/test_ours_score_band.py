"""Native Ours selection must stop at its score band and first usable cluster."""

import ast
import json
from pathlib import Path
import tempfile
import time
import types
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "legacy_isaac_reproduction_20261023"
SOURCE = next(p for p in (
    DEMO / "runtime/RobotManipulationSuite-main/scripts/taskgeo_grasp_demo.py",
    DEMO / "reference/RobotManipulationSuite-main/scripts/taskgeo_grasp_demo.py") if p.exists())
WORKER = Path(__file__).with_name("shard_worker.py")


def patched_observe_and_plan():
    worker = ast.parse(WORKER.read_text(encoding="utf-8"))
    native = next(n for n in worker.body if isinstance(n, ast.FunctionDef)
                  and n.name == "native_namespace")
    pairs = next(ast.literal_eval(n.value) for n in native.body
                 if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                 and t.id == "replacements" for t in n.targets))
    before, after = next((a, b) for a, b in pairs
                         if a.startswith("gp = path_planner.plan("))
    source = SOURCE.read_text(encoding="utf-8")
    assert source.count(before) == 1
    source = source.replace(before, after)
    parsed = ast.parse(source)
    demo = next(n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == "Demo")
    method = next(n for n in demo.body if isinstance(n, ast.FunctionDef)
                  and n.name == "observe_and_plan")
    harness = ast.ClassDef(name="Harness", bases=[], keywords=[], body=[method],
                           decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[harness], type_ignores=[]))
    return compile(module, str(SOURCE), "exec")


class NativeSelectionTests(unittest.TestCase):
    def test_preflight_veto_preserves_native_score_band_and_cluster_exit(self):
        adapter = ast.parse(Path(__file__).with_name("demo_adapter.py").read_text(encoding="utf-8"))
        native_calls = [node for node in ast.walk(adapter) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "old_observe_and_plan"]
        self.assertEqual(len(native_calls), 1)
        self.assertEqual(len(native_calls[0].args), 3)  # collect defaults to zero
        self.assertFalse(native_calls[0].keywords)
        planned = []
        model_calls = []
        preflight = []
        rows = [dict(rank=i, score=s, width=.04, T=np.eye(4))
                for i, s in ((1, 1.0), (2, .9), (3, .1))]

        class Planner:
            fail = "ik"
            def __init__(self, _table):
                pass
            def plan(self, *_args, **_kwargs):
                planned.append(len(planned) + 1)
                return types.SimpleNamespace(flipped=False)

        class Image:
            @staticmethod
            def fromarray(_value):
                return types.SimpleNamespace(save=lambda _path: None)

        def model_plan(*_args):
            model_calls.append(1)
            return ({"no_grasp": False, "diagnostics": {}}, rows,
                    np.zeros(3), np.zeros((1, 3)), np.eye(4))

        scope = dict(np=np, json=json, time=time, Image=Image,
                     capture=lambda *_args: (np.zeros((1, 3)), np.zeros((1, 1, 3),
                         dtype=np.uint8), np.ones((1, 1)), np.eye(3),
                         (np.eye(3), np.zeros(3))),
                     estimate_table_z=lambda _pts: 0.,
                     find_clusters=lambda _pts, _z: [dict(centroid=np.zeros(2),
                         points=np.zeros((1, 3)), top=.1, n=1)] * 2,
                     kin=types.SimpleNamespace(GraspPathPlanner=Planner),
                     args=types.SimpleNamespace(clutter=False, score_band=.2,
                                                depth_noise_mm=0.),
                     hand_hits=lambda *_args: 0,
                     MAX_OPEN=.079, draw_grasp=lambda *_args: None)
        exec(patched_observe_and_plan(), scope)
        with tempfile.TemporaryDirectory() as temporary:
            obj = scope["Harness"]()
            obj.out = Path(temporary)
            obj.env = obj.camera = obj.rng = None
            obj.ctl = types.SimpleNamespace(step=lambda _n: None,
                                            q_now=lambda: np.zeros(6))
            obj.model = types.SimpleNamespace(plan=model_plan)
            obj._paired_preflight_log = preflight
            def check(_names, candidate):
                rank = candidate[1]["rank"]
                return dict(allowed=rank != 1, stage="carry")
            obj._paired_preflight_candidate = check
            result = obj.observe_and_plan(["a", "b"], "fixture")
        self.assertEqual(result["grasp"][1]["rank"], 2)
        self.assertEqual(len(planned), 2)  # rank 3 is below the original score band
        self.assertEqual(len(model_calls), 1)  # second cluster is never evaluated
        self.assertEqual([x["rank"] for x in preflight], [1, 2])


if __name__ == "__main__":
    unittest.main()

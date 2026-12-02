"""CPU-only provenance, input-contract, and one-candidate frame checks."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gripper_convention import graspgen_pose_to_vgn_tcp
from legacy_graspnet import graspnet_to_sim
from server import HERE, request_data, SingleViewGeometrySim, SOURCE_FILE_SHA256


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_extraction():
    receipt = json.loads((HERE / "extraction_receipt.json").read_text(encoding="utf-8"))
    workspace = HERE.parents[1]
    for item in receipt.values():
        source = workspace / item["source"]
        if not source.is_file():
            source = HERE / "provenance_source" / Path(item["source"]).name
        if sha(source.read_bytes()) != item["source_sha256"]:
            raise AssertionError(f"source changed: {source}")
        if "extracted" not in item:
            if sha((workspace / item["copied"]).read_bytes()) != item["copied_sha256"]:
                raise AssertionError("verbatim copy changed")
            continue
        extracted = workspace / item["extracted"]
        if sha(extracted.read_bytes()) != item["extracted_sha256"]:
            raise AssertionError(f"extracted bytes changed: {extracted}")
        source_nodes = ast.parse(source.read_bytes()).body
        extracted_nodes = ast.parse(extracted.read_bytes()).body
        if len(extracted_nodes) != len(item["nodes"]):
            raise AssertionError("extracted node count changed")
        for record, node in zip(item["nodes"], extracted_nodes):
            reference = next(n for n in source_nodes if n.lineno == record["lines"][0]
                             and n.end_lineno == record["lines"][1])
            if ast.dump(reference, include_attributes=False) != ast.dump(node, include_attributes=False):
                raise AssertionError(f"AST changed: {record['name']}")
            if sha(ast.dump(node, include_attributes=False).encode()) != record["ast_sha256"]:
                raise AssertionError(f"AST receipt changed: {record['name']}")


def verify_contract():
    depth = np.zeros((480, 640), dtype=np.float32)
    request = {"cmd": "plan", "depth": depth, "points": np.empty((0, 3), dtype=np.float64),
               "K": np.array([[540., 0, 320.], [0, 540., 240.], [0, 0, 1.]]),
               "camera_extrinsic": np.eye(4), "size": 6 * 0.05, "seed": 17,
               "request_id": "cpu-frame-fixture"}
    data = request_data(request)
    assert data.raw_hashes["depth"]["sha256"] == sha(depth.tobytes())
    try:
        request_data({**request, "size": 0.3})
    except ValueError:
        pass
    else:
        raise AssertionError("literal 0.3 silently replaced historical 6 * 0.05")
    try:
        request_data({**request, "object_pose": np.eye(4)})
    except ValueError:
        pass
    else:
        raise AssertionError("GT object pose was accepted")
    sim = SingleViewGeometrySim(depth)
    assert sim.camera.render(SimpleNamespace(as_matrix=lambda: np.eye(4)))[1] is depth
    assert sim.camera.render_calls == 1
    try:
        sim.world
    except RuntimeError:
        pass
    else:
        raise AssertionError("GT/physics world became available")


def verify_native_source_locks():
    runtime = HERE.parent / "baseline_sources/runtime"
    roots = {
        "vgn": runtime / "giga/GIGA/src",
        "neugraspnet": runtime / "neugraspnet_protocol_20260930",
        "graspnet": runtime / "baselines/graspnet-baseline",
        "graspgen": runtime / "baselines/GraspGen",
    }
    for method, files in SOURCE_FILE_SHA256.items():
        for name, expected in files.items():
            path = (runtime / "graspnetAPI/graspnetAPI/grasp.py") if method == "graspnet" and name.startswith("api_source/") else roots[method] / name
            if sha(path.read_bytes()) != expected:
                raise AssertionError(f"source lock changed: {method}/{name}")
    scene = ast.parse((roots["neugraspnet"] / "neugraspnet/src/experiments/scene_renderer.py").read_bytes())
    surface = next(n for n in scene.body if isinstance(n, ast.FunctionDef) and n.name == "get_scene_surf_render")
    loads = [n for n in ast.walk(surface) if isinstance(n, ast.Name) and n.id == "depth_imgs_full" and isinstance(n.ctx, ast.Load)]
    if loads:
        raise AssertionError("NeuGraspNet unexpectedly reads additional rendered depths")
    detection = ast.parse((roots["neugraspnet"] / "neugraspnet/src/experiments/detection_implicit.py").read_bytes())
    infer = next(n for n in ast.walk(detection) if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    gt_values = [n.value.value for n in ast.walk(infer) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "gt_render" for t in n.targets)
                 and isinstance(n.value, ast.Constant)]
    if gt_values != [False]:
        raise AssertionError("NeuGraspNet GT rendering branch is not statically disabled")


def verify_frame_fixture():
    # One tilted world grasp, viewed through a rotated and translated camera.
    a, b = np.deg2rad(30.), np.deg2rad(35.)
    c, s = np.cos(a), np.sin(a)
    world_to_camera_R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    c, s = np.cos(b), np.sin(b)
    grasp_world_R = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    origin_world = np.array([0.14, 0.16, 0.14])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = world_to_camera_R
    extrinsic[:3, 3] = [0.02, -0.03, 0.01]
    grasp_camera_R = world_to_camera_R @ grasp_world_R
    grasp_camera_t = world_to_camera_R @ origin_world + extrinsic[:3, 3]
    depth = 0.04
    sim_R, sim_tcp = graspnet_to_sim(grasp_camera_R, grasp_camera_t, depth, extrinsic)
    gn_tip_world = origin_world + depth * grasp_world_R[:, 0]
    panda_tip_world = sim_tcp + 0.050249 * sim_R[:, 2]
    error = float(np.linalg.norm(gn_tip_world - panda_tip_world))
    if error > 1e-12 or not np.allclose(sim_R.T @ sim_R, np.eye(3), atol=1e-12):
        raise AssertionError("tilted GN/Panda tip planes are misaligned")
    gg = np.eye(4)
    gg[:3, :3] = grasp_world_R
    gg[:3, 3] = origin_world
    vgn = graspgen_pose_to_vgn_tcp(gg)
    gg_expected_tcp = origin_world + 0.10527314 * grasp_world_R[:, 2]
    gg_error = float(np.linalg.norm(vgn[:3, 3] - gg_expected_tcp))
    if gg_error > 1e-12 or not np.allclose(vgn[:3, 2], grasp_world_R[:, 2], atol=1e-12):
        raise AssertionError("old GraspGen wrapper formula changed")
    mesh_path = HERE / "full_mesh_alignment.json"
    mesh = json.loads(mesh_path.read_text(encoding="utf-8"))
    calibrated_mesh_error = mesh["tilted_world_candidate"]["calibrated_full_mesh"]["bidirectional_max_m"]
    legacy_mesh_error = mesh["tilted_world_candidate"]["legacy_full_mesh"]["bidirectional_max_m"]
    for name, expected_sha in mesh["asset_sha256"].items():
        if sha((HERE / "assets_for_audit" / name).read_bytes()) != expected_sha:
            raise AssertionError(f"GG/Panda mesh fixture asset changed: {name}")
    calibrated_helper_sha = sha((HERE / "calibrated_isaac_mapping.py").read_bytes())
    if calibrated_helper_sha != "c4d7a74a3efbf3ab20870a1c93261a0fb9666cc4dbdf6bf79de4236d9da09ab8" \
            or calibrated_mesh_error > 1e-6 or legacy_mesh_error < 0.05:
        raise AssertionError("GG calibrated/legacy full-mesh evidence changed")
    result = {"fixture": "single tilted candidate; no detector inference",
              "GN_tip_plane_alignment_error_m": error,
              "GG_legacy_formula_self_consistency_error_m": gg_error,
              "GG_legacy_mapping_known_physically_misaligned": True,
              "GG_calibrated_full_mesh_bidirectional_max_m": calibrated_mesh_error,
              "GG_legacy_full_mesh_bidirectional_max_m": legacy_mesh_error,
              "GG_calibration_helper_sha256": calibrated_helper_sha,
              "GG_full_mesh_fixture_sha256": sha(mesh_path.read_bytes()),
              "world_to_camera": extrinsic.tolist(), "GN_camera_rotation": grasp_camera_R.tolist(),
              "GN_camera_origin_m": grasp_camera_t.tolist(), "GN_depth_m": depth,
              "GN_sim_TCP_m": sim_tcp.tolist(), "GN_sim_rotation": sim_R.tolist(),
              "GG_VGN_TCP_m": vgn[:3, 3].tolist(), "GG_VGN_rotation": vgn[:3, :3].tolist()}
    (HERE / "geometry_fixture.json").write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    return result


if __name__ == "__main__":
    verify_extraction()
    verify_contract()
    verify_native_source_locks()
    result = verify_frame_fixture()
    print("CPU static checks passed; GN tip-plane %.3g m; GG legacy formula %.3g m (known physically misaligned); calibrated full-mesh %.3g m" %
          (result["GN_tip_plane_alignment_error_m"],
           result["GG_legacy_formula_self_consistency_error_m"],
           result["GG_calibrated_full_mesh_bidirectional_max_m"]))

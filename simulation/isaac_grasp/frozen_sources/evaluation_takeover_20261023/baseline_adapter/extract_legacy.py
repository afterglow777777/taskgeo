"""Extract unchanged native planner nodes from the frozen comparison sources.

Run locally before deploying the adapter. The receipt proves AST identity of
every extracted node; IPC entrypoints and historical embedded keys are omitted.
"""
import ast
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SOURCES = {
    "vgn": WORKSPACE / "frozen_physics_20260930" / "vgn_server.py",
    "graspnet": WORKSPACE / "frozen_physics_20260930" / "graspnet_server.py",
    "graspgen": WORKSPACE / "taskgeo_reproducibility_20261015" / "runtime" / "giga" / "graspgen" / "graspgen_server.py",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def node_name(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign):
        return ",".join(target.id for target in node.targets if isinstance(target, ast.Name))
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return ast.unparse(node)
    return ""


def selected(kind, node):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    name = node_name(node)
    if kind == "vgn":
        return name == "GridVolume"
    if kind == "graspnet":
        return name in {
            "NUM_POINTS", "MAX_PANDA_WIDTH", "PANDA_TIP_FROM_SIM_TCP_M",
            "CONFIG", "check_rotation", "check_extrinsic", "points_to_camera",
            "sample_official", "panda_width_mask", "graspnet_to_sim",
            "sha256_file", "GraspNetPlanner",
        }
    return name in {
        "TABLE_HEIGHT_M", "TABLE_MARGIN_M", "DBSCAN_EPS_M",
        "DBSCAN_MIN_SAMPLES", "MIN_CLUSTER_POINTS", "GRASP_TOPK_PER_CLUSTER",
        "GRASP_MIN_GRASPS", "GRASP_MAX_TRIES", "COLLISION_THRESHOLD_M",
        "NUM_COLLISION_SAMPLES", "MAX_SCENE_POINTS", "RETURN_TOPK",
        "cluster_points", "GraspGenServer", "grasp_to_dict",
    }


def main():
    receipt = {}
    for kind, source in SOURCES.items():
        raw = source.read_bytes()
        lines = raw.decode("utf-8").splitlines(keepends=True)
        tree = ast.parse(raw, filename=str(source))
        nodes = [node for node in tree.body if selected(kind, node)]
        chunks = ["# Extracted without changing native calculation nodes. See extraction_receipt.json.\n"]
        records = []
        for node in nodes:
            chunk = "".join(lines[node.lineno - 1:node.end_lineno])
            chunks.append(chunk.rstrip() + "\n\n")
            records.append({
                "name": node_name(node), "lines": [node.lineno, node.end_lineno],
                "source_slice_sha256": digest(chunk.encode("utf-8")),
                "ast_sha256": digest(ast.dump(node, include_attributes=False).encode("utf-8")),
            })
        target = HERE / f"legacy_{kind}.py"
        target.write_text("".join(chunks), encoding="utf-8")
        new_nodes = ast.parse(target.read_bytes()).body
        if len(new_nodes) != len(nodes):
            raise RuntimeError(f"node count changed: {kind}")
        for before, after in zip(nodes, new_nodes):
            if ast.dump(before, include_attributes=False) != ast.dump(after, include_attributes=False):
                raise RuntimeError(f"AST changed: {kind}: {node_name(before)}")
        receipt[kind] = {
            "source": str(source.relative_to(WORKSPACE)).replace("\\", "/"),
            "source_sha256": digest(raw),
            "extracted": str(target.relative_to(WORKSPACE)).replace("\\", "/"),
            "extracted_sha256": digest(target.read_bytes()),
            "nodes": records,
            "excluded": "historical IPC entrypoint, server main, and embedded AUTHKEY assignment",
        }
    convention = WORKSPACE / "taskgeo_reproducibility_20261015" / "runtime" / "giga" / "graspgen" / "gripper_convention.py"
    raw = convention.read_bytes()
    target = HERE / "gripper_convention.py"
    target.write_bytes(raw)
    receipt["gripper_convention"] = {
        "source": str(convention.relative_to(WORKSPACE)).replace("\\", "/"),
        "source_sha256": digest(raw),
        "copied": str(target.relative_to(WORKSPACE)).replace("\\", "/"),
        "copied_sha256": digest(target.read_bytes()),
    }
    (HERE / "extraction_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

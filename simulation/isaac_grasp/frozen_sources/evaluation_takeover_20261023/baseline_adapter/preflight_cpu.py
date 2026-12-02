"""Read-only CPU preflight for four isolated native source trees."""
import ast
import json
from pathlib import Path

from server import (HERE, IPC_PROTOCOL, IPC_PROTOCOL_SHA256, NEU_DATA_ROOT,
                    NEU_RENDER_CONFIG_SHA256, NG_PERCEPTION_SHA256,
                    SOURCE_FILE_SHA256, SOURCE_ROOTS, TAKEOVER, file_sha256,
                    verify_weights)


BUILD_ROOTS = {
    "vgn": TAKEOVER / "build_sources/vgn/GIGA/src",
    "neugraspnet": TAKEOVER / "build_sources/neu/protocol",
    "graspnet": TAKEOVER / "build_sources/graspnet001",
    "graspgen": TAKEOVER / "build_sources/graspgen001",
}
KNOWN_CHECKPOINTS = {
    "vgn": TAKEOVER / "recovered_vgn_checkpoint001/vgn_conv.pth",
    "neugraspnet": TAKEOVER / "public_weight_neu_checkpoint_003/neugraspnet_pile_efficient.pt",
    "graspnet": TAKEOVER / "graspnet_weight_recovery_hf001/checkpoint-rs.tar",
}


def main():
    result = {"adapter_py_ast": {}, "source_roots": {}, "locked_auxiliary": {},
              "verified_checkpoint": {}, "pending": []}
    for path in sorted(HERE.glob("*.py")):
        ast.parse(path.read_bytes(), filename=str(path))
        result["adapter_py_ast"][path.name] = file_sha256(path)
    for method, root in BUILD_ROOTS.items():
        files = {}
        for name, expected in SOURCE_FILE_SHA256[method].items():
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(f"{method} build source missing: {path}")
            actual = file_sha256(path)
            if actual != expected:
                raise ValueError(f"{method} build source differs from original lock: {name} {actual}")
            files[name] = actual
        result["source_roots"][method] = {"root": str(root), "files": files}
    auxiliary = {
        "ipc_protocol.py": (IPC_PROTOCOL, IPC_PROTOCOL_SHA256),
        "NG canonical perception.py": (SOURCE_ROOTS["neugraspnet"] / "neugraspnet/src/utils/perception.py", NG_PERCEPTION_SHA256),
        "NG neural render JSON": (NEU_DATA_ROOT / "data/grasp_cloud_setup_efficient.json", NEU_RENDER_CONFIG_SHA256),
    }
    for name, (path, expected) in auxiliary.items():
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(f"locked auxiliary differs: {name} {actual}")
        result["locked_auxiliary"][name] = {"path": str(path), "sha256": actual}
    for method, path in KNOWN_CHECKPOINTS.items():
        result["verified_checkpoint"][method] = verify_weights(method, path)
    result["pending"].append("GraspGen generator checkpoint not yet accepted; no model loads or CUDA calls in this preflight")
    (HERE / "cpu_preflight.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("CPU_PREFLIGHT_OK: adapter AST, four source trees, IPC/TSDF/render locks, VGN/NG/GN weight size+SHA")


if __name__ == "__main__":
    main()

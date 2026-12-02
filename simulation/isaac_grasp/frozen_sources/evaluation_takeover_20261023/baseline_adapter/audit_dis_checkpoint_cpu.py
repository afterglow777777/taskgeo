"""CPU-only, weights-only GraspGen discriminator checkpoint coverage audit."""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType


TAKEOVER = Path(__file__).resolve().parent.parent
WEIGHT = TAKEOVER / "graspgen_weight_resume001/graspgen_franka_panda_dis.pth"
CONFIG = TAKEOVER / "graspgen_weight_resume001/graspgen_franka_panda.yml"
SOURCE = TAKEOVER / "build_sources/graspgen001"
OUTPUT = Path(__file__).resolve().parent / "discriminator_cpu_audit.json"
EXPECTED_WEIGHT_BYTES = 165853892
EXPECTED_WEIGHT_SHA256 = "e47d703c63b54c2d11fbc1effd43898f251b4147250888541e3b16e9c0d19e1c"
EXPECTED_CONFIG_BYTES = 4868
EXPECTED_CONFIG_SHA256 = "3b666d28ffb91001ddb6ba24a2e0c11458478a986b808b493cf6fa9a987c2abd"


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(path, nbytes, digest):
    if path.stat().st_size != nbytes or sha_file(path) != digest:
        raise ValueError(f"size/SHA mismatch before CPU load: {path.name}")


def tensor_record(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "numel": int(value.numel())}


def main():
    validate(WEIGHT, EXPECTED_WEIGHT_BYTES, EXPECTED_WEIGHT_SHA256)
    validate(CONFIG, EXPECTED_CONFIG_BYTES, EXPECTED_CONFIG_SHA256)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("this audit requires CUDA_VISIBLE_DEVICES='' before importing torch")
    import torch
    torch.set_num_threads(1)
    checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise TypeError("weights-only checkpoint lacks a model state dictionary")
    state = checkpoint["model"]
    if not all(isinstance(name, str) and isinstance(value, torch.Tensor)
               for name, value in state.items()):
        raise TypeError("model state dictionary contains non-tensor entries")
    keys = sorted(state)
    encoder_keys = sorted(name for name in keys if name.startswith("object_encoder."))
    receipt = {
        "weight": {"path": str(WEIGHT), "bytes": EXPECTED_WEIGHT_BYTES,
                   "sha256": EXPECTED_WEIGHT_SHA256},
        "config": {"path": str(CONFIG), "bytes": EXPECTED_CONFIG_BYTES,
                   "sha256": EXPECTED_CONFIG_SHA256},
        "torch_version": torch.__version__, "weights_only": True,
        "map_location": "cpu", "cuda_visible_devices": "empty",
        "top_level_keys": sorted(checkpoint),
        "model_state": {"key_count": len(keys),
                        "tensor_numel": sum(int(value.numel()) for value in state.values()),
                        "prefix_counts": dict(sorted(Counter(name.split(".", 1)[0] for name in keys).items())),
                        "keys": {name: tensor_record(state[name]) for name in keys}},
        "object_encoder": {"key_count": len(encoder_keys),
                           "tensor_numel": sum(int(state[name].numel()) for name in encoder_keys),
                           "keys": encoder_keys},
        "source_sha256": {name: sha_file(SOURCE / name) for name in
                          ("grasp_gen/models/discriminator.py", "grasp_gen/models/grasp_gen.py",
                           "grasp_gen/grasp_server.py")},
    }
    OUTPUT.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # The source imports the PointNet2 extension even when this configured
    # discriminator uses PTV3. A fail-closed import-only stub prevents its
    # fallback JIT CUDA build. Any attempted kernel call raises immediately.
    fake_package = ModuleType("pointnet2_ops")
    fake_extension = ModuleType("pointnet2_ops._ext")
    def forbidden_kernel(*args, **kwargs):
        raise RuntimeError("pointnet2 CUDA kernel call is forbidden in CPU key audit")
    def extension_attr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return forbidden_kernel
    fake_extension.__getattr__ = extension_attr
    fake_package._ext = fake_extension
    sys.modules["pointnet2_ops"] = fake_package
    sys.modules["pointnet2_ops._ext"] = fake_extension
    receipt["pointnet2_import_only_stub"] = True
    OUTPUT.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Model construction is CPU-only; disable an optional constructor-time
    # pretrained-encoder file for this key-coverage comparison. The full
    # discriminator state is loaded strictly below.
    sys.path.insert(0, str(SOURCE))
    from omegaconf import OmegaConf
    from grasp_gen.models.discriminator import GraspGenDiscriminator
    cfg = OmegaConf.load(CONFIG)
    original_pretrained = cfg.discriminator.checkpoint_object_encoder_pretrained
    pretrained_relative = Path(str(original_pretrained))
    if pretrained_relative.is_absolute():
        raise ValueError("configured pretrained encoder path is not relative")
    receipt["constructor_pretrained_encoder"] = {
        "configured_path": str(original_pretrained),
        "exists_from_adapter_cwd": (Path(__file__).resolve().parent / pretrained_relative).exists(),
        "audit_override": "None; architecture-only CPU comparison",
    }
    cfg.discriminator.checkpoint_object_encoder_pretrained = None
    model = GraspGenDiscriminator.from_config(cfg.discriminator)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatch = {name: {"expected": list(expected[name].shape), "checkpoint": list(state[name].shape)}
                for name in sorted(set(expected) & set(state))
                if tuple(expected[name].shape) != tuple(state[name].shape)}
    receipt["strict_coverage"] = {
        "expected_key_count": len(expected), "missing_keys": missing,
        "unexpected_keys": unexpected, "shape_mismatch": mismatch,
        "expected_object_encoder_key_count": sum(name.startswith("object_encoder.") for name in expected),
        "missing_object_encoder_keys": sorted(name for name in missing if name.startswith("object_encoder.")),
    }
    if missing or unexpected or mismatch:
        raise AssertionError("discriminator checkpoint does not cover CPU model state strictly")
    model.load_state_dict(state, strict=True)
    receipt["strict_coverage"]["cpu_load_state_dict_strict_pass"] = True
    OUTPUT.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"weight_sha256": EXPECTED_WEIGHT_SHA256,
                      "state_keys": len(keys), "object_encoder_keys": len(encoder_keys),
                      "object_encoder_numel": receipt["object_encoder"]["tensor_numel"],
                      "missing": len(missing), "unexpected": len(unexpected),
                      "shape_mismatch": len(mismatch), "strict_cpu_load": True}, sort_keys=True))


if __name__ == "__main__":
    main()

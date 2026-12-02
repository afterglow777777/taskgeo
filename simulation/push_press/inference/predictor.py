"""Load an approved Panda weights file and dispatch the archived fingertip batch."""
from pathlib import Path
import argparse
import hashlib
import sys

from .batch import dispatch

REPOSITORY = Path(__file__).resolve().parents[3]
APPROVED_SHA = {
    "bf32e48eb5de06c3ce663f44b6007e31ec841bf27e7366d318d0e98114ee690c",
    "bfcbc425835080081db327a067a41f9326a2347100e719ecf966364fad83089e",
}
# Execution-locked file hashes and their English release revisions.
FROZEN_SOURCES = {
    'rich_model.py': ('00927ed847200cc8eaa1e33934fc339a68c6b1c4e64c26950b25a8632e610040',),
    'rich_inference.py': ('cc606f23a25392dce28f9c542050172203a1fa5e503a85a2e6ef69aceb400803', 'e59a8f6c98db0cc8c18b7612ae2e16be4fac26f10df3c64121a99b0f5a9cc6a4'),
    'backend/repo/models/taskgeo.py': ('96b64a52924304bb82917f9e087ece20cf665f641ccd5f827d7b683b8e5867b5', '377caeaab36cb354befc0a6597ab3264278c7e398c04319e5c3456c8eb2676aa'),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TipPredictor:
    def __init__(self, model, config, device, api, checkpoint_sha256):
        self.model = model
        self.config = config
        self.device = device
        self.api = api
        self.checkpoint_sha256 = checkpoint_sha256

    @classmethod
    def load(cls, checkpoint, device="cuda"):
        identity = sha256(checkpoint)
        if identity not in APPROVED_SHA:
            raise ValueError("Expected the archived Panda checkpoint or its approved inference copy")

        deployment = REPOSITORY / "deploy_inference"
        sys.path.insert(0, str(deployment))
        from taskgeo_backend._frozen import frozen_root, setup
        from taskgeo_backend.backend import _load_rich_model

        source = frozen_root()
        for relative, expected in FROZEN_SOURCES.items():
            if sha256(source / relative) not in expected:
                raise RuntimeError(f"Archived push/press inference source mismatch: {relative}")
        setup()
        import rich_inference
        import rich_model
        import taskgeo

        for module, relative in (
            (rich_inference, "rich_inference.py"),
            (rich_model, "rich_model.py"),
            (taskgeo, "backend/repo/models/taskgeo.py"),
        ):
            if Path(module.__file__).resolve() != (source / relative).resolve():
                raise RuntimeError(f"Conflicting import of {module.__name__}")
        model, config, kind, metadata = _load_rich_model(checkpoint, device)
        if kind != "unified" or metadata["epoch"] != 60:
            raise RuntimeError("Expected the unified fixed-final Panda checkpoint at epoch 60")
        api = {"rich_inference": rich_inference, "taskgeo": taskgeo}
        return cls(model, config, device, api, identity)

    def predict_batch(self, items):
        return dispatch(self.model, self.config, items, self.device, self.api)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    predictor = TipPredictor.load(args.checkpoint, args.device)
    print(f"{predictor.checkpoint_sha256} ({len(predictor.model.state_dict())} tensors; {predictor.device})")


if __name__ == "__main__":
    main()

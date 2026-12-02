"""Precompute E2 collision-surface samples for every object used by the scene bank (CPU)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import B
import target_v2

dirs = set()
for snap in sorted((B / "scene_bank/snapshots").glob("*/*/scene_*.json")):
    for o in json.loads(snap.read_text())["objects"]:
        dirs.add(str(Path(o["usd_path"]).parent))
for i, d in enumerate(sorted(dirs)):
    s = target_v2.object_samples(d)
    print(i, len(dirs), d, len(s["points"]), round(s["area_m2"], 5), flush=True)

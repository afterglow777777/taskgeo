
import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import json
import numpy as np
from plane_input import preprocess

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
entries=json.loads((ROOT/'evidence/scene_manifest.json').read_text())
inventory=[]
for e in entries:
    scene=e['scene'];out=ROOT/'inputs'/scene
    out.mkdir(parents=True,exist_ok=False)
    with np.load(ROOT/'shared'/scene/'observation.npz') as z:points=z['points_world_m']
    filtered,receipt=preprocess(points)
    receipt.update(scene=scene,observation_sha256=e['observation_sha256'])
    np.savez_compressed(out/'points.npz',points_model=filtered)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    inventory.append(receipt)
    print(scene,receipt['raw_count'],receipt['filtered_count'],receipt['plane']['fit'],flush=True)
(ROOT/'evidence/plane_input_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')

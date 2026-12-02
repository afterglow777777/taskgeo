"""Run the unchanged SI plane preprocessing in the existing Open3D environment."""
from pathlib import Path
import argparse
import json
import numpy as np
from plane_input import preprocess

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
with np.load(a.input,allow_pickle=False) as z:filtered,receipt=preprocess(z['points_world_m'])
np.savez_compressed(a.output,points_model=filtered)
a.output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')

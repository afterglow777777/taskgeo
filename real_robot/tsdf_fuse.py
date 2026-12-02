# -*- coding: utf-8 -*-
"""One-shot TSDF subprocess. Invoke with IN.npz, OUT.npy and the fusion source directory. The input contains raw depth frames, scale, a table-from-depth transform, intrinsics and fusion parameters."""
import json
import sys

import numpy as np

inp, outp, src = sys.argv[1:4]
sys.path.insert(0, src)
from realgrasp.camera import fuse_depth  # noqa: E402

z = np.load(inp)
pts = fuse_depth(z["depth"], json.loads(str(z["intr"])), float(z["scale"]), z["T"], json.loads(str(z["cfg"])))
np.save(outp, np.asarray(pts, np.float64))

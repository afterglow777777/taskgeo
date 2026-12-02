# -*- coding: utf-8 -*-
"""Persistent TSDF process. Invoke with the fusion source directory. Standard input takes IN.npz OUT.npy pairs; standard output emits ready at startup, then ok with a point count or err."""
import json
import sys
import traceback

import numpy as np

sys.path.insert(0, sys.argv[1])
from realgrasp.camera import fuse_depth  # noqa: E402
import open3d

print("ready", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        inp, outp = line.split()
        z = np.load(inp)
        pts = fuse_depth(z["depth"], json.loads(str(z["intr"])), float(z["scale"]), z["T"], json.loads(str(z["cfg"])))
        np.save(outp, np.asarray(pts, np.float64))
        print("ok %d" % len(pts), flush=True)
    except Exception as exc:  # noqa: BLE001
        print("err %s" % (repr(exc) + " | " + traceback.format_exc().replace("\n", " "))[:1500], flush=True)

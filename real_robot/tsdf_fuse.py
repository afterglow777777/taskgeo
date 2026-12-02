# -*- coding: utf-8 -*-
"""camtest 的 TSDF 融合子进程：原样调用 isaac 真机代码 realgrasp.camera.fuse_depth（open3d 只在 isaac 的环境里）。
用法：<isaac 环境 python> tsdf_fuse.py IN.npz OUT.npy ISAAC_SRC
IN.npz：depth (帧, H, W) uint16、scale、T（桌面<-深度相机 4x4）、intr（json）、cfg（json：voxel_m、sdf_trunc_m、depth_min_m、depth_max_m、
fuse_roi_workspace_m）。OUT.npy：融合后的表面点（桌面系，米）。"""
import json
import sys

import numpy as np

inp, outp, src = sys.argv[1:4]
sys.path.insert(0, src)
from realgrasp.camera import fuse_depth  # noqa: E402

z = np.load(inp)
pts = fuse_depth(z["depth"], json.loads(str(z["intr"])), float(z["scale"]), z["T"], json.loads(str(z["cfg"])))
np.save(outp, np.asarray(pts, np.float64))

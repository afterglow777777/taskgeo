# -*- coding: utf-8 -*-
"""常驻 TSDF 融合进程（isaac 环境：open3d 只装在那里）。与 tsdf_fuse.py 完全相同的调用（realgrasp.camera.fuse_depth），
只是进程和 open3d 常驻：每次融合省掉起进程 + 导入 open3d（实测约 2-3 s，融合本身约 0.8 s）。

用法：<isaac python> tsdf_server.py ISAAC_SRC
协议：每行 "IN.npz OUT.npy"（同 tsdf_fuse.py 的输入输出文件）-> 回一行 "ok <点数>" 或 "err <原因>"。启动完成先回 "ready"。
"""
import json
import sys
import traceback

import numpy as np

sys.path.insert(0, sys.argv[1])
from realgrasp.camera import fuse_depth  # noqa: E402
import open3d  # noqa: E402,F401  预先导入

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

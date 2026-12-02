"""Object-following planning window, as in the simulation demo: the model always sees a +-105 mm window, but the window is
centred on the target object cluster found in a larger search region instead of sitting at one fixed spot on the table.

Only the frame origin moves (translation in the workspace x/y, axes unchanged). The model, its ranking, and every later check
(TCP box, IK, joint limits) are untouched; the shifted frame is simply what the rest of the run calls "workspace"."""
import copy
import numpy as np
from scipy import ndimage


def find_target(points, search_box_xy, min_height_m=.012, max_height_m=.25, min_points=400, cell_m=.005, rule="nearest_to_center", max_cluster_height_m=.15, exclude_discs=(), centre="bbox"):
    """Pick the target above-table cluster inside the search box. points: Nx3 in the workspace frame.
    rule "nearest_to_center": the cluster closest to the current window centre (objects are placed near it; far clutter such as
    cables or fixtures is ignored); "largest": the cluster with most points. Clusters taller than max_cluster_height_m (the parked
    arm/gripper) are never targets. Returns dict (with all candidate clusters listed) or None.
    centre "bbox" (default): the window centre is the middle of the cluster's footprint (its occupied 5 mm cells in x and y), so the whole
    object sits in the middle of the window; "mean": the mean of the observed points, which leans toward the faces the camera sees
    densely (a tall object seen from the side is then off-centre and its far end can fall out of the +-105 mm window)."""
    p = np.asarray(points, float); lo, hi = np.asarray(search_box_xy, float)
    sel = p[(p[:, 0] >= lo[0]) & (p[:, 0] <= hi[0]) & (p[:, 1] >= lo[1]) & (p[:, 1] <= hi[1]) & (p[:, 2] > min_height_m) & (p[:, 2] < max_height_m+.1)]
    for (cx, cy), r in exclude_discs:                                   # e.g. the drop zone: anything lying there is already cleared
        sel = sel[np.hypot(sel[:, 0]-cx, sel[:, 1]-cy) > r]
    if len(sel) < min_points: return None
    ij = np.floor((sel[:, :2]-lo)/cell_m).astype(int); shape = ij.max(0)+3
    grid = np.zeros(shape, bool); grid[ij[:, 0]+1, ij[:, 1]+1] = True
    grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3)), iterations=1)       # bridge small depth holes (<= ~5 mm)
    labels, n = ndimage.label(grid, structure=np.ones((3, 3)))
    lab = labels[ij[:, 0]+1, ij[:, 1]+1]; found = []
    for k in range(1, n+1):
        q = sel[lab == k]
        if len(q) < min_points or q[:, 2].max() > max_cluster_height_m: continue
        m = q[:, :2].mean(0); cells = ij[lab == k]                       # occupied 5 mm cells: unweighted by point density
        c = lo+(cells.min(0)+cells.max(0)+1)/2*cell_m if centre == "bbox" else m
        found.append(dict(points=len(q), centroid_xy=c.tolist(), mean_xy=m.tolist(), centre=centre, _members_xy=q[::max(1, len(q)//4000), :2], top_m=float(np.percentile(q[:, 2], 98)), extent_xy_m=(q[:, :2].max(0)-q[:, :2].min(0)).tolist(),
                          distance_to_center_m=float(np.linalg.norm(c))))
    if not found: return None
    if rule.startswith("index:"):                                      # k-th cluster by distance to the window centre (0 = nearest); for planning every object in turn
        order = sorted(found, key=lambda f: f["distance_to_center_m"]); k = int(rule.split(":")[1])
        if k >= len(order): return None
        best = order[k]
    else: best = max(found, key=lambda f: f["points"]) if rule == "largest" else min(found, key=lambda f: f["distance_to_center_m"])
    return dict(best, clusters=len(found), rule=rule, all_clusters=[{k: v for k, v in f.items() if not k.startswith("_")} for f in found])


def shift_config(c, dxy, dz=0.):
    """Config copy whose workspace origin sits dxy (workspace x/y, metres) and dz (workspace z) away from the old one; axes unchanged."""
    c2 = copy.deepcopy(c); W = np.asarray(c["calibration"]["T_base_workspace"], float).copy()
    W[:3, 3] = W[:3, 3]+W[:3, :3] @ np.array([dxy[0], dxy[1], dz])
    c2["calibration"]["T_base_workspace"] = W.tolist(); return c2


def shift_cloud(points, dxy):
    return np.asarray(points, float)-np.array([dxy[0], dxy[1], 0.])


def tall_cluster_mask(points, min_height_m=.012, tall_limit_m=.15, cell_m=.005, grow_m=.02):
    """True for points that belong to a cluster taller than tall_limit_m (the parked arm/gripper) plus a grow_m margin around it. The arm must not
    reach the planner: a planning window next to it would otherwise contain the gripper and propose grasps on it."""
    p = np.asarray(points, float); hi = p[:, 2] > min_height_m
    if not hi.any(): return np.zeros(len(p), bool)
    q = p[hi]; lo = q[:, :2].min(0); ij = np.floor((q[:, :2]-lo)/cell_m).astype(int); shape = ij.max(0)+3
    grid = np.zeros(shape, bool); grid[ij[:, 0]+1, ij[:, 1]+1] = True
    labels, n = ndimage.label(ndimage.binary_dilation(grid, structure=np.ones((3, 3))), structure=np.ones((3, 3)))
    lab = labels[ij[:, 0]+1, ij[:, 1]+1]; tall_labels = [k for k in range(1, n+1) if q[lab == k][:, 2].max() > tall_limit_m]
    if not tall_labels: return np.zeros(len(p), bool)
    cells = np.zeros(shape, bool)
    for k in tall_labels: cells |= labels == k
    cells = ndimage.binary_dilation(cells, structure=np.ones((3, 3)), iterations=max(1, int(round(grow_m/cell_m))))
    ij_all = np.floor((p[:, :2]-lo)/cell_m).astype(int)+1; inside = np.all((ij_all >= 0) & (ij_all < shape), axis=1)
    mask = np.zeros(len(p), bool); mask[inside] = cells[ij_all[inside, 0], ij_all[inside, 1]]
    return mask & (p[:, 2] > -.01)

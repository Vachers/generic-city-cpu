"""Build a flat-array BVH over shapes, for the numba kernels in sdf.py.

shapes: list of dicts (geom.py style). Returns dict with:
  node_box  (N,6) float32   node AABBs
  node_idx  (N,4) int64     per node: left, right, start, count (count>=0 => leaf)
  kinds     (M,) int32      shape kind per shape, reordered to match params
  params    (M,8) float32   packed shape constants
"""

import numpy as np


def _bounds(s):
    k = s["kind"]
    if k == 0:
        return s["lo"], s["hi"]
    if k == 1:
        return (s["x"] - s["r"], s["y"] - s["r"], s["z0"]), (s["x"] + s["r"], s["y"] + s["r"], s["z0"] + s["h"])
    if k == 2:
        r = max(s["r"], s["r2"])
        return (s["x"] - r, s["y"] - r, s["z0"]), (s["x"] + r, s["y"] + r, s["z0"] + s["h"])
    if k == 3:
        return (s["x"] - s["r"], s["y"] - s["r"], s["z"] - s["r"]), (s["x"] + s["r"], s["y"] + s["r"], s["z"] + s["r"])
    if k == 4:
        return (s["x"] - s["rx"], s["y"] - s["ry"], s["z"] - s["rz"]), (s["x"] + s["rx"], s["y"] + s["ry"], s["z"] + s["rz"])
    raise ValueError(k)


def _pack(s):
    k = s["kind"]
    if k == 0:
        return [s["lo"][0], s["lo"][1], s["lo"][2], s["hi"][0], s["hi"][1], s["hi"][2], 0, 0]
    if k == 1:
        return [s["x"], s["y"], s["z0"], s["r"], s["h"], 0, 0, 0]
    if k == 2:
        return [s["x"], s["y"], s["z0"], s["r"], s["r2"], s["h"], 0, 0]
    if k == 3:
        return [s["x"], s["y"], s["z"], s["r"], 0, 0, 0, 0]
    if k == 4:
        return [s["x"], s["y"], s["z"], s["rx"], s["ry"], s["rz"], 0, 0]
    raise ValueError(k)


def build(shapes, max_leaf=8):
    n = len(shapes)
    boxes = np.empty((n, 6), np.float64)
    kinds = np.empty(n, np.int64)
    mats = np.empty(n, np.int64)
    params = np.zeros((n, 8), np.float64)
    for i, sh in enumerate(shapes):
        lo, hi = _bounds(sh)
        boxes[i] = [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
        kinds[i] = sh["kind"]
        mats[i] = sh.get("mat", 0)
        params[i] = _pack(sh)
    # recursive build with reordering of an index permutation
    order = np.arange(n)
    node_box = []
    node_idx = []

    def rec(ids):
        idx = len(node_box)
        node_box.append(None)
        node_idx.append(None)
        bs = boxes[ids]
        bmin = bs[:, :3].min(0); bmax = bs[:, 3:].max(0)
        node_box[idx] = np.concatenate([bmin, bmax])
        if len(ids) <= max_leaf:
            node_idx[idx] = (ids[0], -1, ids[0], len(ids))  # start,count into perm arrays
            # store contiguous slice: we reorder so leaf shapes are contiguous
            return idx
        # choose axis
        ext = bmax - bmin
        axis = int(np.argmax(ext))
        cent = (bs[:, axis] + bs[:, axis + 3]) * 0.5
        srt = np.argsort(cent, kind="stable")
        ids2 = ids[srt]
        half = len(ids2) // 2
        # reorder global arrays for contiguity
        left_ids = ids2[:half]; right_ids = ids2[half:]
        # permute so that ids2 occupies a contiguous block is complex; instead store indices and
        # gather in kernel. Simplest: store permutation array 'shape_ids' and leaves reference it.
        l = rec(left_ids); r = rec(right_ids)
        node_idx[idx] = (l, r, -1, -1)
        return idx

    # To keep leaves contiguous we rebuild with an explicit permutation buffer.
    perm = np.arange(n)
    node_box = []; node_idx = []

    def rec2(lo, hi):
        # operates on perm[lo:hi] indices into shapes; sorts perm in place
        idx = len(node_box)
        node_box.append(None); node_idx.append(None)
        ids = perm[lo:hi]
        bs = boxes[ids]
        bmin = bs[:, :3].min(0); bmax = bs[:, 3:].max(0)
        node_box[idx] = np.concatenate([bmin, bmax])
        if hi - lo <= max_leaf:
            node_idx[idx] = (lo, -1, lo, hi - lo)
            return idx
        ext = bmax - bmin
        axis = int(np.argmax(ext))
        cent = (bs[:, axis] + bs[:, axis + 3]) * 0.5
        order_local = np.argsort(cent, kind="stable")
        perm[lo:hi] = ids[order_local]
        mid = lo + (hi - lo) // 2
        l = rec2(lo, mid); r = rec2(mid, hi)
        node_idx[idx] = (l, r, -1, -1)
        return idx

    rec2(0, n)
    # apply permutation to shape arrays
    inv = np.empty(n, np.int64)
    # perm[i] is original shape index at sorted position i
    kinds_s = kinds[perm]
    mats_s = mats[perm]
    params_s = params[perm]
    node_box_a = np.array(node_box, np.float32)
    node_idx_a = np.array(node_idx, np.int64)
    return dict(node_box=node_box_a, node_idx=node_idx_a,
                kinds=kinds_s.astype(np.int32), mats=mats_s.astype(np.int32),
                params=params_s.astype(np.float32), perm=perm, n=n)

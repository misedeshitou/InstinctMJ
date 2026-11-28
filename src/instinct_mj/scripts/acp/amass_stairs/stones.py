"""Stepping stones rebuilt from the footholds of the source human (numpy only; shared by retarget_terrain.py and the renderer).

A stance is a run of >= 5 frames in which the ankle or the toe of the source human moves slower than 0.12 m/s. The sole height of a
stance is the median over its frames of the lowest foot point (SMPL-X mesh vertices around the foot when available, else the
ankle / toe joints minus their height on the floor). The floor is the lowest stance of the clip (the clips start and end on the
floor). Stances at least 2 cm above the floor are footholds; footholds within 5 cm of each other (footprint gap) whose heights differ
by < 3 cm are one stone: a box from the floor up to the median foothold height, over the merged footprints plus 2 cm, aligned with
the walking direction.
"""
import numpy as np

VMAX, NMIN, MIN_STONE, MERGE_GAP, MERGE_DZ, MARGIN = 0.12, 5, 0.02, 0.05, 0.03, 0.02
SIDES = ("left", "right")


def runs(mask, nmin=NMIN):
    out, j = [], 0
    while j < len(mask):
        if mask[j]:
            k = j
            while k < len(mask) and mask[k]:
                k += 1
            if k - j >= nmin:
                out.append((j, k))
            j = k
        else:
            j += 1
    return out


def speed(x, fps):
    return np.linalg.norm(np.gradient(x, 1.0 / fps, axis=0), axis=-1)


def unit(v, fallback):
    n = np.linalg.norm(v)
    return v / n if n > 0.3 else np.asarray(fallback, float)


def walk_frame(walk):
    """world xy -> (along the walk, lateral)."""
    return np.array([[walk[0], walk[1]], [-walk[1], walk[0]]])


def stances(H, names, fps):
    """Per side [(start, end)] of the source human; H (T, J, 3) joint positions."""
    out = []
    for s in SIDES:
        a, t = H[:, names.index(f"{s}_ankle")], H[:, names.index(f"{s}_foot")]
        out.append(runs(np.minimum(speed(a, fps), speed(t, fps)) < VMAX))
    return out


def human_soles(H, names, verts=None):
    """Per frame and side: sole height (T, 2) and footprint points [[(n, 2)] * T] * 2.
    verts (T, V, 3): SMPL-X mesh; the foot vertices are those within 12 cm of the ankle or toe joint, below the ankle and closer to
    this foot than to the other one, at frame 0 (the clips start with the feet together: without the last test a foot picks up
    vertices of the other one)."""
    T = len(H)
    sole, prints = np.zeros((T, 2)), [[None] * T, [None] * T]

    def foot_dist(v, side):
        a, t = names.index(f"{side}_ankle"), names.index(f"{side}_foot")
        return np.minimum(np.linalg.norm(v - H[0, a], axis=1), np.linalg.norm(v - H[0, t], axis=1))

    for k, s in enumerate(SIDES):
        ia, it = names.index(f"{s}_ankle"), names.index(f"{s}_foot")
        if verts is not None:
            v0 = verts[0]
            dist, other = foot_dist(v0, s), foot_dist(v0, SIDES[1 - k])
            idx = np.where((dist < 0.12) & (dist < other) & (v0[:, 2] < H[0, ia, 2]))[0]
            for f in range(T):
                w = verts[f, idx]
                sole[f, k] = w[:, 2].min()
                prints[k][f] = w[w[:, 2] < sole[f, k] + 0.015, :2]
        else:
            for f in range(T):
                sole[f, k] = min(H[f, ia, 2], H[f, it, 2])
                prints[k][f] = np.stack([H[f, ia, :2], H[f, it, :2]])
    return sole, prints


PRINT_DZ, PRINT_DXY = 0.01, 0.05


def footholds(st, sole, prints):
    """[(side, start, end, sole z, footprint (n, 2))] for every stance, and the floor height.
    The footprint only takes the frames of the stance in which the foot is planted: sole within 1 cm of the stance median and
    footprint centre within 5 cm of its median. A stance can begin or end while one of ankle / toe already moves (the other is
    still slow), and those frames stretched a footprint over a whole step (stones up to 1.2 m long)."""
    fh = []
    for k in range(2):
        for a, b in st[k]:
            z = float(np.median(sole[a:b, k]))
            frames = [f for f in range(a, b) if abs(sole[f, k] - z) < PRINT_DZ and len(prints[k][f])]
            if not frames:
                frames = list(range(a, b))
            c = np.array([prints[k][f].mean(0) for f in frames])
            keep = [f for f, ci in zip(frames, c) if np.linalg.norm(ci - np.median(c, 0)) < PRINT_DXY] or frames
            fh.append((k, a, b, z, np.concatenate([prints[k][f] for f in keep])))
    return fh, min(f[3] for f in fh)


def build_stones(fh, floor, walk, min_height=MIN_STONE):
    """footholds -> boxes [{center, half, top, yaw, footholds}] (world xy, top = absolute z)."""
    R = walk_frame(walk)
    items = []
    for _, _, _, z, pts in fh:
        if z - floor >= min_height:
            q = pts @ R.T
            items.append([z, q.min(0), q.max(0)])
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(items)):
        for j in range(i):
            gap = np.maximum(items[i][1] - items[j][2], items[j][1] - items[i][2]).max()
            if gap < MERGE_GAP and abs(items[i][0] - items[j][0]) < MERGE_DZ:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(items[i])
    yaw = float(np.arctan2(walk[1], walk[0]))
    out = []
    for g in groups.values():
        lo = np.min([f[1] for f in g], 0) - MARGIN
        hi = np.max([f[2] for f in g], 0) + MARGIN
        c = R.T @ ((lo + hi) / 2)
        out.append({"center": [float(c[0]), float(c[1])], "half": [float(x) for x in (hi - lo) / 2],
                    "top": float(np.median([f[0] for f in g])), "yaw": yaw, "footholds": len(g)})
    return out


def inside(stone, xy):
    """Mask of the points xy (n, 2) over the stone."""
    q = (np.asarray(xy) - np.array(stone["center"])) @ walk_frame([np.cos(stone["yaw"]), np.sin(stone["yaw"])]).T
    return (np.abs(q[:, 0]) < stone["half"][0]) & (np.abs(q[:, 1]) < stone["half"][1])


def heightfield(stones, floor, lo, hi, dx=0.02):
    """Grid over [lo, hi] (xy): floor, raised to the stone tops. Returns hf (nx, ny), min_point."""
    nx, ny = (np.ceil((np.asarray(hi) - lo) / dx).astype(int) + 1)
    gx, gy = np.meshgrid(lo[0] + dx * np.arange(nx), lo[1] + dx * np.arange(ny), indexing="ij")
    hf = np.full((nx, ny), floor, np.float32)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    for s in stones:
        m = inside(s, pts).reshape(nx, ny)
        hf[m] = np.maximum(hf[m], s["top"])
    return hf, np.asarray(lo, np.float32)


def similarity_2d(src, dst):
    """Least-squares dst ~ s * R @ src + t for xy tracks (T, 2): returns s, R (2, 2), t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum())
    return s, R, md - s * R @ ms


def map_stones(stones, floor, s, R, t, floor_to=0.0):
    """Human stones -> another frame by the similarity (s, R, t); heights scaled by s above the new floor."""
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return [{"center": [float(x) for x in s * R @ np.array(st["center"]) + t], "half": [h * s for h in st["half"]],
             "top": floor_to + (st["top"] - floor) * s, "yaw": st["yaw"] + yaw, "footholds": st["footholds"]} for st in stones]

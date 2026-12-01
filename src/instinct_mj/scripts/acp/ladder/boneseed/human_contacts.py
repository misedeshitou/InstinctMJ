"""Source (human, BVH world frame) static toe / hand contacts per clip: is the ladder at the same place in every take?"""
import glob
import os
import sys

import numpy as np

W = sys.argv[1]
pat = sys.argv[2] if len(sys.argv) > 2 else "*"


def runs(m, nmin=5):
    out, j = [], 0
    while j < len(m):
        if m[j]:
            k = j
            while k < len(m) and m[k]:
                k += 1
            if k - j >= nmin:
                out.append((j, k))
            j = k
        else:
            j += 1
    return out


for f in sorted(glob.glob(f"{W}/npz50/{pat}.npz")):
    d = np.load(f, allow_pickle=True)
    n = [str(x) for x in d["bone_names"]]
    p, fps = d["positions"], float(d["framerate"])
    rows = []
    for b in ("LeftToeBase", "RightToeBase", "LeftHand", "RightHand"):
        x = p[:, n.index(b)]
        v = np.linalg.norm(np.gradient(x, 1 / fps, axis=0), axis=1) < 0.12
        for a, c in runs(v):
            q = x[a:c].mean(0)
            if q[2] > 0.08:
                rows.append((a, b[0] + ("T" if "Toe" in b else "H"), q))
    rows.sort(key=lambda r: r[0])
    print(f"== {os.path.basename(f)[7:-4]}  hips0 {p[0, n.index('Hips')].round(2)}")
    print("   " + "  ".join(f"{k}{a}:({q[0]:+.2f},{q[1]:+.2f},{q[2]:.2f})" for a, k, q in rows))

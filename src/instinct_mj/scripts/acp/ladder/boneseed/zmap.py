"""Per clip: least squares robot root z = a + k * human Hips z (hhtools CSV vs the source NPZ). Shows the per-clip vertical anchoring."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contacts import read_csv  # noqa: E402

W = sys.argv[1]
for c in sorted(glob.glob(f"{W}/rp1_csv/*.csv")):
    s = os.path.basename(c)[:-4]
    fps, header, a = read_csv(c)
    z = a[:, header.index("root_z")]
    d = np.load(f"{W}/npz50/{s}.npz", allow_pickle=True)
    n = [str(x) for x in d["bone_names"]]
    H = d["positions"][:, n.index("Hips"), 2][: len(z)]
    k, a0 = np.polyfit(H, z, 1) if np.ptp(H) > 0.05 else (np.nan, np.nan)
    print(f"{s[7:]:40s} H0 {H[0]:.2f} z0 {z[0]:.3f} | k {k:.3f} a {a0:+.3f} | z0 - 0.75*H0 {z[0] - 0.75 * H[0]:+.3f} | resid {np.std(z - (a0 + k * H)) if k == k else 0:.3f}")

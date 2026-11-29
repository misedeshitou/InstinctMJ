"""Around the pelvis-speed spikes of a clip: per frame pelvis step, joint step max, pin presence and track (target) step per limb.

    python spike_dbg.py <dataset dir> <clip substring> [--from F] [--thr 1.0] [--ref <soma npz>]
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("clip")
ap.add_argument("--from", dest="t0", type=int, default=0)
ap.add_argument("--thr", type=float, default=1.0, help="pelvis speed threshold [m/s]")
ap.add_argument("--ctx", type=int, default=3)
args = ap.parse_args()
meta = yaml.safe_load(open(args.root / "metadata.yaml"))
e = next(e for e in meta["motion_files"] if args.clip in e["motion_file"])
stem = Path(e["motion_file"]).stem
mo = np.load(args.root / e["motion_file"])
tg = np.load(args.root / "motions" / f"{stem}.targets.npz")
p, j = mo["base_pos_w"].astype(float), mo["joint_pos"].astype(float)
names = [str(n).replace("_joint", "") for n in mo["joint_names"]]
pin, track = tg["pin"], tg["track"]
T = len(p)
v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] * 50
spk = [t for t in range(max(1, args.t0), T) if v[t] > args.thr]
shown = set()
for t0 in spk:
    for t in range(max(1, t0 - args.ctx), min(T, t0 + args.ctx + 1)):
        if t in shown:
            continue
        shown.add(t)
        dj = np.degrees(j[t] - j[t - 1])
        i = int(np.abs(dj).argmax())
        dtr = np.linalg.norm(track[t] - track[t - 1], axis=1) * 100
        pins = "".join("P" if not np.isnan(pin[t, k, 0]) else "." for k in range(4))
        print(f"{t:4d} pelvis step {v[t] / 50 * 100:5.1f} cm dz {(p[t, 2] - p[t - 1, 2]) * 100:5.1f} | joint max {dj[i]:6.1f} {names[i]:18s} | pins {pins} "
              f"track step cm " + " ".join(f"{x:4.1f}" for x in dtr))
    print("  --")

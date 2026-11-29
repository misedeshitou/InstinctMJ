"""Hold (pin) errors of a final clip: frame runs where a held hand / foot is more than --thr off its pin, with the limb, the depth, and
which phase it is in (walk / mount / climb / top by the frame index relative to the clip's first hold and platform hold).

    python pin_frames.py <dataset dir> [clip substrings] [--thr 0.03]
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

LIMBS = [("left_ankle_roll_link", np.array([0.08, 0.0, -0.045])), ("right_ankle_roll_link", np.array([0.08, 0.0, -0.045])),
         ("left_wrist_link", np.array([0.10, 0.0, 0.0])), ("right_wrist_link", np.array([0.10, 0.0, 0.0]))]
ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("clips", nargs="*")
ap.add_argument("--thr", type=float, default=0.03)
args = ap.parse_args()
m = get_acp_rp1_spec().compile()
d = mujoco.MjData(m)
bids = [m.body(b).id for b, _ in LIMBS]
meta = yaml.safe_load(open(args.root / "metadata.yaml"))
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if args.clips and not any(c in stem for c in args.clips):
        continue
    mo = np.load(args.root / e["motion_file"])
    pin = np.load(args.root / "motions" / f"{stem}.targets.npz")["pin"]
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(mo["joint_names"]).index(n) for n in names]
    Q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"][:, cols]], 1).astype(float)
    T = len(Q)
    err = np.zeros((T, 4))
    for t in range(T):
        d.qpos[:] = Q[t]
        mujoco.mj_kinematics(m, d)
        for k, (b, lp) in enumerate(zip(bids, LIMBS)):
            if not np.isnan(pin[t, k, 0]):
                err[t, k] = np.linalg.norm(d.xpos[b] + d.xmat[b].reshape(3, 3) @ lp[1] - pin[t, k])
    zmax = np.nanmax(pin[..., 2])
    t_top = int(np.argmax((np.abs(np.nan_to_num(pin[:, :2, 2], nan=-9) - zmax) < 0.05).any(1)))
    out = []
    for k in range(4):
        bad = err[:, k] > args.thr
        t = 0
        while t < T:
            if bad[t]:
                a = t
                while t < T and bad[t]:
                    t += 1
                out.append(f"{['LF', 'RF', 'LH', 'RH'][k]} {a}-{t - 1} max {err[a:t, k].max() * 100:.1f} cm (pin z {pin[a, k, 2]:.2f}, "
                           f"{'top' if a >= t_top - 60 else 'climb'})")
            else:
                t += 1
    print(f"{stem[25:]:15s} T {T}, platform reached ~{t_top}: " + ("; ".join(out) if out else "none"))

"""Smoothness of the top part (ladder -> platform) of ladder clips, and of a reference dataset clip.

    python top_smooth_diag.py <dataset dir> [clip substrings ...] [--from-frac 0.6] [--series]

Per clip: from the frame where the pelvis gets within 0.6 m of its final height (or --from-frac of the clip), report the peaks of
pelvis speed / acceleration / jerk, pelvis angular speed / acceleration, joint speed / acceleration (which joint, which frame), and with
--series a 5-frame-step table of pelvis height, forward position, pitch, and the speeds.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("clips", nargs="*")
ap.add_argument("--from-frac", type=float, default=None)
ap.add_argument("--series", action="store_true")
ap.add_argument("--step", type=int, default=5)
args = ap.parse_args()
meta = yaml.safe_load(open(args.root / "metadata.yaml"))
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if args.clips and not any(c in stem for c in args.clips):
        continue
    mo = np.load(args.root / e["motion_file"])
    fps = float(mo["framerate"]) if "framerate" in mo else 50.0
    p = mo["base_pos_w"].astype(float)
    q = mo["base_quat_w"].astype(float)
    j = mo["joint_pos"].astype(float)
    names = [str(n) for n in mo["joint_names"]]
    T = len(p)
    dt = 1 / fps
    if args.from_frac is not None:
        t0 = int(args.from_frac * T)
    else:
        t0 = int(np.argmax(p[:, 2] > p[-1, 2] - 0.6))
        t0 = max(0, t0 - 25)
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    jk = np.gradient(a, dt, axis=0)
    R = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    w = (R[1:] * R[:-1].inv()).as_rotvec() / dt
    w = np.concatenate([w, w[-1:]])
    wa = np.gradient(w, dt, axis=0)
    jv = np.gradient(j, dt, axis=0)
    ja = np.gradient(jv, dt, axis=0)
    s = slice(t0, T)
    def pk(x, nm, unit, scale=1.0):
        n = np.linalg.norm(x[s], axis=1) if x.ndim == 2 and x.shape[1] == 3 else x[s]
        i = int(np.argmax(n))
        return f"{nm} {n[i] * scale:.2f}{unit}@{t0 + i}"
    jv_s, ja_s = np.abs(jv[s]), np.abs(ja[s])
    iv = np.unravel_index(jv_s.argmax(), jv_s.shape)
    ia = np.unravel_index(ja_s.argmax(), ja_s.shape)
    # roughness: mean |jerk| of the pelvis and mean |joint acc| over the window
    print(f"{stem}: T {T} window {t0}-{T} ({(T - t0) / fps:.1f} s) | {pk(v, 'v', 'm/s')} {pk(a, 'a', 'm/s2')} {pk(jk, 'jerk', 'm/s3')} "
          f"mean|jerk| {np.linalg.norm(jk[s], axis=1).mean():.1f} | {pk(w, 'w', 'deg/s', 57.3)} {pk(wa, 'wa', 'deg/s2', 57.3)} | "
          f"joint v {np.degrees(jv_s[iv]):.0f}deg/s {names[iv[1]]}@{t0 + iv[0]}, joint a {np.degrees(ja_s[ia]):.0f}deg/s2 {names[ia[1]]}@{t0 + ia[0]}, "
          f"mean|joint a| {np.degrees(ja_s.mean()):.0f}")
    if args.series:
        fwd = p[-1, :2] - p[t0, :2]
        fwd /= max(np.linalg.norm(fwd), 1e-6)
        pitch = np.degrees(np.arcsin(np.clip(R.apply([0, 0, 1])[:, :2] @ fwd, -1, 1)))
        for t in range(t0, T, args.step):
            top3 = np.argsort(-np.abs(jv[t]))[:3]
            print(f"  {t:4d} z {p[t, 2]:.3f} u {p[t, :2] @ fwd:.3f} pitch {pitch[t]:5.1f} | v {np.linalg.norm(v[t]):.2f} a {np.linalg.norm(a[t]):5.2f} "
                  f"w {np.degrees(np.linalg.norm(w[t])):5.0f} | " + " ".join(f"{names[i].replace('_joint', '')} {np.degrees(jv[t, i]):5.0f}" for i in top3))

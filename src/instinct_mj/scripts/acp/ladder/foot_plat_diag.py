"""Feet vs the platform block around their landings: per frame foot pitch (toe down > 0), yaw, pin, min distance of the foot capsules
to the block, the deepest frame per clip.

    python foot_plat_diag.py <dataset dir> [clip substrings] [--series] [--terrain-dir <dir with the platform terrains>]
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("clips", nargs="*")
ap.add_argument("--series", action="store_true")
ap.add_argument("--terrain-dir", type=Path, default=None)
args = ap.parse_args()
meta = yaml.safe_load(open(args.root / "metadata.yaml"))
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if args.clips and not any(c in stem for c in args.clips):
        continue
    tdir = args.terrain_dir or args.root / "terrains"
    geoms = yaml.safe_load(open(tdir / f"{stem}.geoms.yaml"))
    blk = [g for g in geoms[1:] if g["type"] == "box" and 0.05 < g["size"][0] < 5]
    if not blk:
        print(stem, "no platform")
        continue
    blk = blk[0]
    spec = get_acp_rp1_spec()
    spec.worldbody.add_geom(name="blk", type=mujoco.mjtGeom.mjGEOM_BOX, pos=blk["pos"], quat=blk["quat"], size=blk["size"], contype=0, conaffinity=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    b = m.geom("blk").id
    zE = blk["pos"][2] + blk["size"][2]
    mo = np.load(args.root / e["motion_file"])
    tgp = args.root / "motions" / f"{stem}.targets.npz"
    pin = np.load(tgp)["pin"] if tgp.exists() else None
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(mo["joint_names"]).index(n) for n in names]
    Q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"][:, cols]], 1).astype(float)
    T = len(Q)
    ft = np.zeros(6)
    fids = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    gs = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == f and m.geom_contype[g]] for f in fids]
    dist = np.full((T, 2), 1.0)
    pitch = np.zeros((T, 2))
    for t in range(T):
        d.qpos[:] = Q[t]
        mujoco.mj_kinematics(m, d)
        for k in range(2):
            x = d.xmat[fids[k]].reshape(3, 3)[:, 0]
            pitch[t, k] = np.degrees(np.arcsin(-x[2]))
            if d.xpos[fids[k]][2] > zE - 0.3:
                dist[t, k] = min(mujoco.mj_geomDistance(m, d, g, b, 0.2, ft) for g in gs[k])
    t, k = np.unravel_index(dist.argmin(), dist.shape)
    n_bad = (dist < -0.005).sum(0)
    print(f"{stem[25:]:15s} deepest {dist[t, k] * 100:5.1f} cm {'LR'[k]} foot @ {t} (pitch {pitch[t, k]:.0f} deg) | frames < -0.5 cm L {n_bad[0]} R {n_bad[1]}")
    if args.series:
        on = np.where((dist < 0.05).any(1))[0]
        for t in range(max(0, on[0] - 15), min(T, on[0] + 45), 3) if len(on) else []:
            ps = "".join("P" if pin is not None and not np.isnan(pin[t, kk, 0]) else "." for kk in range(2))
            print(f"   {t:4d} pins {ps} | L pitch {pitch[t, 0]:5.1f} dist {dist[t, 0] * 100:5.1f} | R pitch {pitch[t, 1]:5.1f} dist {dist[t, 1] * 100:5.1f}")

"""Hands "held in thin air": runs of frames where a hand is raised (grip point above pelvis - --below m) and stretched out (> --reach m
horizontally from the pelvis), nearly still (< --vmax m/s) and
its wrist capsule is more than --gap m from every terrain geom (rungs, rails, platform, floor), lasting >= --min-run s.

    python air_hold.py <dataset dir> [clip substrings ...]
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
ap.add_argument("--gap", type=float, default=0.05)
ap.add_argument("--vmax", type=float, default=0.15)
ap.add_argument("--below", type=float, default=0.15)
ap.add_argument("--min-run", type=float, default=0.2)
ap.add_argument("--reach", type=float, default=0.25, help="horizontal hand - pelvis distance above which the arm counts as stretched out [m]")
args = ap.parse_args()
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
HAND_LP = np.array([0.10, 0.0, 0.0])
meta = yaml.safe_load(open(args.root / "metadata.yaml"))
tot_f, tot_r, tot_T = 0, 0, 0
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if args.clips and not any(s in stem for s in args.clips):
        continue
    mo = np.load(args.root / e["motion_file"])
    geoms = yaml.safe_load(open(args.root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    spec = get_acp_rp1_spec()
    tids = []
    for i, g in enumerate(geoms):
        size = list(g["size"]) + [0] * (3 - len(g["size"]))
        spec.worldbody.add_geom(name=f"ter{i}", type=TYPES[g["type"]], pos=g["pos"], size=size, quat=g.get("quat", [1, 0, 0, 0]),
                                contype=0, conaffinity=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    tids = [m.geom(f"ter{i}").id for i in range(len(geoms))]
    hand_b = [m.body(b).id for b in ("left_wrist_link", "right_wrist_link")]
    hand_g = [m.geom(f"{s}_wrist_collision").id for s in ("left", "right")]
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(mo["joint_names"]).index(n) for n in names]
    fps = float(mo["framerate"])
    T = len(mo["base_pos_w"])
    hp = np.zeros((T, 2, 3)); dist = np.zeros((T, 2)); pz = mo["base_pos_w"][:, 2]
    ft = np.zeros(6)
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t, cols]
        mujoco.mj_kinematics(m, d)
        for k in range(2):
            b = hand_b[k]
            hp[t, k] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ HAND_LP
            dist[t, k] = min(mujoco.mj_geomDistance(m, d, hand_g[k], g_, 0.3, ft) for g_ in tids)
    v = np.r_[np.zeros((1, 2)), np.linalg.norm(np.diff(hp, axis=0), axis=2) * fps]
    reach = np.linalg.norm(hp[:, :, :2] - mo["base_pos_w"][:, None, :2], axis=2)  # arm stretched out (hanging arms are not "propping")
    air = (hp[:, :, 2] > pz[:, None] - args.below) & (v < args.vmax) & (dist > args.gap) & (reach > args.reach)
    out = []
    for k, nm in ((0, "L"), (1, "R")):
        i = 0
        while i < T:
            if air[i, k]:
                j = i
                while j < T and air[j, k]:
                    j += 1
                if (j - i) / fps >= args.min_run:
                    out.append((nm, i, j, float(dist[i:j, k].mean())))
                i = j
            else:
                i += 1
    nf = sum(j - i for _, i, j, _ in out)
    tot_f += nf; tot_r += len(out); tot_T += T
    print(f"{stem[-34:]:34s} air-hold runs {len(out):2d}, {nf / fps:5.2f} s  " + " ".join(f"{nm}[{i}-{j}) {g * 100:.0f}cm" for nm, i, j, g in out))
print(f"TOTAL runs {tot_r}, {tot_f / 50:.1f} s of {tot_T / 50:.0f} s")

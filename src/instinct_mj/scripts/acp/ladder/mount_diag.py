"""Mount diagnostics of RP1 ladder clips: how the robot gets from the floor onto the first rung.

    python mount_diag.py <dataset dir> [clip substrings ...]

Per clip (motions/<clip>.npz + terrains/<clip>.geoms.yaml, cylinders = rungs):
  lead foot  = the first foot whose ball (ankle-roll frame [0.08, 0, -0.045]) lands on the lowest rung (<= 6 cm above its top, <= 12 cm
               horizontally from its axis), at t_land; t_lift = its last floor frame before (ball <= 4 cm above the floor);
  step       = horizontal distance / rise of the lead ball from t_lift to t_land, duration;
  stand      = the longest run of frames before t_lift with both feet on the floor and the pelvis slower than 0.10 m/s (a "standing still"),
               its gap to t_lift; pelvis speed at t_lift;
  slide      = horizontal travel of a foot while it is on the floor and not the lead foot in its swing, from 2 s before t_lift until the
               second foot leaves the floor: total cm and frames faster than 0.15 m/s (a planted foot should not move);
  pel_glide  = pelvis horizontal travel from 1 s before t_lift until t_lift (body drifting while both feet are planted).
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

root = Path(sys.argv[1])
subs = sys.argv[2:]
meta = yaml.safe_load(open(root / "metadata.yaml"))
model = get_acp_rp1_spec().compile()
data = mujoco.MjData(model)
names = [model.joint(j).name for j in range(1, model.njnt)]
FOOT_LP = np.array([0.08, 0.0, -0.045])
FEET = [model.body(b).id for b in ("left_ankle_roll_link", "right_ankle_roll_link")]


def runs(mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


rows = []
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if subs and not any(s in stem for s in subs):
        continue
    mo = np.load(root / e["motion_file"])
    ter = meta["terrains"][e["terrain_id"]]
    geoms = yaml.safe_load(open(root / ter["terrain_geoms"]))
    rungs = [g for g in geoms if g["type"] == "cylinder"]
    r0 = min(rungs, key=lambda g: g["pos"][2])
    c0 = np.array(r0["pos"], float)
    top0 = c0[2] + r0["size"][0]
    cols = [list(mo["joint_names"]).index(n) for n in names]
    bp, bq, jp = mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"][:, cols]
    fps = float(mo["framerate"])
    T = len(bp)
    F = np.zeros((T, 2, 3))
    for t in range(T):
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = bp[t], bq[t], jp[t]
        mujoco.mj_kinematics(model, data)
        for k, b in enumerate(FEET):
            F[t, k] = data.xpos[b] + data.xmat[b].reshape(3, 3) @ FOOT_LP
    floor = F[:, :, 2] <= 0.04
    on0 = (F[:, :, 2] >= top0 - 0.02) & (F[:, :, 2] <= top0 + 0.06) & (np.linalg.norm(F[:, :, :2] - c0[:2], axis=2) <= 0.12)
    land = [int(np.argmax(on0[:, k])) if on0[:, k].any() else T for k in (0, 1)]
    kL = int(np.argmin(land))
    t_land = land[kL]
    if t_land >= T:
        print(f"{stem}: no foot on the first rung")
        continue
    fl = np.where(floor[:t_land, kL])[0]
    t_lift = int(fl[-1]) if len(fl) else 0
    kS = 1 - kL
    after = np.where(~floor[t_land:, kS])[0]
    t_off2 = t_land + int(after[0]) if len(after) else T
    step_h = float(np.linalg.norm(F[t_land, kL, :2] - F[t_lift, kL, :2]))
    rise = float(F[t_land, kL, 2] - F[t_lift, kL, 2])
    vp = np.r_[0.0, np.linalg.norm(np.diff(bp[:, :2], axis=0), axis=1) * fps]
    still = floor[:, 0] & floor[:, 1] & (vp < 0.10)
    st = [(a, b) for a, b in runs(still[:t_lift + 1])]
    best = max(st, key=lambda r: r[1] - r[0]) if st else (t_lift, t_lift)
    vf = np.r_[np.zeros((1, 2)), np.linalg.norm(np.diff(F[:, :, :2], axis=0), axis=2) * fps]
    a0 = max(0, t_lift - round(2 * fps))
    planted = floor.copy()
    planted[t_lift:t_land, kL] = False
    win = slice(a0, t_off2)
    slide = (vf[win] / fps * planted[win]).sum(0)
    fast = ((vf[win] > 0.15) & planted[win]).sum(0)
    g0 = max(0, t_lift - round(fps))
    glide = float(np.linalg.norm(bp[t_lift, :2] - bp[g0, :2]))
    # horizontal distance of the lead ball at lift-off from the first rung axis, along the climb direction
    rows.append(dict(clip=stem, lead="LR"[kL], rung_top=top0, step=step_h, rise=rise, dur=(t_land - t_lift) / fps,
                     stand=(best[1] - best[0]) / fps, stand_gap=(t_lift - best[1]) / fps, v_lift=vp[t_lift],
                     glide=glide, slide=slide.sum(), fast=int(fast.sum()), t_lift=t_lift, t_land=t_land, t_off2=t_off2))

print(f"{'clip':58s} lead rungtop  step  rise  dur | stand gap  v@lift glide1s | slide fast | lift land off2")
for r in rows:
    print(f"{r['clip'][:58]:58s} {r['lead']}   {r['rung_top']:.2f}  {r['step']:.2f}  {r['rise']:.2f} {r['dur']:.2f} | "
          f"{r['stand']:.2f} {r['stand_gap']:.2f}  {r['v_lift']:.2f}  {r['glide']:.2f}  | {r['slide'] * 100:5.1f} {r['fast']:4d} | "
          f"{r['t_lift']} {r['t_land']} {r['t_off2']}")
if rows:
    A = {k: np.array([r[k] for r in rows]) for k in ("step", "rise", "dur", "stand", "v_lift", "glide", "slide", "fast")}
    print("median", " ".join(f"{k}={np.median(v):.2f}" for k, v in A.items()))

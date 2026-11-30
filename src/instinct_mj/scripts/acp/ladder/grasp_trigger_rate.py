"""Does the DH116S grip centre actually come within FingerGrasp's trigger_dist of a rung, on the
frames the reference motion's own contact labels say a hand should be gripping? Pure kinematic
check (no GPU, no rendering): for every (clip, frame, hand) with contact_flag true, compute the
grip centre from the 24-DoF wrist pose via the fixed HAND_MOUNT + GRIP_CENTER_BASE transforms
(same values as tasks/acp/grasp.py; hardcoded here so this runs against any branch's dataset
without needing that module) and its distance to the nearest rung's axis.

    python grasp_trigger_rate.py <datasets root> [--groups lean20 lean25 ...] [--trigger-dist 0.01]
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

HAND_MOUNT = {
    "left": (np.array([0.18114, 0.0016, -0.00537]), np.array([0.0, 0.707107, 0.0, 0.707107])),
    "right": (np.array([0.18114, -0.0016, -0.00537]), np.array([0.0, 0.707107, 0.0, 0.707107])),
}
GRIP_CENTER_BASE = {"left": np.array([0.0, 0.02133, 0.0725]), "right": np.array([0.0, -0.02132, 0.0725])}

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--groups", nargs="+", default=["lean20", "lean25", "lean30", "lean35", "lean40", "lean25_s08", "lean35_s08"])
ap.add_argument("--trigger-dist", type=float, default=0.01)
a = ap.parse_args()

spec = get_acp_rp1_spec()
m = spec.compile()
d = mujoco.MjData(m)
wrist_body = {"left": m.body("left_wrist_link").id, "right": m.body("right_wrist_link").id}
names = [m.joint(j).name for j in range(1, m.njnt)]

all_dists = {"left": [], "right": []}
hits = {"left": 0, "right": 0}
total = {"left": 0, "right": 0}
clips_seen = 0

for group in a.groups:
    gdir = Path(a.root) / f"rp1_ladder_top_{group}"
    if not gdir.is_dir():
        print(f"skip {group}: {gdir} not found")
        continue
    mdir = gdir / "motions"
    for mpth in sorted(mdir.glob("*.npz")):
        if mpth.name.endswith((".contacts.npz", ".targets.npz")):
            continue
        stem = mpth.stem
        cpth = mdir / f"{stem}.contacts.npz"
        gpth = gdir / "terrains" / f"{stem}.geoms.yaml"
        if not cpth.exists() or not gpth.exists():
            print(f"skip {stem}: missing contacts/geoms")
            continue
        mo = np.load(mpth)
        ct = np.load(cpth)
        geoms = yaml.safe_load(open(gpth))
        rungs = [g for g in geoms if g.get("type") == "cylinder"]
        if not rungs:
            print(f"skip {stem}: no cylinder geoms in terrain")
            continue
        rung_pos = np.array([g["pos"] for g in rungs])
        rung_axis = []
        for g in rungs:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.array(g["quat"]))
            rung_axis.append(R.reshape(3, 3)[:, 2])
        rung_axis = np.array(rung_axis)

        mo_names = list(mo["joint_names"])
        robot_names = [n for n in names if n in mo_names]
        cols = np.array([mo_names.index(n) for n in robot_names])
        qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in robot_names])
        hand_col = {"left": list(ct["body_names"]).index("left_hand"), "right": list(ct["body_names"]).index("right_hand")}

        T = len(mo["base_pos_w"])
        for t in range(T):
            d.qpos[:3] = mo["base_pos_w"][t]
            d.qpos[3:7] = mo["base_quat_w"][t]
            d.qpos[qadr] = mo["joint_pos"][t][cols]
            mujoco.mj_kinematics(m, d)
            for side in ("left", "right"):
                if not bool(ct["contact_flag"][t, hand_col[side]]):
                    continue
                wb = wrist_body[side]
                Rw = d.xmat[wb].reshape(3, 3).copy()
                mpos, mquat = HAND_MOUNT[side]
                Rm = np.zeros(9)
                mujoco.mju_quat2Mat(Rm, mquat)
                Rh = Rw @ Rm.reshape(3, 3)
                hand_pos = d.xpos[wb] + Rw @ mpos
                grip = hand_pos + Rh @ GRIP_CENTER_BASE[side]
                rel = grip[None, :] - rung_pos
                proj = (rel * rung_axis).sum(-1, keepdims=True)
                perp = rel - proj * rung_axis
                dist = float(np.linalg.norm(perp, axis=-1).min())
                total[side] += 1
                all_dists[side].append(dist)
                if dist <= a.trigger_dist:
                    hits[side] += 1
        clips_seen += 1

print(f"clips: {clips_seen}")
for side in ("left", "right"):
    arr = np.array(all_dists[side])
    if len(arr) == 0:
        print(side, "no contact frames found")
        continue
    rate = 100 * hits[side] / total[side]
    print(f"{side}: contact frames {total[side]}, within trigger_dist ({a.trigger_dist * 100:.1f} cm): {hits[side]} ({rate:.2f}%), "
          f"median {100 * np.median(arr):.1f} cm, p10 {100 * np.percentile(arr, 10):.1f} cm, p90 {100 * np.percentile(arr, 90):.1f} cm, "
          f"min {100 * arr.min():.1f} cm, max {100 * arr.max():.1f} cm")
    for cm in (3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50):
        frac = 100 * float((arr <= cm / 100).mean())
        print(f"    <= {cm:2d} cm: {frac:5.1f}%")

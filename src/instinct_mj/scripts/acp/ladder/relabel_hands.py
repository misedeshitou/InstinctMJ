"""Hand contact labels of the DH116S grip (grip spec README, "label_contacts (hand)"), written over the hand columns of the contact sidecars
that label_contacts made.

    python relabel_hands.py <dataset dir> [clip substrings ...]

Per hand (wrist_link column of contacts.npz): the contact point is the grip centre (hand_grip.CENTER, wrist_link frame), not the wrist
capsule. On a bar (rung cylinder, or a rail box - its axis line, equivalent radius = its smaller half-size): enter when the bar axis is
<= 1.0 cm from the grip centre, leave when > 2.5 cm (hysteresis), only while the bar axis is within 30 deg of the wrist z axis and the grip
centre is slower than 0.4 m/s; runs shorter than 0.08 s are dropped. contact_pos_w = the point of the bar surface nearest the grip centre
(palm side), contact_normal_w = the bar's outward normal there, min_dist = grip-centre-to-axis distance - bar radius, onset_pos_w = the
contact point at the onset of the run, contact_speed = grip-centre speed. Other columns are untouched. Prints the label overlap of the
hand-offs (both hands labelled).
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_grip  # noqa: E402
from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec  # noqa: E402

root = Path(sys.argv[1])
subs = sys.argv[2:]
meta = yaml.safe_load(open(root / "metadata.yaml"))
m = get_acp_rp1_spec().compile()
d = mujoco.MjData(m)
names = [m.joint(j).name for j in range(1, m.njnt)]
hb = [m.body(x).id for x in hand_grip.HANDS]
G = hand_grip.GRIP
ON, OFF, ANG, VMAX = G.get("on_bar_dist", 0.01), G.get("off_bar_dist", 0.025), np.radians(G.get("max_axis_angle", 30.0)), G.get("max_speed", 0.4)


def q2m(q):
    m9 = np.zeros(9)
    mujoco.mju_quat2Mat(m9, np.asarray(q, float))
    return m9.reshape(3, 3)


for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if subs and not any(s in stem for s in subs):
        continue
    geoms = yaml.safe_load(open(root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    bars = []
    for g in geoms:
        if g["type"] == "cylinder":
            bars.append((np.array(g["pos"], float), q2m(g["quat"])[:, 2], float(g["size"][0]), float(g["size"][1])))
        elif g["type"] == "box" and g["size"][0] < 0.05:
            bars.append((np.array(g["pos"], float), q2m(g["quat"])[:, 2], float(min(g["size"][0], g["size"][1])), float(g["size"][2])))
    mo = np.load(root / e["motion_file"])
    cp = root / e["motion_file"].replace(".npz", ".contacts.npz")
    c = dict(np.load(cp))
    fps = float(mo["framerate"])
    cols = [list(mo["joint_names"]).index(n) for n in names]
    T = len(mo["base_pos_w"])
    ln = list(c["link_names"])
    idx = [next(i for i, n in enumerate(ln) if s in n) for s in ("left_wrist", "right_wrist")]
    P = np.zeros((T, 2, 3)); Z = np.zeros((T, 2, 3))
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t, cols]
        mujoco.mj_kinematics(m, d)
        for k in range(2):
            R = d.xmat[hb[k]].reshape(3, 3)
            P[t, k] = d.xpos[hb[k]] + R @ hand_grip.CENTER[k]
            Z[t, k] = R @ hand_grip.GRIP["axis"][k]
    V = np.linalg.norm(np.gradient(P, 1 / fps, axis=0), axis=2)
    for k in range(2):
        dist = np.full(T, 9.0); bi = np.full(T, -1); okang = np.zeros(T, bool)
        for t in range(T):
            for i, (cc, ax, r, hl) in enumerate(bars):
                v = P[t, k] - cc
                a_ = v @ ax
                if abs(a_) > hl + 0.03:
                    continue
                dd = np.linalg.norm(v - a_ * ax)
                if dd < dist[t]:
                    dist[t], bi[t] = dd, i
            if bi[t] >= 0:
                okang[t] = abs(Z[t, k] @ bars[bi[t]][1]) >= np.cos(ANG)
        flag = np.zeros(T, bool)
        on = False
        for t in range(T):
            cond_in = dist[t] <= ON and okang[t] and V[t, k] < VMAX
            cond_keep = dist[t] <= OFF and okang[t]
            on = cond_in or (on and cond_keep)
            flag[t] = on
        # drop runs shorter than 0.08 s
        nmin = max(1, round(0.08 * fps))
        t = 0
        while t < T:
            if flag[t]:
                s0 = t
                while t < T and flag[t]:
                    t += 1
                if t - s0 < nmin:
                    flag[s0:t] = False
            else:
                t += 1
        j = idx[k]
        pos = np.zeros((T, 3), np.float32); nrm = np.zeros((T, 3), np.float32); md = np.full(T, 9.0, np.float32)
        for t in range(T):
            if bi[t] < 0:
                continue
            cc, ax, r, _ = bars[bi[t]]
            v = P[t, k] - cc
            foot = cc + (v @ ax) * ax
            u = P[t, k] - foot
            u = u / max(np.linalg.norm(u), 1e-9)
            pos[t] = foot + r * u
            nrm[t] = u
            md[t] = dist[t] - r
        onset = pos.copy()
        t = 0
        while t < T:
            if flag[t]:
                s0 = t
                while t < T and flag[t]:
                    onset[t] = pos[s0]
                    t += 1
            else:
                t += 1
        c["contact_flag"][:, j] = flag
        c["contact_pos_w"][:, j] = np.where(flag[:, None], pos, c["contact_pos_w"][:, j])
        c["contact_normal_w"][:, j] = np.where(flag[:, None], nrm, c["contact_normal_w"][:, j])
        c["onset_pos_w"][:, j] = np.where(flag[:, None], onset, c["onset_pos_w"][:, j])
        c["min_dist"][:, j] = md
        c["contact_speed"][:, j] = V[:, k]
    np.savez(cp, **c)
    f2 = c["contact_flag"][:, idx]
    # hand-off overlaps: runs of both labelled between a change of the holding hand
    both = f2.all(1)
    ov = []
    t = 0
    while t < T:
        if both[t]:
            s0 = t
            while t < T and both[t]:
                t += 1
            ov.append(t - s0)
        else:
            t += 1
    print(f"{stem}: hand labels L {f2[:, 0].mean() * 100:.0f}% R {f2[:, 1].mean() * 100:.0f}% of frames, both-labelled runs {len(ov)} "
          f"(min {min(ov, default=0)} median {int(np.median(ov)) if ov else 0} frames), neither {int((~f2.any(1)).sum())} frames", flush=True)

"""Ladder clips on RP1 (rp1_ladder_fit output) -> the same clips with an enforced ladder contact schedule, hands / feet pinned on the rungs,
and continuous reach motions of a hand / foot from one rung to the next.

    python rp1_ladder_pin.py --data <rp1_ladder_fit dir> --out <dataset dir> [clip stems ...]

Rule (from the first frame a foot stands on a rung to the end): at every frame at least one hand holds a rung and at least one foot stands
on a rung (or, before the second foot has left it, on the floor); a limb never jumps, it releases, reaches and grasps the next rung.
1. Holds from the source: a limb point (foot ball [0.08, 0, -0.045] in the ankle-roll frame, hand grip [0.10, 0, 0] in the wrist frame)
   slower than 0.15 m/s (feet) / 0.30 m/s (hands) for >= 3 frames (still runs <= 0.2 s and < 8 cm apart are
   joined first, so one still limb gets one rung), near a rung (foot: ball <= 8 cm from a rung top, or <= 5 cm above / below
   and <= 14 cm horizontally off it, or on the floor;
   hand: grip <= 30 cm from a rung axis) -> hold on that rung (the nearest). Consecutive holds of a limb on the same spot are merged.
   A hand is pinned with its grip point on the rung (rung axis + 6 cm in the direction ``--grip-inner`` x (horizontal, towards the
   climber) + ``--grip-up`` x up; default (v7, as v5): the inner side, biased up - the hand closed round the rung, the wrist capsule
   (r 3.9 cm) just touching it; v6 put it on top / over the far side for a push-only hand), a foot with its
   ball ``--foot-lift`` above the rung top (floor: the floor) at the source lateral position (the sole is level with the ball; a foot
   rolled or pitched a little sank 0.3-1.8 cm into the rung with the ball exactly on top).
1b. A hand that lets go of a rung and grasps the SAME rung again within ``--regrasp`` s (a lateral shuffle along the rung in the
   source) keeps holding it instead: the two holds become one, pinned at their duration-weighted mean position along the rung. A shuffle
   leaves the hand free while the other hand is often reaching too (both hands off the ladder), and it adds nothing to the climb.
2. Coverage: for every frame of the ladder phase without a held hand (foot), one hold of that pair is stretched over the gap
   (+ ``--overlap`` frames, both held; a hand hold covers only from ``--grasp-settle`` frames after its start, so a hand-off always
   overlaps by that much): the previous hold of a limb is kept longer or the next hold of a limb starts earlier. Only options
   that leave the limb its reach time (below; for a kept-longer hold: also if the next hold can start later and keep >= 3 frames) are taken; among them the one whose stretched frames stay closest to the source limb point.
3. Reach time: between two holds of a limb on different spots the limb gets >= max(``--reach-min`` s, distance / ``--reach-speed``);
   a too short gap is opened by ending the earlier hold sooner where the other limb of the pair holds, else by letting the limb wait
   (the later hold starts later, or is dropped if < 3 frames remain); 2. and 3. alternate until both hold. If rounds run out with a
   gap left, the remaining rounds only let a limb wait (never shorten a hold that covers the pair) and a last coverage pass closes any
   gap even at the cost of a shorter reach: the rule (>= 1 hand and >= 1 foot held every frame) wins over the reach time.
4. Limb targets: during a hold the pin; during a reach a minimum-jerk path from pin to pin, bowed away from the ladder (hand 4 cm,
   foot 8 cm + up 3 cm at mid reach; floor -> floor steps: the source step, shifted to the pins); before the first / after the last hold
   the source path, blended into / out of the pin over ``--ramp`` frames.
5. Whole-body IK per frame: limb targets (weight 100 on a hold, 30 else), pelvis pose and joints track the source.
Writes <out>/motions/<clip>.npz (+ .targets.npz for render_robot.py: pin on hold frames, track = all limb targets), terrains and
metadata.yaml, and a report line per clip.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

LIMBS = [("foot", "left_ankle_roll_link", np.array([0.08, 0.0, -0.045])), ("foot", "right_ankle_roll_link", np.array([0.08, 0.0, -0.045])),
         ("hand", "left_wrist_link", np.array([0.10, 0.0, 0.0])), ("hand", "right_wrist_link", np.array([0.10, 0.0, 0.0]))]
HAND_OFF = 0.06
SAME = 0.03  # holds of a limb closer than this are the same spot


def quat_err(q_target, q):
    return (Rotation.from_quat(q_target, scalar_first=True) * Rotation.from_quat(q, scalar_first=True).inv()).as_rotvec()


def runs(mask, nmin=1):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if j - i >= nmin:
                out.append([i, j])
            i = j
        else:
            i += 1
    return out


def min_jerk(s):
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--overlap", type=int, default=3)
    ap.add_argument("--ramp", type=int, default=10)
    ap.add_argument("--reach-min", type=float, default=0.25)
    ap.add_argument("--reach-speed", type=float, default=1.2)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--w-smooth", type=float, default=1.0, help="weight pulling each frame's joints to the previous frame's")
    ap.add_argument("--grip-inner", type=float, default=1.0, help="grip direction, horizontal component towards the climber (v6: -0.25)")
    ap.add_argument("--grip-up", type=float, default=0.6, help="grip direction, upward component (v6: 1.0)")
    ap.add_argument("--foot-lift", type=float, default=0.006, help="foot ball this far above the rung top [m]")
    ap.add_argument("--grasp-settle", type=int, default=0, help="a hand hold covers the hand pair only from this many frames after its start")
    ap.add_argument("--regrasp", type=float, default=0.8, help="a hand re-grasping the same rung within this many s keeps holding it")
    args = ap.parse_args()
    meta = yaml.safe_load(open(args.data / "metadata.yaml"))
    model = get_acp_rp1_spec().compile()
    data = mujoco.MjData(model)
    nv = model.nv
    lo_j, hi_j = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    pelvis = model.body(model.body(1).name).id
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    out_meta = {"terrains": [], "motion_files": []}
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if args.clips and stem not in args.clips:
            continue
        ter = meta["terrains"][e["terrain_id"]]
        geoms = yaml.safe_load(open(args.data / ter["terrain_geoms"]))
        rungs = []
        for g in geoms:
            if g["type"] == "cylinder":
                m9 = np.zeros(9)
                mujoco.mju_quat2Mat(m9, np.array(g["quat"], float))
                rungs.append((np.array(g["pos"]), m9.reshape(3, 3)[:, 2], g["size"][0]))
        mo = np.load(args.data / e["motion_file"])
        fps = float(mo["framerate"])
        T = len(mo["base_pos_w"])
        q_src = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        P = np.zeros((T, 4, 3))
        for t in range(T):
            data.qpos[:] = q_src[t]
            mujoco.mj_kinematics(model, data)
            for k, (_, b, lp) in enumerate(LIMBS):
                bid = model.body(b).id
                P[t, k] = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ lp
        # rp1_ladder_fit moved the ladder by D and the motion by rung_shift(t) (ramped in): which rung a limb holds is decided at the
        # position it would have with the full shift (PI), the pins are the rungs themselves
        PI = P.copy()
        if "rung_shift" in mo.files:
            PI[:, :, 2] -= (float(mo["rung_shift_total"]) - mo["rung_shift"].astype(float))[:, None]

        def nearest_rung(p):
            best = None
            for c, ax, r in rungs:
                d = p - c
                perp = d - (d @ ax) * ax
                dist = np.linalg.norm(perp)
                if best is None or dist < best[0]:
                    best = (dist, c, ax, r, perp)
            return best

        # 1. holds per limb: [start, end (excl.), kind, target]
        holds = [[] for _ in LIMBS]
        for k, (kind, b, lp) in enumerate(LIMBS):
            v = np.linalg.norm(np.gradient(P[:, k], 1 / fps, axis=0), axis=1) < (0.15 if kind == "foot" else 0.30)
            rs = []  # still runs; runs close in time (<= 0.2 s) and in the source (< 8 cm) are one hold, the rung is picked once
            for i, j in runs(v, 3):
                if rs and i - rs[-1][1] <= round(0.2 * fps) and np.linalg.norm(P[i:j, k].mean(0) - P[rs[-1][0]:rs[-1][1], k].mean(0)) < 0.08:
                    rs[-1][1] = j
                else:
                    rs.append([i, j])
            for i, j in rs:
                pa_ = P[i:j, k].mean(0)
                p = PI[i:j, k].mean(0)
                if kind == "foot":
                    if pa_[2] < 0.06:
                        p = pa_
                        holds[k].append([i, j, "floor", np.array([p[0], p[1], 0.0])])
                        continue
                    dist, c, ax, r, perp = nearest_rung(p)
                    top = c + (p - c) @ ax * ax + np.array([0, 0, r])
                    dd = p - top  # the source foot often rests at rung-top height but a few cm before / behind the rung
                    if np.linalg.norm(dd) <= 0.08 or (abs(dd[2]) <= 0.05 and np.linalg.norm(dd[:2]) <= 0.14):
                        holds[k].append([i, j, "rung", top + np.array([0, 0, args.foot_lift])])
                else:
                    dist, c, ax, r, perp = nearest_rung(p)
                    if dist <= 0.30:
                        # grip on the INNER side of the rung (the climber's side): the horizontal ladder normal towards the
                        # pelvis, biased up, so the hand never rests on the outer face even if the source hand reached around it
                        root = q_src[(i + j) // 2, :3]
                        inner = root - c
                        inner -= (inner @ ax) * ax
                        inner[2] = 0.0
                        if np.linalg.norm(inner) < 1e-6:
                            inner = np.array([0.0, 1.0, 0.0])
                        inner /= np.linalg.norm(inner)
                        side = args.grip_inner * inner + np.array([0.0, 0.0, args.grip_up])  # see --grip-inner / --grip-up
                        side -= (side @ ax) * ax
                        side /= np.linalg.norm(side)
                        holds[k].append([i, j, "rung", c + (p - c) @ ax * ax + (r + HAND_OFF) * side])

        def rung_id(p):
            best_ = None
            for ir, (c, ax, r) in enumerate(rungs):
                d = p - c
                dist = np.linalg.norm(d - (d @ ax) * ax)
                if best_ is None or dist < best_[0]:
                    best_ = (dist, ir)
            return best_[1]

        def merge(k):
            # two holds are one only if they are the same spot AND the limb stays near it through the gap (else the limb left
            # and regrasped: keep them apart so the gap becomes a reach, not a long pin the source never had); a hand re-grasping
            # the same rung soon (a lateral shuffle) keeps holding it, at the duration-weighted mean spot (1b.)
            hs = sorted(holds[k], key=lambda h: h[0])
            out = []
            for h in hs:
                if out and np.linalg.norm(out[-1][3] - h[3]) < SAME and h[0] <= out[-1][1] + int(fps) \
                        and (h[0] <= out[-1][1] or np.linalg.norm(P[out[-1][1]:h[0], k] - h[3], axis=1).max() < 0.12):
                    out[-1][1] = max(out[-1][1], h[1])
                elif out and LIMBS[k][0] == "hand" and out[-1][2] == "rung" and h[2] == "rung" \
                        and h[0] - out[-1][1] <= round(args.regrasp * fps) and rung_id(out[-1][3]) == rung_id(h[3]):
                    w0_, w1_ = out[-1][1] - out[-1][0], h[1] - h[0]
                    out[-1][3] = (w0_ * out[-1][3] + w1_ * h[3]) / max(w0_ + w1_, 1)
                    out[-1][1] = max(out[-1][1], h[1])
                    regrasps[k] += 1
                else:
                    out.append(h)
            holds[k] = out

        regrasps = [0, 0, 0, 0]
        for k in range(4):
            merge(k)
        if os.environ.get("PIN_DEBUG"):
            for k in range(4):
                print("  raw", "LF RF LH RH".split()[k], " ".join(f"[{i}-{j}){'f' if kd == 'floor' else ''}z{p[2]:.2f}" for i, j, kd, p in holds[k]))
            if os.environ.get("PIN_DEBUG_LIMB"):
                kk, ta, tb = (int(x) for x in os.environ["PIN_DEBUG_LIMB"].split(","))
                vv = np.linalg.norm(np.gradient(P[:, kk], 1 / fps, axis=0), axis=1)
                for t in range(ta, tb, 3):
                    dist, c, ax, r, perp = nearest_rung(P[t, kk])
                    top = c + (P[t, kk] - c) @ ax * ax + np.array([0, 0, r])
                    dd = P[t, kk] - top
                    print(f"   t{t} z{P[t,kk,2]:.2f} v{vv[t]:.2f} axis{dist*100:.0f} top{np.linalg.norm(dd)*100:.0f} (dz{dd[2]*100:.0f} dh{np.linalg.norm(dd[:2])*100:.0f})")
        rung_feet = [h[0] for k in (0, 1) for h in holds[k] if h[2] == "rung"]
        if not rung_feet:
            print(f"{stem}: no foot on a rung, skipped")
            continue
        t0 = min(rung_feet)

        def need(a, b):  # frames a limb needs to reach from hold a to hold b
            d = np.linalg.norm(a[3] - b[3])
            return 0 if d < SAME else int(math.ceil(fps * max(args.reach_min, d / args.reach_speed)))

        def held(ks, settle=0):
            m = np.zeros(T, bool)
            for k in ks:
                for i, j, *_ in holds[k]:
                    m[min(i + settle, j):j] = True
            return m

        def cost(k, h, a, b):
            return 0.0 if b <= a else float(np.linalg.norm(P[a:b, k] - h[3], axis=1).max())

        # 2. coverage of the ladder phase for the feet (0, 1) and the hands (2, 3)
        fixes, forced = 0, 0

        def t_start(ks):
            # feet: from the first foot on a rung; hands (v7): only the climb proper - both feet off the floor and both hands holding
            # (the mount keeps the source hand timing, nothing is forced there)
            if ks != (2, 3):
                return t0
            fl = [h[1] for k in (0, 1) for h in holds[k] if h[2] == "floor"]
            first_h = [min((h[0] for h in holds[k]), default=T) for k in (2, 3)]
            return max(t0, max(fl, default=0), max(first_h))

        def cover(ks):
            nonlocal fixes, forced
            settle = args.grasp_settle if ks == (2, 3) else 0
            for _ in range(300):
                ts_ = t_start(ks)
                gaps = [g for g in runs(~held(ks, settle)) if g[1] > ts_]
                if not gaps:
                    return
                g0, g1 = max(gaps[0][0], ts_), gaps[0][1]
                opts = []
                for k in ks:
                    prev = [h for h in holds[k] if h[1] <= g0]
                    nxt = [h for h in holds[k] if h[0] >= g1]
                    if prev:
                        h, nh = prev[-1], (nxt[0] if nxt else None)
                        end = min(T, g1 + args.overlap)
                        # the next hold may start later (open_reaches lets the limb wait) if >= 3 frames of it remain
                        ok = nh is None or nh[0] - end >= need(h, nh) or nh[1] - (end + need(h, nh)) >= 3
                        opts.append((not ok, cost(k, h, h[1], end), "end", k, h, end))
                    if nxt:
                        h, ph = nxt[0], (prev[-1] if prev else None)
                        start = max(0, g0 - args.overlap - settle)
                        ok = ph is None or start - ph[1] >= need(ph, h)
                        opts.append((not ok, cost(k, h, start, h[0]), "start", k, h, start))
                if not opts:
                    return
                bad, _, side, k, h, f = min(opts, key=lambda o: (o[0], o[1]))
                if side == "end":
                    h[1] = f
                else:
                    h[0] = f
                merge(k)
                fixes += 1
                forced += bad

        # 3. reach time between holds of a limb (cut holds), then cover again; a few rounds
        def open_reaches(delay_only=False):
            # end the earlier hold sooner only over frames the other limb of the pair holds; else the limb waits (later hold starts
            # later); a later hold left shorter than 3 frames is dropped (the limb reaches on to the hold after it).
            # delay_only: never shorten the earlier hold (it may be the one covering the pair)
            cut = 0
            for k in range(4):
                o = k ^ 1
                n = 0
                while n + 1 < len(holds[k]):
                    a, b = holds[k][n], holds[k][n + 1]
                    deficit = need(a, b) - (b[0] - a[1])
                    if deficit <= 0:
                        n += 1
                        continue
                    cut += 1
                    m_o = held([o])
                    m_o[:t0] = True
                    ca = 0
                    while not delay_only and ca < deficit and a[1] - ca - 1 >= a[0] + 3 and m_o[a[1] - ca - 1]:
                        ca += 1
                    a[1] -= ca
                    b[0] += deficit - ca
                    if b[1] - b[0] < 3:
                        del holds[k][n + 1]
                    else:
                        n += 1
            return cut

        cuts = 0
        for _ in range(10):
            cover((0, 1))
            cover((2, 3))
            c = open_reaches()
            cuts += c
            if c == 0:
                break
        else:
            for _ in range(30):  # out of rounds: only let limbs wait from here on
                cover((0, 1))
                cover((2, 3))
                c = open_reaches(delay_only=True)
                cuts += c
                if c == 0:
                    break
        cover((0, 1))  # the rule wins over the reach time
        cover((2, 3))
        m_feet, m_hands = held((0, 1)), held((2, 3))
        if os.environ.get("PIN_DEBUG"):
            print(f"{stem}: t0 {t0}")
            for k in range(4):
                print("  ", "LF RF LH RH".split()[k], " ".join(f"[{i}-{j}){'f' if kd == 'floor' else ''}z{p[2]:.2f}y{p[1]:.2f}d{float(np.linalg.norm(P[i:j, k] - p, axis=1).max())*100:.0f}" for i, j, kd, p in holds[k]))
            print("   hand gaps", [g for g in runs(~m_hands) if g[1] > t0], "foot gaps", [g for g in runs(~m_feet) if g[1] > t0])

        # 4. limb targets
        hold_m = np.zeros((T, 4), bool)
        X = P.copy()
        for k, (kind, b, lp) in enumerate(LIMBS):
            hs = holds[k]
            for i, j, _, p in hs:
                X[i:j, k] = p
                hold_m[i:j, k] = True
            if not hs:
                continue
            i0 = hs[0][0]  # into the first hold
            for t in range(max(0, i0 - args.ramp), i0):
                s = min_jerk((t - (i0 - args.ramp - 1)) / (args.ramp + 1))
                X[t, k] = P[t, k] + s * (hs[0][3] - P[i0, k])
            j1 = hs[-1][1]  # out of the last hold
            for t in range(j1, T):
                s = min_jerk(min(1.0, (t - j1 + 1) / (args.ramp + 1)))
                X[t, k] = P[t, k] + (1 - s) * (hs[-1][3] - P[j1 - 1, k])
            for a, bb in zip(hs[:-1], hs[1:]):
                a1, b0 = a[1] - 1, bb[0]  # last frame on a, first frame on b
                if b0 - a1 < 2:
                    continue
                ts = np.arange(a1 + 1, b0)
                s = min_jerk((ts - a1) / (b0 - a1))[:, None]
                if a[2] == "floor" and bb[2] == "floor":
                    X[ts, k] = P[ts, k] + (1 - s) * (a[3] - P[a1, k]) + s * (bb[3] - P[b0, k])
                    continue
                rung_end = bb if bb[2] == "rung" else a
                _, c, ax, _, _ = nearest_rung(rung_end[3])
                out = q_src[(a1 + b0) // 2, :3] - c
                out -= (out @ ax) * ax
                out[2] = 0.0
                out /= max(np.linalg.norm(out), 1e-6)
                bow = 0.04 * out if kind == "hand" else 0.08 * out + np.array([0, 0, 0.03])
                X[ts, k] = a[3] + s * (bb[3] - a[3]) + np.sin(np.pi * (ts - a1) / (b0 - a1))[:, None] * bow

        # 5. IK
        q = q_src[0].copy()
        out_q = np.zeros_like(q_src)
        jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
        err, terr = [], []
        Jq = np.zeros((nv - 6, nv))
        Jq[:, 6:] = np.eye(nv - 6)
        for t in range(T):
            for _ in range(args.iters):
                data.qpos[:] = q
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                Js, rs, ws = [], [], []
                mujoco.mj_jacBody(model, data, jp, jr, pelvis)
                Js += [jp.copy(), jr.copy()]
                rs += [q_src[t, :3] - data.xpos[pelvis], quat_err(q_src[t, 3:7], q[3:7])]
                ws += [np.full(3, 1.0), np.full(3, 1.0)]
                for k, (kind, b, lp) in enumerate(LIMBS):
                    bid = model.body(b).id
                    p = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ lp
                    mujoco.mj_jac(model, data, jp, jr, p, bid)
                    Js.append(jp.copy()); rs.append(X[t, k] - p); ws.append(np.full(3, 100.0 if hold_m[t, k] else 30.0))
                Js.append(Jq); rs.append(q_src[t, 7:] - q[7:]); ws.append(np.full(nv - 6, 0.1))
                if t > 0:  # smoothness: joints stay near the previous frame (a knee must not snap straight in one frame)
                    Js.append(Jq); rs.append(out_q[t - 1, 7:] - q[7:]); ws.append(np.full(nv - 6, args.w_smooth))
                J, r, W = np.vstack(Js), np.concatenate(rs), np.concatenate(ws)
                JW = J.T * W
                dq = np.linalg.solve(JW @ J + 1e-3 * np.eye(nv), JW @ r)
                mujoco.mj_integratePos(model, q, dq, 1.0)
                q[7:] = np.clip(q[7:], lo_j, hi_j)
            out_q[t] = q
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            for k, (kind, b, lp) in enumerate(LIMBS):
                bid = model.body(b).id
                e_ = np.linalg.norm(X[t, k] - (data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ lp))
                (err if hold_m[t, k] else terr).append(e_)
        np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=mo["joint_names"], joint_pos=out_q[:, 7:].astype(np.float32),
                 base_pos_w=out_q[:, :3].astype(np.float32), base_quat_w=out_q[:, 3:7].astype(np.float32))
        pin = np.where(hold_m[..., None], X, np.nan).astype(np.float32)
        np.savez(args.out / "motions" / f"{stem}.targets.npz", pin=pin, track=X.astype(np.float32), limbs=np.array([b for _, b, _ in LIMBS]))
        for key in ("terrain_geoms", "terrain_file"):
            shutil.copy(args.data / ter[key], args.out / "terrains" / Path(ter[key]).name)
        tid = len(out_meta["terrains"])
        out_meta["terrains"].append({"terrain_id": tid, "terrain_file": ter["terrain_file"], "terrain_geoms": ter["terrain_geoms"]})
        out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        # output limb speeds and reach durations
        Po = np.zeros((T, 4, 3))
        for t in range(T):
            data.qpos[:] = out_q[t]
            mujoco.mj_kinematics(model, data)
            for k, (_, b, lp) in enumerate(LIMBS):
                bid = model.body(b).id
                Po[t, k] = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ lp
        sp_o = np.linalg.norm(np.diff(Po, axis=0), axis=2).max(0) * fps
        sp_s = np.linalg.norm(np.diff(P, axis=0), axis=2).max(0) * fps
        reach = [(bb[0] - a[1]) / fps for k in (2, 3) for a, bb in zip(holds[k][:-1], holds[k][1:]) if need(a, bb) > 0]
        short = sum(need(a, bb) > bb[0] - a[1] for k in range(4) for a, bb in zip(holds[k][:-1], holds[k][1:]))
        lad = slice(t0, T)
        lad_h = slice(t_start((2, 3)), T)
        dj = np.degrees(np.abs(out_q[:, 7:] - q_src[:, 7:]).max())
        print(f"{stem}: {T} frames @ {fps:.0f}, ladder from {t0} | holds feet {sum(len(holds[k]) for k in (0, 1))} hands {sum(len(holds[k]) for k in (2, 3))}, "
              f"{fixes} coverage fixes ({forced} forced), {cuts} reach cuts, {sum(regrasps)} same-rung regrasps merged, {short} short reaches | ladder frames w/o held foot {int((~m_feet[lad]).sum())}, climb frames w/o held hand {int((~m_hands[lad_h]).sum())} | "
              f"hand reaches {len(reach)}, {min(reach, default=0):.2f}-{max(reach, default=0):.2f} s | "
              f"pin err p50 {np.median(err) * 100:.1f} p95 {np.quantile(err, .95) * 100:.1f} max {np.max(err) * 100:.1f} cm, track err p95 {np.quantile(terr, .95) * 100:.1f} cm | "
              f"peak speed LF RF LH RH {' '.join(f'{v:.1f}' for v in sp_o)} m/s (src {' '.join(f'{v:.1f}' for v in sp_s)}) | "
              f"root shift max {np.linalg.norm(out_q[:, :3] - q_src[:, :3], axis=1).max() * 100:.0f} cm, joint change max {dj:.0f} deg", flush=True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

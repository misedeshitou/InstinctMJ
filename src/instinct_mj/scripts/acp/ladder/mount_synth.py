"""Re-synthesise the mount (floor -> ladder) of the pinned ladder clips in the human order:
stand -> ONE foot steps onto the first rung (hands free) -> both hands reach and grab while the body tilts -> the other foot leaves the
floor (from here on the pinned source climb is kept unchanged). The other foot starts to lift only ``--lift-after`` s after the second
hand holds (v5 lifted it up to 0.45 s before the second grab: no hand on the ladder with one foot already in the air).

    python mount_synth.py --data <rp1_ladder_pin dir> --out <dir> [clip stems ...]

The source clips grab with both hands first and only then step on; that head is replaced.
Per clip (pinned motion + .targets.npz):
  lead foot  = the foot that holds a rung first; second foot = the other one;
  ta         = last frame before the second foot's first rung hold with that foot on the floor (both hands and the lead foot already
               hold at ta) -> the anchor where the source climb is resumed;
  start pose = the source frame 0 (upright standing) translated so its second foot stands where the second foot stands at ta, then
               pushed back (away from the ladder, along out_dir) so the lead foot's horizontal reach to the first rung is at least
               ``--min-step`` m -- the mocap often stood almost under the first rung, stepping onto it like a short hop rather than a
               stair step. The push is capped by feasibility: the whole mount is re-solved at the full push and, if that increases the
               worst pin error (lead foot / hands landing off their target) by more than a small margin over the un-pushed solve, at
               3/4, 1/2, 1/4 of the push instead, keeping the largest that stays within budget (never worse than the un-pushed clip);
               clips that already stood farther than --min-step are left alone. The 0.6 m skip guard below uses the un-pushed distance,
               so the push itself can never cause a skip.
Synthesised frames (``--stand`` s, ``--step`` s, then hands: ``--stagger`` s apart, ``--reach`` s each, ``--settle`` s):
  second foot pinned on the floor all along; lead foot pinned on the floor, then a minimum-jerk step (bowed up / away from the ladder,
  the bow scaling with the step length so a pushed-back step still clears the ladder on the way up) onto its rung pin of ta, then
  pinned; hands kept at the standing pose, then each reaches (min-jerk, bowed towards the body) onto its grip pin of ta, then pinned;
  pelvis position min-jerk from the start pose to ta over step + hands, pelvis rotation (the tilt) only during the hands phase; joints
  referenced by the same interpolation. Whole-body IK per frame (as rp1_ladder_pin), then the residual to the source frame ta is faded
  in over the last ``--fade`` s so the synthesised head ends exactly on frame ta.
Writes motions/<clip>.npz + .targets.npz (pin / track, shifted), terrains, metadata.yaml.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

LIMBS = [("foot", "left_ankle_roll_link", np.array([0.08, 0.0, -0.045])), ("foot", "right_ankle_roll_link", np.array([0.08, 0.0, -0.045])),
         ("hand", "left_wrist_link", np.array([0.10, 0.0, 0.0])), ("hand", "right_wrist_link", np.array([0.10, 0.0, 0.0]))]
NAMES = ("LF", "RF", "LH", "RH")


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def R(q_wxyz):
    return Rotation.from_quat(q_wxyz, scalar_first=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--stand", type=float, default=0.3)
    ap.add_argument("--step", type=float, default=0.8)
    ap.add_argument("--min-step", type=float, default=0.4, help="push the stand point back from the ladder until the lead foot's step "
                     "onto the first rung is at least this far horizontally [m], capped by IK feasibility (see module docstring)")
    ap.add_argument("--err-margin", type=float, default=0.02, help="the pushed-back mount may land this much worse (max pin error, m) "
                     "than the un-pushed one before the push is reduced")
    ap.add_argument("--reach", type=float, default=0.6)
    ap.add_argument("--stagger", type=float, default=0.15)
    ap.add_argument("--settle", type=float, default=0.15)
    ap.add_argument("--fade", type=float, default=0.3)
    ap.add_argument("--lift", type=float, default=0.6, help="seconds the second foot takes to lift off when the source foot hangs")
    ap.add_argument("--lift-after", type=float, default=0.04, help="the second foot lifts this long after the second hand holds [s]")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--swing-knee", type=float, default=60.0, help="extra knee flexion at mid step of the lead leg [deg]")
    ap.add_argument("--swing-hip", type=float, default=40.0, help="extra hip flexion at mid step of the lead leg [deg]")
    args = ap.parse_args()
    meta = yaml.safe_load(open(args.data / "metadata.yaml"))
    model = get_acp_rp1_spec().compile()
    data = mujoco.MjData(model)
    nv = model.nv
    lo_j, hi_j = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    pelvis = model.body(1).id
    bids = [model.body(b).id for _, b, _ in LIMBS]
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    out_meta = {"terrains": [], "motion_files": []}

    def limb_pts(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return np.array([data.xpos[b] + data.xmat[b].reshape(3, 3) @ lp for b, (_, _, lp) in zip(bids, LIMBS)])

    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    Jq = np.zeros((nv - 6, nv))
    Jq[:, 6:] = np.eye(nv - 6)

    def ik(q, root_p, root_q, joints, X, hold):
        for _ in range(args.iters):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            Js, rs, ws = [], [], []
            mujoco.mj_jacBody(model, data, jp, jr, pelvis)
            Js += [jp.copy(), jr.copy()]
            rs += [root_p - data.xpos[pelvis], (R(root_q) * R(q[3:7]).inv()).as_rotvec()]
            ws += [np.full(3, 1.0), np.full(3, 1.0)]
            for k, (b, (_, _, lp)) in enumerate(zip(bids, LIMBS)):
                p = data.xpos[b] + data.xmat[b].reshape(3, 3) @ lp
                mujoco.mj_jac(model, data, jp, jr, p, b)
                Js.append(jp.copy()); rs.append(X[k] - p); ws.append(np.full(3, 100.0 if hold[k] else 30.0))
            Js.append(Jq); rs.append(joints - q[7:]); ws.append(np.full(nv - 6, 0.1))
            J, r, W = np.vstack(Js), np.concatenate(rs), np.concatenate(ws)
            JW = J.T * W
            dq = np.linalg.solve(JW @ J + 1e-3 * np.eye(nv), JW @ r)
            mujoco.mj_integratePos(model, q, dq, 1.0)
            q[7:] = np.clip(q[7:], lo_j, hi_j)
        return q

    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if args.clips and stem not in args.clips:
            continue
        mo = np.load(args.data / e["motion_file"])
        tg = dict(np.load(args.data / "motions" / f"{stem}.targets.npz"))
        fps = float(mo["framerate"])
        q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        T = len(q)
        pin, track = tg["pin"].astype(float), tg["track"].astype(float)
        on_rung = (~np.isnan(pin[..., 0])) & (np.nan_to_num(pin[..., 2]) > 0.06)
        first = [int(np.argmax(on_rung[:, k])) if on_rung[:, k].any() else T for k in range(4)]
        kL = 0 if first[0] <= first[1] else 1
        kS = 1 - kL
        P = np.array([limb_pts(q[t]) for t in range(T)])
        # t_floor: last frame the second foot stands on the floor before its first rung; tall: both hands + lead foot hold.
        # Some sources lift the second foot long before it reaches its rung (it hangs in the air): then ta = tall and the
        # second foot leaves the floor during the final fade into the source frame ta.
        fl = np.where(P[:first[kS], kS, 2] < 0.03)[0]
        t_floor = int(fl[-1]) if len(fl) else 0
        tall = max(first[2], first[3], first[kL]) + 2
        ta = max(t_floor, tall)
        if ta > 5.0 * fps:
            print(f"{stem}: the climb leaves the floor only at {ta / fps:.1f} s (a foot back on the floor mid-climb), skipped")
            continue
        if ta >= first[kS]:
            print(f"{stem}: second foot on its rung before the hands / lead foot hold (first {first}), skipped")
            continue
        # start pose: source frame 0 translated so its second foot stands where the second foot last stood on the floor
        q0_base = q[0].copy()
        F0_base = limb_pts(q0_base)
        hang = ta > t_floor + round(0.2 * fps)  # the source second foot hangs in the air before ta: stand it below its ta position
        G0 = (P[ta, kS] if hang else P[t_floor, kS]).copy(); G0[2] = 0.0
        q0_base[:2] += G0[:2] - F0_base[kS, :2]
        F0_base = limb_pts(q0_base)
        SL0 = F0_base[kL].copy(); SL0[2] = 0.0
        E0 = [track[ta, k] for k in range(4)]  # the pins of ta (lead foot rung, second foot floor, both grips)
        E0[kS] = G0
        out_dir = q[ta, :3] - E0[kL]; out_dir[2] = 0.0; out_dir /= max(np.linalg.norm(out_dir), 1e-6)  # from the ladder towards the body
        d0 = np.linalg.norm((E0[kL] - SL0)[:2])
        if d0 > 0.6:
            print(f"{stem}: lead foot step {d0 * 100:.0f} cm onto the first rung, skipped")
            continue
        target_back = max(0.0, args.min_step - d0)
        # timeline (independent of the push-back)
        ns, na = round(args.stand * fps), round(args.step * fps)
        nh, nst, nse = round(args.reach * fps), round(args.stagger * fps), round(args.settle * fps)
        nb = nst + nh + nse
        N = ns + na + nb  # synthesised frames; frame N-1 plays the role of the source frame ta
        nl = round((args.lift if hang else args.fade) * fps) if ta > t_floor else 0
        N = max(N, ns + na + nst + nh + round(args.lift_after * fps) + nl)  # both hands hold before the second foot lifts
        hand_order = sorted((2, 3), key=lambda k: first[k])
        h_start = {hand_order[0]: ns + na, hand_order[1]: ns + na + nst}
        rot = Slerp([0, 1], Rotation.concatenate([R(q0_base[3:7]), R(q[ta, 3:7])]))  # push-back is translation only, rotation unaffected
        jn = [model.joint(i).name for i in range(1, model.njnt)]
        side = "left" if kL == 0 else "right"
        g_lead = np.array([n.startswith(side) and any(s in n for s in ("hip", "knee", "ankle")) for n in jn])
        g_arm = np.array([any(s in n for s in ("shoulder", "elbow", "wrist")) for n in jn])
        # swing flexion of the lead leg (a step up lifts the knee): knee / hip pitch bent by a sin bump over the step, in the
        # joint's flexion direction (the side of its range away from 0); without it the reference goes straight from the
        # standing leg to the leg on the rung, and when that leg is straight (low first rung) the knee sticks at its limit
        flex = np.zeros(len(jn))
        for i, n in enumerate(jn):
            if g_lead[i] and ("knee" in n or "hip_pitch" in n):
                lo, hi = model.jnt_range[i + 1]
                flex[i] = np.radians(args.swing_knee if "knee" in n else args.swing_hip) * (1.0 if hi > -lo else -1.0)

        def attempt(back):
            """Synthesise the mount with the stand point pushed back by ``back`` m; returns the frames and the resulting pin error."""
            q0 = q0_base.copy()
            G = G0.copy()
            if back > 0:
                q0[:2] += back * out_dir[:2]
                G = G + back * out_dir; G[2] = 0.0
            F0 = limb_pts(q0)
            SL = F0[kL].copy(); SL[2] = 0.0
            E = list(E0); E[kS] = G
            d_step = np.linalg.norm((E[kL] - SL)[:2])
            # the swing bow (lift + push away from the ladder) scales with the step length, so a push-back step still clears the
            # ladder's rails/rungs on the way up instead of keeping the short step's small bow over a longer reach
            bow_z, bow_out = 0.25 * d_step, 0.10 * d_step
            X = np.zeros((N, 4, 3)); hold = np.zeros((N, 4), bool)
            for t in range(N):
                X[t, kS], hold[t, kS] = G, True
                if t < ns:
                    X[t, kL], hold[t, kL] = SL, True
                elif t < ns + na:
                    s = (t - ns + 1) / (na + 1)
                    X[t, kL] = SL + min_jerk(s) * (E[kL] - SL) + np.sin(np.pi * s) * (np.array([0, 0, bow_z]) + bow_out * out_dir)
                else:
                    X[t, kL], hold[t, kL] = E[kL], True
                for k in (2, 3):
                    t0 = h_start[k]
                    if t < t0:
                        X[t, k] = F0[k]
                    elif t < t0 + nh:
                        s = (t - t0 + 1) / (nh + 1)
                        X[t, k] = F0[k] + min_jerk(s) * (E[k] - F0[k]) + np.sin(np.pi * s) * 0.05 * out_dir
                    else:
                        X[t, k], hold[t, k] = E[k], True
            if ta > t_floor:  # the second foot lifts at the end (min-jerk, unpinned) onto the source foot of ta
                hold[N - nl:, kS] = False
                for i, t in enumerate(range(N - nl, N)):
                    X[t, kS] = G + min_jerk((i + 1) / nl) * (P[ta, kS] - G)
            # pelvis / joint references. The pelvis moves towards the ladder during the step (like stepping up a stair; an upright
            # pelvis far from the rung leaves the lead leg straight at its knee limit); the tilt starts late in the step and ends
            # with the hands. Joint references: lead leg over the step (bent knee as at ta), arms over the hands phase, the rest
            # over the whole mount.
            Q = np.zeros((N, q.shape[1]))
            qi = q0.copy()
            for t in range(N):
                sp = min_jerk((t - ns + 1) / (na + nb // 2))
                sr = min_jerk((t - (ns + na // 2) + 1) / (N - ns - na // 2))
                s_lead = min_jerk((t - ns + 1) / na)
                s_arm = min_jerk((t - (ns + na) + 1) / nb)
                s_all = min_jerk((t - ns + 1) / (N - ns))
                sj = np.where(g_lead, s_lead, np.where(g_arm, s_arm, s_all))
                rp = (1 - sp) * q0[:3] + sp * q[ta, :3]
                rq = rot([sr]).as_quat(scalar_first=True)[0]
                jj = (1 - sj) * q0[7:] + sj * q[ta, 7:]
                # flexion rises over the first half of the step and is released only towards the end of the mount (the pelvis
                # reaches its rung-standing height there); a straight-knee reference with a low pelvis traps the IK at the
                # knee-extension singularity
                w_flex = min_jerk((t - ns + 1) / max(1, na // 2)) * (1 - min_jerk((t - (ns + na) + 1) / (N - (ns + na))))
                jj = jj + w_flex * flex
                qi = ik(qi, rp, rq, jj, X[t], hold[t])
                Q[t] = qi
            Po = np.array([limb_pts(Q[t]) for t in range(N)])
            perr = np.linalg.norm(Po - X, axis=2)[hold]
            return {"back": back, "q0": q0, "SL": SL, "E": E, "d_step": d_step, "X": X, "hold": hold, "Q": Q, "perr": perr, "Po": Po}

        base = attempt(0.0)
        base_max = float(base["perr"].max()) if len(base["perr"]) else 0.0
        tol = base_max + args.err_margin
        best = base
        if target_back > 1e-6:
            for frac in (1.0, 0.75, 0.5, 0.25):
                cand = attempt(target_back * frac)
                cand_max = float(cand["perr"].max()) if len(cand["perr"]) else 0.0
                if cand_max <= tol:
                    best = cand
                    break
        q0, SL, E, d_step, X, hold, Q, perr, back = (best[k] for k in ("q0", "SL", "E", "d_step", "X", "hold", "Q", "perr", "back"))
        # fade the residual to the source frame ta in over the last --fade s (root pos, root rot, joints)
        nf = min(N - 1, round(args.fade * fps))
        d_p = q[ta, :3] - Q[-1, :3]
        d_r = (R(q[ta, 3:7]) * R(Q[-1, 3:7]).inv()).as_rotvec()
        d_j = q[ta, 7:] - Q[-1, 7:]
        for i, t in enumerate(range(N - nf, N)):
            w = min_jerk((i + 1) / nf)
            Q[t, :3] += w * d_p
            Q[t, 3:7] = (Rotation.from_rotvec(w * d_r) * R(Q[t, 3:7])).as_quat(scalar_first=True)
            Q[t, 7:] += w * d_j
        new = np.concatenate([Q, q[ta + 1:]], 0)
        pin_new = np.concatenate([np.where(hold[..., None], X, np.nan), pin[ta + 1:]], 0).astype(np.float32)
        track_new = np.concatenate([X, track[ta + 1:]], 0).astype(np.float32)
        np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=mo["joint_names"], joint_pos=new[:, 7:].astype(np.float32),
                 base_pos_w=new[:, :3].astype(np.float32), base_quat_w=new[:, 3:7].astype(np.float32))
        np.savez(args.out / "motions" / f"{stem}.targets.npz", pin=pin_new, track=track_new, limbs=tg["limbs"])
        ter = meta["terrains"][e["terrain_id"]]
        for key in ("terrain_geoms", "terrain_file"):
            shutil.copy(args.data / ter[key], args.out / "terrains" / Path(ter[key]).name)
        tid = len(out_meta["terrains"])
        out_meta["terrains"].append({"terrain_id": tid, "terrain_file": ter["terrain_file"], "terrain_geoms": ter["terrain_geoms"]})
        out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        # report: pin error of the synthesised part (after the chosen push-back), residual faded in, peak limb speed
        sp = np.linalg.norm(np.diff(np.concatenate([np.array([limb_pts(Q[t]) for t in range(N)]), P[ta + 1:ta + 2]], 0), axis=0), axis=2).max(0) * fps
        print(f"{stem}: lead {NAMES[kL]}, hands {NAMES[hand_order[0]]}->{NAMES[hand_order[1]]} | source head 0..{ta} ({ta / fps:.1f} s) -> "
              f"{N} synth frames ({N / fps:.1f} s); total {len(new)} | lead step {d_step * 100:.0f} cm (+{back * 100:.0f} back, target "
              f"+{target_back * 100:.0f}), base err {base_max * 100:.1f} cm -> chosen err {(perr.max() * 100 if len(perr) else 0.0):.1f} cm | "
              f"pin err p95 {(np.quantile(perr, .95) * 100 if len(perr) else 0.0):.1f} max {(perr.max() * 100 if len(perr) else 0.0):.1f} cm | "
              f"residual faded {np.linalg.norm(d_p) * 100:.1f} cm {np.degrees(np.linalg.norm(d_r)):.1f} deg joints "
              f"{np.degrees(np.abs(d_j).max()):.1f} deg | peak speed {' '.join(f'{v:.1f}' for v in sp)} m/s", flush=True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

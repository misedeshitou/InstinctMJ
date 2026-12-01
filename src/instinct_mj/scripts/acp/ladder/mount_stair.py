"""Re-synthesise the mount (floor -> ladder) of pinned ladder clips as a stair step from a standing start (v9):

    walk in, stop, STAND STILL with both feet side by side at a stand distance from the first rung -> both hands reach and grab
    (staggered) -> weight onto the stance foot -> the lead foot steps up onto the first rung like onto a stair step (lift first, then
    forward, then down onto the rung top) -> the body follows -> the other foot leaves the floor from where it stood (its source swing
    onto its first rung re-anchored to the new stand point) -> the pinned source climb, unchanged from there on.

    python mount_stair.py --data <top_synth / pinned dir> --out <dir> [--walk <soma root>] [clip stems ...]

Why: v7 kept the source head: the mocap actor walks into the ladder without stopping and the lead foot lunges ~0.6 m at ~1 m/s onto the
(re-fitted, lower) first rung - the robot "floats" onto the ladder. mount_synth (v5 / mountfix) puts the foot on first and stands almost
under the rung (a 10-17 cm hop).

Per clip (pinned motion + .targets.npz):
  lead foot kL = the foot that holds a rung first, second foot kS; ta = last frame with the second foot on the floor while both hands and
  the lead foot hold (the anchor); t2 = first rung hold of the second foot; t_floor = its last floor frame before.
  Ladder frame from the terrain: rung axis a (horizontal), n = horizontal normal towards the climber, rung step u.
  Stand: lead ball at E_L + d n (E_L = lead pin of ta, d = stand distance), second ball beside it at its source lateral offset (along a);
  the standing pose = source frame 0 turned to face the ladder, moved onto the feet, arms from the last frame of --walk (relaxed).
  Hands: the grips of ta. Reach test from the floor (feet pinned, CoM at --reach-com between the feet centre and the stance CoM); a hand
  that misses by > --reach-tol first grabs a rung below (up to --max-down) and regrips after the step, one hand at a time.
Phases (s): --stand, hands (--reach each, --stagger apart, --settle), --shift (CoM over the stance foot), --step (lead foot: stair path,
  --clear above the rung top), --transfer (CoM between both feet; pelvis towards the source pose of ta, shifted back by the CoM
  difference), regrips (duration grows with the distance, --hand-vmax), then the second foot's source swing ta..t2 re-anchored:
  target = source target + (1 - min_jerk) * (new floor point - source point at ta), stretched to >= --swing-min s (--foot-vmax);
  the synth residual (pelvis, rotation, joints) decays over that swing; blended into the source over --fade s after t2.
IK per frame (warm started): pelvis pose (soft; --w-root-late after the lead foot lands), limb pins (30 free -> 100 held, ramped over
  5 frames), CoM along the rung axis (--w-com, weight onto the stance foot) and the ladder normal (--w-com-n: the hands take the
  fore-aft balance while they hold), joint reference (0.1), soft joint limits at --soft of the range (--w-limit).
Variants: per clip the stand distances --step-dists x the late pelvis weights --w-root-lates are tried in order; the first within
  --max-err / --max-pelvis / --max-limb is kept, else the best; a clip whose best is still beyond --skip-err / --skip-pelvis /
  --skip-limb is left out (the source swing of its second foot does not fit a stand point away from the ladder).
Writes motions/<clip>.npz + .targets.npz (pin / track), terrains, metadata.yaml; prints the variant and one line per clip.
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


def mj(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def R(q_wxyz):
    return Rotation.from_quat(q_wxyz, scalar_first=True)


def yaw_rot(yaw):
    return Rotation.from_euler("z", yaw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--step-dists", default="0.32,0.28,0.24", help="stand distances tried in order: horizontal distance lead ball (standing) -> "
                    "its first-rung pin [m]; per clip the first variant within --max-err / --max-pelvis / --max-limb is kept (else the best)")
    ap.add_argument("--w-root-lates", default="0.3,0.05", help="late pelvis reference weights tried (after the lead foot lands)")
    ap.add_argument("--max-err", type=float, default=0.05)
    ap.add_argument("--max-pelvis", type=float, default=2.5)
    ap.add_argument("--max-limb", type=float, default=3.5)
    ap.add_argument("--skip-err", type=float, default=0.10, help="no variant passes and the best is worse than this (or --skip-pelvis / "
                    "--skip-limb): the clip is left out")
    ap.add_argument("--skip-pelvis", type=float, default=3.0)
    ap.add_argument("--skip-limb", type=float, default=5.0)
    ap.add_argument("--stand", type=float, default=0.5)
    ap.add_argument("--reach", type=float, default=0.6)
    ap.add_argument("--stagger", type=float, default=0.25)
    ap.add_argument("--settle", type=float, default=0.15)
    ap.add_argument("--shift", type=float, default=0.4)
    ap.add_argument("--step", type=float, default=0.7)
    ap.add_argument("--transfer", type=float, default=0.5)
    ap.add_argument("--regrip", type=float, default=0.5)
    ap.add_argument("--fade", type=float, default=0.3)
    ap.add_argument("--reach-com", type=float, default=0.5, help="CoM of the floor reach test: 0 = between the feet, 1 = the stance CoM of the step")
    ap.add_argument("--swing-min", type=float, default=0.5, help="the second foot's swing (source ta..t2, re-anchored) lasts at least this long [s]")
    ap.add_argument("--foot-vmax", type=float, default=1.2, help="peak speed of the second foot's re-anchored swing [m/s]")
    ap.add_argument("--hand-vmax", type=float, default=1.2, help="peak hand speed of a regrip reach [m/s] (its duration grows with the distance)")
    ap.add_argument("--clear", type=float, default=0.06, help="lead ball this far above its landing height before it moves over the rung [m]")
    ap.add_argument("--reach-tol", type=float, default=0.02, help="standing hand miss above which the hand first grabs a lower rung [m]")
    ap.add_argument("--max-down", type=int, default=3)
    ap.add_argument("--com-stance", type=float, default=0.10, help="single support: CoM target this far from the stance ball towards the ladder [m]")
    ap.add_argument("--w-com", type=float, default=10.0, help="CoM weight along the rung axis (lateral)")
    ap.add_argument("--w-com-n", type=float, default=1.0, help="CoM weight along the ladder normal (fore-aft)")
    ap.add_argument("--w-limit", type=float, default=20.0)
    ap.add_argument("--soft", type=float, default=0.9)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--swing-knee", type=float, default=50.0, help="extra knee flexion at mid step of the lead leg [deg]")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--walk", type=Path, help="soma dataset root of the walk prepend_walk puts in front: the standing arms (shoulders, "
                    "elbows, wrists) are taken from its last frame (the source frame 0 often holds the arms out towards the ladder)")
    ap.add_argument("--walk-clip", default="walk_forward_stop_003__A024")
    ap.add_argument("--swing-hip", type=float, default=35.0, help="extra hip flexion at mid step of the lead leg [deg]")
    args = ap.parse_args()
    meta = yaml.safe_load(open(args.data / "metadata.yaml"))
    model = get_acp_rp1_spec().compile()
    data = mujoco.MjData(model)
    nv = model.nv
    lo_j, hi_j = model.jnt_range[1:, 0].copy(), model.jnt_range[1:, 1].copy()
    mid_j, half_j = (lo_j + hi_j) / 2, (hi_j - lo_j) / 2
    pelvis = model.body(1).id
    bids = [model.body(b).id for _, b, _ in LIMBS]
    jn = [model.joint(i).name for i in range(1, model.njnt)]
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    out_meta = {"terrains": [], "motion_files": []}
    total_mass = float(model.body_subtreemass[pelvis])
    arm_idx, arm_q = [], None
    if args.walk is not None:
        import glob
        wf = (glob.glob(str(args.walk / "*" / f"{args.walk_clip}.npz")) + glob.glob(str(args.walk / f"{args.walk_clip}.npz")))[0]
        wd = np.load(wf)
        wn = [str(x) for x in wd["joint_names"]]
        for i, nm in enumerate(jn):
            if any(k in nm for k in ("shoulder", "elbow", "wrist")):
                src = nm if nm in wn else nm.replace("_wrist_joint", "_wrist_roll_joint")
                if src in wn:
                    arm_idx.append(i)
        arm_q = np.array([wd["dof_pos"][-1, wn.index(jn[i] if jn[i] in wn else jn[i].replace("_wrist_joint", "_wrist_roll_joint"))] for i in arm_idx])

    def limb_pts(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return np.array([data.xpos[b] + data.xmat[b].reshape(3, 3) @ lp for b, (_, _, lp) in zip(bids, LIMBS)])

    def com_of(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        return data.subtree_com[pelvis].copy()

    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    jc = np.zeros((3, nv))
    Jq = np.zeros((nv - 6, nv))
    Jq[:, 6:] = np.eye(nv - 6)

    COM_AX = {"M": np.eye(2)}

    def ik(q, root_p, root_q, joints, X, w_limb, com=None, w_root=1.0):
        for _ in range(args.iters):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            Js, rs, ws = [], [], []
            mujoco.mj_jacBody(model, data, jp, jr, pelvis)
            Js += [jp.copy(), jr.copy()]
            rs += [root_p - data.xpos[pelvis], (R(root_q) * R(q[3:7]).inv()).as_rotvec()]
            ws += [np.full(3, w_root), np.full(3, w_root)]
            for k, (b, (_, _, lp)) in enumerate(zip(bids, LIMBS)):
                if w_limb[k] <= 0:
                    continue
                p = data.xpos[b] + data.xmat[b].reshape(3, 3) @ lp
                mujoco.mj_jac(model, data, jp, jr, p, b)
                Js.append(jp.copy()); rs.append(X[k] - p); ws.append(np.full(3, w_limb[k]))
            if com is not None:
                mujoco.mj_jacSubtreeCom(model, data, jc, pelvis)
                # rows along the rung axis (lateral: weight onto the stance foot, --w-com) and the ladder normal (fore-aft: the hands
                # take that balance while they hold, --w-com-n)
                Mc = COM_AX["M"]
                Js.append(Mc @ jc[:2]); rs.append(Mc @ (com[:2] - data.subtree_com[pelvis][:2])); ws.append(np.array([args.w_com, args.w_com_n]))
            Js.append(Jq); rs.append(joints - q[7:]); ws.append(np.full(nv - 6, 0.1))
            if args.w_limit > 0:  # soft limits: pull back joints beyond --soft of their half range
                x = (q[7:] - mid_j) / half_j
                over = np.abs(x) > args.soft
                if over.any():
                    tgt = mid_j + np.sign(x) * args.soft * half_j
                    Js.append(Jq[over]); rs.append((tgt - q[7:])[over]); ws.append(np.full(int(over.sum()), args.w_limit))
            J, r, W = np.vstack(Js), np.concatenate(rs), np.concatenate(ws)
            JW = J.T * W
            dq = np.linalg.solve(JW @ J + 1e-3 * np.eye(nv), JW @ r)
            mujoco.mj_integratePos(model, q, dq, 1.0)
            q[7:] = np.clip(q[7:], lo_j, hi_j)
        return q

    side_flex = {}
    for i, n in enumerate(jn):
        if "knee" in n or "hip_pitch" in n:
            lo, hi = model.jnt_range[i + 1]
            side_flex[i] = 1.0 if hi > -lo else -1.0

    def process(e, step_dist, w_root_late, save):
        """one clip with the given stand distance / late pelvis weight; save: write the clip and print its line; returns the metrics"""
        stem = Path(e["motion_file"]).stem
        mo = np.load(args.data / e["motion_file"])
        tg = dict(np.load(args.data / "motions" / f"{stem}.targets.npz"))
        fps = float(mo["framerate"])
        q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        T = len(q)
        pin, track = tg["pin"].astype(float), tg["track"].astype(float)
        ter = meta["terrains"][e["terrain_id"]]
        geoms = yaml.safe_load(open(args.data / ter["terrain_geoms"]))
        on_rung = (~np.isnan(pin[..., 0])) & (np.nan_to_num(pin[..., 2]) > 0.06)
        first = [int(np.argmax(on_rung[:, k])) if on_rung[:, k].any() else T for k in range(4)]
        kL = 0 if first[0] <= first[1] else 1
        kS = 1 - kL
        P = np.array([limb_pts(q[t]) for t in range(T)])
        fl = np.where(P[:first[kS], kS, 2] < 0.03)[0]
        t_floor = int(fl[-1]) if len(fl) else 0
        tall = max(first[2], first[3], first[kL]) + 2
        ta = max(t_floor, tall)
        t2 = first[kS]
        if ta > 5.0 * fps or ta >= t2:
            if save:
                print(f"{stem}: unusable source head (ta {ta}, first {first}), skipped", flush=True)
            return None
        # ladder frame from the rungs (cylinders)
        rungs = sorted([g for g in geoms if g["type"] == "cylinder"], key=lambda g: g["pos"][2])
        C = np.array([g["pos"] for g in rungs], float)
        a = R(np.array(rungs[0]["quat"], float)).apply([0, 0, 1.0]); a[2] = 0.0; a /= np.linalg.norm(a)
        n = np.array([-a[1], a[0], 0.0])
        if n[:2] @ (q[0, :2] - C[0, :2]) < 0:
            n = -n
        COM_AX["M"] = np.stack([a[:2], n[:2]])
        du = np.diff(C, axis=0)
        u_step = np.median(du, axis=0)  # one rung up the ladder
        E = [track[ta, k].copy() for k in range(4)]
        E_L = E[kL]
        G_src = P[ta, kS].copy() if ta > t_floor + round(0.2 * fps) else P[t_floor, kS].copy()
        z_ball = float(P[0, :2, 2].mean())
        lat_S = (G_src - E_L) @ a
        SL = E_L.copy(); SL[:2] = E_L[:2] + step_dist * n[:2]; SL[2] = z_ball
        G = SL + lat_S * a; G[2] = z_ball
        com_stand = (SL + G) / 2
        com_stance = G + args.com_stance * (-n)
        com_mid = G + 0.5 * (E_L - G)  # after the lead step: between the stance foot and the lead foot
        # standing pose: source frame 0 facing the ladder (-n), feet centre onto (SL + G) / 2
        q0 = q[0].copy()
        F0 = limb_pts(q0)
        fwd0 = R(q0[3:7]).apply([1.0, 0, 0]); yaw0 = np.arctan2(fwd0[1], fwd0[0])
        yaw_t = np.arctan2(-n[1], -n[0])
        rz = yaw_rot(yaw_t - yaw0)
        mid0 = F0[:2].mean(0)
        q0[:3] = mid0 + rz.apply(q0[:3] - mid0)
        q0[3:7] = (rz * R(q0[3:7])).as_quat(scalar_first=True)
        F0 = limb_pts(q0)
        q0[:2] += ((SL + G) / 2)[:2] - F0[:2, :2].mean(0)
        if arm_q is not None:
            q0[7 + np.array(arm_idx)] = arm_q  # relaxed arms of the walk's end
        F0 = limb_pts(q0)
        Xs = F0.copy(); Xs[kL], Xs[kS] = SL, G
        q0 = ik(q0, q0[:3], q0[3:7], q0[7:], Xs, [100, 100, 0, 0], com=(SL + G) / 2)
        F0 = limb_pts(q0)
        H0 = F0[2:].copy()

        # timeline
        ns, nh, nst, nse = (round(x * fps) for x in (args.stand, args.reach, args.stagger, args.settle))
        nw, na, ntr, nrg = (round(x * fps) for x in (args.shift, args.step, args.transfer, args.regrip))
        hand_order = sorted((2, 3), key=lambda k: first[k])
        h_start = {hand_order[0]: ns, hand_order[1]: ns + nst}
        t_hands = ns + nst + nh + nse
        t_sh, t_st, t_tr = t_hands, t_hands + nw, t_hands + nw + na  # shift / step / transfer starts
        t_end0 = t_tr + ntr

        # hand grips reachable from the floor? (feet pinned, CoM at --reach-com between the feet centre and the stance CoM of the step)
        def stand_reach(Hg):
            qq = q0.copy()
            X = F0.copy(); X[2:] = Hg
            # torso may lean: pelvis rotation reference = halfway to the source pose of ta, position free-ish
            rq = Slerp([0, 1], Rotation.concatenate([R(q0[3:7]), R(q[ta, 3:7])]))([0.5]).as_quat(scalar_first=True)[0]
            for _ in range(3):
                qq = ik(qq, q0[:3], rq, q0[7:], X, [100, 100, 60, 60], com=com_stand + args.reach_com * (com_stance - com_stand), w_root=0.2)
            return qq, np.linalg.norm(limb_pts(qq)[2:] - Hg, axis=1)

        # per hand: the highest grip (ta grip, then 1..--max-down rungs below it) reached within --reach-tol, else the best one
        cands = []
        for d_ in range(args.max_down + 1):
            g_ = np.array(E[2:]) - d_ * u_step
            cands.append(stand_reach(g_)[1])
        cands = np.array(cands)  # (down, hand)
        down = [0, 0]
        for i in range(2):
            ok = np.where(cands[:, i] <= args.reach_tol)[0]
            down[i] = int(ok[0]) if len(ok) else int(np.argmin(cands[:, i]))
        grip0 = np.array([E[2 + i] - down[i] * u_step for i in range(2)])
        _, miss = stand_reach(grip0)
        regrips = [k for k in hand_order if down[k - 2] > 0]
        nrg_k = {k: max(nrg, round(1.875 * np.linalg.norm(E[k] - grip0[k - 2]) / args.hand_vmax * fps)) for k in regrips}
        rg_start, t_ = {}, t_end0
        for k in regrips:
            rg_start[k] = t_; t_ += nrg_k[k] + nse
        N = t_
        # second-foot swing re-anchor after ta (source frames ta+1 .. t2 + fade); the source swing ta..t2 is time-stretched to at
        # least --swing-min s (and the extra distance to the new stand point at --foot-vmax)
        nf = round(args.fade * fps)
        t_post_end = min(T - 1, t2 + nf)
        d_extra = float(np.linalg.norm((G - track[ta, kS])[:2]))
        M = max(t2 - ta, round(args.swing_min * fps), round(1.875 * (d_extra + float(np.linalg.norm(track[t2, kS] - track[ta, kS]))) / args.foot_vmax * fps))
        t_src = list(np.linspace(ta, t2, M + 1)[1:]) + list(range(t2 + 1, t_post_end + 1))

        def samp(arr, tf):
            i0 = int(np.floor(tf)); i1 = min(i0 + 1, T - 1); w_ = tf - i0
            return (1 - w_) * arr[i0] + w_ * arr[i1]

        def samp_q(tf):
            i0 = int(np.floor(tf)); i1 = min(i0 + 1, T - 1); w_ = tf - i0
            out = (1 - w_) * q[i0] + w_ * q[i1]
            out[3:7] = Slerp([0, 1], Rotation.concatenate([R(q[i0, 3:7]), R(q[i1, 3:7])]))([w_]).as_quat(scalar_first=True)[0]
            return out

        def samp_pin(tf):
            return pin[int(round(tf))]

        X = np.zeros((N, 4, 3)); hold = np.zeros((N, 4), bool)
        for t in range(N):
            X[t, kS], hold[t, kS] = G, True
            if t < t_st:
                X[t, kL], hold[t, kL] = SL, True
            elif t < t_tr:
                s = (t - t_st + 1) / (na + 1)
                hpos = mj((s - 0.2) / 0.8)
                vz = mj(s / 0.6)
                z = SL[2] + vz * (E_L[2] + args.clear - SL[2]) - args.clear * mj((s - 0.7) / 0.3)
                X[t, kL] = SL + hpos * (E_L - SL); X[t, kL, 2] = z
            else:
                X[t, kL], hold[t, kL] = E_L, True
            for k in (2, 3):
                t0 = h_start[k]
                tgt0 = grip0[k - 2]
                if t < t0:
                    X[t, k] = H0[k - 2]
                elif t < t0 + nh:
                    s = (t - t0 + 1) / (nh + 1)
                    X[t, k] = H0[k - 2] + mj(s) * (tgt0 - H0[k - 2]) + np.sin(np.pi * s) * 0.05 * n
                else:
                    X[t, k], hold[t, k] = tgt0, True
        for k in regrips:  # after the transfer: move up to the grip of ta, one hand at a time (the other holds)
            t0 = rg_start[k]
            for t in range(t0, N):
                s = (t - t0 + 1) / (nrg_k[k] + 1)
                if t < t0 + nrg_k[k]:
                    X[t, k] = grip0[k - 2] + mj(s) * (E[k] - grip0[k - 2]) + np.sin(np.pi * s) * 0.06 * n
                    hold[t, k] = False
                else:
                    X[t, k], hold[t, k] = E[k], True

        # limb weights ramp over 5 frames when a hold starts / ends (a step 30 -> 100 makes the IK jump)
        wts = np.zeros((N, 4))
        for k in range(4):
            r_ = 1.0 if hold[0, k] else 0.0
            for t in range(N):
                r_ = min(1.0, r_ + 0.2) if hold[t, k] else max(0.0, r_ - 0.2)
                wts[t, k] = 30.0 + 70.0 * r_
        # pelvis / CoM / joint references
        Rq = Slerp([0, 1], Rotation.concatenate([R(q0[3:7]), R(q[ta, 3:7])]))
        flex = np.zeros(len(jn))
        side = "left" if kL == 0 else "right"
        for i, nm in side_flex.items():
            if jn[i].startswith(side):
                flex[i] = np.radians(args.swing_knee if "knee" in jn[i] else args.swing_hip) * nm
        com_ta = com_of(q[ta])
        back = np.zeros(3); back[:2] = (com_mid - com_ta)[:2]  # the source of ta stands further in (its second foot often already up)
        p_stand = q0[:3].copy()
        Q = np.zeros((N, q.shape[1]))
        qi = q0.copy()
        com_t = np.zeros((N, 3))
        for t in range(N):
            # CoM: between the feet -> over the stance foot (shift) -> held there over the step -> between both feet (transfer); the
            # rest of the way to the source (CoM / pelvis of ta) is made up during the second foot's swing (post offsets)
            if t < t_sh:
                c = com_stand
            elif t < t_st:
                c = com_stand + mj((t - t_sh + 1) / nw) * (com_stance - com_stand)
            elif t < t_tr:
                c = com_stance
            else:
                c = com_stance + mj((t - t_tr + 1) / ntr) * (com_mid - com_stance)
            com_t[t] = c
            sp = mj((t - t_st - na // 2 + 1) / (na // 2 + ntr))  # pelvis travels up / forward from mid step through the transfer
            rp = (1 - sp) * p_stand + sp * (q[ta, :3] + back)
            rp[:2] += (c - com_stand)[:2] * (1 - sp)  # the pelvis follows the CoM shift while on the floor
            sr = mj((t - h_start[hand_order[0]] + 1) / (t_end0 - h_start[hand_order[0]]))
            rq = Rq([sr]).as_quat(scalar_first=True)[0]
            sj = mj((t - ns + 1) / (t_end0 - ns))
            jj = (1 - sj) * q0[7:] + sj * q[ta, 7:]
            w_flex = np.sin(np.pi * np.clip((t - t_st + 1) / (na + ntr // 2), 0, 1))
            jj = jj + w_flex * flex
            # from the lead foot's landing on, the pelvis reference (the source pose of ta, often with the second foot already up and
            # the pelvis high) is only a hint: the feet on their pins and the hands decide (--w-root-late)
            wr = 0.3 if t < t_tr else w_root_late
            qi = ik(qi, rp, rq, jj, X[t], wts[t], com=c, w_root=wr)
            Q[t] = qi
        Po = np.array([limb_pts(Q[t]) for t in range(N)])
        perr = np.linalg.norm(Po - X, axis=2)[hold]
        # post: frames ta+1 .. t_post_end, second foot re-anchored; IK from the source with the source pins of the other limbs
        # 3-D offset from the source second-foot target at ta (some sources already lift that foot before ta: it hangs in the air there)
        dG = G - track[ta, kS]
        post = []
        qi = Q[-1].copy()
        Xp_all = []
        # the synth ends near (not exactly at) the source pose of ta: its residual (root pos / rot, joints) is carried into the post
        # references and decays with the second foot's swing, so the post IK starts where the synth ends
        o_p = Q[-1, :3] - q[ta, :3]
        o_r = (R(Q[-1, 3:7]) * R(q[ta, 3:7]).inv()).as_rotvec()
        o_j = Q[-1, 7:] - q[ta, 7:]
        Pp_all = []
        for i, tf in enumerate(t_src):
            s = mj((i + 1) / M) if i < M else 1.0
            qs = samp_q(tf)
            Xp = samp(track, tf).copy()
            Xp[kS] = Xp[kS] + (1 - s) * dG
            ps = samp_pin(tf)
            wl = [100.0 if not np.isnan(ps[k, 0]) else 30.0 for k in range(4)]
            wl[kS] = 100.0
            rp_ = qs[:3] + (1 - s) * o_p
            rq_ = (Rotation.from_rotvec((1 - s) * o_r) * R(qs[3:7])).as_quat(scalar_first=True)
            qi = ik(qi, rp_, rq_, qs[7:] + (1 - s) * o_j, Xp, wl, w_root=0.3)
            post.append(qi.copy()); Xp_all.append(Xp); Pp_all.append(ps.copy())
        post = np.array(post)
        # fade the post IK back into the source over the last nf frames; fade the synth end onto Q-ta continuity (it ends at the ta-like pose)
        for i, tf in enumerate(t_src):
            w = mj((i - M + 1) / max(1, nf)) if i >= M else 0.0
            if w > 0:
                t = int(tf)
                post[i, :3] = (1 - w) * post[i, :3] + w * q[t, :3]
                post[i, 3:7] = Slerp([0, 1], Rotation.concatenate([R(post[i, 3:7]), R(q[t, 3:7])]))([w]).as_quat(scalar_first=True)[0]
                post[i, 7:] = (1 - w) * post[i, 7:] + w * q[t, 7:]
        new = np.concatenate([Q, post, q[t_post_end + 1:]], 0)
        pin_post = np.array(Pp_all) if Pp_all else pin[:0].copy()
        trk_post = np.array(Xp_all) if Xp_all else track[:0].copy()
        if len(Xp_all):
            trk_post[:, kS] = np.array(Xp_all)[:, kS]
            m_ = ~np.isnan(pin_post[:, kS, 0])
            pin_post[m_, kS] = trk_post[m_, kS]
        pin_new = np.concatenate([np.where(hold[..., None], X, np.nan), pin_post, pin[t_post_end + 1:]], 0).astype(np.float32)
        track_new = np.concatenate([X, trk_post, track[t_post_end + 1:]], 0).astype(np.float32)
        if save:
            np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=mo["joint_names"], joint_pos=new[:, 7:].astype(np.float32),
                     base_pos_w=new[:, :3].astype(np.float32), base_quat_w=new[:, 3:7].astype(np.float32))
            np.savez(args.out / "motions" / f"{stem}.targets.npz", pin=pin_new, track=track_new, limbs=tg["limbs"])
            for key in ("terrain_geoms", "terrain_file"):
                shutil.copy(args.data / ter[key], args.out / "terrains" / Path(ter[key]).name)
            tid = len(out_meta["terrains"])
            out_meta["terrains"].append({"terrain_id": tid, "terrain_file": ter["terrain_file"], "terrain_geoms": ter["terrain_geoms"]})
            out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        # report
        Pn = np.array([limb_pts(new[t]) for t in range(min(len(new), N + len(post) + 1))])
        vlim = np.linalg.norm(np.diff(Pn, axis=0), axis=2).max(0) * fps
        vp = np.linalg.norm(np.diff(new[:N + len(post) + 1, :3], axis=0), axis=1).max() * fps
        cm_err = []
        for t in range(t_st, t_tr):
            cm_err.append(np.linalg.norm(com_of(Q[t])[:2] - G[:2]))
        jump = np.abs(np.diff(new[:, 7:], axis=0)).max() * fps
        if args.debug and save:
            vpel = np.linalg.norm(np.diff(new[:, :3], axis=0), axis=1) * fps
            vj = np.abs(np.diff(new[:, 7:], axis=0)).max(1) * fps
            bounds = dict(hands=ns, shift=t_sh, step=t_st, transfer=t_tr, regrip=t_end0, post=N, t2=N + M - 1, src=N + len(post))
            for nm_, arr in (("pelvis m/s", vpel), ("joint deg/s", np.degrees(vj))):
                top = np.argsort(arr)[::-1][:5]
                print(f"   {nm_}: " + " ".join(f"{int(f)}:{arr[f]:.1f}" for f in sorted(top)), "| phases", bounds)
            Pe = np.array([limb_pts(Q[t]) for t in range(N)])
            err = np.linalg.norm(Pe - X, axis=2) * hold
            bad = np.where(err.max(1) > 0.05)[0]
            if len(bad):
                print(f"   synth frames with a held limb > 5 cm off: {bad[0]}..{bad[-1]} ({len(bad)}), limbs {[NAMES[k] for k in range(4) if (err[bad, k] > 0.05).any()]}")
        xlim = (np.abs((new[:N, 7:] - mid_j) / half_j) > args.soft).sum()
        if save:
            print(f"{stem}: lead {NAMES[kL]} | rung1 top {E_L[2]:.2f} m, stand {step_dist:.2f} m (source head 0..{ta} = {ta / fps:.1f} s, "
                  f"second foot moved {np.linalg.norm(dG[:2]) * 100:.0f} cm, swing {t2 - ta} -> {M} frames) | hands {NAMES[hand_order[0]]}->{NAMES[hand_order[1]]} miss "
                  f"{miss[0] * 100:.1f}/{miss[1] * 100:.1f} cm down {down} | synth {N / fps:.1f} s + post {len(post) / fps:.1f} s, total "
                  f"{len(new) / fps:.1f} s | pin err p95 {np.quantile(perr, .95) * 100:.1f} max {perr.max() * 100:.1f} cm | CoM-stance during step "
                  f"max {max(cm_err) * 100:.1f} cm | peak limb speed {' '.join(f'{v:.1f}' for v in vlim)} pelvis {vp:.2f} m/s | max joint speed "
                  f"{np.degrees(jump):.0f} deg/s | soft-limit frames {xlim}", flush=True)
        return dict(err=float(perr.max()), vp=float(vp), vl=float(vlim.max()))

    variants = [(float(sd), float(wr)) for sd in args.step_dists.split(",") for wr in args.w_root_lates.split(",")]
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if args.clips and stem not in args.clips:
            continue
        best, chosen = None, None
        for sd, wr in variants:
            m_ = process(e, sd, wr, False)
            if m_ is None:
                break
            ok_ = m_["err"] <= args.max_err and m_["vp"] <= args.max_pelvis and m_["vl"] <= args.max_limb
            score = m_["err"] * 10 + max(0.0, m_["vp"] - args.max_pelvis) + max(0.0, m_["vl"] - args.max_limb)
            if ok_:
                chosen = (sd, wr, m_, True)
                break
            if best is None or score < best[0]:
                best = (score, sd, wr, m_)
        if chosen is None and best is None:
            process(e, variants[0][0], variants[0][1], True)
            continue
        if chosen is None:
            chosen = (best[1], best[2], best[3], False)
            m_ = chosen[2]
            if m_["err"] > args.skip_err or m_["vp"] > args.skip_pelvis or m_["vl"] > args.skip_limb:
                print(f"{stem}: mount infeasible in every variant (best: stand {chosen[0]:.2f} m, max err {m_['err'] * 100:.1f} cm, pelvis "
                      f"{m_['vp']:.2f} m/s, limb {m_['vl']:.2f} m/s), skipped", flush=True)
                continue
        print(f"   variant: stand {chosen[0]:.2f} m, late pelvis weight {chosen[1]:.2f} ({'ok' if chosen[3] else 'BEST OF FAILED'}: "
              f"max err {chosen[2]['err'] * 100:.1f} cm, pelvis {chosen[2]['vp']:.2f} m/s, limb {chosen[2]['vl']:.2f} m/s)", flush=True)
        process(e, chosen[0], chosen[1], True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

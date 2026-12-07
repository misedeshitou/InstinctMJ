"""Top platform + the step-over onto it, synthesised like climbing stairs (v10; replaces top_synth.py, whose reference is a soma
*descent* played backwards on a vertical ladder and turned back upright about the platform edge: that rigid turn dragged the pelvis
27-61 cm, the trunk bent 63-76 deg, the "through" references turned 155 deg on the platform - analysis 2026-12-02).

    python top_stair.py --data <extend_climb dir> --out <dir> [--walk <soma root>] [clip stems ...]

Per clip (extend_climb output: pinned climb + .targets.npz, ladder terrain with rungs well above the last foot hold):
1. Cut tc: a foot F1 has landed on rung K, the other foot F2 holds K-1 (preferred) or K-2, at least one hand holds; the highest such K.
   Platform top zP = top of rung K+1 (the platform takes the place of the next rung: the step onto it is one rung spacing high);
   rungs K+1.. removed, rails extended --rail-ext m above the platform, platform front face --edge m behind the rung line at zP.
2. Climb hand holds on removed rungs (frames <= tc) move onto the rail at the same height (inner, climber side, --rail-off), the free
   hand paths around them shifted with min-jerk ramps; those frames are re-solved (whole-body IK, source pose as the reference).
3. Synthesised top (whole-body IK per frame, warm started from the climb):
     a hand free at tc finishes its reach | the hands move up the rails one at a time (lower grip first) to a grip along the rail
     above the platform | F2 steps to rung K (beside F1) | F1 steps K -> platform | F1's hand lets go | F2 steps K -> platform beside
     it | F2's hand lets go, the body straightens up | F1, F2 step --fwd forward (away from the edge) | stand.
   Every foot step: CoM onto the stance foot along the rung axis (ramped in over --shift, out over --settle), then a stair swing
   (height first, forward delayed, --clear above the landing, straight down); the swinging foot firms up over the last 40 % of the
   swing and its sole levels over the swing (platform). References: pelvis = support-feet centre + an offset ramped from the climb's to
   the standing one (from the last frame of --walk; half by F2's swing, the rest by the last release); pelvis rotation slerps to
   upright with the climb's heading; joints ramp to the standing pose (+ knee / hip flexion bumps on a swinging leg); CoM fore-aft weak
   while a hand holds (the hands balance on the ladder), firm once both have let go.
Variants: the rail grip (--grip-variants <along the rail above the platform>:<max reach over the platform>) is tried in order per clip;
   the first within --max-err / --max-pelvis / --max-limb is kept, else the best; a clip beyond --skip-* in every variant is left out.
Writes motions/<clip>.npz + .targets.npz (pin / track), terrains (geoms yaml + stl), metadata.yaml; one line per clip.
"""
from __future__ import annotations

import argparse
import glob
import math
import shutil
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation, Slerp

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

LIMBS = [("foot", "left_ankle_roll_link", np.array([0.08, 0.0, -0.045])), ("foot", "right_ankle_roll_link", np.array([0.08, 0.0, -0.045])),
         ("hand", "left_wrist_link", np.array([0.10, 0.0, 0.0])), ("hand", "right_wrist_link", np.array([0.10, 0.0, 0.0]))]
NAMES = ("LF", "RF", "LH", "RH")
R_RUNG = 0.02


def mj(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def R(q_wxyz):
    return Rotation.from_quat(q_wxyz, scalar_first=True)


def write_stl(geoms, path):
    meshes = []
    for g in geoms:
        tf, mq = np.eye(4), np.zeros(9)
        mujoco.mju_quat2Mat(mq, np.array(g["quat"], float))
        tf[:3, :3], tf[:3, 3] = mq.reshape(3, 3), g["pos"]
        mesh = trimesh.creation.box(extents=2 * np.array(g["size"])) if g["type"] == "box" else trimesh.creation.cylinder(g["size"][0], 2 * g["size"][1], sections=16)
        mesh.apply_transform(tf)
        meshes.append(mesh)
    trimesh.util.concatenate(meshes).export(path)


def runs_of(pin_k):
    """hold runs (start, end) of one limb: consecutive non-nan pins that stay within 2 cm of the run's first pin"""
    out, t, T = [], 0, len(pin_k)
    while t < T:
        if np.isnan(pin_k[t, 0]):
            t += 1
            continue
        i = t
        while t < T and not np.isnan(pin_k[t, 0]) and np.linalg.norm(pin_k[t] - pin_k[i]) < 0.02:
            t += 1
        out.append((i, t))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--walk", type=Path, default=Path("/data/miku/miku_lib/raw_datasets/boneseed_soma_rp1_50hz/rp1_soma_uniform_seed_nomirror_50hz"))
    ap.add_argument("--walk-clip", default="walk_forward_stop_003__A024")
    ap.add_argument("--edge", type=float, default=0.10, help="platform front face behind the rung line at the platform height [m]")
    ap.add_argument("--depth", type=float, default=1.6)
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--rail-ext", type=float, default=1.0, help="rails this far above the platform (along the ladder) [m]")
    ap.add_argument("--rail-off", type=float, default=0.05, help="rail grip: offset from the rail axis inwards and towards the climber [m]")
    ap.add_argument("--land-in", type=float, default=0.20, help="foot ball this far behind the platform edge when it lands [m]")
    ap.add_argument("--fwd", type=float, default=0.30, help="the final step away from the edge [m]")
    ap.add_argument("--foot-lift", type=float, default=0.006)
    ap.add_argument("--settle-cut", type=float, default=0.02, help="cut at least this long after F1 lands on rung K [s]")
    ap.add_argument("--shift", type=float, default=0.3)
    ap.add_argument("--swing-rung", type=float, default=0.6)
    ap.add_argument("--swing-plat", type=float, default=0.8)
    ap.add_argument("--settle", type=float, default=0.2)
    ap.add_argument("--release", type=float, default=0.6)
    ap.add_argument("--stagger", type=float, default=0.25)
    ap.add_argument("--fwd-swing", type=float, default=0.55)
    ap.add_argument("--stand-end", type=float, default=0.8)
    ap.add_argument("--clear", type=float, default=0.08)
    ap.add_argument("--fwd-lift", type=float, default=0.06)
    ap.add_argument("--w-com", type=float, default=10.0)
    ap.add_argument("--w-com-n-hold", type=float, default=1.0)
    ap.add_argument("--w-com-n-free", type=float, default=10.0)
    ap.add_argument("--w-foot-rot", type=float, default=20.0)
    ap.add_argument("--w-limit", type=float, default=20.0)
    ap.add_argument("--soft", type=float, default=0.9)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--swing-knee", type=float, default=50.0)
    ap.add_argument("--swing-hip", type=float, default=35.0)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--grip-variants", default="0.7:9,0.9:9,0.5:9,0.7:0.45,0.7:0.25", help="rail regrips tried in order, <along the rail above "
                    "the platform [m]>:<max reach over the platform [m]>; per clip the first within --max-err / --max-pelvis / --max-limb is kept")
    ap.add_argument("--max-err", type=float, default=0.05)
    ap.add_argument("--max-pelvis", type=float, default=2.5)
    ap.add_argument("--max-limb", type=float, default=3.5)
    ap.add_argument("--skip-err", type=float, default=0.10)
    ap.add_argument("--skip-pelvis", type=float, default=3.0)
    ap.add_argument("--skip-limb", type=float, default=5.0)
    ap.add_argument("--regrip", type=float, default=0.5)
    ap.add_argument("--resolve-pad", type=float, default=0.3, help="re-solve the climb frames from this long before the first moved hand hold")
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

    def limb_pts(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return np.array([data.xpos[b] + data.xmat[b].reshape(3, 3) @ lp for b, (_, _, lp) in zip(bids, LIMBS)])

    def com_of(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        return data.subtree_com[pelvis].copy()

    jp, jr, jc = np.zeros((3, nv)), np.zeros((3, nv)), np.zeros((3, nv))
    Jq = np.zeros((nv - 6, nv))
    Jq[:, 6:] = np.eye(nv - 6)
    COM_AX = {"M": np.eye(2)}

    def ik(q, root_p, root_q, joints, X, w_limb, com=None, w_com=(0.0, 0.0), w_root=0.3, foot_rot=None, w_frot=(0.0, 0.0)):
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
                if k < 2 and foot_rot is not None and w_frot[k] > 0:
                    rs.append((foot_rot * Rotation.from_matrix(data.xmat[b].reshape(3, 3)).inv()).as_rotvec())
                    Js.append(jr.copy()); ws.append(np.full(3, w_frot[k]))
            if com is not None and (w_com[0] > 0 or w_com[1] > 0):
                mujoco.mj_jacSubtreeCom(model, data, jc, pelvis)
                Mc = COM_AX["M"]
                Js.append(Mc @ jc[:2]); rs.append(Mc @ (com[:2] - data.subtree_com[pelvis][:2])); ws.append(np.array(w_com, float))
            Js.append(Jq); rs.append(joints - q[7:]); ws.append(np.full(nv - 6, 0.1))
            if args.w_limit > 0:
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

    # standing pose (last frame of the walk): joints, pelvis above the feet, hands relative to the pelvis
    wf = (glob.glob(str(args.walk / "*" / f"{args.walk_clip}.npz")) + glob.glob(str(args.walk / f"{args.walk_clip}.npz")))[0]
    wd = np.load(wf)
    wn = [str(x) for x in wd["joint_names"]]
    stand_j = np.array([wd["dof_pos"][-1, wn.index(n if n in wn else n.replace("_wrist_joint", "_wrist_roll_joint"))] for n in jn])
    qs = np.zeros(model.nq); qs[3] = 1.0; qs[7:] = stand_j
    Fs = limb_pts(qs)
    foot_mid_s = Fs[:2].mean(0)
    qs[2] -= foot_mid_s[2]  # feet balls at z = 0
    Fs = limb_pts(qs)
    stand_off = qs[:3] - Fs[:2].mean(0)  # pelvis - feet-ball centre (pelvis frame = world, heading +x)
    hand_rel = Fs[2:] - qs[:3]  # hands relative to the pelvis, heading +x
    z_ball = 0.0  # ball point height of a flat foot standing on a surface (qs is built with it at 0)
    side_flex = {}
    for i, n in enumerate(jn):
        if "knee" in n or "hip_pitch" in n:
            lo, hi = model.jnt_range[i + 1]
            side_flex[i] = (1.0 if hi > -lo else -1.0, "knee" in n, n.startswith("left"))

    def process(e, grip_h, grip_fwd, save):
        """one clip with the given rail regrip height / reach limit; save: write it and print its line; returns the metrics"""
        stem = Path(e["motion_file"]).stem
        mo = np.load(args.data / e["motion_file"])
        tg = dict(np.load(args.data / "motions" / f"{stem}.targets.npz"))
        fps = float(mo["framerate"])
        q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        T = len(q)
        pin, track = tg["pin"].astype(float).copy(), tg["track"].astype(float).copy()
        ter = meta["terrains"][e["terrain_id"]]
        geoms = yaml.safe_load(open(args.data / ter["terrain_geoms"]))
        rung_g = sorted([g for g in geoms if g["type"] == "cylinder"], key=lambda g: g["pos"][2])
        rail_i = [i for i, g in enumerate(geoms[1:], 1) if g["type"] == "box" and g["size"][0] < 0.05]
        RP = np.array([g["pos"] for g in rung_g], float)
        half = float(rung_g[0]["size"][1])
        slope = np.polyfit(RP[:, 2], RP[:, :2], 1)
        along = np.array([slope[0, 0], slope[0, 1], 1.0]); along /= np.linalg.norm(along)
        lat = R(np.array(rung_g[0]["quat"], float)).as_matrix()[:, 2]
        lat = lat - (lat @ along) * along; lat /= np.linalg.norm(lat)
        dirh = np.array([slope[0, 0], slope[0, 1], 0.0])
        dirh = dirh / np.linalg.norm(dirh) if np.linalg.norm(dirh) > 1e-6 else -np.array([*(q[0, :2] - RP[0, :2]), 0.0]) / np.linalg.norm(q[0, :2] - RP[0, :2])
        nvec = -dirh  # horizontal, towards the climber
        lat_h = np.array([lat[0], lat[1], 0.0]); lat_h /= np.linalg.norm(lat_h)
        COM_AX["M"] = np.stack([lat_h[:2], nvec[:2]])
        heading = math.atan2(dirh[1], dirh[0])
        R_head = Rotation.from_euler("z", heading)

        def line_at(z):
            return np.array([slope[0, 0] * z + slope[1, 0], slope[0, 1] * z + slope[1, 1], z])

        def rung_of(p):
            return int(np.argmin(np.linalg.norm(RP - p, axis=1)))

        # 1. cut: F1 has landed on rung K, F2 holds K-1 / K-2, at least one hand holds (prefer the highest K, then both hands)
        P = np.array([limb_pts(q[t]) for t in range(T)])
        nset = max(1, round(args.settle_cut * fps))
        best = None
        for k1 in (0, 1):
            k2 = 1 - k1
            for i, j in runs_of(pin[:, k1]):
                if pin[i, k1, 2] < 0.06:
                    continue
                K = rung_of(pin[i, k1] - np.array([0, 0, R_RUNG + args.foot_lift]))
                if K + 1 >= len(RP):
                    continue
                for t in range(min(i + nset, j - 1), min(j, T)):
                    if np.isnan(pin[t, k2, 0]) or np.isnan(pin[t, 2:, 0]).all():
                        continue
                    if rung_of(pin[t, k2] - np.array([0, 0, R_RUNG + args.foot_lift])) not in (K - 1, K - 2):
                        continue
                    k2r = rung_of(pin[t, k2] - np.array([0, 0, R_RUNG + args.foot_lift]))
                    key = (int(k2r == K - 1), K, int((~np.isnan(pin[t, 2:, 0])).sum()), -t)  # F2 one rung below first (a one-rung step)
                    if best is None or key > best[4]:
                        best = (t, k1, k2, K, key)
        if best is None:
            if save:
                print(f"{stem}: no frame with one foot on a rung K, the other on K-1 / K-2 and a hand holding, skipped", flush=True)
            return None
        tc, F1, F2, K, _ = best
        zP = float(RP[K + 1, 2] + R_RUNG)
        E = line_at(RP[K + 1, 2]); E[2] = zP
        u_face = float(E[:2] @ dirh[:2]) + args.edge

        # 2. hand holds on removed rungs (<= tc) -> rails at the same height
        def rail_grip(p):
            side = 1.0 if (p - line_at(p[2])) @ lat > 0 else -1.0
            c = line_at(p[2]) + side * (half + 0.03) * lat
            ax = along
            c = c + ((p - c) @ ax) * ax  # nearest point on the rail axis
            return c - side * args.rail_off * lat + args.rail_off * nvec

        t_rt = tc + 1
        n_moved = 0
        for k in (2, 3):
            nan0 = np.isnan(pin[:, k, 0]).copy()
            for i, j in runs_of(pin[:tc + 1, k]):
                if rung_of(pin[i, k]) < K + 1:
                    continue
                g = rail_grip(pin[i, k])
                off = g - pin[i, k]
                jj = min(j, T)
                pin[i:jj, k] = g
                track[i:jj, k] = g
                a_ = i - 1
                while a_ >= 0 and nan0[a_]:
                    a_ -= 1
                ts_ = np.arange(a_ + 1, i)
                if len(ts_):
                    track[ts_, k] += mj((ts_ - a_) / (i - a_))[:, None] * off
                b_ = jj
                while b_ < T and nan0[b_]:
                    b_ += 1
                ts_ = np.arange(jj, min(b_, T))
                if len(ts_):
                    track[ts_, k] += (1 - mj((ts_ - jj + 1) / (b_ - jj + 1)))[:, None] * off
                t_rt = min(t_rt, a_ + 1)
                n_moved += 1
        Qc = q[:tc + 1].copy()
        if n_moved:
            t0 = max(1, t_rt - round(args.resolve_pad * fps))
            qi = q[t0 - 1].copy()
            for t in range(t0, tc + 1):
                held = ~np.isnan(pin[t, :, 0])
                qi = ik(qi, q[t, :3], q[t, 3:7], q[t, 7:], track[t], np.where(held, 100.0, 30.0), w_root=1.0)
                # ramp in over the first frames so the re-solve starts on the source
                w = mj((t - t0 + 1) / max(1, round(0.2 * fps)))
                Qc[t] = q[t] if w <= 0 else qi
                if w < 1:
                    Qc[t, :3] = (1 - w) * q[t, :3] + w * qi[:3]
                    Qc[t, 3:7] = Slerp([0, 1], Rotation.concatenate([R(q[t, 3:7]), R(qi[3:7])]))([w]).as_quat(scalar_first=True)[0]
                    Qc[t, 7:] = (1 - w) * q[t, 7:] + w * qi[7:]
                    qi = Qc[t].copy()

        # 3. the synthesised top
        X1, X2 = pin[tc, F1].copy(), pin[tc, F2].copy()
        H = pin[tc, 2:].copy()
        Pc = limb_pts(Qc[tc])
        hreach = {}  # free hand at tc -> (start point, frames of the reach)
        for k in (2, 3):
            if not np.isnan(H[k - 2, 0]):
                continue
            nxt = [i for i, j in runs_of(pin[:, k]) if i > tc]
            g = pin[nxt[0], k].copy() if nxt else Pc[k].copy()
            if rung_of(g) >= K + 1 or not nxt:
                g = rail_grip(g)
            H[k - 2] = g
            hreach[k] = (Pc[k].copy(), max(round(0.3 * fps), round(1.875 * float(np.linalg.norm(g - Pc[k])) / 1.0 * fps)))
        P2K = X1 + ((X2 - X1) @ lat) * lat  # F2 on rung K, beside F1

        def plat_pt(x_lat_src, u_in):
            lat_c = (x_lat_src - E) @ lat_h
            p = E + lat_c * lat_h
            p[:2] = p[:2] + (u_face + u_in - float(p[:2] @ dirh[:2])) * dirh[:2]
            p[2] = zP + z_ball
            return p

        L1, L2 = plat_pt(X1, args.land_in), plat_pt(X2, args.land_in)
        L1f, L2f = plat_pt(X1, args.land_in + args.fwd), plat_pt(X2, args.land_in + args.fwd)
        nsh, nsr, nsp, nse = (round(x * fps) for x in (args.shift, args.swing_rung, args.swing_plat, args.settle))
        nrl, nstg, nfw, nend = (round(x * fps) for x in (args.release, args.stagger, args.fwd_swing, args.stand_end))
        # phases: (foot, from, to, stance foot, shift start, swing start, swing end, kind)
        # hands up the rails first (one at a time, the lower grip first) to --grip-h above the platform, unless already there
        t = max([v[1] for v in hreach.values()], default=0)
        regrip = {}
        H_pre = H.copy()  # grips before the regrips
        for k in sorted((2, 3), key=lambda k_: H[k_ - 2, 2]):
            g_side = H[k - 2] if (H[k - 2] - line_at(H[k - 2][2])) @ lat != 0 else Pc[k]
            side = 1.0 if (g_side - line_at(g_side[2])) @ lat > 0 else -1.0
            g_al = min(grip_h, grip_fwd / max(1e-3, float(np.linalg.norm(along[:2]))))  # not further than --grip-fwd over the platform
            zg = zP + g_al * along[2]
            tgt = rail_grip(line_at(zg) + side * (half + 0.03) * lat)
            if H[k - 2, 2] > zg - 0.10 and abs(np.linalg.norm(H[k - 2] - tgt)) < 0.15:
                continue
            nrg = max(round(args.regrip * fps), round(1.875 * float(np.linalg.norm(tgt - H[k - 2])) / 1.0 * fps))
            regrip[k] = (t, t + nrg, H[k - 2].copy(), tgt)
            H[k - 2] = tgt
            t += nrg + round(0.1 * fps)
        steps = []
        for foot, p0, p1, kind, nsw in ((F2, X2, P2K, "rung", nsr), (F1, X1, L1, "plat", nsp), (F2, P2K, L2, "plat", nsp)):
            steps.append((foot, p0, p1, t, t + nsh, t + nsh + nsw, kind))
            t += nsh + nsw + nse
        t_rel = steps[1][5] + nse
        rel = {2 + F1: t_rel, 2 + F2: steps[2][5] + nse}  # F1's hand lets go once F1 stands on the platform, the other once F2 does
        t = max(t, rel[2 + F2] + nrl)
        t_fwd = t
        for foot, p0, p1 in ((F1, L1, L1f), (F2, L2, L2f)):
            steps.append((foot, p0, p1, t, t + nsh, t + nsh + nfw, "fwd"))
            t += nsh + nfw + nse // 2
        N = t + nend

        def stair(p0, p1, s, clear):
            hpos = mj((s - 0.2) / 0.8)
            vz = mj(s / 0.6)
            z = p0[2] + vz * (max(p1[2], p0[2]) + clear - p0[2]) - (max(p1[2], p0[2]) + clear - p1[2]) * mj((s - 0.7) / 0.3)
            x = p0 + hpos * (p1 - p0)
            x[2] = z
            return x

        def walk_step(p0, p1, s, lift):
            x = p0 + mj(s) * (p1 - p0)
            x[2] = p0[2] + mj(s) * (p1[2] - p0[2]) + lift * np.sin(np.pi * np.clip(s, 0, 1))
            return x

        X = np.zeros((N, 4, 3)); hold = np.zeros((N, 4), bool)
        foot_pos = {F1: X1.copy(), F2: X2.copy()}
        on_plat = np.zeros((N, 2), bool)
        stance = np.full(N, -1)
        swinging = np.full(N, -1)
        wfoot = np.full((N, 2), 100.0)
        wrot = np.zeros((N, 2))
        for t in range(N):
            for k in (0, 1):
                X[t, k], hold[t, k] = foot_pos[k], True
            for foot, p0, p1, ts, tw0, tw1, kind in steps:
                if ts <= t < tw1:
                    stance[t] = 1 - foot
                if tw0 <= t < tw1:
                    s = (t - tw0 + 1) / (tw1 - tw0 + 1)
                    X[t, foot] = stair(p0, p1, s, args.clear) if kind in ("rung", "plat") else walk_step(p0, p1, s, args.fwd_lift)
                    hold[t, foot] = False
                    swinging[t] = foot
                    wfoot[t, foot] = 30.0 + 70.0 * mj((s - 0.6) / 0.4)
                    if kind != "rung":
                        wrot[t, foot] = args.w_foot_rot * mj(s / 0.8)  # the sole levels over the swing, not just before the landing
                elif t == tw1:
                    foot_pos[foot] = p1.copy()
                    X[t, foot], hold[t, foot] = p1, True
            for k in (0, 1):
                on_plat[t, k] = hold[t, k] and abs(X[t, k, 2] - (zP + z_ball)) < 0.02
                if on_plat[t, k]:
                    wrot[t, k] = args.w_foot_rot
        # hands: hold H until their release, then swing to the relaxed standing position (relative to the pelvis reference)
        # pelvis reference: support centre + offset ramped climb -> standing
        def support_mid(t):
            return 0.5 * (X[t, 0] + X[t, 1])

        o_climb = Qc[tc, :3] - 0.5 * (X1 + X2)
        o_stand = R_head.apply(stand_off)
        t_up0, t_s2, t_up1 = steps[1][4], steps[2][4], rel[2 + F2] + nrl  # straighten up: half by F2's swing, the rest by the last release
        Rq = Slerp([0, 1], Rotation.concatenate([R(Qc[tc, 3:7]), R_head]))
        com_w = np.zeros((N, 2))
        com_t = np.zeros((N, 3))
        Qs = np.zeros((N, q.shape[1]))
        Xh = np.zeros((N, 2, 3))
        qi = Qc[tc].copy()
        rp_prev = None
        for t in range(N):
            sup = support_mid(t)
            a = 0.5 * mj((t - t_up0) / (t_s2 - t_up0)) + 0.5 * mj((t - t_s2) / (t_up1 - t_s2))
            rp = sup + (1 - a) * o_climb + a * o_stand
            rq = Rq([mj((t - steps[0][3]) / (t_up1 - steps[0][3]))]).as_quat(scalar_first=True)[0]
            # hands
            whand = [0.0, 0.0]
            for k in (2, 3):
                tr0 = rel[k]
                relaxed = rp + R_head.apply(hand_rel[k - 2])
                whand[k - 2] = 100.0
                if k in regrip and regrip[k][0] <= t < regrip[k][1]:
                    t0_, t1_, g0_, g1_ = regrip[k]
                    s = (t - t0_ + 1) / (t1_ - t0_ + 1)
                    X[t, k] = g0_ + mj(s) * (g1_ - g0_) + np.sin(np.pi * s) * 0.06 * nvec
                    whand[k - 2] = 30.0 + 70.0 * mj((s - 0.6) / 0.4)
                elif k in hreach and t < hreach[k][1]:
                    s = (t + 1) / (hreach[k][1] + 1)
                    X[t, k] = hreach[k][0] + mj(s) * (H_pre[k - 2] - hreach[k][0]) + np.sin(np.pi * s) * 0.05 * nvec
                    whand[k - 2] = 30.0 + 70.0 * mj((s - 0.8) / 0.2)
                elif t < tr0:
                    X[t, k], hold[t, k] = (H_pre[k - 2] if (k in regrip and t < regrip[k][0]) else H[k - 2]), True
                elif t < tr0 + nrl:
                    s = (t - tr0 + 1) / (nrl + 1)
                    X[t, k] = H[k - 2] + mj(s) * (relaxed - H[k - 2]) + np.sin(np.pi * s) * 0.05 * nvec
                    whand[k - 2] = 10.0 + 90.0 * (1 - mj(s / 0.3))
                else:
                    X[t, k] = relaxed
                    whand[k - 2] = 10.0
            hands_held = hold[t, 2:].any()
            # CoM: over the stance foot along the rung axis while one foot swings (and during its shift), between the feet otherwise
            # lam: 0 -> 1 over a step's shift, 1 over its swing, 1 -> 0 over the settle after its landing (continuous)
            c = sup
            for foot_, p0_, p1_, ts0, tw0_, tw1_, kind_ in steps:
                if ts0 <= t < tw1_ + nse:
                    if t < tw0_:
                        lam = mj((t - ts0 + 1) / max(1, tw0_ - ts0))
                    elif t < tw1_:
                        lam = 1.0
                    else:
                        lam = 1.0 - mj((t - tw1_ + 1) / max(1, nse))
                    xs = X[t, 1 - foot_]
                    c = sup + lam * ((xs - sup) @ lat_h) * lat_h  # lateral only; fore-aft from the support centre
                    break
            if not hands_held:
                c = c + 0.0 * nvec
            com_t[t] = c
            # fore-aft CoM weight: weak while a hand holds, firm once both have let go (ramped over the last release)
            r_last = max(rel.values())
            wn_ = args.w_com_n_hold + (args.w_com_n_free - args.w_com_n_hold) * mj((t - r_last) / max(1, nrl))
            jj = (1 - a) * Qc[tc, 7:] + a * stand_j
            if swinging[t] >= 0:
                ts = next(s_ for s_ in steps if s_[4] <= t < s_[5])
                s = (t - ts[4] + 1) / (ts[5] - ts[4] + 1)
                bump = np.sin(np.pi * s) * (1.0 if ts[6] != "fwd" else 0.3)
                for i, (sg, is_knee, is_left) in side_flex.items():
                    if is_left == (swinging[t] == 0):
                        jj[i] += bump * np.radians(args.swing_knee if is_knee else args.swing_hip) * sg
            wl = np.array([wfoot[t, 0], wfoot[t, 1], whand[0], whand[1]])
            wfr = (wrot[t, 0], wrot[t, 1])
            qi = ik(qi, rp, rq, jj, X[t], wl, com=c, w_com=(args.w_com, wn_), w_root=0.3, foot_rot=R_head, w_frot=wfr)
            Qs[t] = qi
        Po = np.array([limb_pts(Qs[t]) for t in range(N)])
        perr = np.linalg.norm(Po - X, axis=2)[hold]
        new = np.concatenate([Qc[:tc + 1], Qs], 0)
        pin_new = np.concatenate([pin[:tc + 1], np.where(hold[..., None], X, np.nan)], 0).astype(np.float32)
        track_new = np.concatenate([track[:tc + 1], X], 0).astype(np.float32)
        if save:
            # terrain: rungs up to K, rails up to zP + rail_ext (fix_rails rebuilds them along the rungs to 2 * pos z), platform block
            ng = [geoms[0]] + [g for g in rung_g[:K + 1]]
            top_z = zP + args.rail_ext * along[2]
            for i in rail_i:
                g2 = dict(geoms[i]); g2["pos"] = [float(geoms[i]["pos"][0]), float(geoms[i]["pos"][1]), round(float(top_z) / 2, 5)]
                ng.append(g2)
            cxy = E[:2] + (u_face - float(E[:2] @ dirh[:2]) + args.depth / 2) * dirh[:2]
            qy = Rotation.from_euler("z", heading).as_quat(scalar_first=True)
            ng.append({"type": "box", "pos": [round(float(cxy[0]), 5), round(float(cxy[1]), 5), round(zP / 2, 5)], "quat": [round(float(x), 6) for x in qy],
                       "size": [float(args.depth) / 2, float(args.width) / 2, round(zP / 2, 5)]})
            name = Path(ter["terrain_geoms"]).name
            with open(args.out / "terrains" / name, "w") as fh:
                yaml.safe_dump(ng, fh, sort_keys=False)
            write_stl(ng, args.out / "terrains" / name.replace(".geoms.yaml", ".stl"))
            np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=mo["joint_names"], joint_pos=new[:, 7:].astype(np.float32),
                     base_pos_w=new[:, :3].astype(np.float32), base_quat_w=new[:, 3:7].astype(np.float32))
            tg["pin"], tg["track"] = pin_new, track_new
            np.savez(args.out / "motions" / f"{stem}.targets.npz", **tg)
            tid = len(out_meta["terrains"])
            out_meta["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{name.replace('.geoms.yaml', '.stl')}", "terrain_geoms": f"terrains/{name}"})
            out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        # report
        n_rep = min(len(new), tc + 1 + N)
        seg = new[max(0, tc - 25):n_rep]
        vp = np.linalg.norm(np.diff(seg[:, :3], axis=0), axis=1).max() * fps
        Pn = np.array([limb_pts(x) for x in seg])
        vl = np.linalg.norm(np.diff(Pn, axis=0), axis=2).max(0) * fps
        vj = np.degrees(np.abs(np.diff(seg[:, 7:], axis=0)).max()) * fps
        tilt = np.degrees(np.arccos(np.clip(R(seg[:, 3:7]).apply([0, 0, 1])[:, 2], -1, 1)))
        st1 = float(np.linalg.norm((L1 - X1)[:2])), float(L1[2] - X1[2])
        if args.debug and save:
            vpel = np.linalg.norm(np.diff(Qs[:, :3], axis=0), axis=1) * fps
            vjs = np.degrees(np.abs(np.diff(Qs[:, 7:], axis=0)).max(1)) * fps
            bounds = {f"{k_}:{NAMES[s_[0]]}": (s_[3], s_[4], s_[5]) for k_, s_ in enumerate(steps)}
            bounds.update(release=rel, fwd=t_fwd, end=N)
            for nm_, arr in (("pelvis m/s", vpel), ("joint deg/s", vjs)):
                top = np.argsort(arr)[::-1][:6]
                print(f"   {nm_}: " + " ".join(f"{int(f)}:{arr[f]:.1f}" for f in sorted(top)), "| phases", bounds)
            for f in sorted(np.argsort(vjs)[::-1][:3]):
                dj_ = np.degrees(np.abs(Qs[f + 1, 7:] - Qs[f, 7:])) * fps
                print(f"   frame {f}: " + ", ".join(f"{jn[i]} {dj_[i]:.0f}" for i in np.argsort(dj_)[::-1][:3]))
            err = np.linalg.norm(Po - X, axis=2) * hold
            for k_ in range(4):
                bad = np.where(err[:, k_] > 0.05)[0]
                if len(bad):
                    print(f"   {NAMES[k_]} held > 5 cm off: {bad[0]}..{bad[-1]} ({len(bad)} f, max {err[:, k_].max() * 100:.0f} cm)")
        if save:
            print(f"{stem}: cut {tc}/{T} (F1 {NAMES[F1]} on rung {K}, F2 on {rung_of(X2 - np.array([0, 0, R_RUNG + args.foot_lift]))}), platform z {zP:.2f}, hand holds moved to rails {n_moved} | top "
                  f"{N / fps:.1f} s, step onto the platform {st1[0] * 100:.0f} cm fwd / {st1[1] * 100:.0f} cm up | pin err p95 "
                  f"{np.quantile(perr, .95) * 100:.1f} max {perr.max() * 100:.1f} cm | trunk tilt max {tilt.max():.0f} deg, end {tilt[-1]:.0f} deg | "
                  f"peak speed limbs {' '.join(f'{v:.1f}' for v in vl)} pelvis {vp:.2f} m/s, joints {vj:.0f} deg/s", flush=True)
        return dict(err=float(perr.max()), vp=float(vp), vl=float(vl.max()))

    variants = [tuple(float(x) for x in v.split(":")) for v in args.grip_variants.split(",")]
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if args.clips and stem not in args.clips and not any(c in stem for c in args.clips):
            continue
        best, chosen = None, None
        for gh, gf in variants:
            m_ = process(e, gh, gf, False)
            if m_ is None:
                break
            ok_ = m_["err"] <= args.max_err and m_["vp"] <= args.max_pelvis and m_["vl"] <= args.max_limb
            score = m_["err"] * 10 + max(0.0, m_["vp"] - args.max_pelvis) + max(0.0, m_["vl"] - args.max_limb)
            if ok_:
                chosen = (gh, gf, m_, True)
                break
            if best is None or score < best[0]:
                best = (score, gh, gf, m_)
        if chosen is None and best is None:
            process(e, variants[0][0], variants[0][1], True)
            continue
        if chosen is None:
            chosen = (best[1], best[2], best[3], False)
            m_ = chosen[2]
            if m_["err"] > args.skip_err or m_["vp"] > args.skip_pelvis or m_["vl"] > args.skip_limb:
                print(f"{stem}: step-over infeasible in every variant (best: grip {chosen[0]:.2f} m / reach {chosen[1]:.2f} m, max err "
                      f"{m_['err'] * 100:.1f} cm, pelvis {m_['vp']:.2f} m/s, limb {m_['vl']:.2f} m/s), skipped", flush=True)
                continue
        print(f"   variant: grip {chosen[0]:.2f} m along the rail, reach limit {chosen[1]:.2f} m ({'ok' if chosen[3] else 'BEST OF FAILED'}: "
              f"max err {chosen[2]['err'] * 100:.1f} cm, pelvis {chosen[2]['vp']:.2f} m/s, limb {chosen[2]['vl']:.2f} m/s)", flush=True)
        process(e, chosen[0], chosen[1], True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

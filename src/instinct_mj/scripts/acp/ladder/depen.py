"""Remove robot-vs-ladder penetration from finished ladder clips (motion npz + .targets.npz + terrain geoms), keeping the hand / foot holds.

    python depen.py --data <dataset dir> --out <dir> [clip stems ...]

Per frame, whole-body damped least squares (warm-started from the previous corrected frame), starting from the clip pose:
  * limb targets: the pinned hand / foot points of .targets.npz on hold frames (weight 100), else the clip's own limb points (weight 10);
  * pose: pelvis position / rotation and joints pulled to the clip pose (weights 3 / 3 / 0.3), so the motion changes only where needed;
  * non-penetration: for every robot collision capsule within ``--margin`` of a ladder geom (rungs and rails; mj_geomDistance gives the
    witness points), a one-sided residual pushing the capsule surface out to ``--clear`` along the separating normal (weight 300).
    The contact links (wrist on a hand hold, ankle_roll on a foot hold) are exempt from their own held rung only: a gripping hand /
    a standing foot touches it by design (the grip point sits 6 cm from the axis, the sole on top).
Then the per-frame correction (dq) is smoothed in time (Gaussian, ``--smooth`` s) only over frames that needed correcting (+ padding),
re-solved once with the smoothed pose as the start, and checked again.
Report per clip: body penetration before / after, hand / foot pin error, max root / joint change, peak joint speed change.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

LIMBS = [("left_ankle_roll_link", np.array([0.08, 0.0, -0.045])), ("right_ankle_roll_link", np.array([0.08, 0.0, -0.045])),
         ("left_wrist_link", np.array([0.10, 0.0, 0.0])), ("right_wrist_link", np.array([0.10, 0.0, 0.0]))]
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}


def min_jerk_(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def R(q):
    return Rotation.from_quat(q, scalar_first=True)


def traj_solve(m, Q0, before, after, rows_fn, w_acc=(2000.0, 500.0, 300.0), iters=8, lam=1e-3):
    """Whole-window IK (Gauss-Newton over all frames at once): rows_fn(i, q) -> (J, r, W) per frame, plus a penalty on the
    acceleration (second difference per frame) of the pelvis position / rotation / joints (w_acc); ``before`` / ``after`` = the 2 fixed
    poses on each side (continuity at both ends of the window)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    nv = m.nv
    n = len(Q0)
    Q = Q0.copy()
    nb_, na_ = len(before), len(after)
    wvec = np.concatenate([np.full(3, w_acc[0]), np.full(3, w_acc[1]), np.full(nv - 6, w_acc[2])])
    blk = np.arange(nv)
    ii0, jj0 = np.meshgrid(blk, blk, indexing="ij")
    lo_j, hi_j = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    for _ in range(iters):
        gb = np.zeros(n * nv)
        ri, ci, vals = [], [], []
        for t in range(n):
            J, r, W = rows_fn(t, Q[t])
            JW = J.T * W
            gb[t * nv:(t + 1) * nv] = JW @ r
            ri.append((ii0 + t * nv).ravel()); ci.append((jj0 + t * nv).ravel()); vals.append((JW @ J + lam * np.eye(nv)).ravel())
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(ri), np.concatenate(ci))), shape=(n * nv, n * nv))
        aq = np.concatenate([before, Q, after])
        Rs = [R(x[3:7]) for x in aq]
        Dr, Dc, Dv, a0 = [], [], [], []
        k = 0
        for f1 in range(1, len(aq) - 1):
            f0, f2 = f1 - 1, f1 + 1
            if not any(0 <= f - nb_ < n for f in (f0, f1, f2)):
                continue
            acc = np.zeros(nv)
            acc[:3] = aq[f0, :3] - 2 * aq[f1, :3] + aq[f2, :3]
            acc[3:6] = (Rs[f2] * Rs[f1].inv()).as_rotvec() - (Rs[f1] * Rs[f0].inv()).as_rotvec()
            acc[6:] = aq[f0, 7:] - 2 * aq[f1, 7:] + aq[f2, 7:]
            a0.append(acc)
            for f, c in ((f0, 1.0), (f1, -2.0), (f2, 1.0)):
                wt = f - nb_
                if not 0 <= wt < n:
                    continue
                B = np.eye(nv) * c
                B[3:6, 3:6] = c * Rs[f].as_matrix()  # local angular increment -> world rotation vector
                i_, j_ = np.nonzero(B)
                Dr.append(i_ + k * nv); Dc.append(j_ + wt * nv); Dv.append(B[i_, j_])
            k += 1
        D = sp.csr_matrix((np.concatenate(Dv), (np.concatenate(Dr), np.concatenate(Dc))), shape=(k * nv, n * nv))
        Wa = sp.diags(np.tile(wvec, k))
        A = A + D.T @ Wa @ D
        g = gb - D.T @ (Wa @ np.concatenate(a0))
        dx = spl.spsolve(A.tocsc(), g)
        for t in range(n):
            mujoco.mj_integratePos(m, Q[t], dx[t * nv:(t + 1) * nv], 1.0)
            Q[t, 7:] = np.clip(Q[t, 7:], lo_j, hi_j)
        if np.abs(dx).max() < 1e-4:
            break
    return Q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--clear", type=float, default=0.01, help="target clearance of the body from the ladder [m]")
    ap.add_argument("--margin", type=float, default=0.04, help="capsules closer than this get a constraint row")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--step", type=float, default=0.05, help="max |dq| per IK iteration [rad / m]")
    ap.add_argument("--smooth", type=float, default=0.12, help="temporal smoothing of the correction [s]")
    ap.add_argument("--pad", type=float, default=0.2, help="the corrected windows extend this far around penetrating frames [s]")
    ap.add_argument("--w-root", type=float, default=20.0, help="weight of the pelvis pose (keeps the correction in the legs)")
    ap.add_argument("--max-root-spike", type=float, default=0.03, help="pelvis off the line through its neighbours by more than this [m]")
    ap.add_argument("--max-speed", type=float, default=1000.0, help="joint speed above which a frame step is an IK branch flip [deg/s]")
    ap.add_argument("--max-jump", type=float, default=8.0, help="a joint correction deviating more than this from its neighbours' "
                    "mean is a one-frame IK branch flip and is re-solved [deg]")
    ap.add_argument("--traj-rounds", type=int, default=2, help="pass 8 rounds (0: off)")
    ap.add_argument("--limit-w", type=float, default=50.0, help="weight of the soft joint-limit rows (0: off)")
    ap.add_argument("--acc-pelvis", type=float, default=0.004, help="pass 8: pelvis second difference threshold [m / frame^2] (10 m/s^2)")
    ap.add_argument("--acc-joint", type=float, default=2.5, help="pass 8: joint second difference threshold [deg / frame^2]")
    ap.add_argument("--acc-weight", default="2000,500,300", help="pass 8: acceleration penalty of pelvis position, rotation, joints")
    args = ap.parse_args()
    meta = yaml.safe_load(open(args.data / "metadata.yaml"))
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    out_meta = {"terrains": [], "motion_files": []}
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if args.clips and not any(c in stem for c in args.clips):
            continue
        ter = meta["terrains"][e["terrain_id"]]
        geoms = yaml.safe_load(open(args.data / ter["terrain_geoms"]))
        spec = get_acp_rp1_spec()
        for i, g in enumerate(geoms[1:]):
            spec.worldbody.add_geom(name=f"lad{i}", type=TYPES[g["type"]], pos=g["pos"], quat=g["quat"],
                                    size=list(g["size"]) + [0] * (3 - len(g["size"])), contype=0, conaffinity=0)
        m = spec.compile()
        d = mujoco.MjData(m)
        nv = m.nv
        lo_j, hi_j = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
        pelvis = m.body(1).id
        lad = [m.geom(f"lad{i}").id for i in range(len(geoms) - 1)]
        rob = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] != 0]
        bids = [m.body(b).id for b, _ in LIMBS]
        mo = np.load(args.data / e["motion_file"])
        tf = args.data / "motions" / f"{stem}.targets.npz"
        tg = dict(np.load(tf))
        names = [m.joint(j).name for j in range(1, m.njnt)]
        cols = [list(mo["joint_names"]).index(n) for n in names]
        fps = float(mo["framerate"])
        Q0 = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"][:, cols]], 1).astype(float)
        T = len(Q0)
        pin = tg["pin"].astype(float)
        hold = ~np.isnan(pin[..., 0])

        # ladder frame: lateral axis (rungs), along-ladder axis (rails), plane normal towards the climber
        rung_ids = [l for l in lad if m.geom_type[l] == mujoco.mjtGeom.mjGEOM_CYLINDER]
        rail_ids = [l for l in lad if l not in rung_ids and m.geom_size[l][0] < 0.05]  # thin boxes
        block_ids = [l for l in lad if l not in rung_ids and l not in rail_ids]  # a top platform block
        d.qpos[:] = Q0[0]
        mujoco.mj_kinematics(m, d)
        lat = d.geom_xmat[rung_ids[0]].reshape(3, 3)[:, 2].copy()
        along = d.geom_xmat[rail_ids[0]].reshape(3, 3)[:, 2].copy()
        n_in = np.cross(lat, along)
        n_in /= np.linalg.norm(n_in)
        centre = d.geom_xpos[rung_ids[0]].copy()
        if (np.median(Q0[:, :3], 0) - centre) @ n_in < 0:
            n_in = -n_in
        def held_geom(k, t):
            """the ladder geom a held limb rests on (exempt for that limb's link)"""
            if not hold[t, k]:
                return None
            p = pin[t, k]
            best = None
            for l in lad:
                gp = d.geom_xpos[l]
                dd = np.linalg.norm(p - gp) if m.geom_type[l] != mujoco.mjtGeom.mjGEOM_CYLINDER else None
                ax = d.geom_xmat[l].reshape(3, 3)[:, 2]
                r = p - gp
                dist = np.linalg.norm(r - (r @ ax) * ax) if dd is None else 1e9
                if best is None or dist < best[0]:
                    best = (dist, l)
            if best and best[0] < 0.15:
                return best[1]
            for l in block_ids:  # a hold on the platform top
                top = d.geom_xpos[l][2] + m.geom_size[l][2]
                if abs(p[2] - (top + 0.045)) < 0.08:
                    return l
            return None

        def limb_pts(q):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            return np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ lp for b, (_, lp) in zip(bids, LIMBS)])

        P0 = np.array([limb_pts(Q0[t]) for t in range(T)])
        # foot holds on a platform block (feet on its top face)
        on_plat = np.zeros((T, 2), bool)
        d.qpos[:] = Q0[0]
        mujoco.mj_kinematics(m, d)
        for l in block_ids:
            top_l = d.geom_xpos[l][2] + m.geom_size[l][2]
            on_plat |= hold[:, :2] & (np.abs(np.nan_to_num(pin[:, :2, 2], nan=-9) - top_l) < 0.05)
        # stance orientation of a foot on the platform: level, with the clip's foot yaw at the end of that hold (no pivot about the pin)
        plat_rot = np.full((T, 2, 4), np.nan)
        for k_ in range(2):
            t_ = 0
            while t_ < T:
                if not on_plat[t_, k_]:
                    t_ += 1
                    continue
                s0 = t_
                while t_ < T and on_plat[t_, k_]:
                    t_ += 1
                d.qpos[:] = Q0[t_ - 1]
                mujoco.mj_kinematics(m, d)
                xa = d.xmat[bids[k_]].reshape(3, 3)[:, 0]
                plat_rot[s0:t_, k_] = Rotation.from_euler("z", np.arctan2(xa[1], xa[0])).as_quat(scalar_first=True)
        X = np.where(hold[..., None], pin, P0)

        ft = np.zeros(6)
        jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
        Jq = np.zeros((nv - 6, nv)); Jq[:, 6:] = np.eye(nv - 6)

        def pen_rows(q, t, margin, exempt):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            out = []
            for g in rob:
                b = m.geom_bodyid[g]
                for l in lad:
                    if (b, l) in exempt and l not in block_ids:  # a foot on the platform still must not sink into it
                        continue
                    dist = mujoco.mj_geomDistance(m, d, g, l, margin, ft)
                    if dist < margin:
                        pa = ft[:3].copy()
                        # push direction, fixed per ladder geom kind (a closest-point normal flips once a knee has passed
                        # through a rung and then pushes it further out): rungs -> the ladder-plane normal towards the
                        # climber; rails -> laterally towards the ladder centre line
                        if l in rung_ids:
                            n = n_in
                        elif l in block_ids:
                            # the platform: out of its top face (up) when above the face, else away from its front face
                            top = d.geom_xpos[l][2] + m.geom_size[l][2]
                            n = np.array([0.0, 0.0, 1.0]) if pa[2] > top - 0.08 else n_in
                        else:
                            n = -lat * np.sign((pa - centre) @ lat)
                        out.append((b, pa, n, dist, l))
            return out

        def body_pen(q, exempt):
            # body links only: a hand / foot brushing a rung it is about to grasp / step on is not a defect to repair (repairing it
            # hauls the whole body sideways); they are still kept out of the rungs as soft rows inside solve()
            return min([r[3] for r in pen_rows(q, 0, 0.0, exempt) if r[0] not in bids], default=0.0)

        def rows_at(q, t, qref, exempt, w_post=0.3, w_root=None, w_free=10.0):
            rows = pen_rows(q, t, args.margin, exempt)
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Js, rs, ws = [], [], []
            mujoco.mj_jacBody(m, d, jp, jr, pelvis)
            Js += [jp.copy(), jr.copy()]
            rs += [qref[:3] - d.xpos[pelvis], (R(qref[3:7]) * R(q[3:7]).inv()).as_rotvec()]
            wr_ = args.w_root if w_root is None else w_root
            ws += [np.full(3, wr_), np.full(3, wr_)]
            for k, (b, lp) in enumerate(LIMBS):
                bid = bids[k]
                p = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ lp
                mujoco.mj_jac(m, d, jp, jr, p, bid)
                Js.append(jp.copy()); rs.append(X[t, k] - p); ws.append(np.full(3, 100.0 if hold[t, k] else w_free))
                if k < 2 and on_plat[t, k]:  # standing on a platform: the foot level and facing its stance yaw
                    mujoco.mj_jacBody(m, d, jp, jr, bid)
                    err = (R(plat_rot[t, k]) * Rotation.from_matrix(d.xmat[bid].reshape(3, 3)).inv()).as_rotvec()
                    Js.append(jr.copy()); rs.append(err); ws.append(np.full(3, 60.0))
            Js.append(Jq); rs.append(qref[7:] - q[7:]); ws.append(np.full(nv - 6, w_post))
            # soft joint limits: a joint within 3 deg of its range end is held there (weight 50), so the solve bends the other
            # joints instead of pushing it on and being clipped (an ankle at its -45 deg stop cannot level a foot; the knee / hip must)
            lo_, hi_ = m.jnt_range[1:, 0] + 0.05, m.jnt_range[1:, 1] - 0.05
            qj = q[7:]
            over = np.where(qj > hi_)[0]
            under = np.where(qj < lo_)[0]
            for idx_, tgt_ in [(i_, hi_[i_]) for i_ in over] + [(i_, lo_[i_]) for i_ in under]:
                Js.append(Jq[idx_:idx_ + 1].copy()); rs.append(np.array([tgt_ - qj[idx_]])); ws.append(np.array([args.limit_w]))
            for b, pa, n, dist, l in rows:
                # hands / feet: their pins / tracks decide where they go on the ladder (a swing foot brushing the rung it lands on is no
                # defect); against the platform block they are kept out as well (clearance 0: a sole standing on its top touches it)
                if b in bids and l not in block_ids:
                    continue
                need = (0.0 if b in bids else args.clear) - dist
                if need <= 0:
                    continue
                mujoco.mj_jac(m, d, jp, jr, pa, b)
                Js.append((n @ jp)[None]); rs.append(np.array([need])); ws.append(np.array([300.0]))
            return np.vstack(Js), np.concatenate(rs), np.concatenate(ws)

        def solve(q, t, qref, exempt, w_post=0.3, w_root=None):
            for _ in range(args.iters):
                J, r, W = rows_at(q, t, qref, exempt, w_post, w_root)
                JW = J.T * W
                dq = np.linalg.solve(JW @ J + 1e-2 * np.eye(nv), JW @ r)
                if np.abs(dq).max() < 1e-5:
                    break
                dq *= min(1.0, args.step / max(np.abs(dq).max(), 1e-9))
                mujoco.mj_integratePos(m, q, dq, 1.0)
                q[7:] = np.clip(q[7:], lo_j, hi_j)
            return q

        exempts = []
        for t in range(T):
            d.qpos[:] = Q0[t]
            mujoco.mj_kinematics(m, d)
            ex = set()
            for k in range(4):
                l = held_geom(k, t)
                if l is not None:
                    ex.add((bids[k], l))
            exempts.append(ex)
        before = np.array([body_pen(Q0[t].copy(), exempts[t]) for t in range(T)])
        bad = before < -0.002
        if not bad.any():
            Q = Q0.copy()
        else:
            pad = round(args.pad * fps)
            work = np.convolve(bad.astype(float), np.ones(2 * pad + 1), "same") > 0
            # pass 1: per frame in the padded windows, from the clip pose (no warm-start drift); the step is limited so the
            # solution stays the nearest non-penetrating pose
            # warm start: the clip pose plus the previous frame's correction, so consecutive frames stay on the same IK branch
            # (independent solves let the knee dodge a rung to the left in one frame and to the right in the next)
            Q1 = Q0.copy()
            prev = None
            for t in range(T):
                if not work[t]:
                    prev = None
                    continue
                start = Q0[t].copy()
                if prev is not None:
                    mujoco.mj_integratePos(m, start, prev, 1.0)
                    start[7:] = np.clip(start[7:], lo_j, hi_j)
                Q1[t] = solve(start, t, Q0[t], exempts[t])
                prev = np.zeros(nv)
                mujoco.mj_differentiatePos(m, prev, 1.0, Q0[t], Q1[t])
            # smooth the correction in time (it is 0 outside the windows)
            dq = np.zeros((T, nv))
            for t in range(T):
                mujoco.mj_differentiatePos(m, dq[t], 1.0, Q0[t], Q1[t])
            dq_s = gaussian_filter1d(dq, args.smooth * fps, axis=0, mode="nearest")
            Q2 = Q0.copy()
            for t in range(T):
                mujoco.mj_integratePos(m, Q2[t], dq_s[t], 1.0)
                Q2[t, 7:] = np.clip(Q2[t, 7:], lo_j, hi_j)
            # pass 2: re-solve from the smoothed pose where still needed (keeps pins exact)
            Q = Q2.copy()
            for t in range(T):
                if work[t] or body_pen(Q2[t].copy(), exempts[t]) < -0.002:
                    Q[t] = solve(Q2[t].copy(), t, Q2[t], exempts[t])
            # pass 3: a per-frame solve can flip to another IK branch for a frame or two (a hip roll / shoulder yaw jumping
            # 30-50 deg). Where the joint correction deviates from its temporal median (over +-3 frames) the frame is an outlier:
            # its correction is replaced by the median one (joints) / interpolated (root), then the pins are re-solved with the
            # joint reference held at that pose (posture weight high, so the solve stays on the continuous branch)
            from scipy.ndimage import median_filter
            for _ in range(3):
                dqa = np.zeros((T, nv))
                for t in range(T):
                    mujoco.mj_differentiatePos(m, dqa[t], 1.0, Q0[t], Q[t])
                med = median_filter(dqa, size=(7, 1), mode="nearest")
                jump = np.abs(dqa[:, 6:] - med[:, 6:]).max(1) > np.radians(args.max_jump)
                if not jump.any():
                    break
                for t in np.where(jump)[0]:
                    start = Q0[t].copy()
                    mujoco.mj_integratePos(m, start, med[t], 1.0)
                    start[7:] = np.clip(start[7:], lo_j, hi_j)
                    Q[t] = solve(start, t, start, exempts[t], w_post=5.0)
            # pass 4: a branch switch inside a window (hip roll -30 -> +8 deg in one frame) is a step, not an outlier: smooth
            # the final correction once more and re-solve only to restore the pins, with a high posture weight so the solve
            # stays on the smoothed pose
            dqa = np.zeros((T, nv))
            for t in range(T):
                mujoco.mj_differentiatePos(m, dqa[t], 1.0, Q0[t], Q[t])
            dqs = gaussian_filter1d(dqa, args.smooth * fps, axis=0, mode="nearest")
            for t in range(T):
                if not work[t] and np.abs(dqs[t]).max() < 1e-4:
                    continue
                start = Q0[t].copy()
                mujoco.mj_integratePos(m, start, dqs[t], 1.0)
                start[7:] = np.clip(start[7:], lo_j, hi_j)
                Q[t] = solve(start, t, start, exempts[t], w_post=3.0, w_root=200.0)
        # pass 5 (every clip, also without penetration): joint jumps between consecutive frames above --max-speed are IK branch
        # flips of the earlier stages (a knee going from -48 to +2.5 deg in one frame); spread each one over the frames around
        # it (a short cubic blend of the joint trajectory) and re-solve the pins with the joint reference held there
        vmax = np.radians(args.max_speed) / fps
        for _ in range(3):
            dj_ = np.abs(np.diff(Q[:, 7:], axis=0)).max(1)
            spikes = np.where(dj_ > vmax)[0]
            if not len(spikes):
                break
            for s0 in spikes:
                n = max(2, int(np.ceil(np.abs(Q[s0 + 1, 7:] - Q[s0, 7:]).max() / vmax)))
                a0, a1 = max(0, s0 - n), min(T - 1, s0 + 1 + n)
                w = min_jerk_(np.linspace(0, 1, a1 - a0 + 1))[:, None]
                ref = Q[a0:a1 + 1].copy()
                ref[:, 7:] = (1 - w) * Q[a0, 7:] + w * Q[a1, 7:]
                for i, t in enumerate(range(a0, a1 + 1)):
                    if a0 < t < a1:
                        Q[t] = solve(ref[i].copy(), t, ref[i], exempts[t], w_post=3.0)
        # pass 6: pelvis spikes. A frame whose pelvis position leaves the line through its neighbours by more than --max-root-spike
        # (a 9 cm sideways hop for one or two frames, the solve landing on the other side of a rung) is replaced by the
        # interpolation of the good frames around it (whole pose: root position / rotation and joints), then re-pinned.
        for _ in range(3):
            pos = Q[:, :3]
            dev = np.zeros(T)
            dev[1:-1] = np.linalg.norm(pos[1:-1] - 0.5 * (pos[:-2] + pos[2:]), axis=1)
            sp_ = np.where(dev > args.max_root_spike)[0]
            if not len(sp_):
                break
            for s0 in sp_:
                a0 = s0 - 1
                a1 = s0 + 1
                while a0 > 0 and dev[a0] > args.max_root_spike:
                    a0 -= 1
                while a1 < T - 1 and dev[a1] > args.max_root_spike:
                    a1 += 1
                a0, a1 = max(0, a0 - 1), min(T - 1, a1 + 1)
                dq01 = np.zeros(nv)
                mujoco.mj_differentiatePos(m, dq01, 1.0, Q[a0], Q[a1])
                for t in range(a0 + 1, a1):
                    w_ = (t - a0) / (a1 - a0)
                    ref = Q[a0].copy()
                    mujoco.mj_integratePos(m, ref, w_ * dq01, 1.0)
                    Q[t] = solve(ref.copy(), t, ref, exempts[t], w_post=3.0)
        # pass 7: frames still penetrating after the smoothing passes (the smoothing pulls some back in): re-solve them from their
        # current pose with a low posture weight (the pins and the clearance rows dominate), then blend the change in and out over
        # +-0.1 s so no step appears
        for _ in range(2):
            still = np.array([body_pen(Q[t].copy(), exempts[t]) for t in range(T)]) < -0.005
            if not still.any():
                break
            Qn = Q.copy()
            for t in np.where(still)[0]:
                Qn[t] = solve(Q[t].copy(), t, Q[t], exempts[t], w_post=0.05)
            dq7 = np.zeros((T, nv))
            for t in np.where(still)[0]:
                mujoco.mj_differentiatePos(m, dq7[t], 1.0, Q[t], Qn[t])
            # spread: max-envelope over +-5 frames, then a short Gaussian
            env = np.zeros_like(dq7)
            for t in np.where(still)[0]:
                for u in range(max(0, t - 5), min(T, t + 6)):
                    w_ = 1.0 - abs(u - t) / 6.0
                    if np.abs(w_ * dq7[t]).sum() > np.abs(env[u]).sum():
                        env[u] = w_ * dq7[t]
            env = gaussian_filter1d(env, 1.5, axis=0, mode="nearest")
            for t in range(T):
                if np.abs(env[t]).max() > 1e-6:
                    mujoco.mj_integratePos(m, Q[t], env[t], 1.0)
                    Q[t, 7:] = np.clip(Q[t, 7:], lo_j, hi_j)
        # pass 8: the per-frame solves above pin every hold exactly, so a limb that arrives a few cm off its pin is snapped onto it in one
        # frame and the pelvis jumps with it (1.5 m/s in one frame). Windows where the pelvis / joint acceleration is out of the range
        # of the motion (second difference > --acc-pelvis m / --acc-joint deg per frame^2, +- 15 frames) are re-solved as one
        # trajectory: same rows (pins, sole level, clearance), pose drawn weakly to the current one, plus an acceleration penalty;
        # both window ends stay fixed to the frames around them.
        n_traj = 0
        for _ in range(args.traj_rounds):
            acc_p = np.zeros(T); acc_j = np.zeros(T)
            acc_p[1:-1] = np.linalg.norm(Q[:-2, :3] - 2 * Q[1:-1, :3] + Q[2:, :3], axis=1)
            acc_j[1:-1] = np.degrees(np.abs(Q[:-2, 7:] - 2 * Q[1:-1, 7:] + Q[2:, 7:]).max(1))
            flag = (acc_p > args.acc_pelvis) | (acc_j > args.acc_joint)
            if block_ids:  # a hand / foot sunk into the platform top (> 5 mm)
                lg = [g for g in rob if m.geom_bodyid[g] in bids]
                for t_ in range(T):
                    d.qpos[:] = Q[t_]
                    mujoco.mj_kinematics(m, d)
                    if min(mujoco.mj_geomDistance(m, d, g, l, 0.02, ft) for g in lg for l in block_ids) < -0.005:
                        flag[t_] = True
            if not flag.any():
                break
            wide = np.convolve(flag.astype(float), np.ones(31), "same") > 0
            wide[:2] = False; wide[-2:] = False
            t = 0
            while t < T:
                if not wide[t]:
                    t += 1
                    continue
                a_ = t
                while t < T and wide[t]:
                    t += 1
                b_ = t
                Qref = Q[a_:b_].copy()

                def rf(i, q, a_=a_, Qref=Qref):
                    return rows_at(q, a_ + i, Qref[i], exempts[a_ + i], w_post=0.3, w_root=1.0, w_free=3.0)

                Q[a_:b_] = traj_solve(m, Q[a_:b_], Q[a_ - 2:a_], Q[b_:b_ + 2], rf, w_acc=tuple(float(x) for x in args.acc_weight.split(",")))
                n_traj += b_ - a_
        after = np.array([body_pen(Q[t].copy(), exempts[t]) for t in range(T)])
        Po = np.array([limb_pts(Q[t]) for t in range(T)])
        perr = np.linalg.norm(Po - pin, axis=2)[hold]
        dj = np.degrees(np.abs(Q[:, 7:] - Q0[:, 7:]).max())
        droot = np.linalg.norm(Q[:, :3] - Q0[:, :3], axis=1).max()
        vj0 = np.degrees(np.abs(np.diff(Q0[:, 7:], axis=0)).max()) * fps
        vj1 = np.degrees(np.abs(np.diff(Q[:, 7:], axis=0)).max()) * fps
        out = np.zeros_like(Q)
        out[:] = Q
        jp_out = np.array(mo["joint_pos"], dtype=np.float32)
        jp_out[:, cols] = Q[:, 7:]
        np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=mo["joint_names"], joint_pos=jp_out,
                 base_pos_w=Q[:, :3].astype(np.float32), base_quat_w=Q[:, 3:7].astype(np.float32))
        shutil.copy(tf, args.out / "motions" / f"{stem}.targets.npz")
        for key in ("terrain_geoms", "terrain_file"):
            shutil.copy(args.data / ter[key], args.out / "terrains" / Path(ter[key]).name)
        tid = len(out_meta["terrains"])
        out_meta["terrains"].append({"terrain_id": tid, "terrain_file": ter["terrain_file"], "terrain_geoms": ter["terrain_geoms"]})
        out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        print(f"{stem[25:]:15s} body pen {before.min() * 100:5.1f} -> {after.min() * 100:5.1f} cm ({int(bad.sum())} -> {int((after < -0.002).sum())} frames) | "
              f"pin err p95 {np.quantile(perr, .95) * 100:.1f} max {perr.max() * 100:.1f} cm | root change max {droot * 100:.0f} cm, joints {dj:.0f} deg | "
              f"peak joint speed {vj0:.0f} -> {vj1:.0f} deg/s | trajectory-smoothed {n_traj} frames", flush=True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

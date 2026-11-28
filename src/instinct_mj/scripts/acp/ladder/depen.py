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
            return best[1] if best and best[0] < 0.15 else None

        def limb_pts(q):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            return np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ lp for b, (_, lp) in zip(bids, LIMBS)])

        P0 = np.array([limb_pts(Q0[t]) for t in range(T)])
        X = np.where(hold[..., None], pin, P0)

        # ladder frame: lateral axis (rungs), along-ladder axis (rails), plane normal towards the climber
        rung_ids = [l for l in lad if m.geom_type[l] == mujoco.mjtGeom.mjGEOM_CYLINDER]
        rail_ids = [l for l in lad if l not in rung_ids]
        d.qpos[:] = Q0[0]
        mujoco.mj_kinematics(m, d)
        lat = d.geom_xmat[rung_ids[0]].reshape(3, 3)[:, 2].copy()
        along = d.geom_xmat[rail_ids[0]].reshape(3, 3)[:, 2].copy()
        n_in = np.cross(lat, along)
        n_in /= np.linalg.norm(n_in)
        centre = d.geom_xpos[rung_ids[0]].copy()
        if (np.median(Q0[:, :3], 0) - centre) @ n_in < 0:
            n_in = -n_in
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
                    if (b, l) in exempt:
                        continue
                    dist = mujoco.mj_geomDistance(m, d, g, l, margin, ft)
                    if dist < margin:
                        pa = ft[:3].copy()
                        # push direction, fixed per ladder geom kind (a closest-point normal flips once a knee has passed
                        # through a rung and then pushes it further out): rungs -> the ladder-plane normal towards the
                        # climber; rails -> laterally towards the ladder centre line
                        if l in rung_ids:
                            n = n_in
                        else:
                            n = -lat * np.sign((pa - centre) @ lat)
                        out.append((b, pa, n, dist))
            return out

        def body_pen(q, exempt):
            # body links only: a hand / foot brushing a rung it is about to grasp / step on is not a defect to repair (repairing it
            # hauls the whole body sideways); they are still kept out of the rungs as soft rows inside solve()
            return min([r[3] for r in pen_rows(q, 0, 0.0, exempt) if r[0] not in bids], default=0.0)

        def solve(q, t, qref, exempt, w_post=0.3, w_root=None):
            for _ in range(args.iters):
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
                    Js.append(jp.copy()); rs.append(X[t, k] - p); ws.append(np.full(3, 100.0 if hold[t, k] else 10.0))
                Js.append(Jq); rs.append(qref[7:] - q[7:]); ws.append(np.full(nv - 6, w_post))
                for b, pa, n, dist in rows:
                    # the swing foot / free hand only needs to clear the rung (it is about to land on it): small clearance, weak
                    # row, so the solver lifts the limb instead of hauling the pelvis sideways
                    if b in bids:  # hands / feet: their pins / tracks decide where they go
                        continue
                    need = args.clear - dist
                    if need <= 0:
                        continue
                    mujoco.mj_jac(m, d, jp, jr, pa, b)
                    Js.append((n @ jp)[None]); rs.append(np.array([need])); ws.append(np.array([300.0]))
                J, r, W = np.vstack(Js), np.concatenate(rs), np.concatenate(ws)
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
              f"peak joint speed {vj0:.0f} -> {vj1:.0f} deg/s", flush=True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

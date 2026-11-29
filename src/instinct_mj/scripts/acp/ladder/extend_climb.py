"""Extend the climb of pinned ladder clips (rp1_ladder_pin output) by repeating one climbing cycle, so each clip climbs more rungs.

    python extend_climb.py --data <rp1_ladder_pin dir> --out <dir> [--cycles 3] [clip stems ...]

The source clips climb only 3-4 rungs. A cycle is the stretch between two moments where the same limb sets down on a rung k rungs
higher (one gait period: a foot climbs k = 2 rungs). Per clip:
1. Cycle: the lead foot's (the foot whose 2nd rung hold starts first) rung holds h_i, h_{i+1}, h_{i+2}... ; c0 = start of its hold on rung
   r, c1 = start of its next hold on rung r + k (k from the rung indices). Candidates are all such pairs in the climbing part; the one whose
   end pose best matches its start pose (root offset minus the rung shift, joints) wins.
2. Shift: one cycle climbs D = rung[r + k] - rung[r] (a vector along the ladder). The copy n (1..cycles) is frames c0..c1 shifted by n D
   (root position, the pin / track targets); the original clip runs to c1, then copy 1 (c0..c1 shifted), copy 2, ...; then the tail of the
   original after c1 shifted by cycles * D (so the clip ends with the original ending, higher up).
3. Seams: the copy starts at the pose of c0 while the previous part ends at c1; their mismatch (root - D, root rotation, joints) is
   faded in over ``--blend`` s before each seam (min-jerk, root rotation by slerp of the delta) so the motion stays continuous; the
   pins stay exact because the blend only moves frames where the limbs are re-solved later (depen re-pins every hold).
3c. A limb held across a seam (held on the same rung just before and just after it) keeps the pin it had before the seam for the rest
   of that hold (the copy's pin of the same rung can sit a few cm along it: v5 jumped the hand / foot 3 cm in one frame there); its free
   path after the hold fades the offset out over 10 frames; those frames are re-pinned.
4. Ladder: rungs are added above the old top rung with the fitted spacing (cycles * k more); rails are lengthened to the new top
   (fix_rails.py rebuilds them; run it after).
Writes motions/<clip>.npz + .targets.npz, terrains (geoms.yaml + stl), metadata.yaml. Report: cycle frames, rungs per cycle, mismatch.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

R_ = lambda q: Rotation.from_quat(q, scalar_first=True)


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def holds_of(pin_k):
    """[start, end) runs where a limb is pinned, with the pin point"""
    on = ~np.isnan(pin_k[:, 0])
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j] and np.linalg.norm(pin_k[j] - pin_k[i]) < 0.02:
                j += 1
            out.append((i, j, pin_k[i].copy()))
            i = j
        else:
            i += 1
    return out

_model = None


def repin(q, pin_t, track_t, iters=30):
    """whole-body IK: hands / feet to their pins (or tracks when free), pelvis / joints held at q"""
    global _model, _data
    from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
    if _model is None:
        _model = get_acp_rp1_spec().compile()
        _data = mujoco.MjData(_model)
    m, d = _model, _data
    nv = m.nv
    LIMBS = [("left_ankle_roll_link", [0.08, 0, -0.045]), ("right_ankle_roll_link", [0.08, 0, -0.045]), ("left_wrist_link", [0.1, 0, 0]),
             ("right_wrist_link", [0.1, 0, 0])]
    qref = q.copy()
    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    Jq = np.zeros((nv - 6, nv)); Jq[:, 6:] = np.eye(nv - 6)
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        Js, rs, ws = [], [], []
        mujoco.mj_jacBody(m, d, jp, jr, 1)
        Js += [jp.copy(), jr.copy()]
        rs += [qref[:3] - d.xpos[1], (R_(qref[3:7]) * R_(q[3:7]).inv()).as_rotvec()]
        ws += [np.full(3, 50.0), np.full(3, 50.0)]  # keep the blended pelvis: only the limbs move back onto their pins
        for k, (b, lp) in enumerate(LIMBS):
            bid = m.body(b).id
            p = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ np.array(lp)
            held = not np.isnan(pin_t[k, 0])
            mujoco.mj_jac(m, d, jp, jr, p, bid)
            Js.append(jp.copy()); rs.append((pin_t[k] if held else track_t[k]) - p); ws.append(np.full(3, 100.0 if held else 30.0))
        Js.append(Jq); rs.append(qref[7:] - q[7:]); ws.append(np.full(nv - 6, 0.1))
        J, r, W = np.vstack(Js), np.concatenate(rs), np.concatenate(ws)
        JW = J.T * W
        dq = np.linalg.solve(JW @ J + 1e-3 * np.eye(nv), JW @ r)
        mujoco.mj_integratePos(m, q, dq, 1.0)
        q[7:] = np.clip(q[7:], m.jnt_range[1:, 0], m.jnt_range[1:, 1])
    return q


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--max-mismatch", type=float, default=0.10, help="largest root mismatch of the repeated cycle [m]")
    ap.add_argument("--min-k", type=int, default=2, help="rungs climbed per repeated cycle (at least)")
    ap.add_argument("--rungs", type=int, default=6, help="rungs to add; cycles = rungs / (rungs per cycle), at least 1")
    ap.add_argument("--blend", type=float, default=0.4)
    ap.add_argument("--max-rot", type=float, default=16.0, help="largest root rotation mismatch of the repeated cycle [deg] (v6: 15)")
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
        rungs = sorted([g for g in geoms if g["type"] == "cylinder"], key=lambda g: g["pos"][2])
        RP = np.array([g["pos"] for g in rungs])
        mo = np.load(args.data / e["motion_file"])
        tg = dict(np.load(args.data / "motions" / f"{stem}.targets.npz"))
        fps = float(mo["framerate"])
        Q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        T = len(Q)
        pin, track = tg["pin"].astype(float), tg["track"].astype(float)

        def rung_of(p):
            return int(np.argmin(np.abs(RP[:, 2] - p[2])))

        # 1. candidate cycles: frames c0 < c1 where every limb is in the same state - free at both, or held at both on a rung
        # with the rung index raised by the same k >= 1 for all held limbs (none on the floor). Then copy c0..c1 is one whole
        # gait period: each limb releases / reaches / grasps exactly as in the original, k rungs higher.
        st = np.full((T, 4), -9)
        for t in range(T):
            for kk in range(4):
                p = pin[t, kk]
                if not np.isnan(p[0]):
                    st[t, kk] = -1 if p[2] < 0.06 else rung_of(p)
        # the climb proper: from the last frame a foot is on the floor on (a source that steps back down to the floor mid-climb
        # must not be repeated from before that)
        on_floor = np.array([[(not np.isnan(pin[t, kk, 0])) and pin[t, kk, 2] < 0.06 for kk in (0, 1)] for t in range(T)]).any(1)
        t_free = int(np.where(on_floor)[0].max()) + 1 if on_floor.any() else 0
        cands = []
        for t1 in range(T):
            a_ = st[t1]
            held = a_ >= 0
            if (a_ == -1).any() or held.sum() < 2 or t1 < t_free:
                continue
            for t2 in range(t1 + 40, T):
                b_ = st[t2]
                if not ((a_ == -9) == (b_ == -9)).all():
                    continue
                d_ = b_[held] - a_[held]
                if d_[0] < 1 or not (d_ == d_[0]).all():
                    continue
                k = int(d_[0])
                if k < args.min_k:
                    continue
                r0 = int(a_[held][0])
                if r0 + k >= len(RP):
                    continue
                D = RP[r0 + k] - RP[r0]
                dp = np.linalg.norm(Q[t2, :3] - Q[t1, :3] - D)
                dr = np.degrees((R_(Q[t2, 3:7]) * R_(Q[t1, 3:7]).inv()).magnitude())
                dj = np.degrees(np.abs(Q[t2, 7:] - Q[t1, 7:]).max())
                cands.append((False, dp * 100 + dj / 4 + dr / 2, t1, t2, k, D, dp, dr, dj, int(held.sum())))
        if not cands:
            print(f"{stem}: no whole gait cycle (all four limbs in the same state, k rungs higher) in the clip, skipped")
            continue
        else:
            cands.sort(key=lambda c: (c[0], c[1]))
            bad, _, c0, c1, k, D, dp, dr, dj, nheld = cands[0]
            if dp > args.max_mismatch or dr > args.max_rot:
                print(f"{stem}: best cycle {c0}-{c1} mismatches by {dp * 100:.1f} cm / {dr:.1f} deg (> {args.max_mismatch * 100:.0f} cm / {args.max_rot:.0f} deg), skipped")
                continue
        if True:
            n = c1 - c0
            cycles = max(1, round(args.rungs / k))
            parts_q, parts_p, parts_t = [Q[:c1]], [pin[:c1]], [track[:c1]]
            for i in range(1, cycles + 1):
                seg = Q[c0:c1].copy()
                seg[:, :3] += i * D
                parts_q.append(seg)
                parts_p.append(pin[c0:c1] + i * D)
                parts_t.append(track[c0:c1] + i * D)
            tail = Q[c1:].copy()
            tail[:, :3] += cycles * D
            parts_q.append(tail)
            parts_p.append(pin[c1:] + cycles * D)
            parts_t.append(track[c1:] + cycles * D)
            newQ = np.concatenate(parts_q, 0)
            newpin = np.concatenate(parts_p, 0)
            newtrack = np.concatenate(parts_t, 0)
            # 3c. holds across a seam keep their pin
            cont = set()
            for i in range(1, cycles + 1):
                sidx = c1 + (i - 1) * n
                for kk in range(4):
                    a_p, b_p = newpin[sidx - 1, kk].copy(), newpin[sidx, kk].copy()
                    if np.isnan(a_p[0]) or np.isnan(b_p[0]):
                        continue
                    dd = np.linalg.norm(b_p - a_p)
                    if dd < 1e-6 or dd > 0.10:
                        continue
                    t = sidx
                    while t < len(newpin) and not np.isnan(newpin[t, kk, 0]) and np.linalg.norm(newpin[t, kk] - b_p) < 1e-6:
                        newpin[t, kk] = a_p
                        newtrack[t, kk] = a_p
                        cont.add(t)
                        t += 1
                    for u in range(t, min(t + 10, len(newpin))):
                        if not np.isnan(newpin[u, kk, 0]):
                            break
                        newtrack[u, kk] += (1 - (u - t + 1) / 11) * (a_p - b_p)
                        cont.add(u)
            # 3. seams at c1 + (i-1) n, i = 1..cycles: the frame after the seam is the c0 pose (+ i D), the frame before it the
            # c1 - 1 pose (+ (i-1) D). Fade the mismatch at the seam into the frames before it.
            nb = min(round(args.blend * fps), n - 1)
            for i in range(1, cycles + 1):
                sidx = c1 + (i - 1) * n  # first frame of copy i
                # the part before the seam ends at frame sidx - 1 = (c1 - 1 pose), naturally continuing into the c1 pose; the copy
                # starts with the c0 pose (+ i D). Mismatch = copy start - where the original motion would be at the seam (c1 pose,
                # shifted like the frames before the seam). Fade it into the nb frames before the seam, so frame sidx - 1 continues
                # into the copy as the original continued into c1.
                prev_shift = (i - 1) * D
                d_p = newQ[sidx, :3] - (Q[c1, :3] + prev_shift)
                d_r = (R_(newQ[sidx, 3:7]) * R_(Q[c1, 3:7]).inv()).as_rotvec()
                d_j = newQ[sidx, 7:] - Q[c1, 7:]
                for m_ in range(nb):
                    t = sidx - nb + m_
                    w = min_jerk((m_ + 1) / (nb + 1))
                    newQ[t, :3] += w * d_p
                    newQ[t, 3:7] = (Rotation.from_rotvec(w * d_r) * R_(newQ[t, 3:7])).as_quat(scalar_first=True)
                    newQ[t, 7:] += w * d_j
            # 3b. the seam blend moves the whole body (root + joints) to line up with the next copy, which drags held hands /
            # feet off their rungs; re-pin the blended frames: per-frame IK to the pins (holds) / tracks (free limbs), with the
            # blended pose as the posture reference
            for i in range(1, cycles + 1):
                sidx = c1 + (i - 1) * n
                for t in range(max(0, sidx - nb), sidx):
                    newQ[t] = repin(newQ[t].copy(), newpin[t], newtrack[t])
            for t in sorted(cont):
                newQ[t] = repin(newQ[t].copy(), newpin[t], newtrack[t])
            # 4. more rungs (and taller rails; fix_rails rebuilds them from the rungs and the old rail height)
            sp = np.median(np.diff(RP, axis=0), axis=0)
            add = cycles * k
            for i in range(1, add + 1):
                g = dict(rungs[-1]); g["pos"] = [round(float(v), 5) for v in RP[-1] + i * sp]
                geoms.append(g)
            for g in geoms[1:]:
                if g["type"] == "box":
                    zt = 2 * float(g["pos"][2]) + add * float(sp[2])
                    g["pos"] = [g["pos"][0], g["pos"][1], round(zt / 2, 5)]
        name = Path(ter["terrain_geoms"]).name
        with open(args.out / "terrains" / name, "w") as fh:
            yaml.safe_dump(geoms, fh, sort_keys=False)
        write_stl(geoms, args.out / "terrains" / name.replace(".geoms.yaml", ".stl"))
        np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=mo["joint_names"],
                 joint_pos=newQ[:, 7:].astype(np.float32), base_pos_w=newQ[:, :3].astype(np.float32), base_quat_w=newQ[:, 3:7].astype(np.float32))
        tg["pin"], tg["track"] = newpin.astype(np.float32), newtrack.astype(np.float32)
        np.savez(args.out / "motions" / f"{stem}.targets.npz", **tg)
        tid = len(out_meta["terrains"])
        out_meta["terrains"].append({"terrain_id": tid, "terrain_file": ter["terrain_file"], "terrain_geoms": ter["terrain_geoms"]})
        out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        if True:
            print(f"{stem[25:]:15s} cycle {c0}-{c1} ({n / fps:.2f} s, +{k} rungs, {nheld} limbs held at the seam) "
                  f"mismatch root {dp * 100:.1f} cm {dr:.1f} deg joints {dj:.0f} deg | {T} -> {len(newQ)} frames, +{add} rungs "
                  f"({len(rungs)} -> {len(rungs) + add}), climb {T / fps:.1f} -> {len(newQ) / fps:.1f} s", flush=True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

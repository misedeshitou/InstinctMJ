"""Add a top platform and the climb onto it to extended ladder clips (extend_climb.py output), from a reversed soma
ladder_climbing_down_start_over / _through clip (the descent from a platform onto a ladder, played backwards).

    python top_synth.py --data <extend_climb dir> --out <dir> [--ref-dir <soma 230323 dir>] [clip stems ...]

Per clip (reference = the down clip of the same actor: A300 -> down_start_over_R_001, R_101 / R_103 -> down_start_through_R_101 /
_R_103, R_102 -> down_start_over_R_102):
1. Reference, reversed: limb holds (still runs), the platform height z_P (feet at the end), its ladder (rung spacing / phase and the rung line
   fitted to the foot holds below the platform, centred on the pelvis), E = the rung line at platform height. Each hold is a rung, the
   platform (feet at z_P), a rail extension (hands above the platform, off the rungs) or the floor.
2. Splice: a reference frame t_r before the reference leaves the rungs and a frame t_c of the climb where every limb is in the same state
   (free, or held on a rung, all held limbs k rungs higher in the climb); the best pose match, then the latest t_c.
   Climb holds (frames <= t_c) on a rung at or above the platform: those rungs are removed with the platform (6.), and v5 left the hands
   gripping thin air there for up to 3 s. Such a hand hold moves onto the rail extension at the same height (inner side, as a reference
   rail hold), the reach into / out of it is shifted with it, and the splice window (5.) reaches back over those frames so they are
   re-solved with the new grips. (``--no-phantom-splice`` instead rejects such splices; that forces early, badly matching reference frames.)
3. Mapping: reference positions in its ladder frame (lateral, along the ladder, normal) are stretched along the ladder to the climb's rung
   spacing up to the platform, and placed on the climb's ladder frame at rung (r + k). On the ladder (a = 1) that is a rigid map onto the leaned
   ladder; while the robot steps onto the platform the map turns back upright about E (a: 1 -> 0, min-jerk), so it ends up standing on a
   level platform.
4. Pins: rung holds on the climb's rungs (feet on top, hands on the inner side), platform holds on the platform top (on its side of the edge),
   rail holds on the rail extension (inner side); limbs between holds follow the mapped reference path shifted onto the pins; whole-body IK.
   Hand coverage: from the splice until both feet stand on the platform (+ ``--hand-settle`` s) at least one hand holds a rung or a rail
   every frame: where the reference has both hands free, one hand's hold is kept longer (its next hold then starts later, keeping the
   reach time) or a hand's next hold starts earlier, whichever is feasible and closer to the reference.
5. Splice into the climb (cut at t_c; the pose mismatch is faded into the 0.4 s before the seam and those frames re-pinned).
6. Terrain: rungs only below the platform, the rails extended above it, a platform block (top at E, front face just behind the ladder line).
Writes motions/<clip>.npz + .targets.npz, terrains, metadata.yaml.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation, Slerp

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

LIMBS = [("foot", "left_ankle_roll_link", np.array([0.08, 0.0, -0.045])), ("foot", "right_ankle_roll_link", np.array([0.08, 0.0, -0.045])),
         ("hand", "left_wrist_link", np.array([0.10, 0.0, 0.0])), ("hand", "right_wrist_link", np.array([0.10, 0.0, 0.0]))]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
R_RUNG = 0.02
HAND_OFF = 0.06
FREE, FLOOR, PLAT, RAIL, UNK = -9, -1, -2, -3, -5
REF_DEFAULT = "/data/miku/miku_lib/raw_datasets/boneseed_soma_rp1_50hz/rp1_soma_uniform_seed_nomirror_50hz/230323"


def ref_for(stem):
    for tag, ref in (("R_101", "ladder_climbing_down_start_through_R_101__A301"), ("R_102", "ladder_climbing_down_start_over_R_102__A301"),
                     ("R_103", "ladder_climbing_down_start_through_R_103__A301")):
        if tag in stem:
            return ref
    return "ladder_climbing_down_start_over_R_001__A300"


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def R_(q):
    return Rotation.from_quat(q, scalar_first=True)


def runs(mask, nmin=1):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if j - i >= nmin:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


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


def step_up(p0, p1, n, zE, u_edge, dirh, ref, clear=0.11, vmax_ok=0.05):
    """n target points (frames strictly between p0 and p1) of a foot stepping from the ladder onto the platform (top zE): rise to
    zE + clear, move over the edge, come down onto p1. Three min-jerk pieces: rise (0 .. pr), horizontal (ph .. 1), descent (pd .. 1);
    rule: wherever the point is past u_edge (the sole overlaps the platform) and still moving horizontally (< 97 % of the way), it must be
    at least zE + clear - 2 cm high. Picks the timing that stays closest to ``ref`` (the reference foot path of these frames, so the
    foot moves when the reference body moves it), with a penalty on peak speeds above vmax_ok [m / frame]."""
    phi = (np.arange(n) + 1) / (n + 1)
    zc = max(zE + clear, p0[2], p1[2])
    full = np.concatenate([[0.0], phi, [1.0]])
    best = None
    for ph in np.linspace(0.0, 0.6, 13):
        h = min_jerk((full - ph) / (1 - ph))
        xy = p0[:2] + h[:, None] * (p1[:2] - p0[:2])
        u = xy @ dirh
        for pr in np.linspace(0.25, 0.65, 9):
            for pd in np.linspace(0.6, 0.92, 9):
                if pd < pr:
                    continue
                z = np.where(full < pr, p0[2] + (zc - p0[2]) * min_jerk(full / pr),
                             np.where(full < pd, zc, zc + (p1[2] - zc) * min_jerk((full - pd) / (1 - pd))))
                bad = (u > u_edge) & (h < 0.97) & (z < zE + clear - 0.02)
                P = np.concatenate([xy, z[:, None]], 1)
                vmax = np.linalg.norm(np.diff(P, axis=0), axis=1).max()
                dev = np.linalg.norm(P[1:-1] - ref, axis=1).mean()
                key = (int(bad.sum()), dev + 2.0 * max(0.0, vmax - vmax_ok))
                if best is None or key < best[0]:
                    best = (key, P[1:-1])
    return best[1]


def ladder_frame(along, dirh, lat):
    """columns [e_lat, e_along, e_n]: e_n = e_lat x e_along points towards the climber (against dirh)"""
    along = along / np.linalg.norm(along)
    lat = lat - (lat @ along) * along
    lat /= np.linalg.norm(lat)
    n = np.cross(lat, along)
    if n[:2] @ dirh > 0:
        lat = -lat
        n = -n
    return np.stack([lat, along, n], 1)


class Kin:
    def __init__(self, block=None, limit_w=50.0):
        self.limit_w = limit_w
        spec = get_acp_rp1_spec()
        if block is not None:  # a non-colliding platform block, only for mj_geomDistance
            spec.worldbody.add_geom(name="platform_block", type=mujoco.mjtGeom.mjGEOM_BOX, pos=block["pos"], quat=block["quat"],
                                    size=block["size"], contype=0, conaffinity=0)
        self.m = spec.compile()
        self.block_id = self.m.geom("platform_block").id if block is not None else None
        self.d = mujoco.MjData(self.m)
        self.names = [self.m.joint(i).name for i in range(1, self.m.njnt)]
        self.bids = [self.m.body(b).id for _, b, _ in LIMBS]
        coll = [g for g in range(self.m.ngeom) if self.m.geom_contype[g]]
        self.foot_geoms = [[g for g in coll if self.m.geom_bodyid[g] == self.m.body(fb).id] for fb in FEET]
        leg_bodies = {self.m.body(n).id for side in ("left", "right") for n in (f"{side}_knee_link", f"{side}_ankle_pitch_link", f"{side}_hip_yaw_link")}
        self.leg_geoms = [g for g in coll if self.m.geom_bodyid[g] in leg_bodies]
        self._ft = np.zeros(6)

    def limbs(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        return np.array([self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ lp for b, (_, _, lp) in zip(self.bids, LIMBS)])

    def soles(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        out = []
        for gs in self.foot_geoms:
            pts = np.array([self.d.geom_xpos[g] - [0, 0, self.m.geom_size[g][0]] for g in gs])
            out.append(pts[pts[:, 2].argmin()])
        return np.array(out)

    def rows(self, q, root_p, root_q, joints, X, w, w_root=1.0, w_post=0.1, flat=(0.0, 0.0), edge=None, foot_rot=None):
        """weighted residual rows (J [k x nv], r, w) of one pose: pelvis to (root_p, root_q), the 4 limb points to X (weights w), the
        joints to ``joints`` (w_post), the soles of feet with flat[k] > 0 level (weight 30 * flat[k]), and with
        edge = (block geom id, zE, dirh) the leg collision geoms out of the platform block (pushed up when the witness point is near the
        top, else back towards the ladder; the weight fades in from 4 cm to 1.5 cm clearance so it has no on / off step)"""
        m, d, nv = self.m, self.d, self.m.nv
        jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
        Jq = np.zeros((nv - 6, nv)); Jq[:, 6:] = np.eye(nv - 6)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        Js, rs, ws = [], [], []
        mujoco.mj_jacBody(m, d, jp, jr, 1)
        Js += [jp.copy(), jr.copy()]
        rs += [root_p - d.xpos[1], (R_(root_q) * R_(q[3:7]).inv()).as_rotvec()]
        ws += [np.full(3, w_root), np.full(3, w_root)]
        for k, (b, (_, _, lp)) in enumerate(zip(self.bids, LIMBS)):
            p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ lp
            mujoco.mj_jac(m, d, jp, jr, p, b)
            Js.append(jp.copy()); rs.append(X[k] - p); ws.append(np.full(3, w[k]))
            if k < 2 and flat[k] > 0:
                mujoco.mj_jacBody(m, d, jp, jr, b)
                if foot_rot is not None and not np.isnan(foot_rot[k][0]):
                    # the whole foot orientation (level, facing its stance direction): a planted foot does not pivot about its pin
                    cur = Rotation.from_matrix(d.xmat[b].reshape(3, 3))
                    err = (R_(foot_rot[k]) * cur.inv()).as_rotvec()
                    Js.append(jr.copy()); rs.append(err); ws.append(np.full(3, 60.0 * float(flat[k])))
                else:
                    zf = d.xmat[b].reshape(3, 3)[:, 2]
                    err = np.cross(zf, np.array([0.0, 0.0, 1.0]))  # rotation that levels the sole
                    Js.append(jr[:2].copy()); rs.append(err[:2]); ws.append(np.full(2, 30.0 * float(flat[k])))
        Js.append(Jq); rs.append(joints - q[7:]); ws.append(np.full(nv - 6, w_post))
        # soft joint limits: a joint within 3 deg of its range end is held there (weight 50), so the solve bends the other
        # joints instead of pushing it on and being clipped (an ankle at its -45 deg stop cannot level a foot; the knee / hip must)
        lo_, hi_ = m.jnt_range[1:, 0] + 0.05, m.jnt_range[1:, 1] - 0.05
        qj = q[7:]
        over = np.where(qj > hi_)[0]
        under = np.where(qj < lo_)[0]
        for idx_, tgt_ in [(i_, hi_[i_]) for i_ in over] + [(i_, lo_[i_]) for i_ in under]:
            Js.append(Jq[idx_:idx_ + 1].copy()); rs.append(np.array([tgt_ - qj[idx_]])); ws.append(np.array([self.limit_w]))
        if edge is not None:
            blk_id, zE_, dh_ = edge
            for g in self.leg_geoms:
                dist = mujoco.mj_geomDistance(m, d, g, blk_id, 0.05, self._ft)
                if dist < 0.04:
                    wgt = 300.0 * float(np.clip((0.04 - dist) / 0.025, 0.0, 1.0))
                    pa = self._ft[:3].copy()
                    mujoco.mj_jac(m, d, jp, jr, pa, m.geom_bodyid[g])
                    need = max(0.0, 0.015 - dist)
                    n_ = np.array([0.0, 0.0, 1.0]) if pa[2] > zE_ - 0.05 else -np.array([dh_[0], dh_[1], 0.0])
                    Js.append((n_ @ jp)[None]); rs.append(np.array([need])); ws.append(np.array([wgt]))
        return np.vstack(Js), np.concatenate(rs), np.concatenate(ws)

    def ik(self, q, root_p, root_q, joints, X, w, iters=30, w_root=1.0, w_post=0.1, flat=(0.0, 0.0), prev=None, w_smooth=1.0, edge=None,
           foot_rot=None):
        """per-frame damped least squares on rows(); prev: joints drawn to the previous frame (w_smooth)"""
        m, nv = self.m, self.m.nv
        Jq = np.zeros((nv - 6, nv)); Jq[:, 6:] = np.eye(nv - 6)
        for _ in range(iters):
            J, r, W = self.rows(q, root_p, root_q, joints, X, w, w_root, w_post, flat, edge, foot_rot)
            if prev is not None:
                J = np.vstack([J, Jq]); r = np.concatenate([r, prev[7:] - q[7:]]); W = np.concatenate([W, np.full(nv - 6, w_smooth)])
            JW = J.T * W
            dq = np.linalg.solve(JW @ J + 1e-3 * np.eye(nv), JW @ r)
            mujoco.mj_integratePos(m, q, dq, 1.0)
            q[7:] = np.clip(q[7:], m.jnt_range[1:, 0], m.jnt_range[1:, 1])
        return q

    def traj_ik(self, Q0, fixed, refs, iters=12, w_acc=(2000.0, 500.0, 300.0), lam=1e-3):
        """Whole-window IK: all frames at once (Gauss-Newton) on the per-frame rows of refs[t] (keyword arguments of rows()) plus a
        penalty on the acceleration (second difference per frame) of the pelvis position (w_acc[0]), pelvis rotation (w_acc[1]) and
        joints (w_acc[2]); ``fixed`` = the 2 poses before the window (continuity at its start). Targets that cannot all be met at once
        then leave an error that changes smoothly instead of a jump of the body."""
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl
        m, nv = self.m, self.m.nv
        n = len(Q0)
        Q = Q0.copy()
        wvec = np.concatenate([np.full(3, w_acc[0]), np.full(3, w_acc[1]), np.full(nv - 6, w_acc[2])])
        blk = np.arange(nv)
        ii0, jj0 = np.meshgrid(blk, blk, indexing="ij")
        for it in range(iters):
            gb = np.zeros(n * nv)
            ri, ci, vals = [], [], []
            for t in range(n):
                J, r, W = self.rows(Q[t], **refs[t])
                JW = J.T * W
                H = JW @ J + lam * np.eye(nv)
                gb[t * nv:(t + 1) * nv] = JW @ r
                ri.append((ii0 + t * nv).ravel()); ci.append((jj0 + t * nv).ravel()); vals.append(H.ravel())
            A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(ri), np.concatenate(ci))), shape=(n * nv, n * nv))
            aq = np.concatenate([fixed, Q])  # allq frame f = window frame f - 2
            Rs = [R_(x[3:7]) for x in aq]
            Rm = [r_.as_matrix() for r_ in Rs]
            Dr, Dc, Dv, a0 = [], [], [], []
            k = 0
            for f1 in range(1, n + 1):  # middle frame (allq index); f2 = f1 + 1 <= n + 1 = last window frame
                f0, f2 = f1 - 1, f1 + 1
                acc = np.zeros(nv)
                acc[:3] = aq[f0, :3] - 2 * aq[f1, :3] + aq[f2, :3]
                acc[3:6] = (Rs[f2] * Rs[f1].inv()).as_rotvec() - (Rs[f1] * Rs[f0].inv()).as_rotvec()
                acc[6:] = aq[f0, 7:] - 2 * aq[f1, 7:] + aq[f2, 7:]
                a0.append(acc)
                for f, c in ((f0, 1.0), (f1, -2.0), (f2, 1.0)):
                    wt = f - 2
                    if wt < 0:
                        continue
                    B = np.eye(nv) * c
                    B[3:6, 3:6] = c * Rm[f]  # local angular increment -> world rotation vector
                    i_, j_ = np.nonzero(B)
                    Dr.append(i_ + k * nv); Dc.append(j_ + wt * nv); Dv.append(B[i_, j_])
                k += 1
            D = sp.csr_matrix((np.concatenate(Dv), (np.concatenate(Dr), np.concatenate(Dc))), shape=(k * nv, n * nv))
            Wa = sp.diags(np.tile(wvec, k))
            a0 = np.concatenate(a0)
            A = A + D.T @ Wa @ D
            g = gb - D.T @ (Wa @ a0)
            dx = spl.spsolve(A.tocsc(), g)
            for t in range(n):
                mujoco.mj_integratePos(m, Q[t], dx[t * nv:(t + 1) * nv], 1.0)
                Q[t, 7:] = np.clip(Q[t, 7:], m.jnt_range[1:, 0], m.jnt_range[1:, 1])
            if np.abs(dx).max() < 1e-4:
                break
        return Q


def load_soma(path, kin):
    z = np.load(path)
    src = [str(n) for n in z["joint_names"]]
    cols = [src.index(n) if n in src else src.index(n.replace("_wrist_joint", "_wrist_roll_joint")) for n in kin.names]
    return np.concatenate([z["root_pos"], z["root_rot"][:, [3, 0, 1, 2]], z["dof_pos"][:, cols]], 1).astype(float)


def analyse_ref(path, kin, fps=50.0):
    """reversed reference: poses, limb points, holds with classes, its ladder and platform"""
    q = load_soma(path, kin)[::-1].copy()
    T = len(q)
    P = np.array([kin.limbs(q[t]) for t in range(T)])
    S = np.array([kin.soles(q[t]) for t in range(T)])
    dirh = q[-1, :2] - q[0, :2]
    dirh /= np.linalg.norm(dirh)
    lat2 = np.array([-dirh[1], dirh[0]])
    zP = float(np.median(S[-25:, :, 2]))
    vs = np.linalg.norm(np.gradient(S, 1 / fps, axis=0), axis=2) < 0.15
    fz, fu = [], []
    for k in range(2):
        for i, j in runs(vs[:, k], 5):
            p = S[i:j, k].mean(0)
            if 0.15 < p[2] < zP - 0.1:
                fz.append(p[2]); fu.append(p[:2] @ dirh)
    fz, fu = np.array(fz), np.array(fu)
    best = None
    for s in np.arange(0.20, 0.42, 0.001):
        ph = np.angle(np.exp(2j * np.pi * (fz - R_RUNG) / s).mean()) * s / (2 * np.pi)
        res = np.abs((((fz - R_RUNG) - ph + s / 2) % s) - s / 2).mean()
        if best is None or res < best[0]:
            best = (res, s, ph)
    _, s, ph = best
    b, a = np.polyfit(fz, fu, 1)
    w0 = float(np.median(q[:, :2] @ lat2))
    along = np.array([b * dirh[0], b * dirh[1], 1.0])
    M = ladder_frame(along, dirh, np.array([lat2[0], lat2[1], 0.0]))

    def rung_pos(i):
        z = ph + i * s
        xy = (a + b * z) * dirh + w0 * lat2
        return np.array([xy[0], xy[1], z])

    E = np.array([*((a + b * zP) * dirh + w0 * lat2), zP])
    # holds of the pin points
    v = np.linalg.norm(np.gradient(P, 1 / fps, axis=0), axis=2)
    st = np.full((T, 4), FREE)
    holds = [[] for _ in range(4)]
    for k, (kind, _, _) in enumerate(LIMBS):
        for i, j in runs(v[:, k] < (0.15 if kind == "foot" else 0.30), 3):
            p = P[i:j, k].mean(0)
            if kind == "foot":
                sz = S[i:j, k, 2].mean()
                if sz < 0.06:
                    c = FLOOR
                elif abs(sz - zP) < 0.05:
                    c = PLAT
                else:
                    idx = int(round((sz - R_RUNG - ph) / s))
                    c = idx if abs(sz - R_RUNG - (ph + idx * s)) < 0.07 else UNK
            else:
                idx = int(round((p[2] - ph) / s))
                rp = rung_pos(idx)
                off = (p - rp) @ M  # lat, along, normal
                d_axis = np.hypot(off[1], off[2])
                if abs(off[0]) > 0.15 and off[2] > -0.25:
                    c = RAIL  # a grip on a rail (the descent starts from the rails above the platform)
                elif rp[2] < zP - 0.03 and d_axis < 0.25:
                    c = idx
                elif p[2] > zP - 0.05:
                    c = RAIL
                else:
                    c = UNK
            holds[k].append([i, j, c])
            st[i:j, k] = c
    return dict(q=q, P=P, S=S, T=T, dirh=dirh, zP=zP, s=s, ph=ph, a=a, b=b, w0=w0, M=M, E=E, rung_pos=rung_pos, st=st, holds=holds)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, default=Path(REF_DEFAULT))
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--blend", type=float, default=0.4)
    ap.add_argument("--depth", type=float, default=1.6, help="platform depth behind the ladder top [m]")
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--plat-shift", type=float, default=0.0, help="v9: move the platform part of the reference (root, feet, hands off the "
                    "rails) this far towards the ladder, ramped in over the swing of the first foot onto the platform [m]: shorter "
                    "step-over strides; the face moves with --edge")
    ap.add_argument("--edge", type=float, default=0.15, help="platform front face behind the rung line at the platform height [m]; the rails (3 cm deep) and a hand wrapped round them (wrist capsule r 3.9 cm) fit in front of it")
    ap.add_argument("--late-weight", type=float, default=4.0, help="cost per second of reversed reference climbing before the step-over")
    ap.add_argument("--reach", type=float, default=0.58, help="max shoulder-to-rail-grip distance during a rail hold [m]")
    ap.add_argument("--limb-speed", type=float, default=2.5, help="max hand / foot target speed of a reach [m/s]")
    ap.add_argument("--own-weight", type=float, default=3.0, help="cost per second of our own climb left out after the splice")
    ap.add_argument("--grip-inner", type=float, default=1.0, help="rung grip direction, horizontal towards the climber (as rp1_ladder_pin)")
    ap.add_argument("--grip-up", type=float, default=0.6, help="rung grip direction, upward component")
    ap.add_argument("--hand-cover", default="stepover", choices=("stepover", "platform", "off"), help=">= 1 hand held from the splice "
                    "until the step-over starts (v7: the swing of the first foot that lands on the platform; the step-over itself keeps the "
                    "reference hand timing, as v5) / until both feet stand on the platform + --hand-settle (v6) / not at all (v5)")
    ap.add_argument("--cover-past", type=float, default=0.3, help="--hand-cover stepover: the coverage runs this long past the start of "
                    "the step-over swing [s] (the solved hand starts to move a few frames before its hold ends)")
    ap.add_argument("--rail-off", type=float, default=0.05, help="rail grip: offset from the rail axis inwards and towards the climber [m] (v6: 0.045)")
    ap.add_argument("--foot-lift", type=float, default=0.006, help="foot ball this far above the rung top [m] (as rp1_ladder_pin)")
    ap.add_argument("--grasp-settle", type=int, default=4, help="a hand hold covers only from this many frames after its start")
    ap.add_argument("--hand-settle", type=float, default=0.5, help="a hand holds until this long after both feet stand on the platform [s]")
    ap.add_argument("--no-phantom-splice", action="store_true", help="reject splices with a climb hold above the platform (default: move it to the rail)")
    ap.add_argument("--acc-weight", default="2000,500,300", help="trajectory IK: acceleration penalty of pelvis position, pelvis rotation, joints")
    ap.add_argument("--traj-iters", type=int, default=12)
    ap.add_argument("--limit-w", type=float, default=50.0, help="weight of the soft joint-limit rows (0: off)")
    ap.add_argument("--level-from", type=float, default=1.0, help="a foot stepping onto the platform levels from this fraction of its swing (1: only the last 10 frames)")
    args = ap.parse_args()
    kin = Kin()
    meta = yaml.safe_load(open(args.data / "metadata.yaml"))
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    out_meta = {"terrains": [], "motion_files": []}
    refs = {}
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import extend_climb  # repin (same directory)

    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if args.clips and not any(c in stem for c in args.clips):
            continue
        rname = ref_for(stem)
        if rname not in refs:
            refs[rname] = analyse_ref(args.ref_dir / f"{rname}.npz", kin)
        rf = refs[rname]
        ter = meta["terrains"][e["terrain_id"]]
        geoms = yaml.safe_load(open(args.data / ter["terrain_geoms"]))
        rung_g = sorted([g for g in geoms if g["type"] == "cylinder"], key=lambda g: g["pos"][2])
        rail_g = [g for g in geoms[1:] if g["type"] == "box" and g["size"][0] < 0.05]
        RP = np.array([g["pos"] for g in rung_g], float)
        slope = np.polyfit(RP[:, 2], RP[:, :2], 1)
        along_o = np.array([slope[0, 0], slope[0, 1], 1.0])
        dirh_o = slope[0] / np.linalg.norm(slope[0])
        lat_o = R_(rung_g[0]["quat"]).as_matrix()[:, 2]
        Mo = ladder_frame(along_o, dirh_o, lat_o)
        s_o = float(np.median(np.linalg.norm(np.diff(RP, axis=0), axis=1)))
        s_r = rf["s"] / rf["M"][2, 1]  # along-ladder spacing of the reference
        f = s_o / s_r
        mo = np.load(args.data / e["motion_file"])
        tg = dict(np.load(args.data / "motions" / f"{stem}.targets.npz"))
        Q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        T = len(Q)
        pin, track = tg["pin"].astype(float), tg["track"].astype(float)

        def rung_of(p):
            return int(np.argmin(np.abs(RP[:, 2] - p[2])))

        st_o = np.full((T, 4), FREE)
        for t in range(T):
            for k in range(4):
                p = pin[t, k]
                if not np.isnan(p[0]):
                    st_o[t, k] = FLOOR if p[2] < 0.06 else rung_of(p)
        on_rungs = np.where((st_o[:, :2] >= 0).all(1))[0]
        t_climb = int(on_rungs[0]) if len(on_rungs) else T
        # reference: maneuver start = first foot on the platform (this actor climbs on the rails all the way, so a rail grip alone
        # does not mark the step-over)
        sr = rf["st"]
        man = np.where((sr[:, :2] == PLAT).any(1))[0]
        t_m = int(man[0]) if len(man) else rf["T"]
        Mr, Er = rf["M"], rf["E"]
        R_full = Mo @ Mr.T
        yaw = math.atan2(dirh_o[1], dirh_o[0]) - math.atan2(rf["dirh"][1], rf["dirh"][0])
        R0 = Rotation.from_euler("z", yaw)
        slerp = Slerp([0, 1], Rotation.concatenate([R0, Rotation.from_matrix(R_full)]))
        # splice candidates: the feet in the same state (free, or on rungs k higher in the climb, both the same k, at least one
        # foot on a rung); each hand free in both, or held in both - on a rung (k higher) in the reference, or on a rail in the
        # reference while on any rung in the climb (the hand moves from our rung to the rail over the fade)
        cands = []
        for tr in range(t_m):
            a_ = sr[tr]
            if (a_[:2] < 0).any() and not ((a_[:2] == FREE) | (a_[:2] >= 0)).all():
                continue
            fh = a_[:2] >= 0
            if not fh.any() or (a_[:2] == FLOOR).any() or (a_ == PLAT).any() or (a_ == UNK).any():
                continue
            for tc in range(t_climb, T):
                b_ = st_o[tc]
                if not ((b_[:2] == FREE) == (a_[:2] == FREE)).all() or (b_[:2] == FLOOR).any():
                    continue
                kk = b_[:2][fh] - a_[:2][fh]
                if not (kk == kk[0]).all() or kk[0] < 0:
                    continue
                k = int(kk[0]); r0 = int(a_[:2][fh][0])
                ok = True
                for h in (2, 3):
                    if (a_[h] == FREE) != (b_[h] == FREE):
                        ok = False
                    elif a_[h] >= 0 and b_[h] - a_[h] != k:
                        ok = False
                if not ok or r0 + k >= len(RP):
                    continue
                cands.append((tr, tc, k, r0))
        if not cands:
            print(f"{stem}: no state match with {rname}, skipped", flush=True)
            continue

        def mapper(tr, k, r0):
            """mapping of reference positions for a splice: returns (map_pos(x, a), E_w, vE)"""
            O_r = rf["rung_pos"](r0)
            O_o = RP[r0 + k]
            vE = Mr.T @ (Er - O_r)

            def local(x):
                v = (x - O_r) @ Mr  # rows: points; columns: lat, along, n
                al = v[..., 1]
                v = v.copy()
                v[..., 1] = f * np.minimum(al, vE[1]) + np.maximum(0.0, al - vE[1])
                return v

            vEs = vE.copy(); vEs[1] = f * vE[1]
            E_w = O_o + Mo @ vEs

            def map_pos(x, a):
                # displacement from E in the reference ladder frame, stretched along the ladder, back to reference-world axes,
                # then rotated by slerp(a): a = 1 the full ladder alignment, a = 0 the upright (yaw-only) alignment
                x = np.asarray(x, float)
                dd = (local(x) - vEs) @ Mr.T
                return E_w + slerp([float(a)])[0].apply(dd.reshape(-1, 3)).reshape(dd.shape)

            return map_pos, E_w, O_o, O_r, vEs, local

        # highest rung held so far in the climb (any limb), per frame: a splice at tc must not leave a hold on a rung that the
        # platform removes (rung centre at or above its top - 4 cm)
        zh = np.full(T, -9.0)
        for t in range(T):
            for kk_ in range(4):
                if st_o[t, kk_] >= 0:
                    zh[t] = max(zh[t], RP[st_o[t, kk_], 2])
        zh = np.maximum.accumulate(zh)
        ok_c = [c_ for c_ in cands if zh[c_[1]] < mapper(c_[0], c_[2], c_[3])[1][2] - 0.04]
        n_phantom = len(cands) - len(ok_c)
        if not args.no_phantom_splice:
            n_phantom = 0
        elif ok_c:
            cands = ok_c
        else:
            print(f"{stem}: WARNING every splice leaves a climb hold above the platform", flush=True)
        best = None
        for tr, tc, k, r0 in cands:
            O_r_ = rf["rung_pos"](r0)
            v_ = (rf["q"][tr, :3] - O_r_) @ Mr
            v_[1] *= f  # below the platform: plain stretch
            p_w = RP[r0 + k] + Mo @ v_
            dp = np.linalg.norm(p_w - Q[tc, :3])
            qr_w = Rotation.from_matrix(R_full) * R_(rf["q"][tr, 3:7])
            dr = np.degrees((qr_w * R_(Q[tc, 3:7]).inv()).magnitude())
            dj = np.degrees(np.abs(rf["q"][tr, 7:] - Q[tc, 7:]).max())
            cost = dp * 100 + dj / 4 + dr / 2 + args.late_weight * (t_m - tr) / 50.0 + args.own_weight * (T - tc) / 50.0
            cands_cost = (cost, -tc, tr, tc, k, r0, dp, dr, dj)
            if best is None or cands_cost < best:
                best = cands_cost
        cost, _, tr, tc, k, r0, dp, dr, dj = best
        map_pos, E_w, O_o, O_r, vEs, local = mapper(tr, k, r0)
        # ramp of the upright map. The body (pelvis, joints) turns upright from the first foot on the platform until the hands let go of
        # the rails after both feet stand on it (``alpha``); while a hand still grips a rail its position is mapped with the full ladder
        # map (it grips a rail fixed to the leaned ladder) - per limb, see ``alpha_limb``.
        Tr = rf["T"]
        both = np.where((sr[:, :2] == PLAT).all(1))[0]
        t_both = int(both[0]) if len(both) else Tr - 1
        free_h = [t for t in range(t_both, Tr) if not ((sr[t, 2:] == RAIL) | (sr[t, 2:] >= 0)).any()]
        t_b = free_h[0] if free_h else Tr - 1
        t_a = max(tr, t_m - 25)
        t_b = max(t_b, t_a + 40)
        alpha = np.ones(Tr)
        for t in range(Tr):
            alpha[t] = 1.0 - float(min_jerk((t - t_a) / (t_b - t_a)))
        # mapped reference (root, limbs)
        n_top = Tr - tr
        Qm = np.zeros((n_top, Q.shape[1]))
        Pm = np.zeros((n_top, 4, 3))
        alpha_limb = np.repeat(alpha[:, None], 4, 1)
        w_rail = np.zeros((Tr, 4))
        for kk_ in (2, 3):
            on_rail = sr[:, kk_] == RAIL
            last = -10 ** 6
            for t in range(Tr):
                if on_rail[t]:
                    last = t
                w_ = 1.0 if on_rail[t] else max(0.0, 1.0 - (t - last) / 15.0)
                w_rail[t, kk_] = w_
                alpha_limb[t, kk_] = w_ * 1.0 + (1 - w_) * alpha[t]
        # --plat-shift: ramp 0 -> 1 over the swing of the first foot that lands on the platform (reference frames)
        ramp_sh = np.zeros(Tr)
        if args.plat_shift > 0:
            sw = []
            for kk_ in (0, 1):
                hs_ = rf["holds"][kk_]
                p0_ = [h_[0] for h_ in hs_ if h_[2] == PLAT and h_[1] > tr]
                if not p0_:
                    continue
                f0_ = min(p0_)
                prev_ = [h_[1] for h_ in hs_ if h_[1] <= f0_ and h_[2] != PLAT]
                sw.append((f0_, max(prev_) if prev_ else max(tr, f0_ - 25)))
            if sw:
                f0_, s0_ = min(sw)
                s0_ = max(s0_, tr)
                for t in range(Tr):
                    ramp_sh[t] = float(min_jerk((t - s0_) / max(1, f0_ - s0_)))
        for i, t in enumerate(range(tr, Tr)):
            a = alpha[t]
            Qm[i, :3] = map_pos(rf["q"][t, :3], a)
            Qm[i, 3:7] = (slerp([a])[0] * R_(rf["q"][t, 3:7])).as_quat(scalar_first=True)
            Qm[i, 7:] = rf["q"][t, 7:]
            for kk_ in range(4):
                Pm[i, kk_] = map_pos(rf["P"][t, kk_], alpha_limb[t, kk_])
            if args.plat_shift > 0 and ramp_sh[t] > 0:
                sh3 = np.zeros(3); sh3[:2] = -args.plat_shift * ramp_sh[t] * np.asarray(dirh_o, float)[:2]
                Qm[i, :3] += sh3
                for kk_ in range(4):
                    Pm[i, kk_] += sh3 * (1.0 - w_rail[t, kk_])
        # geometry of the top: platform top at E_w, rails extended, rungs below the platform
        zE = float(E_w[2])  # python float (yaml)
        face_u = float(E_w[:2] @ dirh_o) + args.edge
        keep = RP[:, 2] < zE - 0.04
        RPk = RP[keep]
        lat_h = Mo[:, 0]
        half = float(rung_g[0]["size"][1])

        def rail_point(p):
            """nearest point on the rail axis (side of p) and the inward lateral direction"""
            side = 1.0 if (p - E_w) @ lat_h > 0 else -1.0
            c = E_w + side * (half + 0.03) * lat_h
            ax = Mo[:, 1]
            return c + ((p - c) @ ax) * ax, -side * lat_h

        def nearest_rung(p):
            best_ = None
            ax = lat_h
            for c in RPk:
                d_ = p - c
                perp = d_ - (d_ @ ax) * ax
                dist = np.linalg.norm(perp)
                if best_ is None or dist < best_[0]:
                    best_ = (dist, c)
            return best_[1], ax

        # pins of the reference holds in the top part
        X = Pm.copy()
        hold = np.zeros((n_top, 4), bool)
        flat = np.zeros((n_top, 2), bool)
        edge_w = np.zeros((n_top, 4), bool)  # a free limb crossing the platform edge: tracked as firmly as a hold
        pins_k = [[] for _ in range(4)]
        rail_hand_al = []
        # climb hand holds on rungs the platform removes -> the rail extension at the same height (see 2.)
        n_rt, t_rt = 0, tc
        for kk_ in (2, 3):
            runs_ = []
            t_ = 0
            while t_ <= tc:
                if np.isnan(pin[t_, kk_, 0]):
                    t_ += 1
                    continue
                i_ = t_
                while t_ < T and not np.isnan(pin[t_, kk_, 0]) and np.linalg.norm(pin[t_, kk_] - pin[i_, kk_]) < 0.02:
                    t_ += 1
                runs_.append((i_, t_, pin[i_, kk_].copy()))
            nan0 = np.isnan(pin[:, kk_, 0]).copy()
            for i_, j_, p_ in runs_:
                if RP[rung_of(p_), 2] < zE - 0.04:
                    continue
                rp_, inward = rail_point(p_)
                g_ = rp_ + args.rail_off * inward - args.rail_off * Mo[:, 2]
                off = g_ - p_
                pin[i_:j_, kk_] = g_
                track[i_:j_, kk_] = g_
                a_ = i_ - 1
                while a_ >= 0 and nan0[a_]:
                    a_ -= 1
                ts_ = np.arange(a_ + 1, i_)
                if len(ts_):
                    track[ts_, kk_] += min_jerk((ts_ - a_) / (i_ - a_))[:, None] * off
                b_ = j_
                while b_ < T and nan0[b_]:
                    b_ += 1
                ts_ = np.arange(j_, min(b_, T))
                if len(ts_):
                    track[ts_, kk_] += (1 - min_jerk((ts_ - j_ + 1) / (b_ - j_ + 1)))[:, None] * off
                rail_hand_al.append(float((rp_ - E_w) @ Mo[:, 1]))
                n_rt += 1
                t_rt = min(t_rt, a_ + 1)
        for kk_, (kind, _, _) in enumerate(LIMBS):
            for i0, j0, c in rf["holds"][kk_]:
                if j0 <= tr:
                    continue
                i, j = max(i0, tr) - tr, j0 - tr
                mid = (i + j) // 2
                p = Pm[mid, kk_]
                if i0 <= tr and not np.isnan(pin[tc, kk_, 0]):
                    tgt = pin[tc, kk_].copy()  # held across the splice: the hold of our climb
                elif c >= 0:
                    rc, ax = nearest_rung(p)
                    if kind == "foot":
                        tgt = rc + ((p - rc) @ ax) * ax + np.array([0, 0, R_RUNG + args.foot_lift])
                    else:
                        inner = Qm[mid, :3] - rc
                        inner -= (inner @ ax) * ax
                        inner[2] = 0.0
                        inner /= max(np.linalg.norm(inner), 1e-6)
                        side = args.grip_inner * inner + np.array([0, 0, args.grip_up])
                        side -= (side @ ax) * ax
                        side /= np.linalg.norm(side)
                        tgt = rc + ((p - rc) @ ax) * ax + (R_RUNG + HAND_OFF) * side
                elif c == PLAT and kind == "foot":
                    p_end = Pm[j - 1, kk_].copy()
                    u = p_end[:2] @ dirh_o
                    if u < face_u + 0.05:
                        p_end[:2] += (face_u + 0.05 - u) * dirh_o
                    tgt = np.array([p_end[0], p_end[1], zE])
                    flat[i:j, kk_] = True
                elif c == RAIL and kind == "hand":
                    # the grip goes where the hand meets the rail (start of the hold), and that spot must stay within reach of the
                    # shoulder for the whole hold on the leaned ladder: clamp it along the rail so that it is at most --reach from
                    # the mapped shoulder (~ pelvis + 0.45 m along the torso) at every frame of the hold
                    rp_, inward = rail_point(Pm[i, kk_])
                    ax = Mo[:, 1]
                    sh = Qm[i:j, :3] + np.array([R_(Qm[t_, 3:7]).apply([0.0, 0.0, 0.45]) for t_ in range(i, j)])
                    best_s, best_cost = 0.0, None
                    for ds in np.linspace(-0.5, 0.5, 41):
                        c_ = rp_ + ds * ax
                        reach = np.linalg.norm(sh - c_, axis=1).max()
                        cost = max(0.0, reach - args.reach) * 10 + abs(ds)
                        if best_cost is None or cost < best_cost:
                            best_s, best_cost = ds, cost
                    rp_ = rp_ + best_s * ax
                    tgt = rp_ + args.rail_off * inward - args.rail_off * Mo[:, 2]  # wrapped round the rail from the inner side, on its climber side
                    rail_hand_al.append((rp_ - E_w) @ Mo[:, 1])
                else:
                    continue
                X[i:j, kk_] = tgt
                hold[i:j, kk_] = True
                pins_k[kk_].append((i, j, tgt, PLAT if (c == PLAT and kind == "foot") else c))
        # hand coverage (4.): >= 1 hand held from the splice until both feet stand on the platform (+ --hand-settle)
        def need_fr(pa, pb):
            return int(np.ceil(50 * max(0.25, 1.875 * float(np.linalg.norm(np.asarray(pb) - np.asarray(pa))) / args.limb_speed)))

        plat_start = [min([h[0] for h in pins_k[k_] if h[3] == PLAT], default=n_top) for k_ in (0, 1)]
        t_hend = min(n_top, max(plat_start) + round(args.hand_settle * 50))
        if args.hand_cover == "stepover":
            k1 = int(np.argmin(plat_start))
            t_hend = max([h[1] for h in pins_k[k1] if h[1] <= plat_start[k1] and h[3] != PLAT], default=plat_start[k1])
            t_hend = min(n_top, t_hend + round(args.cover_past * 50))
        elif args.hand_cover == "off":
            t_hend = 0
        hand_fix = 0
        for _ in range(80 if t_hend > 0 else 0):
            for kk_ in (2, 3):
                pins_k[kk_] = sorted([list(h) for h in pins_k[kk_]], key=lambda h: h[0])
            # reach time between consecutive holds of a hand (the speed limit below would take it from the earlier hold): two holds on
            # the same spot are one; else the earlier hold ends sooner only over frames the other hand holds (or after t_hend), the
            # rest by letting the hand wait (the later hold starts later; dropped if < 3 frames remain)
            changed = False
            for kk_ in (2, 3):
                hs = pins_k[kk_]
                hm_o = np.zeros(n_top, bool)
                for h in pins_k[5 - kk_]:
                    hm_o[h[0]:h[1]] = True
                hm_o[t_hend:] = True
                n_ = 0
                while n_ + 1 < len(hs):
                    a, b = hs[n_], hs[n_ + 1]
                    if np.linalg.norm(np.asarray(a[2]) - np.asarray(b[2])) < 0.03 and b[0] - a[1] < 25:
                        a[1] = max(a[1], b[1])
                        del hs[n_ + 1]
                        changed = True
                        continue
                    deficit = need_fr(a[2], b[2]) - (b[0] - a[1])
                    if deficit <= 0:
                        n_ += 1
                        continue
                    ca = 0
                    while ca < deficit and a[1] - ca - 1 >= a[0] + 3 and hm_o[a[1] - ca - 1]:
                        ca += 1
                    a[1] -= ca
                    b[0] += deficit - ca
                    changed = True
                    if b[1] - b[0] < 3:
                        del hs[n_ + 1]
                    else:
                        n_ += 1
            hm = np.zeros(n_top, bool)
            for kk_ in (2, 3):
                for h in pins_k[kk_]:
                    hm[min(h[0] + (args.grasp_settle if h[0] > 0 else 0), h[1]):h[1]] = True
            gaps = runs(~hm[:t_hend])
            if not gaps:
                if changed:
                    continue
                break
            g0, g1 = gaps[0]
            opts = []
            for kk_ in (2, 3):
                hs = pins_k[kk_]
                prev = [h for h in hs if h[1] <= g0]
                nxt = [h for h in hs if h[0] >= g1]
                virt = [0, 0, track[tc, kk_].copy(), None]  # where the limb is at the splice
                if prev:
                    h, nh = prev[-1], (nxt[0] if nxt else None)
                    end = min(n_top, g1 + 3)
                    ok = nh is None or nh[0] - end >= need_fr(h[2], nh[2]) or nh[1] - (end + need_fr(h[2], nh[2])) >= 3
                    opts.append((not ok, g1 - h[1], "end", kk_, h, end))
                if nxt:
                    h, ph = nxt[0], (prev[-1] if prev else virt)
                    start = max(0, g0 - 3 - args.grasp_settle)
                    ok = start - ph[1] >= need_fr(ph[2], h[2])
                    opts.append((not ok, h[0] - g0, "start", kk_, h, start))
            if not opts:
                break
            bad, _, side_, kk_, h, f_ = min(opts, key=lambda o: (o[0], o[1]))
            if side_ == "end":
                h[1] = f_
                hs = pins_k[kk_]
                i_ = hs.index(h)
                if i_ + 1 < len(hs):
                    nh = hs[i_ + 1]
                    nh[0] = max(nh[0], f_ + need_fr(h[2], nh[2]))
                    if nh[1] - nh[0] < 3:
                        del hs[i_ + 1]
            else:
                h[0] = f_
            hand_fix += 1
        if os.environ.get("TOPDBG"):
            print("   t_hend", t_hend, "plat_start", plat_start, "hand pins", [[(h[0], h[1], h[3]) for h in pins_k[kk_]] for kk_ in (2, 3)])
        for kk_ in (2, 3):
            pins_k[kk_] = [tuple(h) for h in sorted(pins_k[kk_], key=lambda h: h[0])]
            hold[:, kk_] = False
            for i, j, tgt, c in pins_k[kk_]:
                X[i:j, kk_] = tgt
                hold[i:j, kk_] = True
        # between / around holds: the mapped path shifted onto the pins (offset blend)
        segs_k = [[] for _ in range(4)]  # per limb: the hold list incl. the virtual start / end holds, (i, j, target, class)
        for kk_ in range(4):
            hs = sorted(pins_k[kk_], key=lambda h: h[0])
            if not hs or hs[0][0] > 0:  # free at the splice: start from where our limb is (track at tc), as a virtual hold
                hs = [(0, 0, track[tc, kk_].copy(), None)] + hs
                if len(hs) == 1:
                    hs.append((n_top, n_top, Pm[-1, kk_].copy(), None))
            segs_k[kk_] = hs
            for (a0, a1, pa, _), (b0, b1, pb, _) in zip(hs[:-1], hs[1:]):
                if b0 - a1 < 1:
                    continue
                ts = np.arange(a1, b0)
                sw = min_jerk((ts - a1 + 1) / (b0 - a1 + 1))[:, None]
                ref_a = Pm[max(a1 - 1, 0), kk_]
                ref_b = Pm[min(b0, n_top - 1), kk_]
                X[ts, kk_] = Pm[ts, kk_] + (1 - sw) * (pa - ref_a) + sw * (pb - ref_b)
            # a reach must not be faster than --limb-speed: where the free path between two holds would, it is replaced by a
            # min-jerk reach from pa to pb whose duration fits (taking frames from the end of the earlier hold if needed)
            hs2 = sorted([h for h in hs], key=lambda h: h[0])
            for (a0, a1, pa, _), (b0, b1, pb, _) in zip(hs2[:-1], hs2[1:]):
                if b0 - a1 < 1:
                    continue
                seg = X[max(a1 - 1, 0):b0 + 1, kk_]
                v_max = np.linalg.norm(np.diff(seg, axis=0), axis=1).max() * 50 if len(seg) > 1 else 0.0
                if v_max <= args.limb_speed:
                    continue
                dist = np.linalg.norm(pb - pa)
                need = int(np.ceil(50 * max(0.25, 1.875 * dist / args.limb_speed)))  # min-jerk peak speed = 1.875 * mean
                start = max(a0 + 3, b0 - need) if a1 > a0 else max(0, b0 - need)
                start = min(start, a1)
                ts = np.arange(start, b0)
                if len(ts) == 0:
                    continue
                sw = min_jerk((ts - start + 1) / (b0 - start + 1))[:, None]
                bow = np.sin(np.pi * (ts - start + 1) / (b0 - start + 1))[:, None] * (-0.05 * Mo[:, 2])
                X[ts, kk_] = pa + sw * (pb - pa) + bow
                hold[start:a1, kk_] = False
                if kk_ < 2:
                    flat[start:a1, kk_] = False
            if hs and hs[-1][1] < n_top and hs[-1][1] > hs[-1][0]:
                j1 = hs[-1][1]
                for t in range(j1, n_top):
                    sw = float(min_jerk((t - j1 + 1) / 11))
                    X[t, kk_] = Pm[t, kk_] + (1 - sw) * (hs[-1][2] - Pm[j1 - 1, kk_])
        # Clearing the platform edge, without steps in the targets (a target that jumps drags the whole body along in one frame):
        # - a foot stepping from the ladder onto the platform gets an explicit swing: up above the edge first, then forward over it,
        #   then down onto its hold (min-jerk pieces, timing searched for the lowest peak speed that keeps the clearance);
        # - other free feet / hands: a floor under the target that is continuous in the position along the climb (zero in front of
        #   the face, rising over a few cm to the clearance height above the platform), so the clamp can bend the path but not step it
        #   (a foot shuffling on the platform: floor at the platform top).
        edge_band = 0.20  # the foot (sole from ~13 cm behind to ~12 cm ahead of the pin point) overlaps the platform before the pin does

        stepups = []  # (foot, first, end) of the swings from the ladder onto the platform

        def floor_z(u, clear, start):
            return zE + clear - 6.0 * np.maximum(0.0, start - u)

        def lift(s0, s1, kk_, clear, start):
            """raise the free targets s0 .. s1-1 onto the floor; tapered to 0 over 6 frames next to a hold (the hold itself is valid)"""
            u = X[s0:s1, kk_, :2] @ dirh_o
            lo = floor_z(u, clear, start)
            idx = np.arange(s0, s1)
            dist_ = np.minimum(idx - s0 + 1, (s1 - idx) if s1 < n_top else 10 ** 6)
            if s0 == 0:
                dist_ = np.minimum(idx + 1 + 6, dist_)  # the splice start is not a hold of this part: no taper there
            tap = min_jerk(dist_ / 6.0)
            raise_ = tap * np.maximum(0.0, lo - X[s0:s1, kk_, 2])
            X[s0:s1, kk_, 2] += raise_
            edge_w[s0:s1, kk_] |= raise_ > 0.01  # firm only where the clearance actually moved the target

        for kk_ in range(4):
            hs = segs_k[kk_]
            for (a0, a1, pa, ca), (b0, b1, pb, cb) in zip(hs[:-1], hs[1:]):
                fr = [t for t in range(a0, b0) if not hold[t, kk_]]
                if not fr:
                    continue
                s0, s1 = fr[0], b0  # free frames s0 .. s1 - 1
                p0 = X[s0 - 1, kk_].copy() if s0 > 0 else track[tc, kk_].copy()
                if kk_ < 2 and cb == PLAT and ca != PLAT:
                    seg_ = step_up(p0, pb, s1 - s0, zE, face_u - edge_band, dirh_o, X[s0:s1, kk_].copy(), vmax_ok=args.limb_speed / 50)
                    X[s0:s1, kk_] = seg_
                    stepups.append((kk_, s0, s1))
                    # firm only near the edge corner (past the band, below the clearance + 6 cm)
                    edge_w[s0:s1, kk_] = (seg_[:, :2] @ dirh_o > face_u - edge_band) & (seg_[:, 2] < zE + 0.17)
                    continue
                if kk_ < 2 and ca == PLAT:
                    clear, start = 0.0, face_u + 0.13
                elif kk_ < 2:
                    clear, start = 0.09, face_u - 0.12
                else:
                    clear, start = 0.05, face_u - 0.05
                lift(s0, s1, kk_, clear, start)
            if hs[-1][1] < n_top and hs[-1][1] > hs[-1][0]:  # after the last hold (released till the end)
                t1 = hs[-1][1]
                clear, start = ((0.0, face_u + 0.13) if hs[-1][3] == PLAT else (0.09, face_u - 0.12)) if kk_ < 2 else (0.05, face_u - 0.05)
                lift(t1, n_top, kk_, clear, start)
        # light smoothing of the free stretches (endpoints = the holds) to round off the kinks of the clamps / piecewise paths
        for kk_ in range(4):
            free = ~hold[:, kk_]
            for s0, s1 in runs(free):
                if s1 - s0 < 3:
                    continue
                a_ = X[s0 - 1, kk_] if s0 > 0 else track[tc, kk_]
                b_ = X[s1, kk_] if s1 < n_top else None
                seg = np.concatenate([[a_], X[s0:s1, kk_]] + ([[b_]] if b_ is not None else []))
                lo_seg = seg[:, 2].copy()
                for _ in range(12):
                    inner = 0.25 * seg[:-2] + 0.5 * seg[1:-1] + 0.25 * seg[2:]
                    seg[1:-1] = inner
                    if b_ is None:
                        seg[-1] = seg[-2]
                    seg[:, 2] = np.maximum(seg[:, 2], lo_seg - 0.02)  # never sag more than 2 cm below the cleared path
                X[s0:s1, kk_] = seg[1:1 + (s1 - s0)]
        # IK of the top part
        # a kinematics model with this platform block (for the leg-vs-edge clearance in the IK)
        cxy_ = E_w[:2] + (args.edge + args.depth / 2) * dirh_o
        qy_ = Rotation.from_euler("z", math.atan2(dirh_o[1], dirh_o[0])).as_quat(scalar_first=True)
        kin_b = Kin(limit_w=args.limit_w, block=dict(pos=[float(cxy_[0]), float(cxy_[1]), zE / 2], quat=[float(x) for x in qy_], size=[args.depth / 2, args.width / 2, zE / 2]))
        # limb weights: 100 on a hold / near the edge, 30 free; the change is ramped over 6 frames (a step in the weight is a step in
        # how hard the limb pulls the body)
        # sole levelling of a foot landing on the platform: ramped in over the 10 frames before the landing (and out after it)
        flat_w = flat.astype(float)
        for k_ in range(2):
            base_ = flat[:, k_].astype(float)
            for dd in range(1, 11):
                flat_w[:-dd, k_] = np.maximum(flat_w[:-dd, k_], base_[dd:] * (1 - dd / 11))
                flat_w[dd:, k_] = np.maximum(flat_w[dd:, k_], base_[:-dd] * (1 - dd / 11))
        flat_w = min_jerk(flat_w)
        # stance orientation of a foot on the platform: level, with the yaw of the mapped reference foot at the end of that hold
        # (applied with the ramped sole weight, so the foot turns level / to its yaw while it comes down, then stays put)
        foot_rot = np.full((n_top, 2, 4), np.nan)
        for k_ in range(2):
            for s0, s1 in runs(flat[:, k_]):
                kin.limbs(Qm[s1 - 1])
                xa = kin.d.xmat[kin.bids[k_]].reshape(3, 3)[:, 0]
                q_y = Rotation.from_euler("z", math.atan2(xa[1], xa[0])).as_quat(scalar_first=True)
                lo_, hi_ = max(0, s0 - 11), min(n_top, s1 + 11)
                foot_rot[lo_:hi_, k_] = q_y
        # a foot swinging up onto the platform turns to its stance orientation over the second half of the swing (full at the
        # touchdown), not only in the last frames: else it lands toe-down (the ankle at its stop) and its toes sink into the platform
        for k_, s0, s1 in stepups:
            if s1 >= n_top or np.isnan(foot_rot[s1, k_, 0]):
                continue
            f0_ = args.level_from
            if f0_ >= 1.0:
                continue
            ramp = min_jerk((np.arange(s0, s1) - s0 + 1 - f0_ * (s1 - s0)) / max(1.0, (1.0 - f0_) * (s1 - s0)))
            flat_w[s0:s1, k_] = np.maximum(flat_w[s0:s1, k_], ramp)
            foot_rot[s0:s1, k_] = foot_rot[s1, k_]
        firm = (hold | edge_w).astype(float)
        Wl = np.zeros((n_top, 4))
        for k_ in range(4):
            near = firm[:, k_].copy()
            for dd in range(1, 7):
                near[:-dd] = np.maximum(near[:-dd], firm[dd:, k_] * (1 - dd / 7))
                near[dd:] = np.maximum(near[dd:], firm[:-dd, k_] * (1 - dd / 7))
            Wl[:, k_] = 30.0 + 70.0 * min_jerk(near)
        Qt = np.zeros_like(Qm)
        qi = Qm[0].copy()
        for i in range(n_top):
            qi = kin_b.ik(qi, Qm[i, :3], Qm[i, 3:7], Qm[i, 7:], X[i], Wl[i], flat=tuple(flat_w[i]), foot_rot=foot_rot[i], prev=(Qt[i - 1] if i else Q[tc - 1]),
                          edge=(kin_b.block_id, zE, dirh_o))
            Qt[i] = qi
        # splice, solved as one trajectory: the window = the last --blend s of the climb + the whole top part. Climb frames keep their
        # pins (track weights 100 on a pin, 30 free) and are drawn to their own pose; top frames to the mapped reference. The
        # acceleration penalty spreads the pose mismatch at the seam and any targets that do not fit together over time (no jumps).
        newpin = np.concatenate([pin[:tc], np.where(hold[..., None], X, np.nan)], 0)
        newtrack = np.concatenate([track[:tc], X], 0)
        nb = max(0, min(max(round(args.blend * 50), tc - t_rt + 10), tc - t_climb - 3))  # back over re-gripped climb frames
        w0 = tc - nb
        edge_ = (kin_b.block_id, zE, dirh_o)
        trefs, Q0 = [], []
        for t in range(w0, tc):
            hp = ~np.isnan(pin[t, :, 0])
            trefs.append(dict(root_p=Q[t, :3], root_q=Q[t, 3:7], joints=Q[t, 7:], X=track[t], w=np.where(hp, 100.0, 30.0), w_root=1.0,
                             w_post=0.3, flat=(0.0, 0.0), edge=edge_))
            Q0.append(Q[t])
        for i in range(n_top):
            trefs.append(dict(root_p=Qm[i, :3], root_q=Qm[i, 3:7], joints=Qm[i, 7:], X=X[i], w=Wl[i], w_root=1.0, w_post=0.1,
                             flat=tuple(flat_w[i]), edge=edge_, foot_rot=foot_rot[i]))
            Q0.append(Qt[i])
        Q0 = np.array(Q0)
        acc_w = tuple(float(x) for x in args.acc_weight.split(","))
        Qw = kin_b.traj_ik(Q0, Q[w0 - 2:w0], trefs, iters=args.traj_iters, w_acc=acc_w)
        newQ = np.concatenate([Q[:w0], Qw], 0)
        Qt = Qw[nb:]
        if os.environ.get("TOPDBG"):
            print("   final hand gaps", runs(~hold[:t_hend, 2:].any(1)))
            np.savez(args.out / f"debug_{stem}.npz", Qm=Qm, Qt=Qt, X=X, Pm=Pm, hold=hold, Wl=Wl, flat_w=flat_w, edge_w=edge_w, tc=tc, tr=tr,
                     alpha=alpha[tr:], Q0=Q0[nb:])
        # terrain
        ng = [geoms[0]]
        for g in rung_g:
            if g["pos"][2] < zE - 0.04:
                ng.append(g)
        ext = max([0.6] + [a_ + 0.25 for a_ in rail_hand_al])
        top_z = zE + ext * Mo[2, 1]
        for g in rail_g:
            g2 = dict(g)
            g2["pos"] = [float(g["pos"][0]), float(g["pos"][1]), round(float(top_z) / 2, 5)]
            ng.append(g2)
        cxy = E_w[:2] + (args.edge + args.depth / 2) * dirh_o
        qy = Rotation.from_euler("z", math.atan2(dirh_o[1], dirh_o[0])).as_quat(scalar_first=True)
        ng.append({"type": "box", "pos": [round(float(cxy[0]), 5), round(float(cxy[1]), 5), round(zE / 2, 5)], "quat": [round(float(x), 6) for x in qy],
                   "size": [float(args.depth) / 2, float(args.width) / 2, round(zE / 2, 5)]})
        name = Path(ter["terrain_geoms"]).name
        with open(args.out / "terrains" / name, "w") as fh:
            yaml.safe_dump(ng, fh, sort_keys=False)
        write_stl(ng, args.out / "terrains" / name.replace(".geoms.yaml", ".stl"))
        np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(50.0), joint_names=mo["joint_names"],
                 joint_pos=newQ[:, 7:].astype(np.float32), base_pos_w=newQ[:, :3].astype(np.float32), base_quat_w=newQ[:, 3:7].astype(np.float32))
        tg["pin"], tg["track"] = newpin.astype(np.float32), newtrack.astype(np.float32)
        np.savez(args.out / "motions" / f"{stem}.targets.npz", **tg)
        tid = len(out_meta["terrains"])
        out_meta["terrains"].append({"terrain_id": tid, "terrain_file": ter["terrain_file"], "terrain_geoms": ter["terrain_geoms"]})
        out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        Po = np.array([kin.limbs(Qt[i]) for i in range(n_top)])
        perr = np.linalg.norm(Po - X, axis=2)[hold]
        print(f"{stem[25:]:15s} ref {rname[27:]:18s} splice climb {tc}/{T} <-> ref {tr} (step-over at {t_m}, +{k} rungs, f {f:.3f}) mismatch root "
              f"{dp * 100:.1f} cm {dr:.1f} deg joints {dj:.0f} deg | platform z {zE:.2f}, {int(keep.sum())} rungs, rails +{ext:.2f} m | top {n_top / 50:.1f} s, "
              f"pin err p95 {np.quantile(perr, .95) * 100:.1f} max {perr.max() * 100:.1f} cm | {T} -> {len(newQ)} frames | climb holds moved to the rails {n_rt} "
              f"(window {nb} frames), splices dropped {n_phantom}, hand coverage fixes {hand_fix}, frames w/o hand {int((~hold[:t_hend, 2:].any(1)).sum())} / {t_hend}", flush=True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

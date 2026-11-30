"""Repair the retargeting glitches inside ACP TerrainMotion clips (stepstones): stance-foot teleports, one- / few-frame spikes, a start in motion.

The stepping-stone clips (hhtools interaction-mesh retarget, AMASS KIT / EKUT) have glitches that the human source does not have (EKUT 234
SS1D101: human ankles and root change velocity by <= 0.5 m/s per frame at 100 Hz, the retarget CSV by up to 0.97 m/s (root) / 8 rad/s (joints)
at single frames, e.g. 100 Hz frames 42-45, 71-72, 97-98). In the 50 Hz clips they show as

- one- or two-frame spikes: the pelvis drops ~1 cm and both feet jump 4-8 cm for one frame and come back;
- stance-foot teleports: a planted foot jumps 5-10 cm within one or two frames and stays there (ss_ekut234_ss1d101: the left foot of one
  stance stands at three places 7-10 cm apart while the human ankle does not move);
- a start in motion (a step under way at frame 0, so the start cannot be cut later without cutting the step).

Measure (``velocity spike`` of a signal, per step t = frame t -> t + 1): the step velocity differs from both neighbouring step velocities in the
same direction, spike = the smaller of the two differences. A landing / take-off changes the velocity once (no spike); a frame that is off and
comes back, or a jump that stays, does. Levels (RP1 datasets of 2026-11-29, per-step spike p99.9 / max): ankle of the clean stairs_v1 0.30 /
0.41 m/s, ladder_v2 0.09 / 0.36, amass_stairs_v2 0.65 / 1.08, but stepstones 2.4 / 3.5; pelvis stairs_v1 0.09 / 0.13, stepstones 0.4 / 0.8.

Repair, per clip (``repair <source> --out <new>``):

1. Stances (needs ``--human``): the source (human) ankle is the reference for when a foot stands. Over every run of >= ``MIN_SEG`` frames in
   which the human ankle is at rest (speed < ``HUMAN_STILL``, staying within ``HUMAN_SPREAD`` of its median; one frame off each end), the robot
   ankle is held at one pose: the median position of the run, the orientation of the run frame nearest to it (runs where it moves less than
   ``STILL_DEV`` are left alone), ramped in / out over ``RAMP`` frames outside the run; leg IK (six joints, position and orientation; a frame
   out of reach gets the largest reachable part of the correction). Pelvis and the other joints are not touched. The human feet come from the
   AMASS source of the clip (``human-feet``: the hhtools ``export_src`` joint files), clip frame t = source frame (t + start cut) * 2.
2. Spikes: frames around a step with an ankle spike > ``FOOT_SPIKE``, a pelvis spike > ``PELVIS_SPIKE`` or a joint spike > ``JOINT_SPIKE`` are
   replaced by a cubic Hermite interpolation (pelvis position, joints; slerp of the pelvis orientation) between the good frames around them,
   with the velocities of the neighbouring steps; a foot in contact at both ends (< 3 cm apart) is held on the blend of its two end poses by
   leg IK (position and orientation), so the stance foot does not slide. Repeated with windows grown by one frame until no step is above the
   levels (at most ``MAX_ITER`` times). A window that reaches the first / last frame is cut off instead (at most ``EDGE_CUT`` frames).
   Then every changed frame whose foot is more than ``PEN_TOL`` deeper in the terrain than in the source frame (mj_geomDistance of the foot capsules to the terrain boxes
   of ``geoms.yaml``) gets its ankle raised by the difference, spread as a tent over ``LIFT_RAMP`` frames on each side (leg IK); spikes and
   lift are repeated up to 3 times.
3. Start in motion: if the first step still has a joint faster than ``EASE_QD`` rad/s, the pelvis faster than ``EASE_V`` m/s or an ankle faster
   than ``EASE_FOOT`` m/s, the first ``EASE_W`` frames are replaced by 2 x ``EASE_W`` frames that play them with constant acceleration from rest
   (time warp s(u) = W (u / 2W)^2: the reference starts at zero velocity and meets the clip at its own speed; pure retiming, a planted foot
   stays planted).

``--no-ik``: steps 2 (interpolation, edge cuts) only, without the foot pins and the penetration lift, and no stance pins: the joints are never
solved for (raw retargets that must keep their own joint angles, stepstones_v7).

A clip that still fails the whole-clip check of ``fix_start_glitch`` after the repair with stance pins is repaired again without them and the
better result is kept (``fallback`` in repair.yaml). Clips not matching ``--select`` (or, with ``--select-flagged``, without a step above the
flag levels of that check) are linked to the source unchanged. The contact sidecars of the repaired clips are relabelled from the repaired motions (``label_contacts --robot rp1``, the parameters of the source sidecars, which
are label_contacts' defaults). Every changed frame is listed in ``repair.yaml`` (per clip: frames in the new numbering, what was done,
spikes before / after, IK residuals) and summed up in ``FIX_NOTES.md``; ``terrains/`` is a symlink to the source's.

    python -m instinct_mj.scripts.acp.repair_glitch_frames human-feet <export_src dir> --out <feet npz>
    python -m instinct_mj.scripts.acp.repair_glitch_frames repair <source dataset> --out <new dataset> [--select REGEX]
        [--human <feet npz> --human-offsets <start_fix.yaml>] [--workers 16]

CPU only (``CUDA_VISIBLE_DEVICES=""``).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

FOOT_SPIKE, PELVIS_SPIKE, JOINT_SPIKE = 0.8, 0.2, 3.0  # m/s, m/s, rad/s per step
PIN_MAX, RAMP, MIN_SEG = 0.03, 4, 6
HUMAN_STILL, HUMAN_SPREAD, STILL_DEV = 0.05, 0.015, 0.01  # human ankle at rest: speed [m/s], spread of the run [m]; a robot stance that moves less is left alone
PEN_TOL, LIFT_RAMP = 0.005, 3  # m: a changed frame whose foot is deeper in the terrain is lifted (the source clips reach 0.4 cm)
IK_TOL = 0.005
IK_MAX_DQ = 0.6  # rad: an IK solution that turns a leg joint further than this from the frame's own pose is rejected (branch flip)
ROBOT_STILL_V, ROBOT_PATH = 0.25, 0.04  # robot-only stance (no human source): ankle speed [m/s], ankle path of the run without the spike steps [m]  # a pinned frame whose IK misses by more keeps a partial correction (bisection on the blend weight)
MAX_ITER, EDGE_CUT = 6, 12
EASE_QD, EASE_V, EASE_FOOT, EASE_W = 5.0, 0.3, 0.5, 10
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
LEG_JOINTS = tuple(tuple(f"{s}_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")) for s in ("left", "right"))
FOOT_IDX = (3, 4)
SOLE_FWD = 0.04  # sole centre ahead of the ankle_roll origin along the foot x axis [m]


def spike(x: np.ndarray, fps: float) -> np.ndarray:
    """x (T, ..., dim) -> (T - 1, ...) velocity spike of every step (0 at the first / last step)"""
    v = np.diff(x, axis=0) * fps
    a, b = v[1:-1] - v[:-2], v[1:-1] - v[2:]
    s = np.where((a * b).sum(-1) > 0, np.minimum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)), 0.0)
    pad = np.zeros((1,) + s.shape[1:])
    return np.concatenate([pad, s, pad])


def quat_slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    dot = min(1.0, float(np.dot(q0, q1)))
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = np.arccos(dot)
        q = (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def mat_slerp(r0: np.ndarray, r1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q0, r0.reshape(-1))
    mujoco.mju_mat2Quat(q1, r1.reshape(-1))
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, quat_slerp(q0, q1, s))
    return out.reshape(3, 3)


def segments(flag: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for t, f in enumerate(list(flag) + [False]):
        if f and start is None:
            start = t
        elif not f and start is not None:
            out.append((start, t - 1))
            start = None
    return out


class Kin:
    """RP1 forward kinematics of the feet and leg IK."""

    def __init__(self, joint_names, boxes: list | None = None):
        from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

        spec = get_acp_rp1_spec()
        for i, g in enumerate(boxes or []):  # the terrain primitives (no contacts: only mj_geomDistance)
            size = list(g["size"]) + [0.0] * (3 - len(g["size"]))
            spec.worldbody.add_geom(name=f"terrain{i}", type=getattr(mujoco.mjtGeom, f"mjGEOM_{g['type'].upper()}"), pos=g["pos"],
                                    quat=g.get("quat", [1, 0, 0, 0]), size=size, contype=0, conaffinity=0)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        names = list(joint_names)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in names])
        self.feet = [self.m.body(n).id for n in FEET]
        self.leg_q = [np.array([names.index(j) for j in leg]) for leg in LEG_JOINTS]  # columns of joint_pos
        self.leg_dof = [np.array([self.m.jnt_dofadr[self.m.joint(j).id] for j in leg]) for leg in LEG_JOINTS]
        self.leg_range = [np.array([self.m.jnt_range[self.m.joint(j).id] for j in leg]) for leg in LEG_JOINTS]
        self.terrain = [self.m.geom(f"terrain{i}").id for i in range(len(boxes or []))]
        self.foot_geoms = [[g for g in range(self.m.ngeom) if self.m.geom_contype[g] and self.m.geom_bodyid[g] == b] for b in self.feet]

    def foot_clearance(self, foot: int) -> float:
        """signed distance of the foot's collision geoms to the terrain (posed by ``set``; negative = inside)"""
        ft = np.zeros(6)
        return min((mujoco.mj_geomDistance(self.m, self.d, g, tg, 0.3, ft) for g in self.foot_geoms[foot] for tg in self.terrain), default=1.0)

    def set(self, p, quat, q):
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[self.qadr] = p, quat, q
        mujoco.mj_kinematics(self.m, self.d)

    def feet_traj(self, mo: dict) -> tuple[np.ndarray, np.ndarray]:
        T = len(mo["joint_pos"])
        pos, mat = np.zeros((T, 2, 3)), np.zeros((T, 2, 3, 3))
        for t in range(T):
            self.set(mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t])
            pos[t] = self.d.xpos[self.feet]
            mat[t] = self.d.xmat[self.feet].reshape(2, 3, 3)
        return pos, mat

    def ik(self, p, quat, q, foot: int, tpos, tmat=None, iters: int = 80) -> tuple[np.ndarray, float]:
        """leg joints of ``foot`` so that its ankle_roll body reaches tpos (and tmat if given); returns joint_pos, position residual [m]"""
        q = q.astype(np.float64).copy()
        q0 = q.copy()
        b, cols, qc, rng = self.feet[foot], self.leg_dof[foot], self.leg_q[foot], self.leg_range[foot]
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        err = 0.0
        for _ in range(iters):
            self.set(p, quat, q)
            mujoco.mj_comPos(self.m, self.d)
            ep = tpos - self.d.xpos[b]
            err = float(np.linalg.norm(ep))
            R = self.d.xmat[b].reshape(3, 3)
            if tmat is not None:
                er = 0.5 * sum(np.cross(R[:, i], tmat[:, i]) for i in range(3))
            if err < 2e-4 and (tmat is None or np.linalg.norm(er) < 2e-3):
                break
            mujoco.mj_jacBody(self.m, self.d, jacp, jacr, b)
            if tmat is None:
                J, e = jacp[:, cols], ep
            else:
                J, e = np.vstack([jacp[:, cols], 0.2 * jacr[:, cols]]), np.concatenate([ep, 0.2 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(len(e)), e)
            q[qc] = np.clip(q[qc] + np.clip(dq, -0.2, 0.2), rng[:, 0], rng[:, 1])
        if np.abs(q[qc] - q0[qc]).max() > IK_MAX_DQ:  # another IK branch (a leg joint turned far): rejected
            return q0.astype(np.float32), np.inf
        return q.astype(np.float32), err


def box_margin(xyz: np.ndarray, boxes: list[dict]) -> float:
    """horizontal margin of a point to the edge of the highest axis-aligned box top below it (-inf: none; the floor slab counts 0.3 m)"""
    best = None
    for g in boxes:
        if g.get("type") != "box":
            continue
        c, h = np.asarray(g["pos"], float), np.asarray(g["size"], float)
        top = c[2] + h[2]
        if (np.abs(xyz[:2] - c[:2]) <= h[:2]).all() and top <= xyz[2] + 0.02 and (best is None or top > best[0]):
            best = (top, min(0.3, float(np.min(h[:2] - np.abs(xyz[:2] - c[:2])))))
    return -np.inf if best is None else best[1]


def clip_spikes(mo: dict, kin: Kin) -> dict[str, np.ndarray]:
    fps = float(mo["framerate"])
    fp, _ = kin.feet_traj(mo)
    return {"foot": spike(fp, fps), "pelvis": spike(mo["base_pos_w"][:, None].astype(float), fps)[:, 0],
            "joint": spike(mo["joint_pos"][:, :, None].astype(float), fps).max(1)}


def bad_steps(sp: dict) -> np.ndarray:
    return (sp["foot"].max(1) > FOOT_SPIKE) | (sp["pelvis"] > PELVIS_SPIKE) | (sp["joint"] > JOINT_SPIKE)


def pin_stances(mo: dict, still: np.ndarray, kin: Kin, boxes: list, log: list, modified: np.ndarray) -> None:
    """still (T, 2): the source (human) ankle of the frame is at rest. Over every run of still frames (>= MIN_SEG, one frame off each end) the
    robot ankle is held at one pose: the median position of the run, the orientation of the run frame nearest to it; ramped in / out over
    RAMP frames outside the run. Leg IK (6 joints, position and orientation); pelvis and the other joints untouched."""
    T = len(mo["joint_pos"])
    fp, fm = kin.feet_traj(mo)
    target = [dict() for _ in range(2)]  # frame -> (pos, mat)
    for f in range(2):
        for a, b in segments(still[:, f]):
            a, b = a + 1, b - 1
            if b - a + 1 < MIN_SEG:
                continue
            P = np.median(fp[a:b + 1, f], axis=0)
            dev = np.linalg.norm(fp[a:b + 1, f, :2] - P[:2], axis=1)
            if dev.max() < STILL_DEV:
                continue
            k0 = a + int(np.argmin(np.linalg.norm(fp[a:b + 1, f] - P, axis=1)))
            Rm = fm[k0, f]
            for t in range(a, b + 1):
                target[f][t] = (P, Rm)
            for side, edge in ((-1, a), (1, b)):
                dP, dR = P - fp[edge, f], Rm @ fm[edge, f].T
                for k in range(1, RAMP + 1):
                    t = edge + side * k
                    if 0 <= t < T and t not in target[f]:
                        w = 1 - k / (RAMP + 1)
                        target[f][t] = (fp[t, f] + w * dP, mat_slerp(np.eye(3), dR, w) @ fm[t, f])
            sole = P + Rm[:, 0] * SOLE_FWD
            log.append({"kind": "stance_pin", "foot": "LR"[f], "frames": [int(a), int(b)], "max_dev_cm": round(float(dev.max()) * 100, 1),
                        "sole_box_margin_cm": round(float(box_margin(sole, boxes)) * 100, 1) if np.isfinite(box_margin(sole, boxes)) else None})
    res, partial = [], 0
    for f in range(2):
        for t, (P, R) in sorted(target[f].items()):
            args_t = (mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t], f)
            q, err = kin.ik(*args_t, P, R)
            if err > IK_TOL:  # out of reach: the largest blend towards the target that the leg reaches
                lo, hi, best = 0.0, 1.0, (mo["joint_pos"][t].copy(), 0.0)
                for _ in range(6):
                    w = (lo + hi) / 2
                    qw, ew = kin.ik(*args_t, fp[t, f] + w * (P - fp[t, f]), mat_slerp(fm[t, f], R, w))
                    if ew <= IK_TOL:
                        lo, best = w, (qw, ew)
                    else:
                        hi = w
                q, err = best
                partial += 1
            mo["joint_pos"][t] = q
            modified[t] = True
            res.append(err)
    if res:
        log.append({"kind": "stance_ik", "frames": int(len(res)), "partial": partial, "max_residual_mm": round(max(res) * 1000, 2)})


def human_still(feet: np.ndarray, fps_h: float, fps: float, offset: int, T: int) -> np.ndarray:
    """(T, 2) human ankle at rest: speed < HUMAN_STILL and, over the run, within HUMAN_SPREAD of the run median (runs that spread more are
    dropped). Frame t of the clip = source frame (t + offset) * fps_h / fps."""
    v = np.zeros((len(feet), 2))
    v[1:-1] = np.linalg.norm(feet[2:, :2] - feet[:-2, :2], axis=2) * fps_h / 2
    v[0], v[-1] = v[1], v[-2]
    idx = np.clip(np.round((np.arange(T) + offset) * fps_h / fps).astype(int), 0, len(feet) - 1)
    still = v[idx] < HUMAN_STILL
    for f in range(2):
        for a, b in segments(still[:, f]):
            pos = feet[idx[a:b + 1], f, :2]
            if np.linalg.norm(pos - np.median(pos, axis=0), axis=1).max() > HUMAN_SPREAD:
                still[a:b + 1, f] = False
    return still


def robot_still(mo: dict, flags: np.ndarray, kin: Kin) -> np.ndarray:
    """(T, 2) stance from the robot itself (no human source): frames flagged in contact by the sidecar whose two neighbouring ankle steps are
    slower than ROBOT_STILL_V horizontally or are velocity spikes (a teleport bridges the run), in runs whose ankle path without the spike
    steps stays below ROBOT_PATH. Less reliable than the human source: a foot that drifts slowly or rolls at toe-off is not told apart."""
    fps = float(mo["framerate"])
    T = len(mo["joint_pos"])
    fp, _ = kin.feet_traj(mo)
    fs = spike(fp, fps)
    v = np.linalg.norm(np.diff(fp[:, :, :2], axis=0), axis=2) * fps
    still = np.zeros((T, 2), bool)
    for f in range(2):
        slow = (v[:, f] < ROBOT_STILL_V) | (fs[:, f] > FOOT_SPIKE)
        ok = np.zeros(T, bool)
        ok[1:-1] = slow[:-1] & slow[1:]
        ok &= flags[:, f]
        for a, b in segments(ok):
            path = sum(v[t, f] for t in range(a, b) if fs[t, f] <= FOOT_SPIKE) / fps
            if path <= ROBOT_PATH:
                still[a:b + 1, f] = True
    return still


def hermite(x0, v0, x1, v1, n: int) -> np.ndarray:
    s = (np.arange(1, n + 1) / (n + 1))[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * x0 + h10 * (n + 1) * v0 + h01 * x1 + h11 * (n + 1) * v1


def despike(mo: dict, flags: np.ndarray, kin: Kin, log: list, modified: np.ndarray) -> tuple[int, int]:
    """returns frames to cut at the start / end"""
    T = len(mo["joint_pos"])
    cut0 = cut1 = 0
    for it in range(MAX_ITER):
        sp = clip_spikes(mo, kin)
        bad = np.nonzero(bad_steps(sp))[0]
        bad = bad[(bad >= cut0) & (bad < T - 1 - cut1)]
        if not len(bad):
            return cut0, cut1
        sus = np.zeros(T, bool)
        for t in bad:
            sus[max(0, t - it):min(T, t + 2 + it)] = True
        fp, fm = kin.feet_traj(mo)
        for a, b in segments(sus):
            if a - 1 < max(cut0, 1) or a <= 1:
                if b + 1 <= EDGE_CUT:
                    cut0 = max(cut0, b + 1)
                    log.append({"kind": "cut_start", "frames": [0, b]})
                    continue
                a = max(a, 2)
            if b + 1 > T - 1 - max(cut1, 1):
                if T - a <= EDGE_CUT:
                    cut1 = max(cut1, T - a)
                    log.append({"kind": "cut_end", "frames": [a, T - 1]})
                    continue
                b = min(b, T - 3)
            n = b - a + 1
            A, B = a - 1, b + 1
            for key in ("base_pos_w", "joint_pos"):
                x = mo[key].astype(np.float64)
                v0 = x[A] - x[A - 1] if A >= 1 else 0 * x[A]
                v1 = x[B + 1] - x[B] if B + 1 < T else 0 * x[B]
                mo[key][a:b + 1] = hermite(x[A], v0, x[B], v1, n).astype(mo[key].dtype)
            for k, t in enumerate(range(a, b + 1)):
                mo["base_quat_w"][t] = quat_slerp(mo["base_quat_w"][A].astype(float), mo["base_quat_w"][B].astype(float), (k + 1) / (n + 1))
            pins = []
            for f in range(2):
                if flags[A, f] and flags[B, f] and np.linalg.norm(fp[A, f] - fp[B, f]) < PIN_MAX:
                    pins.append(f)
                    for k, t in enumerate(range(a, b + 1)):
                        s = (k + 1) / (n + 1)
                        q, err = kin.ik(mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t], f, (1 - s) * fp[A, f] + s * fp[B, f],
                                        mat_slerp(fm[A, f], fm[B, f], s))
                        if np.isfinite(err):
                            mo["joint_pos"][t] = q
            modified[a:b + 1] = True
            log.append({"kind": "interpolate", "frames": [int(a), int(b)], "pinned": "".join("LR"[f] for f in pins), "iteration": it})
    sp = clip_spikes(mo, kin)
    left = np.nonzero(bad_steps(sp))[0]
    left = left[(left >= cut0) & (left < T - 1 - cut1)]
    if len(left):
        log.append({"kind": "unresolved", "steps": [int(x) for x in left]})
    return cut0, cut1


def ease_in(mo: dict, kin: Kin, log: list, modified: np.ndarray) -> np.ndarray:
    fps = float(mo["framerate"])
    fp, _ = kin.feet_traj(mo)
    qd0 = float(np.abs(mo["joint_pos"][1] - mo["joint_pos"][0]).max() * fps)
    v0 = float(np.linalg.norm(mo["base_pos_w"][1] - mo["base_pos_w"][0]) * fps)
    f0 = float(np.linalg.norm(fp[1] - fp[0], axis=1).max() * fps)
    if qd0 <= EASE_QD and v0 <= EASE_V and f0 <= EASE_FOOT:
        return modified
    W = EASE_W
    s = W * (np.arange(2 * W) / (2 * W)) ** 2
    i = np.floor(s).astype(int)
    fr = (s - i)[:, None]
    new = {}
    for key in ("joint_pos", "base_pos_w"):
        x = mo[key].astype(np.float64)
        new[key] = ((1 - fr) * x[i] + fr * x[i + 1]).astype(mo[key].dtype)
    nq = np.array([quat_slerp(mo["base_quat_w"][a].astype(float), mo["base_quat_w"][a + 1].astype(float), float(w)) for a, w in zip(i, fr[:, 0])])
    for key, head in (("joint_pos", new["joint_pos"]), ("base_pos_w", new["base_pos_w"]), ("base_quat_w", nq.astype(mo["base_quat_w"].dtype))):
        mo[key] = np.concatenate([head, mo[key][W:]])
    log.append({"kind": "ease_in", "frames": [0, 2 * W - 1], "replaces": [0, W - 1], "start_qd": round(qd0, 2), "start_v": round(v0, 3), "start_foot_v": round(f0, 3)})
    return np.concatenate([np.ones(2 * W, bool), modified[W:]])


def clearances(mo: dict, kin: Kin) -> np.ndarray:
    """(T, 2) signed distance of each foot to the terrain"""
    out = np.zeros((len(mo["joint_pos"]), 2))
    for t in range(len(out)):
        kin.set(mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t])
        out[t] = kin.foot_clearance(0), kin.foot_clearance(1)
    return out


def lift_penetrations(mo: dict, kin: Kin, modified: np.ndarray, log: list, ref_clear: np.ndarray) -> None:
    """a changed frame whose foot went more than PEN_TOL deeper into the terrain than in the source frame (``ref_clear``; some sources
    already penetrate a little) gets its ankle raised by the difference; the lift is spread as a tent over LIFT_RAMP frames on each side (no new
    spike). Leg IK, orientation kept; a rejected IK keeps the frame."""
    T = len(mo["joint_pos"])
    lifted, worst = 0, 0.0
    for _ in range(3):
        need = np.zeros((T, 2))
        for t in np.nonzero(modified)[0]:
            kin.set(mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t])
            for f in range(2):
                allowed = min(0.0, ref_clear[t, f]) - PEN_TOL
                dist = kin.foot_clearance(f)
                if dist < allowed:
                    need[t, f] = allowed - dist + PEN_TOL / 2
                    worst = min(worst, float(dist - min(0.0, ref_clear[t, f])))
        if not need.any():
            break
        tent = np.zeros_like(need)
        for k in range(-LIFT_RAMP, LIFT_RAMP + 1):
            w = 1 - abs(k) / (LIFT_RAMP + 1)
            sh = np.zeros_like(need)
            if k >= 0:
                sh[k:] = need[:T - k]
            else:
                sh[:k] = need[-k:]
            tent = np.maximum(tent, w * sh)
        for t, f in zip(*np.nonzero(tent > 1e-4)):
            kin.set(mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t])
            pos, mat = kin.d.xpos[kin.feet[f]].copy(), kin.d.xmat[kin.feet[f]].reshape(3, 3).copy()
            q, err = kin.ik(mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t], f, pos + [0, 0, tent[t, f]], mat)
            if np.isfinite(err):
                mo["joint_pos"][t] = q
                modified[t] = True
                lifted += 1
    if lifted:
        log.append({"kind": "lift", "ik_calls": lifted, "deepest_extra_cm": round(-worst * 100, 2)})


def deepest(mo: dict, kin: Kin) -> float:
    """deepest foot penetration of the clip [cm] (0 if none)"""
    worst = 0.0
    for t in range(len(mo["joint_pos"])):
        kin.set(mo["base_pos_w"][t], mo["base_quat_w"][t], mo["joint_pos"][t])
        worst = min(worst, kin.foot_clearance(0), kin.foot_clearance(1))
    return round(-worst * 100, 2)


def summary(sp: dict) -> dict:
    return {"foot": round(float(sp["foot"].max()), 2), "pelvis": round(float(sp["pelvis"].max()), 3), "joint": round(float(sp["joint"].max()), 2),
            "steps_over": int(bad_steps(sp).sum())}


def repair_clip(mo: dict, side: dict, boxes: list, still, ease: bool = True, ik: bool = True) -> tuple[dict, dict]:
    """ik=False: frame jumps only, the joints are never solved for: no stance pins, no foot pins in the interpolated windows (as if no foot
    were in contact), no penetration lift; the interpolation and the edge cuts stay."""
    kin = Kin(mo["joint_names"], boxes)
    T = len(mo["joint_pos"])
    flags = side["contact_flag"][:, list(FOOT_IDX)].astype(bool)
    if not ik:
        still, flags = None, np.zeros_like(flags)
    log: list = []
    ref_clear = clearances(mo, kin)
    before = {**summary(clip_spikes(mo, kin)), "foot_pen_cm": deepest(mo, kin)}
    modified = np.zeros(T, bool)
    if isinstance(still, str) and still == "robot":
        still = robot_still(mo, flags, kin)
        log.append({"kind": "stance_source", "source": "robot"})
    elif still is not None:
        log.append({"kind": "stance_source", "source": "human"})
    if still is not None:
        pin_stances(mo, still, kin, boxes, log, modified)
    cut0, cut1 = despike(mo, flags, kin, log, modified)
    if ik:
        lift_penetrations(mo, kin, modified, log, ref_clear)
    for _ in range(3):  # a lift can make a new spike: interpolate once more and lift again
        if not bad_steps(clip_spikes(mo, kin))[cut0:T - 1 - cut1].any():
            break
        cut0b, cut1b = despike(mo, flags, kin, log, modified)
        cut0, cut1 = max(cut0, cut0b), max(cut1, cut1b)
        if ik:
            lift_penetrations(mo, kin, modified, log, ref_clear)
    if cut0 or cut1:
        for key in ("joint_pos", "base_pos_w", "base_quat_w"):
            mo[key] = mo[key][cut0:T - cut1]
        modified = modified[cut0:T - cut1]
    if ease:
        modified = ease_in(mo, kin, log, modified)
    after = {**summary(clip_spikes(mo, kin)), "foot_pen_cm": deepest(mo, kin)}
    return mo, {"frames_before": T, "frames_after": int(len(mo["joint_pos"])), "cut_start": int(cut0), "cut_end": int(cut1),
                "modified_frames": runs(modified), "n_modified": int(modified.sum()), "spikes_before": before, "spikes_after": after, "log": log}


def fails(sp: dict) -> bool:
    """the whole-clip check of fix_start_glitch would fail (ankle / pelvis spike above its fail levels)"""
    from instinct_mj.scripts.acp.fix_start_glitch import BODY_FOOT_FAIL, BODY_PELVIS_FAIL

    return sp["foot"] > BODY_FOOT_FAIL or sp["pelvis"] > BODY_PELVIS_FAIL


def runs(mask: np.ndarray) -> list[list[int]]:
    return [[int(a), int(b)] for a, b in segments(mask)]


def git_commit() -> str:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.check_output(["git", "-C", str(here), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(here), "status", "--porcelain", "--", str(Path(__file__).resolve())], text=True).strip()
        return sha + (" (script modified)" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def cmd_repair(args) -> int:
    src, out = args.source.expanduser().resolve(), args.out.expanduser().resolve()
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(src / "metadata.yaml"))
    terrains = {int(t["terrain_id"]): t for t in meta["terrains"]}
    (out / "motions").mkdir(parents=True)
    if args.only:  # testing: only the selected clips (all terrains kept)
        meta["motion_files"] = [e for e in meta["motion_files"] if args.only in Path(e["motion_file"]).stem]
        with open(out / "metadata.yaml", "w") as f:
            yaml.safe_dump(meta, f, sort_keys=False)
    else:
        shutil.copy2(src / "metadata.yaml", out / "metadata.yaml")
    (out / "terrains").symlink_to(src / "terrains", target_is_directory=True)
    if args.human:
        shutil.copy2(args.human, out / "human_feet.npz")
    global FOOT_SPIKE, PELVIS_SPIKE, JOINT_SPIKE
    FOOT_SPIKE, PELVIS_SPIKE, JOINT_SPIKE = args.foot_spike, args.pelvis_spike, args.joint_spike
    kins = {}

    def kin_for(names):
        key = tuple(names)
        if key not in kins:
            kins[key] = Kin(names)
        return kins[key]

    rec = {}
    human = np.load(args.human) if args.human else None
    start_fix = (yaml.safe_load(open(args.human_offsets))["clips"] if args.human_offsets else {})
    for e in meta["motion_files"]:
        name = Path(e["motion_file"]).stem
        if args.only and args.only not in name:
            continue
        flagged = True
        if args.select_flagged or args.select_failing:  # only clips with a step above the flag (fail) levels of the whole-clip check
            from instinct_mj.scripts.acp.fix_start_glitch import BODY_FOOT_FAIL, BODY_FOOT_FLAG, BODY_PELVIS_FAIL, BODY_PELVIS_FLAG

            z0 = np.load(src / e["motion_file"])
            sp0 = clip_spikes({k: z0[k] for k in z0.files}, kin_for(z0["joint_names"]))
            lf, lp = (BODY_FOOT_FAIL, BODY_PELVIS_FAIL) if args.select_failing else (BODY_FOOT_FLAG, BODY_PELVIS_FLAG)
            flagged = bool(sp0["foot"].max() > lf or sp0["pelvis"].max() > lp)
        if (args.select and not re.search(args.select, name)) or not flagged:  # not repaired: the source files are linked
            for p in (Path(e["motion_file"]), Path(e["motion_file"]).with_name(name + ".contacts.npz")):
                (out / p).symlink_to(src / p)
            continue
        z = np.load(src / e["motion_file"])
        mo = {k: z[k].copy() for k in z.files}
        side = dict(np.load(src / Path(e["motion_file"]).with_name(name + ".contacts.npz")))
        g = terrains[int(e["terrain_id"])].get("terrain_geoms")
        boxes = (yaml.safe_load(open(src / g)) or []) if g else []
        still = None
        if human is not None and name in human.files and args.stance in ("auto", "human"):
            off = int((start_fix.get(name) or {}).get("trim", 0))
            still = human_still(human[name][:, :2].astype(float), float(human[name + "__fps"]), float(mo["framerate"]), off, len(mo["joint_pos"]))
        elif args.stance in ("auto", "robot"):
            still = "robot"
        orig = {k: v.copy() for k, v in mo.items()}
        if args.no_ik:
            still = None
        mo, r = repair_clip(mo, side, boxes, still, ease=not args.no_ease, ik=not args.no_ik)
        if still is not None and fails(r["spikes_after"]):  # the stance pins made it worse: again without them, the better one is kept
            mo2, r2 = repair_clip({k: v.copy() for k, v in orig.items()}, side, boxes, None, ease=not args.no_ease)
            r["fallback_tried"] = "no stance pins"
            if not fails(r2["spikes_after"]) or r2["spikes_after"]["steps_over"] < r["spikes_after"]["steps_over"]:
                mo, r = mo2, {**r2, "fallback": "no stance pins (with them: " + str(r["spikes_after"]) + ")"}
        np.savez(out / e["motion_file"], **mo)
        rec[name] = r
        print(f"{name:26s} {r['frames_before']} -> {r['frames_after']} modified {r['n_modified']:3d} spikes {r['spikes_before']} -> {r['spikes_after']}", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-m", "instinct_mj.scripts.acp.label_contacts", "--dataset", str(out), "--robot", "rp1", "--workers", str(args.workers)],
                   check=True, env=env)
    record = {"source": str(src), "source_metadata_sha256": hashlib.sha256((src / "metadata.yaml").read_bytes()).hexdigest(), "out": str(out),
              "date": datetime.date.today().isoformat(), "commit": git_commit(),
              "command": "python -m instinct_mj.scripts.acp.repair_glitch_frames " + " ".join(sys.argv[1:]),
              "levels": {"foot_spike": FOOT_SPIKE, "pelvis_spike": PELVIS_SPIKE, "joint_spike": JOINT_SPIKE, "human_still": HUMAN_STILL, "human_spread": HUMAN_SPREAD, "still_dev": STILL_DEV, "ik_tol": IK_TOL, "pin_max": PIN_MAX,
                         "ramp": RAMP, "min_seg": MIN_SEG, "max_iter": MAX_ITER, "edge_cut": EDGE_CUT, "ease_qd": EASE_QD, "ease_v": EASE_V,
                         "ease_foot": EASE_FOOT, "ease_w": EASE_W, "pen_tol": PEN_TOL, "ik_max_dq": IK_MAX_DQ,
                         "robot_still_v": ROBOT_STILL_V, "robot_path": ROBOT_PATH, "ease": not args.no_ease, "stance": args.stance, "ik": not args.no_ik},
              "clips": rec}
    with open(out / "repair.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False, width=200)
    return 0


def cmd_human_feet(args) -> int:
    """<dir>/<SET>/<subject>/<take>.npz (positions (T, J, 3), bone_names, fps) -> npz: ss_<set><subject>_<take> -> (T, 4, 3) left / right
    ankle, left / right foot; <name>__fps"""
    out = {}
    for f in sorted(args.src.expanduser().glob("*/*/*.npz")):
        ds, sub, take = f.parts[-3], f.parts[-2], f.stem
        h = np.load(f)
        names = list(h["bone_names"])
        name = f"ss_{ds.lower()}{sub}_{take.lower()}"
        out[name] = h["positions"][:, [names.index(n) for n in ("left_ankle", "right_ankle", "left_foot", "right_foot")]].astype(np.float32)
        out[name + "__fps"] = np.float32(h["fps"])
    np.savez_compressed(args.out, **out)
    print(len(out) // 2, "clips ->", args.out)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("repair")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16, help="label_contacts processes")
    p.add_argument("--human", type=Path, default=None, help="npz: <clip> -> source feet (T_src, >= 2, 3) [left, right ankle first], <clip>__fps")
    p.add_argument("--human-offsets", type=Path, default=None, help="start_fix.yaml of fix_start_glitch: per clip the frames cut from the source start")
    p.add_argument("--select-failing", action="store_true", help="repair only the clips that fail the whole-clip check (fail levels)")
    p.add_argument("--select-flagged", action="store_true", help="repair only the clips with a step above the flag levels of the whole-clip check")
    p.add_argument("--stance", default="auto", choices=("auto", "human", "robot", "none"),
                   help="stance pins from the human source (auto: if the clip is in --human), the robot itself (contact flags + ankle speed), or none")
    p.add_argument("--no-ease", action="store_true", help="no start from rest (clips that start in motion by design: LAFAN segments, beam walk-in)")
    p.add_argument("--no-ik", action="store_true", help="frame jumps only: interpolation and edge cuts, no stance / foot pins, no penetration lift (no IK at all)")
    p.add_argument("--foot-spike", type=float, default=FOOT_SPIKE)
    p.add_argument("--pelvis-spike", type=float, default=PELVIS_SPIKE)
    p.add_argument("--joint-spike", type=float, default=JOINT_SPIKE)
    p.add_argument("--select", default=None, help="regex: repair only these clips, link the others (motion and sidecar) to the source")
    p.add_argument("--only", default=None, help="only the clips whose name contains this (testing)")
    p = sub.add_parser("human-feet")
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(cmd_repair(args) if args.cmd == "repair" else cmd_human_feet(args))


if __name__ == "__main__":
    main()

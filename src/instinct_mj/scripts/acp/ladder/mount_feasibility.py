"""Can RP1 do the mount (floor -> ladder) of the reference? Kinematics and inverse dynamics of the synthesised mount of every ladder clip.

    python -m instinct_mj.scripts.acp.ladder.mount_feasibility <dataset dir> --out <dir> [clip substrings ...]

Per clip (TerrainMotion dataset with the contact sidecars and the ``.geoms.yaml`` ladders):
  ladder     the rungs (lowest rung top height, spacing along the ladder, horizontal step, lean angle), the ladder axes: ``u`` horizontal towards
             the ladder (perpendicular to the rungs, the side the ladder leans to), the rung axis;
  events     from the reference contact labels: the lead foot (first foot on a rung), its lift-off from the floor and touch-down on the rung,
             the hand grabs, the lift-off of the second foot;
  swing      lead-foot sole height / distance in front of the rung over the swing, the closest approach of the foot / shank capsules to every
             rung before touch-down (negative = the reference passes THROUGH the rung), hip / knee flexion;
  limits     joint positions over the mount window against the MJCF range and the 0.9 soft range of the task (``soft_joint_pos_limit_factor``);
  dynamics   the reference qvel / qacc (finite differences, Savitzky-Golay), ``mj_inverse`` (constraints off) -> the generalized force; the root wrench
             (free joint) must come from the labelled contacts: per frame an NNLS over pyramidal friction cones (8 edges, ``--mu``) at the contact
             points (floor foot: the 4 sole corners; foot on a rung: the 2 ends of the foot's line on the rung; hand / knee: the labelled point,
             normal = sidecar terrain normal). ``push``: every contact push-only (what MuJoCo can do: the RP1 hand is a capsule, it cannot grasp);
             ``grasp``: the hands may pull (free 3-D force); ``graspcap``: the env's hand grasp (``tasks/acp/grasp.py``): a hand whose labelled point is on
             a bar (rung / stile, ``grasp.bars_from_geoms``, within ``label_bar_tol``) pushes as in ``push`` plus a free 3-D pull of at most ``--grasp-max-force``
             / sqrt(3) per axis (the cube inside the force ball: conservative), other hands push only. Residual = the part of the root wrench the contacts cannot give (|force| / mg,
             |torque| N m). Joint torques of the push solution against the effort limits of the task (RP1_24DOF_CFG);
  balance    CoM horizontal position against the support (the floor foot sole / the rung line) in the frames with one supporting foot and no hand.
Writes ``<out>/<clip>.npz`` (per-frame series) and ``<out>/summary.yaml``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml
from scipy.optimize import lsq_linear, nnls
from scipy.signal import savgol_filter

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
from instinct_mj.tasks.acp.grasp import GraspCfg, bar_closest, bars_from_geoms

TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
BODIES = ("left_knee", "right_knee", "pelvis", "left_foot", "right_foot", "left_elbow", "right_elbow", "left_hand", "right_hand")
LINKS = ("left_knee_link", "right_knee_link", "base_link", "left_ankle_roll_link", "right_ankle_roll_link", "left_elbow_link", "right_elbow_link",
         "left_wrist_link", "right_wrist_link")
FEET, HANDS, KNEES = (3, 4), (7, 8), (0, 1)
SOLE = np.array([[-0.083, -0.03, -0.045], [-0.083, 0.03, -0.045], [0.127, -0.03, -0.045], [0.127, 0.03, -0.045]])  # ankle_roll frame (collision capsules)
SOLE_POINT = np.array([0.08, 0.0, -0.045])  # forefoot point of the pins (mount_synth)
EFFORT = {"hip_pitch": 140, "hip_roll": 140, "knee": 140, "waist_roll": 140, "waist_yaw": 140, "hip_yaw": 55, "shoulder_pitch": 55, "ankle_pitch": 64,
          "ankle_roll": 64, "shoulder_roll": 32, "shoulder_yaw": 32, "elbow": 32, "wrist": 32}
FLOOR_Z = 0.05


def effort_of(name: str) -> float:
    return next(v for k, v in EFFORT.items() if k in name)


def segments(flag: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for t, f in enumerate(list(flag) + [False]):
        if f and start is None:
            start = t
        elif not f and start is not None:
            out.append((start, t - 1))
            start = None
    return out


def cone(normal: np.ndarray, mu: float, edges: int = 8) -> np.ndarray:
    n = normal / max(np.linalg.norm(normal), 1e-9)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    g = [n + mu * (np.cos(k * 2 * np.pi / edges) * t1 + np.sin(k * 2 * np.pi / edges) * t2) for k in range(edges)]
    return np.array([v / np.linalg.norm(v) for v in g])  # (edges, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mu", type=float, default=1.0, help="friction coefficient (paper mode: robot geoms 1.0, max-combined with the terrain 0.3; DR U(0.3, 1.2))")
    ap.add_argument("--mu-low", type=float, default=0.5)
    ap.add_argument("--pad", type=float, default=0.6, help="seconds before the lead-foot lift-off and after the second-foot lift-off in the window")
    ap.add_argument("--grasp-max-force", type=float, default=GraspCfg().max_force, help="graspcap mode: grip strength per hand [N] (the env default)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load(open(args.root / "metadata.yaml"))
    summary = {}
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if "ladder" not in stem or (args.clips and not any(c in stem for c in args.clips)):
            continue
        geoms = yaml.safe_load(open(args.root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
        spec = get_acp_rp1_spec()
        rungs = [g for g in geoms[1:] if g["type"] == "cylinder"]
        gcfg = GraspCfg()
        bars = {k_: torch.as_tensor(v_) for k_, v_ in bars_from_geoms(geoms, gcfg.bar_max_radius, gcfg.bar_min_half_length).items()}

        def on_bar(point) -> bool:  # the hand grasp's rule: the labelled point within label_bar_tol of a bar surface
            if len(bars["kind"]) == 0:
                return False
            _, _, dist = bar_closest(torch.as_tensor(point, dtype=torch.float32).view(1, 3), bars["center"], bars["rot"], bars["half"], bars["kind"])
            return bool(dist.abs().min() <= gcfg.label_bar_tol)
        for i, g in enumerate(rungs):
            spec.worldbody.add_geom(name=f"rung{i}", type=TYPES["cylinder"], pos=g["pos"], quat=g["quat"], size=list(g["size"]) + [0], contype=0, conaffinity=0)
        m = spec.compile()
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        d = mujoco.MjData(m)
        rung_ids = [m.geom(f"rung{i}").id for i in range(len(rungs))]
        mo = np.load(args.root / e["motion_file"])
        sc = np.load(args.root / e["motion_file"].replace(".npz", ".contacts.npz"))
        fps = float(mo["framerate"])
        dt = 1.0 / fps
        names = [m.joint(j).name for j in range(1, m.njnt)]
        cols = [list(mo["joint_names"]).index(n) for n in names]
        T = len(mo["base_pos_w"])
        qpos = np.zeros((T, m.nq))
        qpos[:, :3], qpos[:, 3:7], qpos[:, 7:] = mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"][:, cols]

        # ---- ladder geometry
        centers = np.array([g["pos"] for g in rungs])
        order = np.argsort(centers[:, 2])
        centers = centers[order]
        rung_ids = [rung_ids[i] for i in order]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.array(rungs[order[0]]["quat"], dtype=float))
        axis = rot.reshape(3, 3)[:, 2]  # cylinder axis
        axis[2] = 0
        axis /= np.linalg.norm(axis)
        u = np.array([-axis[1], axis[0], 0.0])
        if np.dot(centers[-1] - centers[0], u) < 0:
            u = -u
        steps = np.diff(centers, axis=0)
        spacing = np.linalg.norm(steps, axis=1)
        lean = np.degrees(np.arctan2(steps[:, 2].mean(), np.dot(steps, u).mean()))
        ladder = dict(rungs=len(rungs), first_rung_top=float(centers[0, 2] + rungs[0]["size"][0]), second_rung_top=float(centers[1, 2] + rungs[0]["size"][0]),
                      spacing=float(np.median(spacing)), horizontal_step=float(np.median(np.dot(steps, u))), lean_deg=float(lean), rung_radius=float(rungs[0]["size"][0]))

        # ---- kinematics of every frame
        link_ids = [m.body(n).id for n in LINKS]
        sole_w = np.zeros((T, 2, 3))
        com = np.zeros((T, 3))
        link_w = np.zeros((T, 9, 3))
        for t in range(T):
            d.qpos[:] = qpos[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            com[t] = d.subtree_com[1]
            link_w[t] = d.xpos[link_ids]
            for k, f in enumerate(FEET):
                b = link_ids[f]
                sole_w[t, k] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ SOLE_POINT

        # ---- events
        flag, cpos, cnorm = sc["contact_flag"], sc["contact_pos_w"], sc["contact_normal_w"]
        first_rung = {}
        for k, f in enumerate(FEET):
            on = np.nonzero(flag[:, f] & (cpos[:, f, 2] > FLOOR_Z))[0]  # (a label can slide from the floor onto the rung without a gap)
            first_rung[k] = int(on[0]) if len(on) else T
        lead = int(min(first_rung, key=first_rung.get))
        second = 1 - lead
        t_on = first_rung[lead]
        low = np.nonzero(sole_w[:t_on, lead, 2] < 0.015)[0]  # lift-off = the sole point leaves the floor (the labels lag by a few cm)
        t_lift = int(low[-1] + 1) if len(low) else 0
        hold = sole_w[min(T - 1, t_on + int(0.6 * fps)), lead]  # settled = within 1 cm of where the foot rests on the rung
        near = np.linalg.norm(sole_w[t_on:, lead] - hold, axis=1) < 0.01
        t_settle = t_on + int(np.argmax(near)) if near.any() else t_on
        floor_second = [t for t in range(first_rung[second]) if flag[t, FEET[second]] and cpos[t, FEET[second], 2] < FLOOR_Z]
        t_off = (floor_second[-1] + 1) if floor_second else first_rung[second]
        hand_on = {}
        for k, h in enumerate(HANDS):
            # the first grab on a rung still held at / after the lead-foot lift-off (a hands-first mount grabs before it)
            on = [s for s in segments(flag[:, h]) if s[1] >= t_lift and cpos[s[0], h, 2] > 0.3]
            hand_on[("left_hand", "right_hand")[k]] = (on[0][0] if on else None)
        lead_rung = int(np.argmin(np.linalg.norm(centers - cpos[t_on, FEET[lead]], axis=1)))
        events = dict(lead_foot=("left", "right")[lead], lead_lift_s=t_lift * dt, lead_on_rung_s=t_on * dt, lead_settled_s=t_settle * dt, lead_rung_index=lead_rung,
                      hand_grab_s={k: (None if v is None else v * dt) for k, v in hand_on.items()}, second_off_s=t_off * dt, swing_s=(t_on - t_lift) * dt)

        # ---- swing of the lead foot
        sw = slice(t_lift, t_settle + 1)
        rc = centers[lead_rung]
        rel = sole_w[:, lead] - rc
        swing = dict(sole_peak_z=float(sole_w[sw, lead, 2].max()), rung_top_z=float(rc[2] + ladder["rung_radius"]),
                     sole_peak_above_rung=float(sole_w[sw, lead, 2].max() - rc[2] - ladder["rung_radius"]),
                     sole_u_from_rung_at_lift=float(np.dot(rel[t_lift], u)), sole_u_from_rung_at_on=float(np.dot(rel[t_on], u)),
                     second_foot_u_from_first_rung=float(np.dot(sole_w[t_lift, second] - centers[0], u)),
                     pelvis_u_from_first_rung_at_lift=float(np.dot(qpos[t_lift, :3] - centers[0], u)))
        # closest approach of the lead leg's foot / shank capsules to the rungs before touch-down (the last 3 frames are the landing)
        leg = ("left", "right")[lead]
        leg_geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name in (f"{leg}_ankle_roll_link", f"{leg}_knee_link")]
        fromto = np.zeros(6)
        min_dist = np.full(T, np.inf)
        min_link = [""] * T
        for t in range(max(0, min(t_lift, t_off) - 10), min(T, max(t_on, t_off) + 10)):
            d.qpos[:] = qpos[t]
            mujoco.mj_kinematics(m, d)
            for g in leg_geoms:
                for r in rung_ids:
                    dist = mujoco.mj_geomDistance(m, d, g, r, 0.2, fromto)
                    if dist < min_dist[t]:
                        min_dist[t], min_link[t] = dist, m.body(m.geom_bodyid[g]).name
        pre = range(t_lift, max(t_lift + 1, t_on - 3))
        swing["closest_link_before_touchdown"] = min_link[min(pre, key=lambda t: min_dist[t])] if len(pre) else None
        swing["min_clearance_touchdown_window"] = float(min(min_dist[t] for t in range(t_on, min(T, t_on + 15))))
        swing["min_clearance_before_touchdown"] = float(min(min_dist[t] for t in pre)) if len(pre) else None
        swing["frames_through_rung_before_touchdown"] = int(sum(min_dist[t] < -0.005 for t in pre))
        hp = names.index(f"{leg}_hip_pitch_joint")
        kn = names.index(f"{leg}_knee_joint")
        swing["hip_flexion_peak_deg"] = float(np.degrees(np.max(np.abs(qpos[sw, 7 + hp]))))
        swing["knee_flexion_peak_deg"] = float(np.degrees(np.max(np.abs(qpos[sw, 7 + kn]))))

        # ---- limits over the mount window
        w0, w1 = max(0, t_lift - int(args.pad * fps)), min(T, t_off + int(args.pad * fps))
        rng = m.jnt_range[1:]
        mid, half = rng.mean(1), (rng[:, 1] - rng[:, 0]) / 2
        q = qpos[w0:w1, 7:]
        frac = np.abs(q - mid) / half  # 1 = at the hard limit, 0.9 = at the soft limit of the task
        worst = np.argsort(-frac.max(0))[:4]
        limits = {names[j]: dict(max_frac_of_range=float(frac[:, j].max()), q=float(q[np.argmax(frac[:, j]), j]), range=[float(x) for x in rng[j]]) for j in worst}
        limits["_frames_beyond_soft_0.9"] = int((frac > 0.9).any(1).sum())

        # ---- inverse dynamics
        v_half = np.zeros((T - 1, m.nv))  # velocity at t + 1/2
        for t in range(T - 1):
            mujoco.mj_differentiatePos(m, v_half[t], dt, qpos[t], qpos[t + 1])
        qv, qa = np.zeros((T, m.nv)), np.zeros((T, m.nv))
        qv[1:-1] = 0.5 * (v_half[1:] + v_half[:-1])
        qa[1:-1] = (v_half[1:] - v_half[:-1]) / dt
        qv[0], qv[-1] = v_half[0], v_half[-1]
        qv = savgol_filter(qv, 7, 2, axis=0)
        qa = savgol_filter(qa, 7, 2, axis=0)
        mass = float(m.body_subtreemass[1])
        g9 = 9.81
        jac = np.zeros((3, m.nv))
        series = {k: np.full(T, np.nan) for k in ("res_force_push", "res_torque_push", "res_force_push_lowmu", "res_torque_push_lowmu", "res_force_grasp", "res_torque_grasp",
                                                   "res_force_graspcap", "res_torque_graspcap", "hand_pull_needed", "hand_grasp_force_max", "hand_graspcap_force_max",
                                                   "com_margin")}
        tau_ratio = np.full((T, len(names)), np.nan)
        tau_push = np.full((T, len(names)), np.nan)
        efforts = np.array([effort_of(n) for n in names])
        walk0, walk1 = int(0.5 * fps), max(int(0.5 * fps), t_lift - int(1.0 * fps))  # control: the prepended real walk
        config = [""] * T
        for t in list(range(walk0, walk1)) + list(range(w0, w1)):
            d.qpos[:], d.qvel[:], d.qacc[:] = qpos[t], qv[t], qa[t]
            mujoco.mj_inverse(m, d)
            qfrc = d.qfrc_inverse.copy()
            # contact points / normals / Jacobians
            pts = []  # (body index, point, normal, is_hand)
            for b in range(9):
                if not flag[t, b]:
                    continue
                n = cnorm[t, b] if np.linalg.norm(cnorm[t, b]) > 0.5 else np.array([0.0, 0.0, 1.0])
                if b in FEET:
                    bid = link_ids[b]
                    R = d.xmat[bid].reshape(3, 3)
                    if cpos[t, b, 2] < FLOOR_Z:
                        for c in SOLE:
                            p = d.xpos[bid] + R @ c
                            p[2] = 0.0
                            pts.append((b, p, np.array([0.0, 0.0, 1.0]), False))
                    else:
                        for s in (-0.035, 0.035):
                            pts.append((b, cpos[t, b] + s * axis, n, False))
                else:
                    pts.append((b, cpos[t, b], n, b in HANDS))
            cols_push, cols_low, cols_grasp, cols_cap, ub_cap, cap_hand = [], [], [], [], [], []
            for b, p, n, hand in pts:
                mujoco.mj_jac(m, d, jac, None, p, link_ids[b])
                Jt = jac.T  # (nv, 3)
                cols_push.append(Jt @ cone(n, args.mu).T)
                cols_low.append(Jt @ cone(n, args.mu_low).T)
                cols_grasp.append(Jt @ (np.vstack((np.eye(3), -np.eye(3))).T if hand else cone(n, args.mu).T))
                grip = hand and on_bar(p)
                cols_cap.append(Jt @ (np.vstack((cone(n, args.mu), np.eye(3), -np.eye(3))).T if grip else cone(n, args.mu).T))
                ub_cap.append(np.concatenate((np.full(8, np.inf), np.full(6, args.grasp_max_force / np.sqrt(3)))) if grip else np.full(8, np.inf))
                cap_hand.append(grip)
            wrench = qfrc[:6]
            scale = np.array([1, 1, 1, 1 / 0.3, 1 / 0.3, 1 / 0.3])  # torque rows in N at 0.3 m
            for tag, cols in (("push", cols_push), ("push_lowmu", cols_low), ("grasp", cols_grasp), ("graspcap", cols_cap)):
                if not cols:
                    series[f"res_force_{tag}"][t], series[f"res_torque_{tag}"][t] = np.linalg.norm(wrench[:3]) / (mass * g9), np.linalg.norm(wrench[3:])
                    continue
                A = np.hstack(cols)
                # small ridge on the forces (0.01: 400 N cost like 4 N of residual) against internal squeezing forces in the null space of the root wrench
                A_r, b_r = np.vstack((A[:6] * scale[:, None], 0.01 * np.eye(A.shape[1]))), np.concatenate((wrench * scale, np.zeros(A.shape[1])))
                if tag == "graspcap":  # bounded pull of the gripping hands: box-constrained least squares
                    lam = lsq_linear(A_r, b_r, bounds=(np.zeros(A.shape[1]), np.concatenate(ub_cap)), method="bvls").x
                else:
                    lam, _ = nnls(A_r, b_r)
                r = A[:6] @ lam - wrench
                series[f"res_force_{tag}"][t], series[f"res_torque_{tag}"][t] = np.linalg.norm(r[:3]) / (mass * g9), np.linalg.norm(r[3:])
                if tag == "push":
                    tau = qfrc[6:] - (A @ lam)[6:]
                    tau_push[t] = tau
                    tau_ratio[t] = np.abs(tau) / efforts
                if tag == "grasp":  # horizontal pull of the hands towards the ladder in the grasp solution [N]
                    k, pull = 0, 0.0
                    for (b, p, n, hand), c in zip(pts, cols):
                        nk = c.shape[1]
                        if hand:
                            f = lam[k:k + 3] - lam[k + 3:k + 6]
                            pull += max(0.0, -float(np.dot(f, n)))  # force against the terrain normal = pulling on the rung
                        k += nk
                    series["hand_pull_needed"][t] = pull
                    k, fmax = 0, 0.0  # the largest hand force of the unbounded grasp solution [N]
                    for (b, p, n, hand), c in zip(pts, cols):
                        if hand:
                            fmax = max(fmax, float(np.linalg.norm(lam[k:k + 3] - lam[k + 3:k + 6])))
                        k += c.shape[1]
                    series["hand_grasp_force_max"][t] = fmax
                if tag == "graspcap":  # the largest pull of a gripping hand [N]
                    k, fmax = 0, 0.0
                    for c, grip in zip(cols, cap_hand):
                        if grip:
                            fmax = max(fmax, float(np.linalg.norm(lam[k + 8:k + 11] - lam[k + 11:k + 14])))
                        k += c.shape[1]
                    series["hand_graspcap_force_max"][t] = fmax
            config[t] = " ".join(f"{BODIES[b]}:{'floor' if cpos[t, b, 2] < FLOOR_Z else 'rung'}" if b in FEET else BODIES[b] for b in range(9) if flag[t, b])
            # balance: one supporting foot, no hand
            feet_on = [b for b in FEET if flag[t, b]]
            if len(feet_on) == 1 and not flag[t, list(HANDS)].any():
                b = feet_on[0]
                bid = link_ids[b]
                R = d.xmat[bid].reshape(3, 3)
                if cpos[t, b, 2] < FLOOR_Z:
                    corners = np.array([(d.xpos[bid] + R @ c)[:2] for c in SOLE])
                    lo, hi = corners.min(0), corners.max(0)  # (axis-aligned box of the sole: the foot points along u in the mount)
                    c2 = com[t, :2]
                    inside = np.minimum(c2 - lo, hi - c2)
                    series["com_margin"][t] = float(inside.min())
        win = slice(w0, w1)
        wk = slice(walk0, walk1)
        by_config = {}
        for t in range(w0, w1):
            by_config.setdefault(config[t] or "none", []).append(t)
        res_by_config = {k: dict(seconds=len(v) * dt, first_s=v[0] * dt, mean_res_force_mg=float(np.nanmean(series["res_force_push"][v])),
                                 mean_res_torque_Nm=float(np.nanmean(series["res_torque_push"][v]))) for k, v in sorted(by_config.items(), key=lambda kv: kv[1][0])}
        mount = slice(t_lift, t_off + 1)
        dyn = dict(window_s=[w0 * dt, w1 * dt], by_contact_config=res_by_config)
        if walk1 > walk0:
            rfw, rtw = series["res_force_push"][wk], series["res_torque_push"][wk]
            dyn["walk_control"] = dict(seconds=(walk1 - walk0) * dt, mean_res_force_mg=float(np.nanmean(rfw)), p95_res_force_mg=float(np.nanpercentile(rfw, 95)),
                                       mean_res_torque_Nm=float(np.nanmean(rtw)), p95_res_torque_Nm=float(np.nanpercentile(rtw, 95)),
                                       feasible_frac=float(np.mean((rfw < 0.05) & (rtw < 5))))
        for tag in ("push", "push_lowmu", "grasp", "graspcap"):
            rf, rt = series[f"res_force_{tag}"], series[f"res_torque_{tag}"]
            dyn[tag] = dict(max_res_force_mg=float(np.nanmax(rf[win])), mean_res_force_mg_mount=float(np.nanmean(rf[mount])),
                            max_res_torque_Nm=float(np.nanmax(rt[win])), mean_res_torque_Nm_mount=float(np.nanmean(rt[mount])),
                            frames_res_force_gt_0p1mg=int(np.nansum(rf[win] > 0.1)), frames_res_torque_gt_10Nm=int(np.nansum(rt[win] > 10)))
        dyn["hand_pull_needed_N_max"] = float(np.nanmax(series["hand_pull_needed"][win]))
        feasible = (series["res_force_push"] < 0.05) & (series["res_torque_push"] < 5)
        feasible[:w0], feasible[w1:] = False, False
        dyn["feasible_frames_frac_window"] = float(feasible[win].mean())
        dyn["feasible_frames_frac_mount"] = float(feasible[mount].mean())
        jr = np.nanmax(np.where(feasible[:, None], tau_ratio, np.nan)[win], 0) if feasible.any() else np.zeros(len(names))
        top = np.argsort(-jr)[:4]
        dyn["torque_ratio_top"] = {names[j]: float(jr[j]) for j in top}
        dyn["frames_torque_over_limit_feasible"] = int(np.nansum((tau_ratio[win] > 1).any(1) & feasible[win]))
        # support phases of the mount: lead swing on one floor foot, second foot off the floor with < 2 hands holding
        hands_n = flag[:, list(HANDS)].sum(1)
        ph = dict(lead_swing_single_support_s=float(sum(1 for t in range(t_lift, t_on) if flag[t, FEET[second]] and not flag[t, FEET[lead]] and hands_n[t] == 0) * dt),
                  second_off_before_two_hands_s=float(sum(1 for t in range(t_off, min(T, t_off + int(1.5 * fps))) if hands_n[t] < 2 and not flag[t, FEET[second]]) * dt),
                  one_contact_only_s=float(sum(1 for t in range(t_lift, min(T, t_off + int(1.0 * fps))) if (flag[t, list(FEET)].sum() + hands_n[t]) == 1) * dt))
        hd = sc["min_dist"][:, list(HANDS)]
        ph["hand_rung_dist_at_second_off_m"] = [float(x) for x in hd[t_off]]
        dyn["phases"] = ph
        cm = series["com_margin"][win]
        dyn["single_support_frames"] = int(np.isfinite(cm).sum())
        dyn["single_support_com_margin_min_m"] = float(np.nanmin(cm)) if np.isfinite(cm).any() else None
        summary[stem] = dict(ladder=ladder, events=events, swing=swing, limits=limits, dynamics=dyn, mass=mass)
        np.savez_compressed(args.out / f"{stem}.npz", t=np.arange(T) * dt, sole=sole_w, com=com, link=link_w, rung_centers=centers, u=u, axis=axis,
                            min_dist_leg_rung=min_dist, tau_push=tau_push, tau_ratio=tau_ratio, joint_names=np.array(names), efforts=efforts,
                            flag=flag, cpos=cpos, qpos=qpos, **series)
        print(f"{stem}: lead {events['lead_foot']} lift {t_lift * dt:.2f} on {t_on * dt:.2f} off {t_off * dt:.2f} | rung1 {ladder['first_rung_top']:.2f} m lean {lean:.1f} | "
              f"peak above rung {swing['sole_peak_above_rung'] * 100:.1f} cm clear {swing['min_clearance_before_touchdown'] * 100:.1f} cm | "
              f"push res {dyn['push']['max_res_force_mg']:.2f} mg / {dyn['push']['max_res_torque_Nm']:.0f} Nm, grasp {dyn['grasp']['max_res_force_mg']:.2f} mg | "
              f"tau {max(jr):.2f} | com margin {dyn['single_support_com_margin_min_m']}", flush=True)
    yaml.safe_dump(summary, open(args.out / "summary.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()

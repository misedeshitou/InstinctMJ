"""Human ladder clips retargeted to RP1 (soma_uniform, GMR npz: root_pos, root_rot xyzw?, dof_pos, 50 Hz) -> TerrainMotion with a ladder fitted
to the clip's own hand / foot contacts (the motion is kept as captured).

    python rp1_ladder_fit.py --out <dataset dir> <clip.npz> [...]

Per clip: replay on the ACP RP1 model (instinct_mj.assets.acp_rp1, 24 DoF: wrist roll kept), find the static intervals of the feet (lowest
foot capsule point) and hands (wrist link, + grip offset) above 8 cm (speed < 0.12 m/s, >= 5 frames). Rungs: horizontal cylinders (r 2 cm)
whose heights are fitted as phase + i * spacing to the contact heights (foot: sole - r; hand: grip point), the rung line y(z) by least squares
in the climb direction (the horizontal direction of the root travel, or of hands relative to the root when the travel is tiny). The ladder is
centred laterally on the pelvis (so the climber straddles it); rungs are 2 * ``--half-width`` m long, rails just outside them. The clip's floor stays at z = 0.
First rung (``--first-rung lo,hi,target``, default 0.15,0.22,0.19): if the lowest rung top is outside [lo, hi] the whole ladder is moved
down (or up) by D so that it sits at ``target`` (at the upper bound the A300 clips had it at knee height, 0.31-0.35 m); the rungs keep their
spacing and stay on the same leaned line (their horizontal position is the one of their old height), and the motion is moved by the same D
from the frame both feet are off the floor, ramped in (min-jerk) over 0.6 s, so the climb itself keeps every contact while the robot
still stands on the floor before it. The shift per frame (``rung_shift``) and D (``rung_shift_total``) go into the motion npz:
rp1_ladder_pin uses them to tell which rung a hand / foot of the not yet shifted frames holds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

R = 0.02
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def segments(v, nmin=5):
    out, i = [], 0
    while i < len(v):
        if v[i]:
            j = i
            while j < len(v) and v[j]:
                j += 1
            if j - i >= nmin:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quat", choices=("xyzw", "wxyz"), default="xyzw")
    ap.add_argument("--half-width", type=float, default=0.40, help="rung half-length [m] (rails sit just outside it); default 0.40 (0.80 m wide)")
    ap.add_argument("--lean", type=float, default=0.0, help="lean the climb + ladder back by this many degrees about the ladder foot "
                    "(the source climb is near-vertical ~88 deg; --lean 25 gives ~63 deg). Rigid rotation: every hand/foot contact is kept.")
    ap.add_argument("--spacing-scale", type=float, default=1.0, help="scale the fitted rung spacing (e.g. 0.8: denser rungs)")
    ap.add_argument("--first-rung", default="0.15,0.22,0.19", help="lo,hi,target of the lowest rung top [m] ('' = off)")
    args = ap.parse_args()
    model = get_acp_rp1_spec().compile()
    data = mujoco.MjData(model)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    hands = [b for b in (model.body(i).name for i in range(model.nbody)) if "wrist" in b and "left" in b] + \
            [b for b in (model.body(i).name for i in range(model.nbody)) if "wrist" in b and "right" in b]
    hands = [hands[-1 if len(hands) == 2 else 0]] if False else [h for h in hands]
    coll = [g for g in range(model.ngeom) if model.geom_contype[g]]
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    meta = {"terrains": [], "motion_files": []}
    for tid, path in enumerate(args.clips):
        d = np.load(path)
        fps = float(d["fps"])
        src_names = [str(n) for n in d["joint_names"]]
        cols = []
        for n in names:
            cand = [n, n.replace("_wrist_joint", "_wrist_roll_joint")]
            cols.append(next(src_names.index(c) for c in cand if c in src_names))
        T = len(d["root_pos"])
        rot = d["root_rot"] if args.quat == "wxyz" else d["root_rot"][:, [3, 0, 1, 2]]
        qpos = np.concatenate([d["root_pos"], rot, d["dof_pos"][:, cols]], 1)
        if args.spacing_scale != 1.0:
            # denser rungs: compress the height the pelvis gains above standing by the scale (joint angles unchanged). The climber
            # then rises scale x less per step and the hand / foot contacts end up ~scale x as far apart; the ladder is fitted to them
            # as usual and the pin step re-pins every limb on its rung (fixing the small drift of a planted foot)
            z0 = float(np.median(qpos[: max(5, round(0.3 * d["fps"])), 2]))
            qpos[:, 2] = z0 + (qpos[:, 2] - z0) * args.spacing_scale
        if args.lean != 0.0:
            # Lean the ladder back by rotating the climb about a horizontal (lateral) axis through the ladder foot, with the
            # lean angle RAMPED from 0 before the climb to the full value once both feet have left the floor: so the robot
            # stands upright on the floor before climbing, then the body and the ladder tip back together. During the climb
            # the angle is constant -> a rigid rotation -> the ladder stays straight and every hand/foot contact is preserved;
            # only the short ramp (feet leaving the floor, first grab) is non-rigid, and the pin step re-grounds those feet.
            from scipy.spatial.transform import Rotation as Rot0
            foot0 = np.zeros((T, 2, 3))
            for t in range(T):
                data.qpos[:] = qpos[t]
                mujoco.mj_kinematics(model, data)
                for k, fb in enumerate(FEET):
                    gs = [g for g in coll if model.geom_bodyid[g] == model.body(fb).id]
                    pts = np.concatenate([[data.geom_xpos[g] - [0, 0, model.geom_size[g][0]]] for g in gs])
                    foot0[t, k] = pts[pts[:, 2].argmin()]
            base = foot0.reshape(-1, 3)[foot0.reshape(-1, 3)[:, 2].argmin()].copy()  # ladder foot
            dirh0 = (foot0.reshape(-1, 3)[:, :2].mean(0) - qpos[0, :2])
            dirh0 /= np.linalg.norm(dirh0)
            axis = np.array([-dirh0[1], dirh0[0], 0.0])  # lateral, horizontal
            mfz = foot0[:, :, 2].min(1)  # lower foot height per frame
            off = mfz > 0.12
            t_climb = next((t for t in range(T) if off[t] and off[t:min(T, t + 5)].all()), T)  # both feet first off the floor
            ramp = max(1, round(0.6 * fps))
            alpha = np.clip((np.arange(T) - (t_climb - ramp)) / ramp, 0.0, 1.0)
            alpha = min_jerk(alpha)  # smooth 0 -> 1, ending at t_climb; 0 before the ramp, 1 during the climb
            for t in range(T):
                if alpha[t] == 0.0:
                    continue
                Rl = Rot0.from_rotvec(np.radians(args.lean * alpha[t]) * axis)
                qpos[t, :3] = base + Rl.apply(qpos[t, :3] - base)
                qpos[t, 3:7] = (Rl * Rot0.from_quat(qpos[t, 3:7][[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
        foot_low, hand_pts = np.zeros((T, 2, 3)), np.zeros((T, len(hands), 3))
        for t in range(T):
            data.qpos[:] = qpos[t]
            mujoco.mj_kinematics(model, data)
            for k, fb in enumerate(FEET):
                gs = [g for g in coll if model.geom_bodyid[g] == model.body(fb).id]
                pts = np.concatenate([[data.geom_xpos[g] - [0, 0, model.geom_size[g][0]]] for g in gs])
                foot_low[t, k] = pts[pts[:, 2].argmin()]
            for k, hb in enumerate(hands):
                hand_pts[t, k] = data.xpos[model.body(hb).id]
        contacts = []  # (kind, z, y, x)
        for arr, kind in ((foot_low, "foot"), (hand_pts, "hand")):
            for k in range(arr.shape[1]):
                v = np.linalg.norm(np.gradient(arr[:, k], 1 / fps, axis=0), axis=1) < 0.12
                for i, j in segments(v):
                    p = arr[i:j, k].mean(0)
                    if p[2] > 0.08:
                        contacts.append((kind, p, i, j))
        fz = np.array([p[2] - R for kind, p, i, j in contacts if kind == "foot"])
        if len(fz) < 2:
            print(f"{path.name}: {len(fz)} foot contacts above the floor, skipped")
            continue
        best = None
        for s in np.arange(0.20, 0.42, 0.001):
            ph = np.angle(np.exp(2j * np.pi * fz / s).mean()) * s / (2 * np.pi)
            res = np.abs(((fz - ph + s / 2) % s) - s / 2)
            score = res.mean() + 0.002 * (0.42 - s) * 0  # prefer the plain residual
            if best is None or score < best[0]:
                best = (score, s, ph, res.max())
        _, s, ph, res_max = best
        # climb direction: horizontal from the start root to the mean foot contact
        fp = np.array([p for kind, p, i, j in contacts if kind == "foot"])
        dirh = fp[:, :2].mean(0) - qpos[0, :2]
        dirh /= np.linalg.norm(dirh)
        u = fp[:, :2] @ dirh
        b, a = np.polyfit(fp[:, 2], u, 1)  # horizontal position along the climb direction = a + b z
        lat = np.array([-dirh[1], dirh[0]])
        # centre the ladder laterally on the pelvis (the climber straddles the ladder), not on the feet: the feet rest to one
        # side of the rung, so centring on them puts the robot at the ladder edge
        xc = float(np.median(qpos[:, :2] @ lat))
        top = max(qpos[:, 2].max() + 1.0, max(p[2] for _, p, _, _ in contacts) + 0.4)
        zs = ph + s * np.arange(np.ceil((0.1 - ph) / s), np.floor((top - ph) / s) + 1)
        D = 0.0
        shift = np.zeros(T)
        if args.first_rung:
            lo_, hi_, tg_ = (float(x) for x in args.first_rung.split(","))
            top0 = zs[0] + R
            if top0 > hi_ or top0 < lo_:
                D = float(top0 - tg_)
                zs = zs - D
                a = a + b * D  # a rung at the new height z sits where the old one at z + D sat (same leaned line, same contacts)
                top -= D
                mfz_ = foot_low[:, :, 2].min(1)
                off_ = mfz_ > 0.12
                tcl = next((t for t in range(T) if off_[t] and off_[t:min(T, t + 5)].all()), T)
                t_a = tcl  # only once both feet are off the floor (earlier, the lowered body pushed the last floor foot into the floor)
                shift = D * min_jerk((np.arange(T) - t_a) / round(0.6 * fps))
                qpos[:, 2] -= shift
        yaw = np.arctan2(dirh[1], dirh[0])
        q_yaw = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        geoms = [{"type": "box", "pos": [0.0, 0.0, -0.05], "quat": [1, 0, 0, 0], "size": [20.0, 20.0, 0.05]}]
        cyl_q = (np.array(q_yaw))  # cylinder along the lateral axis: yaw, then the local z turned onto local y
        from scipy.spatial.transform import Rotation as Rot
        qc = (Rot.from_quat(q_yaw, scalar_first=True) * Rot.from_euler("x", np.pi / 2)).as_quat(scalar_first=True)
        for z in zs:
            c = (a + b * z) * dirh + xc * lat
            geoms.append({"type": "cylinder", "pos": [round(float(c[0]), 5), round(float(c[1]), 5), round(float(z), 5)], "quat": qc.round(6).tolist(), "size": [R, args.half_width]})
        tilt = np.arctan2(1.0, b)  # angle of the rail to the floor
        L = top / np.sin(tilt)
        qr = (Rot.from_quat(q_yaw, scalar_first=True) * Rot.from_euler("y", np.pi / 2 - tilt)).as_quat(scalar_first=True)
        for sx in (-1, 1):
            zm = top / 2
            c = (a + b * zm) * dirh + (xc + sx * (args.half_width + 0.03)) * lat
            geoms.append({"type": "box", "pos": [round(float(c[0]), 5), round(float(c[1]), 5), round(float(zm), 5)], "quat": qr.round(6).tolist(),
                          "size": [0.015, 0.03, round(float(L / 2), 5)]})
        name = path.stem
        with open(args.out / "terrains" / f"{name}.geoms.yaml", "w") as fh:
            yaml.safe_dump(geoms, fh, sort_keys=False)
        meshes = []
        for g in geoms:
            tf, mq = np.eye(4), np.zeros(9)
            mujoco.mju_quat2Mat(mq, np.array(g["quat"], float))
            tf[:3, :3], tf[:3, 3] = mq.reshape(3, 3), g["pos"]
            mesh = trimesh.creation.box(extents=2 * np.array(g["size"])) if g["type"] == "box" else trimesh.creation.cylinder(g["size"][0], 2 * g["size"][1], sections=16)
            mesh.apply_transform(tf)
            meshes.append(mesh)
        trimesh.util.concatenate(meshes).export(args.out / "terrains" / f"{name}.stl")
        np.savez(args.out / "motions" / f"{name}.npz", framerate=np.array(fps), joint_names=np.array(names), joint_pos=qpos[:, 7:].astype(np.float32),
                 base_pos_w=qpos[:, :3].astype(np.float32), base_quat_w=qpos[:, 3:7].astype(np.float32), rung_shift=shift.astype(np.float32),
                 rung_shift_total=np.array(D))
        meta["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{name}.stl", "terrain_geoms": f"terrains/{name}.geoms.yaml"})
        meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{name}.npz"})
        hz = [p[2] for kind, p, i, j in contacts if kind == "hand"]
        print(f"{name}: {T} frames {T / fps:.1f} s | {len(fz)} foot / {len(hz)} hand contacts | rung spacing {s:.3f} m, phase {ph:.3f}, max residual "
              f"{res_max * 100:.1f} cm | first rung top {zs[0] + R:.2f} m (moved {-D * 100:+.0f} cm) | ladder {np.degrees(tilt):.1f} deg, {len(zs)} rungs, top {top:.2f} m | foot contact z {np.round(np.sort(fz + R), 2).tolist()}")
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

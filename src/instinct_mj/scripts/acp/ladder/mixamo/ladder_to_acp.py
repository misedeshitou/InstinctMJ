"""Mixamo ladder clips retargeted to RP1 (hhtools ``retarget run`` CSV, 50 Hz) -> ACP TerrainMotion dataset with a fitted ladder terrain.

    python ladder_to_acp.py --human <npz50 dir> --csv <rp1 csv dir> --out <dataset dir> --clips Climbing Climbing1 Climbing_To_Top

Per clip: the ladder is fitted in the human (source) frame from the static toe contacts (ToeBase speed < 0.15 m/s for >= 4 frames):
rung spacing s and phase from the contact heights, the rung line y = a + b z (climb along -y) by least squares, rungs are 2 cm radius cylinders
along x, side rails are tilted 3 x 6 cm boxes, toe contacts above PLATFORM_Z (Climbing_To_Top) are a platform box behind the ladder top.
The human -> robot map (scale + offset) is the least-squares fit of the robot root to the human hips; the rung radius / rail section stay metric.
The root height is then set so that the median gap of the static robot feet to the terrain is 0 (as r2r_to_acp).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
from instinct_mj.scripts.acp.r2r_to_acp import FEET, FPS, STATIC_SPEED, capsule_bottoms, read_r2r_csv

R = 0.02  # rung radius
S45 = float(np.sqrt(0.5))
PLATFORM_Z = {"Climbing_To_Top": 1.4}  # human-frame toe height above which a toe contact is on the top platform


def static_segments(x: np.ndarray, fps: float, vmax=0.15, nmin=4):
    v = np.linalg.norm(np.gradient(x, 1.0 / fps, axis=0), axis=-1)
    st, out, i = v < vmax, [], 0
    while i < len(st):
        if st[i]:
            j = i
            while j < len(st) and st[j]:
                j += 1
            if j - i >= nmin:
                out.append(x[i:j].mean(0))
            i = j
        else:
            i += 1
    return out


def fit_ladder(human: Path, clip: str) -> tuple[list[dict], dict]:
    d = np.load(human, allow_pickle=True)
    names = [str(n).split(":")[-1] for n in d["bone_names"]]
    p, fps = d["positions"], float(d["framerate"])
    toes = np.array([c for s in ("LeftToeBase", "RightToeBase") for c in static_segments(p[:, names.index(s)], fps)])
    hands = np.array([c for s in ("LeftHand", "RightHand") for c in static_segments(p[:, names.index(s)], fps)])
    pz = PLATFORM_Z.get(clip)
    plat = toes[toes[:, 2] > pz] if pz else toes[:0]
    keep = toes[:, 2] > 0.08
    if pz:
        keep &= toes[:, 2] <= pz
    rung = toes[keep]
    zc = rung[:, 2] - R  # rung centre under the toe (the Mixamo toe joint is at sole height: 0.001 m standing on the floor)
    best = None
    for s in np.arange(0.20, 0.36, 0.001):
        ph = np.angle(np.exp(2j * np.pi * zc / s).mean()) * s / (2 * np.pi)
        res = np.abs(((zc - ph + s / 2) % s) - s / 2).max()
        if best is None or res < best[0]:
            best = (res, s, ph)
    res, s, ph = best
    b, a = np.polyfit(zc, rung[:, 1], 1)  # y = a + b z
    xc = float(np.median(rung[:, 0]))
    top = float(plat[:, 2].mean()) if len(plat) else None
    zmax = (top - 0.1) if top else float(max(hands[:, 2].max(), rung[:, 2].max()) + 0.3)
    ks = np.arange(np.ceil((0.06 - ph) / s), np.floor((zmax - ph) / s) + 1)
    zs = ph + ks * s
    half_w = 0.30
    geoms = [{"type": "box", "pos": [0.0, 0.0, -0.05], "quat": [1, 0, 0, 0], "size": [20.0, 20.0, 0.05]}]
    for z in zs:
        geoms.append({"type": "cylinder", "pos": [xc, float(a + b * z), float(z)], "quat": [S45, 0.0, S45, 0.0], "size": [R, half_w]})
    rail_top = (top + 0.9) if top else zmax + 0.2
    n = np.hypot(1.0, b)
    phi = np.arctan2(-b, 1.0)
    L = rail_top * n
    for sx in (-1, 1):
        zm = rail_top / 2
        geoms.append({"type": "box", "pos": [xc + sx * (half_w + 0.015), float(a + b * zm), float(zm)],
                      "quat": [float(np.cos(phi / 2)), float(np.sin(phi / 2)), 0.0, 0.0], "size": [0.015, 0.03, float(L / 2)], "rail": True})
    if top:
        front = float(a + b * top) - 0.12
        geoms.append({"type": "box", "pos": [xc, front - 1.5, top / 2], "quat": [1, 0, 0, 0], "size": [1.0, 1.5, top / 2], "platform": True})
    info = dict(spacing=float(s), phase=float(ph), fit_residual_cm=float(res * 100), tilt_deg=float(np.degrees(np.arctan2(1.0, -b))),
                n_rungs=len(zs), toe_contacts=len(rung), platform_top=top, hand_contacts=len(hands))
    return geoms, info


def to_robot(geoms: list[dict], k: float, off: np.ndarray) -> list[dict]:
    out = [geoms[0]]
    for g in geoms[1:]:
        g = dict(g)
        rail, platform = g.pop("rail", False), g.pop("platform", False)
        pos = (k * np.array(g["pos"]) + off).tolist()
        size = list(g["size"])
        if g["type"] == "cylinder":
            size = [R, size[1] * k]
        elif rail:  # metric section, scaled length, foot of the rail on the floor
            size = [0.015, 0.03, size[2] * k]
        elif platform:
            size = [v * k for v in size]
            pos[2] = size[2]  # stands on the floor
        out.append({**g, "pos": [round(float(v), 5) for v in pos], "size": [round(float(v), 5) for v in size]})
    return out


def sdf(geoms: list[dict], pts: np.ndarray) -> np.ndarray:
    """Signed distance of points (N, 3) to the terrain geoms (box / cylinder along local z), min over geoms."""
    best = np.full(len(pts), np.inf)
    for g in geoms:
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, np.array(g["quat"], dtype=np.float64))
        loc = (pts - np.array(g["pos"])) @ m.reshape(3, 3)
        if g["type"] == "box":
            dq = np.abs(loc) - np.array(g["size"])
        else:
            r, h = g["size"]
            dq = np.stack([np.linalg.norm(loc[:, :2], axis=1) - r, np.abs(loc[:, 2]) - h], 1)
        best = np.minimum(best, np.linalg.norm(np.maximum(dq, 0), axis=1) + np.minimum(dq.max(1), 0))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clips", nargs="+", required=True)
    args = ap.parse_args()
    model = get_acp_rp1_spec().compile()
    data = mujoco.MjData(model)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    coll = [g for g in range(model.ngeom) if model.geom_contype[g]]
    feet = {f: [g for g in coll if model.geom_bodyid[g] == model.body(f).id] for f in FEET}
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    meta = {"terrains": [], "motion_files": []}
    for tid, clip in enumerate(args.clips):
        hgeoms, info = fit_ladder(args.human / f"{clip}.npz", clip)
        hd = np.load(args.human / f"{clip}.npz", allow_pickle=True)
        hips = hd["positions"][:, [str(n).split(":")[-1] for n in hd["bone_names"]].index("Hips")]
        _, header, rows = read_r2r_csv(args.csv / f"{clip}.csv")
        col = {n: i for i, n in enumerate(header)}
        joint_pos = np.stack([rows[:, col["dof_" + n.replace("_wrist_joint", "_wrist_roll_joint")]] for n in names], 1).astype(np.float32)
        base_pos = rows[:, [col["root_x"], col["root_y"], col["root_z"]]].astype(np.float32)
        base_quat = rows[:, [col["root_qw"], col["root_qx"], col["root_qy"], col["root_qz"]]].astype(np.float32)  # xyzw -> wxyz
        T = min(len(rows), len(hips))
        hc, rc = hips[:T] - hips[:T].mean(0), base_pos[:T] - base_pos[:T].mean(0)
        k = float((hc * rc).sum() / (hc * hc).sum())
        off = base_pos[:T].mean(0) - k * hips[:T].mean(0)
        off[2] = 0.0  # height from the stance feet below
        geoms = to_robot(hgeoms, k, off)
        foot_pos, pts_all = np.zeros((len(rows), 2, 3)), []
        for t in range(len(rows)):
            data.qpos[:3], data.qpos[3:7], data.qpos[7:] = base_pos[t], base_quat[t], joint_pos[t]
            mujoco.mj_kinematics(model, data)
            pts_all.append([capsule_bottoms(model, data, feet[f]) for f in FEET])
            for i, f in enumerate(FEET):
                foot_pos[t, i] = data.xpos[model.body(f).id]
        static = np.linalg.norm(np.gradient(foot_pos, 1.0 / FPS, axis=0), axis=-1) < STATIC_SPEED
        if not static.any():
            raise ValueError(f"{clip}: no static foot frame")
        dz = 0.0
        for _ in range(4):  # the gap depends on the height (which rung is under the foot): iterate
            gaps = np.array([sdf(geoms, pts_all[t][i] - [0, 0, dz]).min() for t, i in zip(*np.nonzero(static))])
            dz += float(np.median(gaps))
        base_pos[:, 2] -= dz
        gaps = np.array([sdf(geoms, pts_all[t][i] - [0, 0, dz]).min() for t, i in zip(*np.nonzero(static))])
        low = sdf(geoms, np.concatenate([np.concatenate(p) for p in pts_all]) - [0, 0, dz])
        with open(args.out / "terrains" / f"{clip}.geoms.yaml", "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        meshes = []
        for g in geoms:
            tf, q = np.eye(4), np.zeros(9)
            mujoco.mju_quat2Mat(q, np.array(g["quat"], dtype=np.float64))
            tf[:3, :3], tf[:3, 3] = q.reshape(3, 3), g["pos"]
            if g["type"] == "box":
                mesh = trimesh.creation.box(extents=2 * np.array(g["size"]))
            else:
                mesh = trimesh.creation.cylinder(radius=g["size"][0], height=2 * g["size"][1], sections=16)
            mesh.apply_transform(tf)
            meshes.append(mesh)
        trimesh.util.concatenate(meshes).export(args.out / "terrains" / f"{clip}.stl")
        meta["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{clip}.stl", "terrain_geoms": f"terrains/{clip}.geoms.yaml"})
        np.savez(args.out / "motions" / f"{clip}.npz", framerate=np.array(FPS), joint_names=np.array(names), joint_pos=joint_pos,
                 base_pos_w=base_pos, base_quat_w=base_quat)
        meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{clip}.npz"})
        q = np.quantile(gaps, [0.1, 0.5, 0.9]) * 100
        print(f"{clip}: {len(rows)} frames | ladder (human frame): spacing {info['spacing']:.3f} m, tilt {info['tilt_deg']:.1f} deg, "
              f"{info['n_rungs']} rungs, fit residual {info['fit_residual_cm']:.1f} cm, toe contacts {info['toe_contacts']}, "
              f"platform {info['platform_top']} | scale {k:.3f}, root z {-dz:+.3f} m | stance foot gap p10/p50/p90 "
              f"{q[0]:+.1f}/{q[1]:+.1f}/{q[2]:+.1f} cm over {len(gaps)} | foot points below -2 cm: {(low < -0.02).mean() * 100:.1f}%", flush=True)
    with open(args.out / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)


if __name__ == "__main__":
    main()

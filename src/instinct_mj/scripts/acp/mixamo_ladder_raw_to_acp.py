"""Mixamo ladder clips already retargeted to RP1 28-DoF robot space (the ladder/mixamo "_fix" set: QA-passed, hover-fix applied) -> an ACP
TerrainMotion dataset. Ported from ``partymimic_to_acp.py`` (identical motion npz fields and joint reduction) with the terrain taken directly
from ``terrain.json`` instead of partymimic's embedded axis-aligned-only ``terrain`` field, since this set's side rails are genuinely tilted
(not just z-yawed) -- the terrain geoms keep their full quat and are exported to STL the way ``ladder/mixamo/ladder_to_acp.py`` does.

    python -m instinct_mj.scripts.acp.mixamo_ladder_raw_to_acp --src <dir of clip npz + terrain.json + groups.json> --out <dataset dir>

Input: ``<src>/<clip>.npz`` (``fps`` 50, ``joint_pos`` [T, 28] in I-supermimic's ``rp1_28dof_mjlab`` joint order, the base pose as the first
(only) body of ``body_pos_w`` / ``body_quat_w`` wxyz) and ``<src>/terrain.json`` (``{clip: [row, ...]}``, already in the robot frame used by
the motion -- no re-centering, unlike ``partymimic_to_acp``). Each row is a box: a 7-value row ``[cx, cy, cz, hx, hy, hz, yaw]`` is axis-aligned
(every yaw in this set is exactly 0 -- the rungs stay level even on the inclined clips); a 10-value row ``[cx, cy, cz, hx, hy, hz, qw, qx, qy,
qz]`` carries a full quat (the tilted side rails / platform). ``<src>/groups.json`` (``{clip: group}``) sets each clip's ``group``.

Per clip:
  * joints: 28 -> 24 DoF, the wrist roll only (as ``r2r_to_acp`` / ``partymimic_to_acp``).
  * terrain: the ACP tile floor slab (as ``partymimic_to_acp``'s ``FLOOR``) plus the clip's rows converted to geoms (quat identity for the
    7-value rows).
  * stance check: stance-foot (``*_ankle_roll_link``) gap to the terrain via the box SDF of ``ladder/mixamo/ladder_to_acp.py`` (handles the
    tilted rails correctly, unlike the axis-aligned-only ``r2r_to_acp.BoxTerrain``).
The dataset: ``motions/<clip>.npz`` (framerate, joint_names, joint_pos, base_pos_w, base_quat_w), ``metadata.yaml``, ``report.json`` (the stance
check per clip). Run ``label_contacts --robot rp1`` afterwards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
from instinct_mj.scripts.acp.r2r_to_acp import FEET, FPS, STATIC_SPEED, capsule_bottoms
from instinct_mj.tasks.acp.terrain_layout import TILE_SIZE

FLOOR = {"type": "box", "pos": [0.0, 0.0, -0.5], "quat": [1.0, 0.0, 0.0, 0.0], "size": [TILE_SIZE[0] / 2, TILE_SIZE[1] / 2, 0.5]}
# joint order of the motion files (I-supermimic assets/rp1_28dof_mjlab/rp1_28dof.xml), as partymimic_to_acp.py
PM_RP1_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
)  # fmt: skip


def row_to_geom(row: list[float]) -> dict:
    quat = [1.0, 0.0, 0.0, 0.0] if len(row) == 7 else row[6:10]
    return {"type": "box", "pos": [round(float(v), 5) for v in row[:3]], "quat": [round(float(v), 6) for v in quat],
            "size": [round(float(v), 5) for v in row[3:6]]}  # fmt: skip


def sdf(geoms: list[dict], pts: np.ndarray) -> np.ndarray:
    """Signed distance of points (N, 3) to the box terrain geoms (min over geoms), as ladder/mixamo/ladder_to_acp.py."""
    best = np.full(len(pts), np.inf)
    for g in geoms:
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, np.array(g["quat"], dtype=np.float64))
        loc = (pts - np.array(g["pos"])) @ m.reshape(3, 3)
        dq = np.abs(loc) - np.array(g["size"])
        best = np.minimum(best, np.linalg.norm(np.maximum(dq, 0), axis=1) + np.minimum(dq.max(1), 0))
    return best


def convert(npz_path: Path, rows: list[list[float]], model: mujoco.MjModel, names: list[str], feet: dict[str, list[int]]):
    d = np.load(npz_path)
    fps = float(np.ravel(d["fps"])[0])
    if abs(fps - FPS) > 1e-6:
        raise ValueError(f"{npz_path}: fps {fps} != {FPS}")
    if d["joint_pos"].shape[1] != len(PM_RP1_JOINTS):
        raise ValueError(f"{npz_path}: {d['joint_pos'].shape[1]} joints, expected {len(PM_RP1_JOINTS)}")
    col = {n: i for i, n in enumerate(PM_RP1_JOINTS)}
    joint_pos = np.stack([d["joint_pos"][:, col[n.replace("_wrist_joint", "_wrist_roll_joint")]] for n in names], 1).astype(np.float32)
    base_pos = np.asarray(d["body_pos_w"][:, 0], dtype=np.float32)
    base_quat = np.asarray(d["body_quat_w"][:, 0], dtype=np.float32)
    base_quat = base_quat / np.linalg.norm(base_quat, axis=-1, keepdims=True)
    geoms = [FLOOR] + [row_to_geom(r) for r in rows]

    data = mujoco.MjData(model)
    T = len(joint_pos)
    foot_pos, pts_all = np.zeros((T, 2, 3)), []
    for t in range(T):
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = base_pos[t], base_quat[t], joint_pos[t]
        mujoco.mj_kinematics(model, data)
        pts = [capsule_bottoms(model, data, feet[f]) for f in FEET]
        pts_all.append(pts)
        for i, f in enumerate(FEET):
            foot_pos[t, i] = data.xpos[model.body(f).id]
    static = np.linalg.norm(np.gradient(foot_pos, 1.0 / FPS, axis=0), axis=-1) < STATIC_SPEED
    low = sdf(geoms, np.concatenate([np.concatenate(p) for p in pts_all]))
    if static.any():
        gaps = np.array([sdf(geoms, pts_all[t][i]).min() for t, i in zip(*np.nonzero(static))])
        gap_stats = [round(float(v) * 100, 2) for v in np.quantile(gaps, [0.1, 0.5, 0.9])]
    else:
        gap_stats = None
    motion = dict(framerate=np.array(FPS), joint_names=np.array(names), joint_pos=joint_pos, base_pos_w=base_pos, base_quat_w=base_quat)
    stats = dict(frames=T, stance_frames=int(static.any(1).sum()), stance_gap_p10_p50_p90_cm=gap_stats,
                 min_gap_cm=round(float(low.min()) * 100, 2), frames_below_2cm=int((low < -0.02).sum()))  # fmt: skip
    return motion, geoms, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    terrain = json.loads((args.src / "terrain.json").read_text())
    groups = json.loads((args.src / "groups.json").read_text()) if (args.src / "groups.json").exists() else {}
    model = get_acp_rp1_spec().compile()
    names = [model.joint(i).name for i in range(1, model.njnt)]
    coll = [g for g in range(model.ngeom) if model.geom_contype[g]]
    feet = {f: [g for g in coll if model.geom_bodyid[g] == model.body(f).id] for f in FEET}
    (args.out / "motions").mkdir(parents=True)
    (args.out / "terrains").mkdir(parents=True)
    meta: dict = {"terrains": [], "motion_files": []}
    report: dict = {}
    clips = sorted(p.stem for p in args.src.glob("*.npz"))
    for clip in clips:
        if clip not in terrain:
            print(f"{clip}: no terrain, skipped", flush=True)
            continue
        tid = len(meta["terrains"])
        motion, geoms, stats = convert(args.src / f"{clip}.npz", terrain[clip], model, names, feet)
        with open(args.out / "terrains" / f"{clip}.geoms.yaml", "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        meshes = []
        for g in geoms:
            tf = np.eye(4)
            m = np.zeros(9)
            mujoco.mju_quat2Mat(m, np.array(g["quat"], dtype=np.float64))
            tf[:3, :3], tf[:3, 3] = m.reshape(3, 3), g["pos"]
            mesh = trimesh.creation.box(extents=2 * np.array(g["size"]))
            mesh.apply_transform(tf)
            meshes.append(mesh)
        trimesh.util.concatenate(meshes).export(args.out / "terrains" / f"{clip}.stl")
        meta["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{clip}.stl", "terrain_geoms": f"terrains/{clip}.geoms.yaml"})
        np.savez(args.out / "motions" / f"{clip}.npz", **motion)
        meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{clip}.npz", "group": groups.get(clip, "ladder")})
        report[clip] = stats
        print(f"{clip}: {stats['frames']} frames, stance gap p10/p50/p90 {stats['stance_gap_p10_p50_p90_cm']} cm, "
              f"lowest point {stats['min_gap_cm']:+.1f} cm, frames below -2cm: {stats['frames_below_2cm']}", flush=True)  # fmt: skip
    with open(args.out / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(meta['motion_files'])} clips -> {args.out}")


if __name__ == "__main__":
    main()

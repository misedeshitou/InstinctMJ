"""PartyMimic / I-supermimic RP1 clips with a recovered box (``tools/data/recover_box.py``: ``terrain`` rows) -> an ACP TerrainMotion dataset.

    python -m instinct_mj.scripts.acp.partymimic_to_acp --src <dir of clip npz> --out <dataset dir> [--stats <recover_box stats.json>] \
        [--clips <regex>] [--exclude <regex>] [--snap-height] [--flat] [--group-sub <regex>] [--centre box|path] [--terrain-json <file>]

Per clip (``<clip>.npz``: ``fps`` 50, ``joint_pos`` [T, 28] in the joint order of I-supermimic's ``rp1_28dof_mjlab``, the base pose as the first
body of ``body_pos_w`` / ``body_quat_w`` (wxyz), ``terrain`` [N, 10] rows ``[cx, cy, cz, hx, hy, hz, qw, qx, qy, qz]``, boxes standing on the floor;
``--terrain-json``: the boxes from a PartyMimic ``terrain.json`` instead, clip name -> rows ``[cx, cy, cz, hx, hy, hz, yaw]`` (or the 10-number form)):
  * joints: the 24-DoF RP1 (``assets/acp_rp1``) keeps the wrist roll as its single wrist joint; the 28-DoF wrist yaw / pitch are dropped
    (as ``r2r_to_acp``).
  * frame: the whole clip is rotated about z by minus the yaw of its first box (the boxes at 0 / 90 deg to it become axis-aligned, every other
    one is written with its ``quat``: the terrain builder clips only the axis-aligned ones to the tile) and shifted so that this box is centred at the origin (``--centre path``: the middle of the pelvis path instead). The heights are kept: the box was fitted to this motion, floor at z = 0.
    ``--flat``: a clip without a box (flat-ground motions, e.g. getting up) is kept: no rotation, its first base position at the origin.
  * terrain: the floor slab (top at z = 0, the whole ACP tile) and the clip's boxes, as ``terrains/<clip>.geoms.yaml`` and the matching STL; one terrain per clip.
  * height check: the median gap of the stance feet (``*_ankle_roll_link`` capsules, speed < ``STATIC_SPEED``) to the terrain under them and the
    lowest point of all collision capsules are reported; ``--snap-height`` moves the root so that the stance median gap is 0 (off by default).
The dataset: ``motions/<clip>.npz`` (framerate, joint_names, joint_pos, base_pos_w, base_quat_w wxyz), ``metadata.yaml`` (with ``group`` = the clip
name without its take / actor suffix) and ``report.json`` (the height check, and the recover_box statistics with ``--stats``).
Contact sidecars: ``label_contacts --robot rp1``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
from instinct_mj.scripts.acp.r2r_to_acp import FEET, STATIC_SPEED, BoxTerrain, capsule_bottoms
from instinct_mj.tasks.acp.terrain_layout import TILE_SIZE

FPS = 50.0
# the floor slab covers the whole ACP tile (top at z = 0; the terrain importer clips boxes to the tile, a smaller slab leaves holes)
FLOOR = {"type": "box", "pos": [0.0, 0.0, -0.5], "size": [TILE_SIZE[0] / 2, TILE_SIZE[1] / 2, 0.5]}
# joint order of the motion files (I-supermimic assets/rp1_28dof_mjlab/rp1_28dof.xml)
PM_RP1_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
)  # fmt: skip


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:  # wxyz
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)  # fmt: skip


def group_of(clip: str) -> str:
    return re.sub(r"(_[LR])?(_\d+)*__A\d+$", "", clip)


def box_rows(rows) -> np.ndarray:
    """Box rows [N, 10] ``[cx, cy, cz, hx, hy, hz, qw, qx, qy, qz]`` from rows of 10 numbers or of 7 (``[..., yaw]``, PartyMimic ``terrain.json``)."""
    rows = np.asarray(rows, dtype=np.float64).reshape(len(rows), -1) if len(rows) else np.zeros((0, 10))
    if rows.shape[1] == 7:
        h = rows[:, 6] / 2.0
        rows = np.concatenate([rows[:, :6], np.cos(h)[:, None], np.zeros((len(rows), 2)), np.sin(h)[:, None]], 1)
    if rows.shape[1] != 10:
        raise ValueError(f"box rows of {rows.shape[1]} numbers, expected 7 or 10")
    return rows


def convert(path: Path, model: mujoco.MjModel, snap: bool, flat: bool = False, centre_on: str = "box", boxes_override=None) -> tuple[dict, list[dict], dict]:
    d = np.load(path)
    fps = float(np.ravel(d["fps"])[0])
    if abs(fps - FPS) > 1e-6:
        raise ValueError(f"{path}: fps {fps} != {FPS}")
    if d["joint_pos"].shape[1] != len(PM_RP1_JOINTS):
        raise ValueError(f"{path}: {d['joint_pos'].shape[1]} joints, expected {len(PM_RP1_JOINTS)}")
    if boxes_override is not None:
        boxes = box_rows(boxes_override)
    else:
        boxes = np.asarray(d["terrain"], dtype=np.float64) if "terrain" in d.files else np.zeros((0, 10))
    if not len(boxes) and not flat:
        raise ValueError(f"{path}: no terrain box (--flat keeps flat-ground clips)")
    names = [model.joint(i).name for i in range(1, model.njnt)]
    col = {n: i for i, n in enumerate(PM_RP1_JOINTS)}
    joint_pos = np.stack([d["joint_pos"][:, col[n.replace("_wrist_joint", "_wrist_roll_joint")]] for n in names], 1).astype(np.float32)

    yaw = 2.0 * np.arctan2(boxes[0, 9], boxes[0, 6]) if len(boxes) else 0.0
    c, s = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[c, -s], [s, c]])
    centre = boxes[0, :2].copy() if len(boxes) else np.asarray(d["body_pos_w"][0, 0, :2], dtype=np.float64)
    if centre_on == "path":  # the middle of the pelvis path (in the box-aligned frame), so that a clip whose box is near one end stays on the tile
        xy = (np.asarray(d["body_pos_w"][:, 0, :2], dtype=np.float64) - centre) @ np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]]).T
        centre = centre + np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ ((xy.min(0) + xy.max(0)) / 2)
    base_pos = np.asarray(d["body_pos_w"][:, 0], dtype=np.float64).copy()
    base_pos[:, :2] = (base_pos[:, :2] - centre) @ rot.T
    qz = np.array([np.cos(-yaw / 2), 0.0, 0.0, np.sin(-yaw / 2)])
    base_quat = quat_mul(qz, np.asarray(d["body_quat_w"][:, 0], dtype=np.float64))
    base_quat /= np.linalg.norm(base_quat, axis=-1, keepdims=True)
    geoms = [FLOOR]
    for b in boxes:
        byaw = 2.0 * np.arctan2(b[9], b[6]) - yaw
        xy = (b[:2] - centre) @ rot.T
        if abs(np.sin(2 * byaw)) > 1e-3:  # neither 0 nor 90 deg off the first box: a rotated box (its own yaw in the clip frame)
            geoms.append({"type": "box", "pos": [round(float(v), 5) for v in (xy[0], xy[1], b[2])],
                          "quat": [round(float(v), 7) for v in (np.cos(byaw / 2), 0.0, 0.0, np.sin(byaw / 2))],
                          "size": [round(float(v), 5) for v in (b[3], b[4], b[5])]})  # fmt: skip
            continue
        hx, hy = (b[3], b[4]) if abs(np.cos(byaw)) > 0.5 else (b[4], b[3])  # 0 / 90 deg: axis-aligned (half sizes swapped at 90)
        geoms.append({"type": "box", "pos": [round(float(v), 5) for v in (xy[0], xy[1], b[2])],
                      "size": [round(float(v), 5) for v in (hx, hy, b[5])]})  # fmt: skip

    terrain = BoxTerrain(geoms)
    data = mujoco.MjData(model)
    coll = [g for g in range(model.ngeom) if model.geom_contype[g]]
    feet = {f: [g for g in coll if model.geom_bodyid[g] == model.body(f).id] for f in FEET}
    T = len(joint_pos)
    foot_gap, foot_pos, low_gap = np.zeros((T, 2)), np.zeros((T, 2, 3)), np.zeros(T)
    for t in range(T):
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = base_pos[t], base_quat[t], joint_pos[t]
        mujoco.mj_kinematics(model, data)
        for k, f in enumerate(FEET):
            pts = capsule_bottoms(model, data, feet[f])
            foot_gap[t, k] = (pts[:, 2] - terrain.height(pts[:, :2])).min()
            foot_pos[t, k] = data.xpos[model.body(f).id]
        pts = capsule_bottoms(model, data, coll)
        low_gap[t] = (pts[:, 2] - terrain.height(pts[:, :2])).min()
    static = np.linalg.norm(np.gradient(foot_pos, 1.0 / FPS, axis=0), axis=-1) < STATIC_SPEED
    med = float(np.median(foot_gap[static])) if static.any() else float("nan")
    dz = med if (snap and static.any()) else 0.0
    base_pos[:, 2] -= dz
    stats = dict(
        frames=T, yaw_deg=round(float(np.degrees(yaw)), 2), stance_frames=int(static.any(1).sum()),
        stance_gap_median_cm=round(med * 100, 2),
        stance_gap_p10_p90_cm=[round(float(np.quantile(foot_gap[static] - dz, q)) * 100, 2) for q in (0.1, 0.9)] if static.any() else None,
        root_shift_cm=round(-dz * 100, 2), min_gap_cm=round(float((low_gap - dz).min()) * 100, 2),
        frames_below_2cm=int(((low_gap - dz) < -0.02).sum()), frames_below_5cm=int(((low_gap - dz) < -0.05).sum()),
    )  # fmt: skip
    motion = dict(framerate=np.array(FPS), joint_names=np.array(names), joint_pos=joint_pos,
                  base_pos_w=base_pos.astype(np.float32), base_quat_w=base_quat.astype(np.float32))  # fmt: skip
    return motion, geoms, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats", type=Path, default=None, help="recover_box.py stats.json, copied into report.json")
    parser.add_argument("--clips", default=".*", help="regex on the clip name: clips to take")
    parser.add_argument("--exclude", default=None, help="regex on the clip name: clips to leave out")
    parser.add_argument("--snap-height", action="store_true", help="move the root so that the stance feet stand on the terrain (median)")
    parser.add_argument("--flat", action="store_true", help="keep clips without a terrain box: flat floor, first base position at the origin")
    parser.add_argument("--centre", choices=("box", "path"), default="box", help="clip origin: the first box (default) or the middle of the pelvis path")
    parser.add_argument("--terrain-json", type=Path, default=None, help="PartyMimic terrain.json (clip -> box rows): the boxes of every clip")
    parser.add_argument("--group-sub", default=None, help="regex removed from the clip name to form its group (default: the take / actor suffix)")
    args = parser.parse_args()
    model = get_acp_rp1_spec().compile()
    box_stats = json.loads(args.stats.read_text())["clips"] if args.stats else {}
    terrain_json = json.loads(args.terrain_json.read_text()) if args.terrain_json else None
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    meta = {"terrains": [], "motion_files": []}
    report = {"source": str(args.src.resolve()), "snap_height": args.snap_height, "flat": args.flat, "clips": {}, "failed": {}}
    clips = sorted(p.stem for p in args.src.glob("*.npz"))
    clips = [c for c in clips if re.search(args.clips, c) and not (args.exclude and re.search(args.exclude, c))]
    for clip in clips:
        try:
            motion, geoms, stats = convert(args.src / f"{clip}.npz", model, args.snap_height, args.flat, args.centre,
                                           None if terrain_json is None else terrain_json.get(clip, []))
        except ValueError as e:
            report["failed"][clip] = str(e)
            print("FAILED", e)
            continue
        tid = len(meta["terrains"])
        with open(args.out / "terrains" / f"{clip}.geoms.yaml", "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        mesh = [trimesh.creation.box(extents=2 * np.array(g["size"]), transform=trimesh.transformations.translation_matrix(g["pos"])
                                     @ trimesh.transformations.quaternion_matrix(g.get("quat", [1.0, 0.0, 0.0, 0.0]))) for g in geoms]
        trimesh.util.concatenate(mesh).export(args.out / "terrains" / f"{clip}.stl")
        meta["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{clip}.stl", "terrain_geoms": f"terrains/{clip}.geoms.yaml"})
        np.savez(args.out / "motions" / f"{clip}.npz", **motion)
        meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{clip}.npz", "group": re.sub(args.group_sub, "", clip) if args.group_sub else group_of(clip)})
        report["clips"][clip] = {**stats, "box": geoms[1:], "recover_box": box_stats.get(clip)}
        print(f"{clip}: {stats['frames']} frames, yaw {stats['yaw_deg']:+.1f} deg, stance gap median {stats['stance_gap_median_cm']:+.1f} cm "
              f"(p10 / p90 {stats['stance_gap_p10_p90_cm']}), lowest point {stats['min_gap_cm']:+.1f} cm, frames below -2 / -5 cm: "
              f"{stats['frames_below_2cm']} / {stats['frames_below_5cm']}")  # fmt: skip
    with open(args.out / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(meta['motion_files'])} clips -> {args.out}, {len(report['failed'])} failed")


if __name__ == "__main__":
    main()

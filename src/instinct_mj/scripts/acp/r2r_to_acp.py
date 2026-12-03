"""RP1 clips of human-humanoid-tools' robot-to-robot retarget (R2R, G1 -> RP1, ``--profile meshmimic``) -> an ACP TerrainMotion dataset.

    python -m instinct_mj.scripts.acp.r2r_to_acp --r2r-out <R2R out dir> --geoms <dir of <terrain>.geoms.yaml> --clip-terrain <clip>=<terrain> [...] \
        --out <dataset dir>

Per clip (``<R2R out>/<clip>/<clip>.csv``, 50 Hz, the 28-DoF RP1 joints, root quaternion xyzw):
  * joints: the 24-DoF RP1 (``assets/acp_rp1``) keeps the wrist roll as its single wrist joint; the 28-DoF wrist yaw / pitch are dropped.
  * terrain: the clip's box terrain (``stl_to_box_geoms``) scaled by the R2R scene ratio (``# r2r_scale_ratio``; the R2R export scales the terrain
    by it about the origin), written as ``terrains/<terrain>_<ratio>.geoms.yaml`` and the matching STL.
  * height: the R2R export is not at the height of its terrain. Its interaction-mesh pipeline snaps the clip so that the smallest foot-terrain gap
    over the whole clip is 0 (a single penetrating frame of the source lifts the whole clip) in a frame whose floor is shifted by its source
    grounding. The root height is set here instead: the median gap of the feet (the ``*_ankle_roll_link`` capsules) to the terrain under them over
    the frames where a foot is static (speed < ``STATIC_SPEED``, a stance foot) becomes 0. The remaining penetrations are reported (and left to
    the ACP penetration tools / the legal-start filter).
The dataset: ``motions/<clip>.npz`` (framerate, joint_names, joint_pos, base_pos_w, base_quat_w wxyz) and ``metadata.yaml`` (terrain_file +
terrain_geoms per terrain). Contact sidecars: ``label_contacts --robot rp1``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

STATIC_SPEED = 0.05  # m/s, a foot slower than this is a stance foot
FPS = 50.0
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def read_r2r_csv(path: Path) -> tuple[dict[str, str], list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    meta = {k.strip(): v.strip() for k, _, v in (l.lstrip("#").partition(":") for l in lines if l.startswith("#"))}
    rows = [l for l in lines if not l.startswith("#")]
    return meta, rows[0].strip().split(","), np.loadtxt(rows[1:], delimiter=",", ndmin=2)


def scaled_geoms(geoms: list[dict], ratio: float) -> list[dict]:
    return [{**g, "pos": [round(float(v) * ratio, 5) for v in g["pos"]], "size": [round(float(v) * ratio, 5) for v in g["size"]]} for g in geoms]


class BoxTerrain:
    """Height of the upright box terrain (floor slab first; a box may carry a ``quat`` = a yaw about z) under an xy point."""

    def __init__(self, geoms: list[dict]):
        self.floor = geoms[0]["pos"][2] + geoms[0]["size"][2]
        self.boxes = [(np.array(g["pos"]), np.array(g["size"]), 2.0 * np.arctan2(g.get("quat", [1, 0, 0, 0])[3], g.get("quat", [1, 0, 0, 0])[0]))
                      for g in geoms[1:]]  # fmt: skip

    def height(self, xy: np.ndarray) -> np.ndarray:
        h = np.full(xy.shape[:-1], self.floor)
        for p, s, yaw in self.boxes:
            dx, dy = xy[..., 0] - p[0], xy[..., 1] - p[1]
            u, v = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy  # in the box frame
            inside = (np.abs(u) <= s[0]) & (np.abs(v) <= s[1])
            h = np.where(inside, np.maximum(h, p[2] + s[2]), h)
        return h


def capsule_bottoms(model: mujoco.MjModel, data: mujoco.MjData, geoms: list[int]) -> np.ndarray:
    """Lowest points (both end spheres) of capsule geoms, (2 * len(geoms), 3)."""
    out = []
    for g in geoms:
        c, axis, (r, h) = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)[:, 2], model.geom_size[g][:2]
        out += [c + h * axis - [0, 0, r], c - h * axis - [0, 0, r]]
    return np.array(out)


def convert(csv: Path, geoms: list[dict], model: mujoco.MjModel) -> tuple[dict, list[dict], dict]:
    meta, header, rows = read_r2r_csv(csv)
    if abs(float(meta.get("sample_rate", FPS)) - FPS) > 1e-6:
        raise ValueError(f"{csv}: sample_rate {meta.get('sample_rate')} != {FPS}")
    ratio = float(meta.get("r2r_scale_ratio", 1.0))
    col = {n: i for i, n in enumerate(header)}
    names = [model.joint(i).name for i in range(1, model.njnt)]
    src = {n: "dof_" + n.replace("_wrist_joint", "_wrist_roll_joint") for n in names}
    joint_pos = np.stack([rows[:, col[src[n]]] for n in names], 1).astype(np.float32)
    base_pos = rows[:, [col["root_x"], col["root_y"], col["root_z"]]].astype(np.float32)
    base_quat = rows[:, [col["root_qw"], col["root_qx"], col["root_qy"], col["root_qz"]]].astype(np.float32)  # xyzw -> wxyz
    terrain_geoms = scaled_geoms(geoms, ratio)
    terrain = BoxTerrain(terrain_geoms)
    data = mujoco.MjData(model)
    coll = [g for g in range(model.ngeom) if model.geom_contype[g]]
    feet = {f: [g for g in coll if model.geom_bodyid[g] == model.body(f).id] for f in FEET}
    T = len(rows)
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
    speed = np.linalg.norm(np.gradient(foot_pos, 1.0 / FPS, axis=0), axis=-1)
    static = speed < STATIC_SPEED
    if not static.any():
        raise ValueError(f"{csv}: no static foot frame to set the height from")
    dz = float(np.median(foot_gap[static]))
    base_pos[:, 2] -= dz
    stats = dict(
        ratio=ratio, dz=-dz, static_frames=int(static.any(1).sum()), frames=T,
        stance_gap_p10_p90=(float(np.quantile(foot_gap[static] - dz, 0.1)), float(np.quantile(foot_gap[static] - dz, 0.9))),
        min_gap=float((low_gap - dz).min()), frames_below_2cm=int(((low_gap - dz) < -0.02).sum()), frames_below_5cm=int(((low_gap - dz) < -0.05).sum()),
    )
    motion = dict(framerate=np.array(FPS), joint_names=np.array(names), joint_pos=joint_pos, base_pos_w=base_pos, base_quat_w=base_quat)
    return motion, terrain_geoms, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--r2r-out", type=Path, required=True)
    parser.add_argument("--geoms", type=Path, required=True, help="directory of the <terrain>.geoms.yaml of the source terrains")
    parser.add_argument("--clip-terrain", nargs="+", required=True, help="<clip>=<terrain>: the source terrain (geoms.yaml stem) of every clip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = get_acp_rp1_spec().compile()
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)
    terrains: dict[str, int] = {}
    meta = {"terrains": [], "motion_files": []}
    for entry in args.clip_terrain:
        clip, source_terrain = entry.split("=")
        geoms = yaml.safe_load(open(args.geoms / f"{source_terrain}.geoms.yaml"))
        motion, terrain_geoms, stats = convert(args.r2r_out / clip / f"{clip}.csv", geoms, model)
        name = f"{source_terrain}_{stats['ratio']:.4f}"
        if name not in terrains:
            terrains[name] = len(terrains)
            with open(args.out / "terrains" / f"{name}.geoms.yaml", "w") as f:
                yaml.safe_dump(terrain_geoms, f, sort_keys=False)
            boxes = [trimesh.creation.box(extents=2 * np.array(g["size"]), transform=trimesh.transformations.translation_matrix(g["pos"])) for g in terrain_geoms]
            trimesh.util.concatenate(boxes).export(args.out / "terrains" / f"{name}.stl")
            meta["terrains"].append({"terrain_id": terrains[name], "terrain_file": f"terrains/{name}.stl", "terrain_geoms": f"terrains/{name}.geoms.yaml"})
        np.savez(args.out / "motions" / f"{clip}.npz", **motion)
        meta["motion_files"].append({"terrain_id": terrains[name], "motion_file": f"motions/{clip}.npz"})
        lo, hi = stats["stance_gap_p10_p90"]
        print(f"{clip}: {stats['frames']} frames, scene ratio {stats['ratio']:.4f}, root z {stats['dz']:+.3f} m (from {stats['static_frames']} stance frames: "
              f"foot gap p10 {lo * 100:+.1f} / p90 {hi * 100:+.1f} cm); lowest point min {stats['min_gap'] * 100:+.1f} cm, frames below -2 / -5 cm: "
              f"{stats['frames_below_2cm']} / {stats['frames_below_5cm']}")
    with open(args.out / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)


if __name__ == "__main__":
    main()

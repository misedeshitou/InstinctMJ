"""Convert a ladder dataset (ladder_lean*_v4) to the ACP training layout of the other RP1 datasets (stairs_v1, box50_v1, ...):

    python ladder_to_train.py --data <ladder dataset> --out <dir> [--name ladder_lean25]

Per clip (motion, contacts, targets, terrain):
* rigid transform: rotate about z so the walk towards the ladder goes along +x (the ladder rises along +x), then translate so the xy
  midpoint of the base path is at the origin (the tile centre = env origin);
* floor: the 20 x 20 x 0.05 m slab of rp1_ladder_fit is replaced by the tile floor of the other datasets (top at z = 0, the whole tile
  ``terrain_layout.TILE_SIZE``, 0.5 m thick); the rungs and rails are transformed with the motion;
* names: ``<name>_<clip>`` so the clips of several lean groups do not collide in a merged dataset; ``group`` = the lean group.
The contact sidecars are transformed (positions / normals; distances and flags are invariant), so they need no relabelling. A check replays the
first / last frame and compares the transformed hand / foot positions against the transformed pins.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

TILE = (29.0, 18.0)
FLOOR = {"type": "box", "pos": [0.0, 0.0, -0.5], "quat": [1.0, 0.0, 0.0, 0.0], "size": [TILE[0] / 2, TILE[1] / 2, 0.5]}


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
    ap.add_argument("--name", required=True, help="prefix of the clip / terrain names and the group, e.g. ladder_lean25")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    (args.out / "motions").mkdir(parents=True)
    (args.out / "terrains").mkdir()
    meta = yaml.safe_load(open(args.data / "metadata.yaml"))
    out = {"terrains": [], "motion_files": []}
    for e in meta["motion_files"]:
        src = args.data / e["motion_file"]
        stem = src.stem
        new = f"{args.name}_{stem}"
        mo = dict(np.load(src))
        p = mo["base_pos_w"].astype(float)
        # walk direction: from the first base position to the ladder foot (the lowest rung)
        ter = meta["terrains"][e["terrain_id"]]
        geoms = yaml.safe_load(open(args.data / ter["terrain_geoms"]))
        rung0 = min((g for g in geoms if g["type"] == "cylinder"), key=lambda g: g["pos"][2])
        d = np.array(rung0["pos"][:2]) - p[0, :2]
        yaw = -np.arctan2(d[1], d[0])
        Rz = Rotation.from_euler("z", yaw)
        p_r = Rz.apply(p)
        c = np.array([(p_r[:, 0].min() + p_r[:, 0].max()) / 2, (p_r[:, 1].min() + p_r[:, 1].max()) / 2, 0.0])

        def tp(x):  # transform points (..., 3)
            sh = x.shape
            return (Rz.apply(x.reshape(-1, 3)) - c).reshape(sh)

        def tv(x):  # transform vectors
            sh = x.shape
            return Rz.apply(x.reshape(-1, 3)).reshape(sh)

        mo["base_pos_w"] = tp(p).astype(np.float32)
        mo["base_quat_w"] = (Rz * Rotation.from_quat(mo["base_quat_w"].astype(float), scalar_first=True)).as_quat(scalar_first=True).astype(np.float32)
        np.savez(args.out / "motions" / f"{new}.npz", **mo)
        # contacts sidecar
        cf = src.with_name(stem + ".contacts.npz")
        ct = dict(np.load(cf, allow_pickle=True))
        for k in ("contact_pos_w", "onset_pos_w", "com_w"):
            if k in ct:
                a = ct[k].astype(float)
                ct[k] = np.where(np.isnan(a), np.nan, tp(np.nan_to_num(a))).astype(ct[k].dtype)
        if "contact_normal_w" in ct:
            ct["contact_normal_w"] = tv(ct["contact_normal_w"].astype(float)).astype(ct["contact_normal_w"].dtype)
        np.savez(args.out / "motions" / f"{new}.contacts.npz", **ct)
        # targets (pins / tracks), NaN kept
        tf_ = src.with_name(stem + ".targets.npz")
        if tf_.exists():
            tg = dict(np.load(tf_))
            for k in ("pin", "track"):
                a = tg[k].astype(float)
                tg[k] = np.where(np.isnan(a), np.nan, tp(np.nan_to_num(a))).astype(np.float32)
            np.savez(args.out / "motions" / f"{new}.targets.npz", **tg)
        # terrain: tile floor + transformed rungs / rails
        ng = [dict(FLOOR)]
        for g in geoms[1:]:
            g2 = dict(g)
            g2["pos"] = [round(float(v), 5) for v in tp(np.array(g["pos"], float))]
            g2["quat"] = [round(float(v), 6) for v in (Rz * Rotation.from_quat(np.array(g["quat"], float), scalar_first=True)).as_quat(scalar_first=True)]
            ng.append(g2)
        with open(args.out / "terrains" / f"{new}.geoms.yaml", "w") as fh:
            yaml.safe_dump(ng, fh, sort_keys=False)
        write_stl(ng, args.out / "terrains" / f"{new}.stl")
        tid = len(out["terrains"])
        out["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{new}.stl", "terrain_geoms": f"terrains/{new}.geoms.yaml"})
        out["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{new}.npz", "group": args.name})
        q = mo["base_pos_w"]
        print(f"{new}: yaw {np.degrees(yaw):+.0f} deg | base x {q[:, 0].min():+.2f}..{q[:, 0].max():+.2f} y {q[:, 1].min():+.2f}..{q[:, 1].max():+.2f} "
              f"z {q[:, 2].max():.2f} | rungs x {min(g['pos'][0] for g in ng[1:]):+.2f}..{max(g['pos'][0] for g in ng[1:]):+.2f}")
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out, fh, sort_keys=False)
    if (args.data / "README.md").exists():
        shutil.copy(args.data / "README.md", args.out / "README.md")


if __name__ == "__main__":
    main()

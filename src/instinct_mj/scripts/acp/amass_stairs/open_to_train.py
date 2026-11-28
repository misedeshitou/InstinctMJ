"""rp1_open (AMASS KIT stairs, open treads) -> the ACP training layout of the other RP1 datasets (stairs_v1, box50_v1, ladder_v1):

    python open_to_train.py --data <work>/rp1_open --exclude <open_exclude_train.txt> --out <dataset dir>

Per kept clip (motion + terrain; the contact sidecars are NOT copied -- run ``label_contacts --robot rp1`` on the output):
* translate so the floor top is at z = 0 and the xy midpoint of the base path is at the origin (the tile centre = env origin);
* floor: the 28 x 18 m slab of r2r_to_acp is replaced by the tile floor of the other datasets (``terrain_layout.TILE_SIZE``, 0.5 m thick);
  the treads are translated with the motion;
* ``group`` = the clip type (name without ``stairs_kit<subject>_`` and the take number), as in acp_motions_rp1_amass_stairs_v1.
Clips listed in --exclude (first column) are left out.
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import trimesh
import yaml

TILE = (29.0, 18.0)
FLOOR = {"type": "box", "pos": [0.0, 0.0, -0.5], "quat": [1.0, 0.0, 0.0, 0.0], "size": [TILE[0] / 2, TILE[1] / 2, 0.5]}


def group_of(name):
    return re.sub(r"_?\d+$", "", re.sub(r"^stairs_kit\d+_", "", name))


ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--exclude", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
excl = {l.split()[0] for l in open(args.exclude) if l.strip() and not l.startswith("#")}
if args.out.exists():
    raise SystemExit(f"{args.out} exists")
(args.out / "motions").mkdir(parents=True)
(args.out / "terrains").mkdir()
meta = yaml.safe_load(open(args.data / "metadata.yaml"))
terr = {t["terrain_id"]: t for t in meta["terrains"]}
out = {"terrains": [], "motion_files": []}
for e in meta["motion_files"]:
    name = Path(e["motion_file"]).stem
    if name in excl:
        continue
    t = terr[e["terrain_id"]]
    geoms = yaml.safe_load(open(args.data / t["terrain_geoms"]))
    floor_top = geoms[0]["pos"][2] + geoms[0]["size"][2]
    mot = dict(np.load(args.data / e["motion_file"]))
    p = mot["base_pos_w"].astype(np.float64)
    shift = np.array([-(p[:, 0].min() + p[:, 0].max()) / 2, -(p[:, 1].min() + p[:, 1].max()) / 2, -floor_top])
    mot["base_pos_w"] = (p + shift).astype(np.float32)
    new = [dict(FLOOR)]
    for g in geoms[1:]:
        new.append({"type": "box", "pos": [round(float(v + s), 5) for v, s in zip(g["pos"], shift)], "quat": [1.0, 0.0, 0.0, 0.0],
                    "size": [round(float(v), 5) for v in g["size"]]})
    tid = len(out["terrains"])
    with open(args.out / "terrains" / f"{name}.geoms.yaml", "w") as f:
        yaml.safe_dump(new, f, sort_keys=False)
    boxes = [trimesh.creation.box(extents=2 * np.array(g["size"]), transform=trimesh.transformations.translation_matrix(g["pos"])) for g in new]
    trimesh.util.concatenate(boxes).export(args.out / "terrains" / f"{name}.stl")
    np.savez(args.out / "motions" / f"{name}.npz", **mot)
    out["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{name}.stl", "terrain_geoms": f"terrains/{name}.geoms.yaml"})
    out["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{name}.npz", "group": group_of(name)})
with open(args.out / "metadata.yaml", "w") as f:
    yaml.safe_dump(out, f, sort_keys=False)
groups = {}
for e in out["motion_files"]:
    groups[e["group"]] = groups.get(e["group"], 0) + 1
print(len(out["motion_files"]), "clips ->", args.out, groups)

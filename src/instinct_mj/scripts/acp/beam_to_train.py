"""Convert the RP1 balance-beam batch (``acp_beam_rp1_batch_v1``) to the training layout of the other RP1 ACP datasets:

    python -m instinct_mj.scripts.acp.beam_to_train --data ~/Datasets/acp/acp_beam_rp1_batch_v1 --out ~/Datasets/acp/acp_motions_rp1_beam_v1

The beam batch has only the beam box (4 m x 0.10 m, top at z = 0, ~0.15 m tall) and no floor, so off the beam is void, while every other
dataset of the RP1 motion folder has a floor slab over the whole tile (top at z = 0). Per terrain the beam is kept and a floor slab of the tile
size (``terrain_layout.TILE_SIZE``, 0.5 m thick) is added with its top at the bottom of the beam: a ~15 cm beam standing on the floor. The STL is
rebuilt from the boxes. The motions are unchanged (they already walk along +x on the beam around the tile centre); the clips are renamed
``beam_<subject>_<take>`` (with their ``.contacts.npz``) and get ``group: beam``. The pre-narrowing backup (``_backup_raw_rp1_v1``) is not copied.
Relabel the contacts afterwards (``label_contacts --robot rp1 --overwrite``) so they are measured on the terrain with the floor.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import trimesh
import yaml

from instinct_mj.tasks.acp.terrain_layout import TILE_SIZE


def clip_name(motion_file: str) -> str:
    stem = Path(motion_file).stem  # motions__<subject>_<take>.retargetted
    return "beam_" + stem.removeprefix("motions__").removesuffix(".retargetted")


def write_stl(geoms: list[dict], path: Path) -> None:
    boxes = []
    for g in geoms:
        if g["type"] != "box" or not np.allclose(g.get("quat", [1, 0, 0, 0]), [1, 0, 0, 0]):
            raise SystemExit(f"{path}: only axis-aligned boxes are expected, got {g}")
        boxes.append(trimesh.creation.box(extents=2 * np.asarray(g["size"], float), transform=trimesh.transformations.translation_matrix(g["pos"])))
    trimesh.util.concatenate(boxes).export(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", default="beam")
    args = ap.parse_args()
    data, out = args.data.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    (out / "motions").mkdir(parents=True)
    (out / "terrains").mkdir()
    meta = yaml.safe_load(open(data / "metadata.yaml"))
    new = {"terrains": [], "motion_files": []}
    for t in meta["terrains"]:
        beam = yaml.safe_load(open(data / t["terrain_geoms"]))
        bottom = min(float(g["pos"][2]) - float(g["size"][2]) for g in beam)
        floor = {"type": "box", "pos": [0.0, 0.0, round(bottom - 0.5, 5)], "quat": [1.0, 0.0, 0.0, 0.0], "size": [TILE_SIZE[0] / 2, TILE_SIZE[1] / 2, 0.5]}
        geoms = [floor] + [{"type": g["type"], "pos": [float(v) for v in g["pos"]], "quat": [float(v) for v in g.get("quat", [1, 0, 0, 0])],
                            "size": [float(v) for v in g["size"]]} for g in beam]  # fmt: skip
        name = "beam_rp1_" + Path(t["terrain_geoms"]).name.removesuffix(".geoms.yaml").removeprefix("beam_")
        with open(out / "terrains" / f"{name}.geoms.yaml", "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        write_stl(geoms, out / "terrains" / f"{name}.stl")
        new["terrains"].append({"terrain_id": t["terrain_id"], "terrain_file": f"terrains/{name}.stl", "terrain_geoms": f"terrains/{name}.geoms.yaml"})
        print(f"terrain {t['terrain_id']}: {name}, floor top at z = {bottom:.4f} m (beam height {-bottom:.4f} m)")
    for e in meta["motion_files"]:
        src = data / e["motion_file"]
        name = clip_name(e["motion_file"])
        shutil.copy2(src, out / "motions" / f"{name}.npz")
        side = src.with_name(src.stem + ".contacts.npz")
        if side.exists():
            shutil.copy2(side, out / "motions" / f"{name}.contacts.npz")
        new["motion_files"].append({**e, "motion_file": f"motions/{name}.npz", "group": args.group})
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump(new, f, sort_keys=False)
    print(f"{len(new['motion_files'])} clips, {len(new['terrains'])} terrains -> {out}")


if __name__ == "__main__":
    main()

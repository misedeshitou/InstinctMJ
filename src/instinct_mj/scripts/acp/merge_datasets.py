"""Merge ACP TerrainMotion datasets into one dataset folder (the task reads one ``MOTION_FOLDER``).

    python -m instinct_mj.scripts.acp.merge_datasets --out <dataset dir> <dataset dir> [<dataset dir> ...] [--weights w1 w2 ...] [--link]

The motions (with their ``.contacts.npz`` sidecars) and the terrains (STL, ``geoms.yaml``) of every source are copied into ``motions/`` /
``terrains/``; file names must not collide across the sources. ``metadata.yaml`` lists the terrains of all sources with new consecutive
``terrain_id``s, and every motion entry keeps its own fields (``group``, ``weight``) plus ``dataset`` = the name of its source folder.
``--weights``: a sampling weight per source, multiplied into the ``weight`` of each of its motions (default 1, i.e. every clip equally likely).
``SOURCES.txt`` records the source folders and their ``metadata.yaml`` sha256.
``--link``: symlink the motion / terrain files (to their resolved paths) instead of copying them; the sources must then stay in place (pack the
result with ``tar -h``).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=float, nargs="*", default=None)
    parser.add_argument("--link", action="store_true", help="symlink the motion / terrain files instead of copying them")
    args = parser.parse_args()
    weights = args.weights or [1.0] * len(args.sources)
    if len(weights) != len(args.sources):
        raise SystemExit("--weights needs one value per source")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    (args.out / "motions").mkdir(parents=True)
    (args.out / "terrains").mkdir()
    meta = {"terrains": [], "motion_files": []}
    put = (lambda p, dst: dst.symlink_to(p.resolve())) if args.link else shutil.copy2
    sources = []
    for src, w in zip(args.sources, weights):
        src = src.expanduser().resolve()
        m = yaml.safe_load(open(src / "metadata.yaml"))
        new_id = {}
        for t in m["terrains"]:
            new_id[int(t["terrain_id"])] = len(meta["terrains"])
            entry = {"terrain_id": new_id[int(t["terrain_id"])]}
            for key in ("terrain_file", "terrain_geoms"):
                if key in t:
                    dst = args.out / "terrains" / Path(t[key]).name
                    if dst.exists():
                        raise SystemExit(f"{dst.name} of {src} collides with another source")
                    put(src / t[key], dst)
                    entry[key] = f"terrains/{dst.name}"
            meta["terrains"].append(entry)
        for f in m["motion_files"]:
            path = Path(f["motion_file"])
            for p in (src / path, (src / path).with_name(path.stem + ".contacts.npz")):
                dst = args.out / "motions" / p.name
                if dst.exists():
                    raise SystemExit(f"{dst.name} of {src} collides with another source")
                if p.exists():
                    put(p, dst)
            entry = {**f, "terrain_id": new_id[int(f["terrain_id"])], "motion_file": f"motions/{path.name}", "dataset": src.name}
            if w != 1.0 or "weight" in f:
                entry["weight"] = float(f.get("weight", 1.0)) * w
            meta["motion_files"].append(entry)
        sha = hashlib.sha256((src / "metadata.yaml").read_bytes()).hexdigest()
        sources.append(f"{src}  clips={len(m['motion_files'])}  terrains={len(m['terrains'])}  weight={w}  metadata.yaml sha256={sha}" + ("  (linked)" if args.link else ""))
        print(sources[-1])
    with open(args.out / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    (args.out / "SOURCES.txt").write_text("\n".join(sources) + "\n")
    print(f"{len(meta['motion_files'])} clips, {len(meta['terrains'])} terrains -> {args.out}")


if __name__ == "__main__":
    main()

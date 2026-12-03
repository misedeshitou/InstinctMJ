"""A subset of an ACP TerrainMotion dataset: the motion entries whose clip name matches ``--regex`` and only the terrains they use.

    python -m instinct_mj.scripts.acp.subset_dataset <dataset dir> <out dir> --regex ladder

As ``split_holdout``: ``metadata.yaml`` keeps every field of the selected entries (weights unchanged), the terrains get new consecutive
``terrain_id``s in their source order (the terrain generator places one tile per terrain entry, the order matters), ``motions`` / ``terrains``
are symlinks to the source folders (nothing is copied), ``SUBSET.txt`` records the source, its ``metadata.yaml`` sha256 and the regex.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--regex", required=True, help="clip names (motion file stems) to keep")
    args = ap.parse_args()
    src = args.src.resolve()
    meta = yaml.safe_load(open(src / "metadata.yaml"))
    keep = [e for e in meta["motion_files"] if re.search(args.regex, Path(e["motion_file"]).stem)]
    if not keep:
        raise SystemExit(f"no clip of {src} matches {args.regex!r}")
    used = {e["terrain_id"] for e in keep}
    terrains = [t for t in meta["terrains"] if t["terrain_id"] in used]
    new_id = {t["terrain_id"]: i for i, t in enumerate(terrains)}
    out_meta = {k: v for k, v in meta.items() if k not in ("terrains", "motion_files")}
    out_meta["terrains"] = [{**t, "terrain_id": new_id[t["terrain_id"]]} for t in terrains]
    out_meta["motion_files"] = [{**e, "terrain_id": new_id[e["terrain_id"]]} for e in keep]
    args.out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(out_meta, open(args.out / "metadata.yaml", "w"), sort_keys=False)
    for name in ("motions", "terrains"):
        link = args.out / name
        if not link.exists():
            link.symlink_to(src / name)
    sha = hashlib.sha256((src / "metadata.yaml").read_bytes()).hexdigest()
    (args.out / "SUBSET.txt").write_text(f"source {src}\nsource metadata.yaml sha256 {sha}\nregex {args.regex}\nclips {len(keep)} terrains {len(terrains)}\n")
    print(f"{args.out}: {len(keep)} clips, {len(terrains)} terrains")


if __name__ == "__main__":
    main()

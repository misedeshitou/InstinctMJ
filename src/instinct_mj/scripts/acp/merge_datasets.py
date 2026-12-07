"""Merge ACP TerrainMotion datasets into one dataset folder (the task reads one ``MOTION_FOLDER``).

    python -m instinct_mj.scripts.acp.merge_datasets --out <dataset dir> <dataset dir> [<dataset dir> ...] [--weights w1 w2 ...] [--link]

The motions (with their ``.contacts.npz`` sidecars) and the terrains (STL, ``geoms.yaml``) of every source are copied into ``motions/`` /
``terrains/``; file names must not collide across the sources. ``metadata.yaml`` lists the terrains of all sources with new consecutive
``terrain_id``s, and every motion entry keeps its own fields (``group``, ``weight``) plus ``dataset`` = the name of its source folder.
``--weights``: a sampling weight per source, multiplied into the ``weight`` of each of its motions (default 1, i.e. every clip equally likely).
``SOURCES.txt`` records the source folders and their ``metadata.yaml`` sha256.
``--exclude a,b,...``: clips (names without .npz) left out; the remaining clips of their source get their weights scaled so the source keeps its
total weight (with the time prior of ``return_clip_weights_by_time`` its sampling share is total weight x mean duration of the kept clips).
``--link``: symlink the motion / terrain files (to their resolved paths) instead of copying them; the sources must then stay in place (pack the
result with ``tar -h``).
``--categories dir=share,...``: for sources with category sub-folders (the ACP G1 pack: ``motions/<category>/...``): keep only the clips under
``motions/<dir>/`` and give the clips of each category one weight so that its time share (sum of weight x duration over its clips) is
share / sum of shares; the weights are scaled to a mean of 1 per second of motion (with uniform shares every clip gets weight 1). The motion
entries get ``dataset`` = the last component of ``dir`` (the per-source monitor family of the runner) and ``category`` = ``dir``. Replaces
``--weights`` / ``--exclude`` weighting (they cannot be combined).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import yaml


def parse_categories(spec: str) -> dict[str, float]:
    """``"stairs=1,precision_stepping/gaps=1.2"`` -> {dir: share}."""
    out = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        d, _, share = item.partition("=")
        out[d.strip().strip("/")] = float(share) if share else 1.0
    if any(s <= 0 for s in out.values()):
        raise SystemExit("--categories: every share must be > 0")
    return out


def category_of(motion_file: str, cats: dict[str, float]) -> str | None:
    """The (longest) category dir of ``cats`` that holds ``motion_file`` (``motions/<dir>/...``), None if none."""
    hits = [d for d in cats if motion_file.startswith(f"motions/{d}/")]
    return max(hits, key=len) if hits else None


def clip_seconds(path: Path) -> float:
    with np.load(path) as m:
        fps = float(m["framerate"]) if "framerate" in m.files else 50.0
        return len(m["base_pos_w"]) / fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=float, nargs="*", default=None)
    parser.add_argument("--exclude", default="", help="comma-separated clip names to leave out (their source keeps its total weight)")
    parser.add_argument("--link", action="store_true", help="symlink the motion / terrain files instead of copying them")
    parser.add_argument("--categories", default="", help="dir=share,...: keep these category sub-folders, weights by time share (see above)")
    args = parser.parse_args()
    cats = parse_categories(args.categories) if args.categories else {}
    if cats and (args.weights or args.exclude):
        raise SystemExit("--categories cannot be combined with --weights / --exclude")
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
    cat_w = {}
    if cats:  # pre-pass: duration of every category over all sources -> one clip weight per category
        cat_t = dict.fromkeys(cats, 0.0)
        for src in args.sources:
            src = src.expanduser().resolve()
            for f in yaml.safe_load(open(src / "metadata.yaml"))["motion_files"]:
                c = category_of(f["motion_file"], cats)
                if c is not None:
                    cat_t[c] += clip_seconds(src / f["motion_file"])
        if empty := [c for c, t in cat_t.items() if t == 0.0]:
            raise SystemExit(f"--categories: no clips under {empty}")
        total_t, total_s = sum(cat_t.values()), sum(cats.values())
        cat_w = {c: cats[c] / total_s * total_t / cat_t[c] for c in cats}
        for c in cats:
            sources.append(f"category {c}: {cat_t[c]:.1f} s, time share {cats[c] / total_s:.4f} (share {cats[c]:g}), clip weight {cat_w[c]:.6f}")
            print(sources[-1])
    for src, w in zip(args.sources, weights):
        src = src.expanduser().resolve()
        m = yaml.safe_load(open(src / "metadata.yaml"))
        new_id = {}
        excl = {x for x in args.exclude.split(",") if x}
        files = [f for f in m["motion_files"] if Path(f["motion_file"]).stem not in excl]
        if cats:
            files = [f for f in files if category_of(f["motion_file"], cats) is not None]
        w_all = sum(float(f.get("weight", 1.0)) for f in m["motion_files"])
        w_kept = sum(float(f.get("weight", 1.0)) for f in files)
        rescale = w_all / w_kept if w_kept and not cats else 1.0  # --categories sets the weights itself
        dropped = [Path(f["motion_file"]).stem for f in m["motion_files"] if Path(f["motion_file"]).stem in excl]
        used_terrains = {int(f["terrain_id"]) for f in files}
        for t in m["terrains"]:
            if int(t["terrain_id"]) not in used_terrains:  # the terrain of an excluded clip only
                continue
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
        for f in files:
            path = Path(f["motion_file"])
            for p in (src / path, (src / path).with_name(path.stem + ".contacts.npz")):
                dst = args.out / "motions" / p.name
                if dst.exists():
                    raise SystemExit(f"{dst.name} of {src} collides with another source")
                if p.exists():
                    put(p, dst)
            entry = {**f, "terrain_id": new_id[int(f["terrain_id"])], "motion_file": f"motions/{path.name}", "dataset": src.name}
            if cats:
                c = category_of(f["motion_file"], cats)
                entry.update(dataset=c.split("/")[-1], category=c, weight=float(f.get("weight", 1.0)) * cat_w[c])
            elif w != 1.0 or "weight" in f or rescale != 1.0:
                entry["weight"] = float(f.get("weight", 1.0)) * w * rescale
            meta["motion_files"].append(entry)
        sha = hashlib.sha256((src / "metadata.yaml").read_bytes()).hexdigest()
        sources.append(f"{src}  clips={len(files)}  terrains={len(used_terrains)}  weight={w}  metadata.yaml sha256={sha}" + ("  (linked)" if args.link else "")
                       + (f"  excluded {len(dropped)}: {','.join(dropped)} (weights x{rescale:.6f})" if dropped else ""))
        print(sources[-1])
    with open(args.out / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    (args.out / "SOURCES.txt").write_text("\n".join(sources) + "\n")
    print(f"{len(meta['motion_files'])} clips, {len(meta['terrains'])} terrains -> {args.out}")


if __name__ == "__main__":
    main()

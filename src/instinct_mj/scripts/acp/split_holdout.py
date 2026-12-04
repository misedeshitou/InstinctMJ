"""Split an ACP TerrainMotion dataset into a training part and a held-out part (generalization test: train on ``<name>_train``, evaluate on
``<name>_holdout`` with ``eval_tracker`` and compare with the training clips).

    python -m instinct_mj.scripts.acp.split_holdout <dataset dir> [--out-root <dir>] [--frac 0.15] [--seed 0]
    python -m instinct_mj.scripts.acp.split_holdout <dataset dir> --takes-from <split folder or its SPLIT.txt> [--take-rename OLD=NEW ...]

Stratified per source (the ``dataset`` field of ``merge_datasets``, else the ``group`` field): in every source a fraction ``--frac`` of the
*takes* is held out (at least ``--min-takes``, and none of a source with a single take). A take groups the clips that are cut from or augmented
from the same recording, so that no near-copy of a held-out clip stays in training: the clip name without the ``_seg<k>`` suffix (the LAFAN
segments of ``split_lafan``) and without the ``__A<k>`` suffix (the augmented copies of one PartyMimic recording); ``--take-regex`` replaces
the suffix pattern.

``--takes-from``: hold out the takes listed in the ``SPLIT.txt`` of an earlier split instead of drawing them (the same held-out takes in a new
version of the dataset, so that the results compare directly); ``--take-rename OLD=NEW`` (regex, repeatable) maps the listed take names to the
new ones (a source whose clips were renamed). Every listed take must exist in the dataset; takes the list does not know (new clips) stay in
training.

Both outputs are folders like the source: ``metadata.yaml`` with the selected motion entries (all fields kept) and only the terrains they use
(new consecutive ``terrain_id``s), ``motions`` / ``terrains`` are symlinks to the source folders (nothing is copied), and ``SPLIT.txt``
records the source, its ``metadata.yaml`` sha256, the options and the held-out takes. The clip weights of the training part are rescaled
per source so that every source keeps its total weight (``--no-rescale`` keeps them); with the time prior of ``return_clip_weights_by_time`` a source's
sampling share is its total weight x the mean duration of its training clips. Train on the split with ``ACP_DATASET=<out>/<name>_train``
(read by the G1 / RP1 task configs, see ``acp_tracking_cfg.motion_folder``).
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

TAKE_SUFFIX = r"(_seg\d+|__A\d+)$"


def take_of(motion_file: str, pattern: str) -> str:
    return re.sub(pattern, "", Path(motion_file).stem)


def listed_takes(path: Path, renames: list[str]) -> set[str]:
    """the held-out takes of the ``SPLIT.txt`` of an earlier split (lines ``<source>: ... held out <n> takes / <m> clips: a, b, c``), renamed"""
    path = path.expanduser()
    text = (path / "SPLIT.txt" if path.is_dir() else path).read_text()
    out = set()
    for line in text.splitlines():
        m = re.match(r"^\S+: \d+ takes / \d+ clips, held out \d+ takes / \d+ clips: (.*)$", line)
        if m and m.group(1).strip():
            out.update(x.strip() for x in m.group(1).split(","))
    for rule in renames:
        old, new = rule.split("=", 1)
        out = {re.sub(old, new, x) for x in out}
    return out


def write_split(src: Path, out: Path, meta: dict, entries: list[dict], note: str) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    terrains = {int(t["terrain_id"]): t for t in meta["terrains"]}
    used = sorted({int(e["terrain_id"]) for e in entries})
    new_id = {old: k for k, old in enumerate(used)}
    new_meta = {key: value for key, value in meta.items() if key not in ("terrains", "motion_files")}
    new_meta["terrains"] = [{**terrains[old], "terrain_id": new_id[old]} for old in used]
    new_meta["motion_files"] = [{**e, "terrain_id": new_id[int(e["terrain_id"])]} for e in entries]
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump(new_meta, f, sort_keys=False)
    for sub in ("motions", "terrains"):
        (out / sub).symlink_to(src / sub, target_is_directory=True)
    (out / "SPLIT.txt").write_text(note)
    print(f"{out}: {len(entries)} clips, {len(used)} terrains")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out-root", type=Path, default=None, help="folder of the two outputs (default: next to the dataset)")
    parser.add_argument("--frac", type=float, default=0.15, help="fraction of the takes of every source that is held out")
    parser.add_argument("--min-takes", type=int, default=1, help="held-out takes per source at least (sources with >= 2 takes)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--take-regex", default=TAKE_SUFFIX, help="suffix removed from the clip name to get its take")
    parser.add_argument("--takes-from", type=Path, default=None, help="hold out the takes of this earlier split (folder or its SPLIT.txt)")
    parser.add_argument("--take-rename", action="append", default=[], metavar="OLD=NEW", help="regex substitution of the --takes-from take names")
    parser.add_argument("--no-rescale", action="store_true",
                        help="keep the clip weights of the training part (default: rescaled per source so every source keeps its share of the total weight)")
    args = parser.parse_args()
    src = args.dataset.expanduser().resolve()
    out_root = (args.out_root or src.parent).expanduser().resolve()
    meta = yaml.safe_load(open(src / "metadata.yaml"))
    entries = meta["motion_files"]

    takes: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))  # source -> take -> entry indices
    for i, e in enumerate(entries):
        source = e.get("dataset") or e.get("group") or "all"
        takes[source][take_of(e["motion_file"], args.take_regex)].append(i)
    rng = np.random.default_rng(args.seed)
    held: set[int] = set()
    lines = []
    listed = listed_takes(args.takes_from, args.take_rename) if args.takes_from else None
    if listed is not None:
        missing = sorted(listed - {name for source in takes for name in takes[source]})
        if missing:
            raise SystemExit(f"takes of {args.takes_from} not in {src}: {', '.join(missing)}")
    for source in sorted(takes):
        names = sorted(takes[source])
        if listed is not None:
            chosen = sorted(set(names) & listed)
            n_hold = len(chosen)
        else:
            n_hold = 0 if len(names) < 2 else min(len(names) - 1, max(args.min_takes, round(args.frac * len(names))))
            chosen = sorted(rng.choice(names, size=n_hold, replace=False).tolist()) if n_hold else []
        for name in chosen:
            held.update(takes[source][name])
        n_clips = sum(len(v) for v in takes[source].values())
        n_held = sum(len(takes[source][name]) for name in chosen)
        lines.append(f"{source}: {len(names)} takes / {n_clips} clips, held out {n_hold} takes / {n_held} clips: {', '.join(chosen)}")
        print(lines[-1])

    sha = hashlib.sha256((src / "metadata.yaml").read_bytes()).hexdigest()
    how = (f"frac {args.frac} min_takes {args.min_takes} seed {args.seed} take_regex {args.take_regex}\n" if listed is None else
           f"takes from {args.takes_from.expanduser().resolve()} (rename: {' '.join(args.take_rename) or 'none'}) take_regex {args.take_regex}\n")
    note = f"source {src}\nsource metadata.yaml sha256 {sha}\n{how}held out {len(held)} of {len(entries)} clips\n" + "\n".join(lines) + "\n"
    train = [e for i, e in enumerate(entries) if i not in held]
    if not args.no_rescale:  # every source keeps its total sampling weight (its share, ``return_clip_weights``) in the training part
        total: dict[str, float] = defaultdict(float)
        kept: dict[str, float] = defaultdict(float)
        for i, e in enumerate(entries):
            source = e.get("dataset") or e.get("group") or "all"
            total[source] += float(e.get("weight", 1.0))
            if i not in held:
                kept[source] += float(e.get("weight", 1.0))
        scale = {s: total[s] / kept[s] for s in kept}
        train = [{**e, "weight": float(e.get("weight", 1.0)) * scale[e.get("dataset") or e.get("group") or "all"]} for e in train]
        note += "train weights rescaled per source: " + ", ".join(f"{s} x{scale[s]:.4f}" for s in sorted(scale)) + "\n"
    write_split(src, out_root / f"{src.name}_train", meta, train, "part: train\n" + note)
    write_split(src, out_root / f"{src.name}_holdout", meta, [e for i, e in enumerate(entries) if i in held], "part: holdout\n" + note)


if __name__ == "__main__":
    main()

"""sets/g1_main/v6 = v5 with only the ladder clips that Stage 1 climbs (user, 2026-12-08).

Why: g1_acp_v2_s1 Stage 1 model_30000, robust mode, 8 episodes per clip (eval/g1v2_s1_m30000_ladder_strict): these 7 ladder
clips have strict successes (reached the clip end, end error xy < 0.5 m, z < 0.25 m); the other ladder clips have none.

What: ``ladder_climbing`` keeps LADDER_KEEP only; the removed motions lose ``<stem>.npz`` / ``<stem>.contacts.npz``; terrains
no motion uses any more are removed (files deleted unless a kept terrain entry uses them); terrain_id values are unchanged.
The kept ladder clip weights are scaled by (seconds before) / (seconds after) so the category keeps its time share.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v6.ladder_strict_only
"""

import os
import sys

import numpy as np
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v5", "sets/g1_main/v6"
DATASET = "ladder_climbing"
LADDER_KEEP = (
    "ladder_46__expansion_level_116001", "ladder_48__variety_level_115000", "ladder_52__variety_level_115006",
    "ladder_55__handkeyed_cycle_c7", "ladder_58__handkeyed_cycle_c7", "ladder_900145__topout", "ladder_900217__topout",
)


def _stem(e) -> str:
    return os.path.basename(e["motion_file"])[:-4]


def _seconds(root: str, motion_file: str) -> float:
    with np.load(os.path.join(root, motion_file), allow_pickle=False) as z:
        return len(z["joint_pos"]) / float(z["framerate"])


def main() -> None:
    root = ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    mpath = os.path.join(root, "metadata.yaml")
    meta = yaml.safe_load(open(mpath, encoding="utf-8"))
    motions = meta["motion_files"]
    found = {_stem(e) for e in motions if e["dataset"] == DATASET}
    missing = [n for n in LADDER_KEEP if n not in found]
    if missing:
        raise SystemExit(f"names not in {PARENT}: {missing}")
    before = [e for e in motions if e["dataset"] == DATASET]
    drop = [e for e in before if _stem(e) not in LADDER_KEEP]
    after = [e for e in before if _stem(e) in LADDER_KEEP]
    sb = sum(_seconds(root, e["motion_file"]) for e in before)
    sa = sum(_seconds(root, e["motion_file"]) for e in after)
    scale = sb / sa
    for e in after:
        e["weight"] = float(e["weight"]) * scale
    removed = []
    for e in drop:
        for suf in (".npz", ".contacts.npz"):
            p = os.path.join(root, e["motion_file"][:-4] + suf)
            if os.path.exists(p):
                os.unlink(p)
                removed.append(p)
    meta["motion_files"] = [e for e in motions if e not in drop]
    used = {int(e["terrain_id"]) for e in meta["motion_files"]}
    old_t = meta["terrains"]
    meta["terrains"] = [t for t in old_t if int(t["terrain_id"]) in used]
    still = {t[k] for t in meta["terrains"] for k in ("terrain_file", "terrain_geoms") if k in t}
    for t in old_t:
        if int(t["terrain_id"]) in used:
            continue
        for k in ("terrain_file", "terrain_geoms"):
            f = t.get(k)
            if f and f not in still and os.path.exists(os.path.join(root, f)):
                os.unlink(os.path.join(root, f))
                removed.append(f)
    os.unlink(mpath)  # never write through a possible hard link
    with open(mpath, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
    line = f"- {DATASET}: {len(before)} -> {len(after)} clips ({sb:.1f} s -> {sa:.1f} s), kept weight x{scale:.4f}"
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"# {TARGET}: ladder_climbing = the clips with Stage 1 strict successes\n\n{line}\n")
        f.write(f"- motions {len(motions)} -> {len(meta['motion_files'])}, terrains {len(old_t)} -> {len(meta['terrains'])}, files removed {len(removed)}\n\n")
        f.write("## removed motions\n\n" + "\n".join(f"- `{_stem(e)}`" for e in drop) + "\n")
    print(line)
    print(f"motions {len(motions)} -> {len(meta['motion_files'])}, terrains {len(old_t)} -> {len(meta['terrains'])}, {len(removed)} files removed")
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

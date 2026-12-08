"""sets/g1_main/v4 = v3 with only the BONES-SEED clips kept in the ``stairs`` category (user, 2026-12-08).

Why: Stage 1 of g1_acp_v2_s1 tracks the BEI_Going_Up/Down_Stairs, BEI_Stair_Step, DB_Stair_Climbing and stairs__stairs_up clips
badly (strict success 0-12 %), while the BONES-SEED stairs clips (``group`` starts with "BONES-SEED") track best.

What:
- ``stairs`` motions whose ``group`` does not start with "BONES-SEED" are removed from metadata.yaml together with their
  ``<stem>.npz`` / ``<stem>.contacts.npz``. 12 stairs clips remain (7 down, 5 up).
- Terrains that no motion references any more are removed from metadata.yaml; their files are deleted unless another kept
  terrain entry uses them. The remaining terrain_id values are unchanged (motions match terrains by the terrain_id field).
- The weight of each remaining stairs clip is rescaled by (stairs seconds before) / (stairs seconds after), so the category
  keeps the time share it had (weights are share / category seconds, SOURCES.txt). Every other clip and file is unchanged.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v4.stairs_bones_only
"""

import os
import sys

import numpy as np
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v3", "sets/g1_main/v4"
CATEGORY = "stairs"
KEEP_GROUP_PREFIX = "BONES-SEED"


def _seconds(root: str, motion_file: str) -> float:
    with np.load(os.path.join(root, motion_file), allow_pickle=False) as z:
        return len(z["joint_pos"]) / float(z["framerate"])


def main() -> None:
    root = ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    mpath = os.path.join(root, "metadata.yaml")
    meta = yaml.safe_load(open(mpath, encoding="utf-8"))
    stairs = [e for e in meta["motion_files"] if e.get("category") == CATEGORY]
    drop = [e for e in stairs if not str(e.get("group", "")).startswith(KEEP_GROUP_PREFIX)]
    keep = [e for e in stairs if e not in drop]
    sec_before = sum(_seconds(root, e["motion_file"]) for e in stairs)
    sec_after = sum(_seconds(root, e["motion_file"]) for e in keep)
    scale = sec_before / sec_after
    for e in keep:
        e["weight"] = float(e["weight"]) * scale
    meta["motion_files"] = [e for e in meta["motion_files"] if e not in drop]
    removed_files = []
    for e in drop:
        stem = e["motion_file"][:-4]
        for suf in (".npz", ".contacts.npz"):
            p = os.path.join(root, stem + suf)
            if os.path.exists(p):
                os.unlink(p)
                removed_files.append(stem + suf)
    used = {int(e["terrain_id"]) for e in meta["motion_files"]}
    old_terrains = meta["terrains"]
    meta["terrains"] = [t for t in old_terrains if int(t["terrain_id"]) in used]
    dropped_t = [t for t in old_terrains if int(t["terrain_id"]) not in used]
    still = {t[k] for t in meta["terrains"] for k in ("terrain_file", "terrain_geoms") if k in t}
    for t in dropped_t:
        for k in ("terrain_file", "terrain_geoms"):
            f = t.get(k)
            if f and f not in still and os.path.exists(os.path.join(root, f)):
                os.unlink(os.path.join(root, f))
                removed_files.append(f)
    os.unlink(mpath)  # never write through a possible hard link
    with open(mpath, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"# {TARGET}: `{CATEGORY}` = BONES-SEED clips only\n\n")
        f.write(f"- stairs clips {len(stairs)} -> {len(keep)} ({sec_before:.1f} s -> {sec_after:.1f} s); kept clip weight x{scale:.4f}\n")
        f.write(f"- motions {len(meta['motion_files']) + len(drop)} -> {len(meta['motion_files'])}, terrains {len(old_terrains)} -> {len(meta['terrains'])}, files removed {len(removed_files)}\n\n")
        f.write("## kept\n\n" + "\n".join(f"- `{e['motion_file']}` ({e['group']}) weight {e['weight']:.6f}" for e in keep) + "\n\n")
        f.write("## removed\n\n" + "\n".join(f"- `{e['motion_file']}` ({e.get('group')})" for e in drop) + "\n")
    print(f"stairs {len(stairs)} -> {len(keep)}, weight x{scale:.4f}, terrains {len(old_terrains)} -> {len(meta['terrains'])}, {len(removed_files)} files removed")
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

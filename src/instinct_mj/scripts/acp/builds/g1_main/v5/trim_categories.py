"""sets/g1_main/v5 = v4 trimmed to the clips Stage 1 can learn first (user, 2026-12-08).

Why: Stage 1 of g1_acp_v2_s1 (model_30000, eval_tracker_30000_robust.json) fails most clips of climbing, steps,
balance_beams and stepping_stones. The user keeps a smaller, easier set so Stage 1 learns the motions; Stage 3 generalises.

What (``dataset`` field of metadata.yaml):
- climbing: keep only the clips whose name starts with ``climb_`` or ``forward_walk`` (13 of 49).
- balance_beams: keep only D0429_PKO013_balance_beam_01/02/03 (3 of 12).
- steps, walking_running: removed.
- stepping_stones: remove the 31 clips with Stage 1 success 0 (STONES_DROP); 29 remain.
- Removed motions lose their ``<stem>.npz`` / ``<stem>.contacts.npz``; terrains no motion uses any more are removed
  (files deleted unless a kept terrain entry uses them); terrain_id values are unchanged.
- In each trimmed category that still has clips the kept clip weights are scaled by (seconds before) / (seconds after), so the
  category keeps its time share (weights are share / category seconds, SOURCES.txt). Other clips are unchanged.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v5.trim_categories
"""

import os
import sys

import numpy as np
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v4", "sets/g1_main/v5"
DROP_DATASETS = ("steps", "walking_running")
BEAMS_KEEP = ("D0429_PKO013_balance_beam_01_Sk00_112", "D0429_PKO013_balance_beam_02_Sk00_113", "D0429_PKO013_balance_beam_03_Sk00_114")
STONES_DROP = (
    "exact_acp__stakes_011000_001_upright", "posts_accent_20_20_20_48cm", "posts_accent_48_20_20_20cm",
    "posts_alternate_46_20_46_20cm", "posts_close_46_37_28_19_10cm", "posts_clusters_12_32_12_46_12cm", "posts_equal_12cm",
    "posts_equal_16cm", "posts_equal_24cm", "posts_equal_36cm", "posts_equal_40cm", "posts_equal_44cm", "posts_equal_48cm",
    "posts_fine_coarse", "posts_growing", "posts_narrow_gate", "posts_open_8_14_20_26cm", "posts_paired_necks",
    "posts_pinch_42_26_10_26_42cm", "posts_shrinking", "posts_steps_14_14_34_34cm", "posts_steps_42_42_18_18cm",
    "posts_switch_36_12_24_46_16cm", "posts_taper_return", "posts_wide_pairs", "stones__d62_g65_005_upright",
    "test_1__d90_g55_000_upright", "test_1__d90_g55_012_upright", "test_2__d00_g56_008_upright",
    "test_2__d00_g56_010_upright", "test_2__d00_g56_015_upright",
)


def _stem(e) -> str:
    return os.path.basename(e["motion_file"])[:-4]


def _keep(e) -> bool:
    ds, n = e["dataset"], _stem(e)
    if ds in DROP_DATASETS:
        return False
    if ds == "climbing":
        return n.startswith("climb_") or n.startswith("forward_walk")
    if ds == "balance_beams":
        return n in BEAMS_KEEP
    if ds == "stepping_stones":
        return n not in STONES_DROP
    return True


def _seconds(root: str, motion_file: str) -> float:
    with np.load(os.path.join(root, motion_file), allow_pickle=False) as z:
        return len(z["joint_pos"]) / float(z["framerate"])


def main() -> None:
    root = ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    mpath = os.path.join(root, "metadata.yaml")
    meta = yaml.safe_load(open(mpath, encoding="utf-8"))
    motions = meta["motion_files"]
    found = {_stem(e) for e in motions}
    missing = [n for n in BEAMS_KEEP + STONES_DROP if n not in found]
    if missing:
        raise SystemExit(f"names not in {PARENT}: {missing}")
    keep = [e for e in motions if _keep(e)]
    drop = [e for e in motions if not _keep(e)]
    lines = []
    for ds in sorted({e["dataset"] for e in drop}):
        before = [e for e in motions if e["dataset"] == ds]
        after = [e for e in keep if e["dataset"] == ds]
        sb = sum(_seconds(root, e["motion_file"]) for e in before)
        sa = sum(_seconds(root, e["motion_file"]) for e in after)
        scale = sb / sa if after else 0.0
        for e in after:
            e["weight"] = float(e["weight"]) * scale
        lines.append(f"- {ds}: {len(before)} -> {len(after)} clips ({sb:.1f} s -> {sa:.1f} s)" + (f", kept weight x{scale:.4f}" if after else ", removed"))
    removed = []
    for e in drop:
        for suf in (".npz", ".contacts.npz"):
            p = os.path.join(root, e["motion_file"][:-4] + suf)
            if os.path.exists(p):
                os.unlink(p)
                removed.append(p)
    meta["motion_files"] = keep
    used = {int(e["terrain_id"]) for e in keep}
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
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"# {TARGET}: trimmed climbing / balance_beams / stepping_stones, steps and walking_running removed\n\n")
        f.write("\n".join(lines) + "\n")
        f.write(f"- motions {len(motions)} -> {len(keep)}, terrains {len(old_t)} -> {len(meta['terrains'])}, files removed {len(removed)}\n\n")
        f.write("## removed motions\n\n" + "\n".join(f"- `{_stem(e)}` ({e['dataset']})" for e in drop) + "\n")
    print("\n".join(lines))
    print(f"motions {len(motions)} -> {len(keep)}, terrains {len(old_t)} -> {len(meta['terrains'])}, {len(removed)} files removed")
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

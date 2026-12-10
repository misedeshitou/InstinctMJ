"""sets/g1_main/v8 = v7 cut down to the clips the user picked from the v7 videos (user, 2026-12-10).

What (``dataset`` field of metadata.yaml; KEEP lists the clips kept, a dataset not in KEEP is unchanged):
- ladder_climbing, balance_beams, climbing, stairs, ground_recovery, stepping_stones: keep only the clips in KEEP; gaps unchanged.
- climb_76_00 and climb_94_00 keep only their first TRIM_SECONDS seconds (motion and contacts sliced along the frame axis).
- balance_beams: the clips stand still on the beam for 2.9 - 3.8 s before walking; the head is cut so that BEAM_LEAD_SECONDS remain before
  the pelvis starts to move (horizontal pelvis speed, 5-frame mean, above BEAM_MOVE_SPEED).
- Missing contact labels at the start: in a clip whose frame 0 has no contact at all, every body whose first contact starts within
  FILL_MAX_FRAMES frames gets the values of that first labelled frame (flag, position, normal, onset, segment id) copied back to frame 0
  (49 clips of v7 lose the first 1 - 3 frames this way although the feet are on the ground).
- Removed motions lose their ``<stem>.npz`` / ``<stem>.contacts.npz``; terrains no motion uses any more are removed (files deleted unless a
  kept terrain entry uses them); terrain_id values are unchanged.
- In each changed dataset the kept clip weights are scaled by (seconds before) / (seconds after, trims included), so the dataset keeps its
  time share, as in v5 / v7.
- Then SHARE_MOVE moves SHARE_MOVE[2] of the total time share (sum of weight x seconds) from dataset SHARE_MOVE[0] to SHARE_MOVE[1]
  (ladder_climbing -> stairs, 4 points; user, 2026-12-10); the total is unchanged.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v8.user_pick
"""

import os
import sys

import numpy as np
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v7", "sets/g1_main/v8"
KEEP = {
    "ladder_climbing": ("ladder_52__variety_level_115006", "ladder_55__handkeyed_cycle_c7", "ladder_58__handkeyed_cycle_c7", "ladder_900145__topout"),
    "balance_beams": ("D0429_PKO013_balance_beam_01_Sk00_112", "D0429_PKO013_balance_beam_02_Sk00_113", "D0429_PKO013_balance_beam_03_Sk00_114"),
    "climbing": ("climb_58_00", "climb_76_00", "climb_94_00", "forward_walk1.2s_step0.7s", "forward_walk1.2s_step1.2s"),
    "stairs": ("bones_terrain__2c5ec424d5__stairs_climbing_down_loop_R_104__A301", "bones_terrain__467d33b86b__stairs_climbing_down_stop_R_103__A301",
               "stairs_climbing_up_start_R_003__A300", "stairs_climbing_up_start_R_101__A301"),
    "ground_recovery": ("ground_recovery__DB_Fall_and_Fall_Recovery_00158", "ground_recovery__DB_Fall_and_Fall_Recovery_00226",
                        "ground_recovery__DB_Fall_and_Fall_Recovery_00382"),
    "stepping_stones": ("exact_acp__stakes_011000_000_upright", "expanded__posts_62cm_013_upright", "posts_alternate_12_36_12_36_12cm",
                        "posts_alternate_14_48_14_48cm", "posts_close_32_24_16_8cm", "posts_closing", "posts_equal_28cm", "posts_equal_32cm",
                        "posts_stretch_14_26_44_26_14cm"),
}  # fmt: skip
TRIM = ("climb_76_00", "climb_94_00")
TRIM_SECONDS = 7.0
BEAM_LEAD_SECONDS = 0.5
BEAM_MOVE_SPEED = 0.2
FILL_MAX_FRAMES = 5
SHARE_MOVE = ("ladder_climbing", "stairs", 0.04)


def _stem(e) -> str:
    return os.path.basename(e["motion_file"])[:-4]


def _keep(e) -> bool:
    return e["dataset"] not in KEEP or _stem(e) in KEEP[e["dataset"]]


def _seconds(root: str, motion_file: str) -> float:
    with np.load(os.path.join(root, motion_file), allow_pickle=False) as z:
        return len(z["joint_pos"]) / float(z["framerate"])


def _trim(path: str, frames: int, start: int = 0) -> int:
    """Keep frames [start, frames) of every per-frame array; returns the frame count before."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    t = len(d["joint_pos"] if "joint_pos" in d else d["contact_flag"])
    if frames > t or (start == 0 and frames >= t) or start >= frames:
        raise SystemExit(f"{path}: {t} frames, cannot keep [{start}, {frames})")
    d = {k: (v[start:frames] if v.ndim and len(v) == t else v) for k, v in d.items()}
    os.unlink(path)  # never write through a hard link shared with the parent
    np.savez(path, **d)
    return t


def _beam_start(path: str) -> int:
    with np.load(path, allow_pickle=False) as z:
        fr, p = float(z["framerate"]), z["base_pos_w"]
    v = np.r_[0.0, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * fr]
    mv = np.where(np.convolve(v, np.ones(5) / 5, "same") > BEAM_MOVE_SPEED)[0]
    if not len(mv):
        raise SystemExit(f"{path}: the pelvis never moves")
    return max(0, int(mv[0]) - int(round(BEAM_LEAD_SECONDS * fr)))


def _fill_start_contacts(path: str) -> list[str]:
    """Copy each body's first labelled contact frame back to frame 0 when frame 0 has no contact at all."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    f = d["contact_flag"]
    if f[0].any():
        return []
    done = []
    for b in range(f.shape[1]):
        if not f[:, b].any():
            continue
        k = int(np.argmax(f[:, b]))
        if k > FILL_MAX_FRAMES:
            continue
        for key in ("contact_flag", "contact_pos_w", "contact_normal_w", "onset_pos_w", "contact_segment_id"):
            d[key][:k, b] = d[key][k, b]
        done.append(f"{d['body_names'][b]}:{k}")
    if done:
        os.unlink(path)
        np.savez(path, **d)
    return done


def main() -> None:
    root = ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    mpath = os.path.join(root, "metadata.yaml")
    meta = yaml.safe_load(open(mpath, encoding="utf-8"))
    motions = meta["motion_files"]
    found = {(e["dataset"], _stem(e)) for e in motions}
    missing = [(ds, n) for ds, ns in KEEP.items() for n in ns if (ds, n) not in found]
    if missing:
        raise SystemExit(f"names not in {PARENT}: {missing}")
    before = {ds: sum(_seconds(root, e["motion_file"]) for e in motions if e["dataset"] == ds) for ds in KEEP}
    keep = [e for e in motions if _keep(e)]
    drop = [e for e in motions if not _keep(e)]
    lines = []
    for e in keep:
        if _stem(e) in TRIM:
            with np.load(os.path.join(root, e["motion_file"]), allow_pickle=False) as z:
                frames = int(round(TRIM_SECONDS * float(z["framerate"])))
            t = _trim(os.path.join(root, e["motion_file"]), frames)
            tc = _trim(os.path.join(root, e["motion_file"][:-4] + ".contacts.npz"), frames)
            if tc != t:
                raise SystemExit(f"{_stem(e)}: motion {t} frames, contacts {tc}")
            lines.append(f"- `{_stem(e)}`: first {frames} of {t} frames kept ({TRIM_SECONDS:.1f} s)")
        if e["dataset"] == "balance_beams":
            mp = os.path.join(root, e["motion_file"])
            s0 = _beam_start(mp)
            with np.load(mp, allow_pickle=False) as z:
                t, fr = len(z["joint_pos"]), float(z["framerate"])
            _trim(mp, t, s0)
            _trim(mp[:-4] + ".contacts.npz", t, s0)
            lines.append(f"- `{_stem(e)}`: first {s0} frames ({s0 / fr:.2f} s of standing) cut, {t - s0} frames kept")
    filled = []
    for e in keep:
        got = _fill_start_contacts(os.path.join(root, e["motion_file"][:-4] + ".contacts.npz"))
        if got:
            filled.append(f"`{_stem(e)}` ({', '.join(got)})")
    lines.append(f"- frame-0 contacts filled in {len(filled)} clips (body:first labelled frame): " + "; ".join(filled))
    for ds in KEEP:
        after = [e for e in keep if e["dataset"] == ds]
        sa = sum(_seconds(root, e["motion_file"]) for e in after)
        scale = before[ds] / sa
        for e in after:
            e["weight"] = float(e["weight"]) * scale
        n0 = sum(e["dataset"] == ds for e in motions)
        lines.append(f"- {ds}: {n0} -> {len(after)} clips ({before[ds]:.1f} s -> {sa:.1f} s), kept weight x{scale:.4f}")
    src, dst, d = SHARE_MOVE
    ws = {e["motion_file"]: float(e["weight"]) * _seconds(root, e["motion_file"]) for e in keep}
    total = sum(ws.values())
    share = {ds: sum(ws[e["motion_file"]] for e in keep if e["dataset"] == ds) / total for ds in (src, dst)}
    if share[src] <= d:
        raise SystemExit(f"{src} share {share[src]:.4f} <= {d}")
    for e in keep:
        if e["dataset"] in (src, dst):
            e["weight"] = float(e["weight"]) * ((share[src] - d) / share[src] if e["dataset"] == src else (share[dst] + d) / share[dst])
    lines.append(f"- time share {src} {share[src]:.4f} -> {share[src] - d:.4f}, {dst} {share[dst]:.4f} -> {share[dst] + d:.4f}")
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
        f.write(f"# {TARGET}: the clips the user picked from the v7 videos, climb_76_00 / climb_94_00 cut to {TRIM_SECONDS:.0f} s\n\n")
        f.write("\n".join(lines) + "\n")
        f.write(f"- motions {len(motions)} -> {len(keep)}, terrains {len(old_t)} -> {len(meta['terrains'])}, files removed {len(removed)}\n\n")
        f.write("## removed motions\n\n" + "\n".join(f"- `{_stem(e)}` ({e['dataset']})" for e in drop) + "\n")
    print("\n".join(lines))
    print(f"motions {len(motions)} -> {len(keep)}, terrains {len(old_t)} -> {len(meta['terrains'])}, {len(removed)} files removed")
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

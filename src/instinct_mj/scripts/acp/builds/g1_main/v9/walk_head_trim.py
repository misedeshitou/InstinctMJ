"""sets/g1_main/v9 = v8 with the standing at the start of the two walking clips cut to WALK_LEAD_SECONDS and climb_58_00 replaced by
climb_58_02 (user, 2026-12-10).

Why: in v8 the LAFAN1 walking clips stand 1.2 - 1.4 s before they start to walk (first new contact at 1.50 / 1.76 s); a long still start is
what made Stage 2 hang at the start of the stairs clips before. The beams were cut the same way in v8.

What:
- walking: the head is cut so that WALK_LEAD_SECONDS remain before the walk starts = the earlier of the pelvis moving (horizontal pelvis
  speed, 5-frame mean, above MOVE_SPEED) and the first foot lift-off. Motion and contacts are sliced together (world positions unchanged).
- The walking clip weights are scaled by (seconds before) / (seconds after), so walking keeps its time share (6 %).
- climbing: SWAP_OUT (12.1 s, stands 1.7 s on top of the box without a new contact) is replaced by SWAP_IN from SWAP_SRC (6.0 s, the same
  climb over the box without the pause; longest gap between new contacts 1.06 s): its motion, contacts and terrain (same terrain_id) are copied,
  its frame-0 contacts filled as in v8 (every body whose first contact starts within FILL_MAX_FRAMES frames gets that frame's values back to
  frame 0), SWAP_OUT and its terrain removed; the climbing clip weights are scaled by (seconds before) / (seconds after). Everything else unchanged.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v9.walk_head_trim
"""

import os
import sys

import numpy as np
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v8", "sets/g1_main/v9"
DATASET = "walking"
WALK_LEAD_SECONDS = 0.5
MOVE_SPEED = 0.2
FEET = (3, 4)  # left_foot, right_foot in the contact sidecar body order
SWAP_SRC = "sets/g1_main/v7"
SWAP_OUT, SWAP_IN = "climb_58_00", "climb_58_02"
FILL_MAX_FRAMES = 5


def _stem(e) -> str:
    return os.path.basename(e["motion_file"])[:-4]


def _seconds(path: str) -> float:
    with np.load(path, allow_pickle=False) as z:
        return len(z["joint_pos"]) / float(z["framerate"])


def _walk_start(motion: str, contacts: str) -> tuple[int, float]:
    with np.load(motion, allow_pickle=False) as z:
        fr, p = float(z["framerate"]), z["base_pos_w"]
    with np.load(contacts, allow_pickle=False) as c:
        f = c["contact_flag"]
    v = np.r_[0.0, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * fr]
    mv = np.flatnonzero(np.convolve(v, np.ones(5) / 5, "same") > MOVE_SPEED)
    off = [np.flatnonzero(f[:-1, b] & ~f[1:, b]) + 1 for b in FEET]
    cand = ([int(mv[0])] if len(mv) else []) + [int(o[0]) for o in off if len(o)]
    if not cand:
        raise SystemExit(f"{motion}: never starts to walk")
    return min(cand), fr


def _cut_head(path: str, start: int) -> int:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    t = len(d["joint_pos"] if "joint_pos" in d else d["contact_flag"])
    if not 0 < start < t - 1:
        raise SystemExit(f"{path}: cannot cut {start} of {t} frames")
    d = {k: (v[start:] if v.ndim and len(v) == t else v) for k, v in d.items()}
    os.unlink(path)  # never write through a hard link shared with the parent
    np.savez(path, **d)
    return t


def _fill_start_contacts(path: str) -> list[str]:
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


def _swap_climb(root: str, meta: dict) -> list[str]:
    import shutil

    src = os.path.join(ds_guard.ROOT, "instinctmj", SWAP_SRC)
    smeta = yaml.safe_load(open(os.path.join(src, "metadata.yaml"), encoding="utf-8"))
    new = [e for e in smeta["motion_files"] if _stem(e) == SWAP_IN]
    old = [e for e in meta["motion_files"] if _stem(e) == SWAP_OUT]
    if len(new) != 1 or len(old) != 1 or new[0]["dataset"] != old[0]["dataset"]:
        raise SystemExit(f"{SWAP_IN} in {SWAP_SRC}: {len(new)}, {SWAP_OUT} in {PARENT}: {len(old)}")
    new, old = dict(new[0]), old[0]
    ds = old["dataset"]
    clips = [e for e in meta["motion_files"] if e["dataset"] == ds]
    before = sum(_seconds(os.path.join(root, e["motion_file"])) for e in clips)
    tids = {int(t["terrain_id"]) for t in meta["terrains"]}
    if int(new["terrain_id"]) in tids:
        raise SystemExit(f"terrain {new['terrain_id']} of {SWAP_IN} already in {PARENT}")
    for suf in (".npz", ".contacts.npz"):
        shutil.copy2(os.path.join(src, new["motion_file"][:-4] + suf), os.path.join(root, new["motion_file"][:-4] + suf))
    t = next(t for t in smeta["terrains"] if int(t["terrain_id"]) == int(new["terrain_id"]))
    for k in ("terrain_file", "terrain_geoms"):
        shutil.copy2(os.path.join(src, t[k]), os.path.join(root, t[k]))
    meta["terrains"].append(dict(t))
    filled = _fill_start_contacts(os.path.join(root, new["motion_file"][:-4] + ".contacts.npz"))
    new["weight"] = float(old["weight"])
    meta["motion_files"] = [new if e is old else e for e in meta["motion_files"]]
    for suf in (".npz", ".contacts.npz"):
        os.unlink(os.path.join(root, old["motion_file"][:-4] + suf))
    if not any(int(e["terrain_id"]) == int(old["terrain_id"]) for e in meta["motion_files"]):
        ot = next(t for t in meta["terrains"] if int(t["terrain_id"]) == int(old["terrain_id"]))
        meta["terrains"].remove(ot)
        still = {x[k] for x in meta["terrains"] for k in ("terrain_file", "terrain_geoms")}
        for k in ("terrain_file", "terrain_geoms"):
            if ot[k] not in still:
                os.unlink(os.path.join(root, ot[k]))
    clips = [e for e in meta["motion_files"] if e["dataset"] == ds]
    after = sum(_seconds(os.path.join(root, e["motion_file"])) for e in clips)
    for e in clips:
        e["weight"] = float(e["weight"]) * before / after
    return [f"- {ds}: `{SWAP_OUT}` (terrain {old['terrain_id']}) -> `{SWAP_IN}` (terrain {new['terrain_id']}, from {SWAP_SRC}, frame-0 contacts filled "
            f"{', '.join(filled) or 'none needed'}); {before:.1f} s -> {after:.1f} s, clip weight x{before / after:.4f}"]


def main() -> None:
    root = ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    mpath = os.path.join(root, "metadata.yaml")
    meta = yaml.safe_load(open(mpath, encoding="utf-8"))
    walks = [e for e in meta["motion_files"] if e["dataset"] == DATASET]
    if len(walks) != 2:
        raise SystemExit(f"expected 2 walking clips, found {len(walks)}")
    before = sum(_seconds(os.path.join(root, e["motion_file"])) for e in walks)
    lines = []
    for e in walks:
        mp = os.path.join(root, e["motion_file"])
        cp = mp[:-4] + ".contacts.npz"
        s, fr = _walk_start(mp, cp)
        start = max(0, s - int(round(WALK_LEAD_SECONDS * fr)))
        t = _cut_head(mp, start)
        tc = _cut_head(cp, start)
        if tc != t:
            raise SystemExit(f"{_stem(e)}: motion {t} frames, contacts {tc}")
        lines.append(f"- `{_stem(e)}`: walk starts at {s / fr:.2f} s, first {start} frames ({start / fr:.2f} s) cut, {t - start} frames kept")
    after = sum(_seconds(os.path.join(root, e["motion_file"])) for e in walks)
    scale = before / after
    for e in walks:
        e["weight"] = float(e["weight"]) * scale
    lines.append(f"- walking: {before:.1f} s -> {after:.1f} s, clip weight x{scale:.4f} (time share unchanged)")
    lines += _swap_climb(root, meta)
    os.unlink(mpath)
    with open(mpath, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"# {TARGET}: walking clips start {WALK_LEAD_SECONDS:.1f} s before the walk, {SWAP_OUT} -> {SWAP_IN}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

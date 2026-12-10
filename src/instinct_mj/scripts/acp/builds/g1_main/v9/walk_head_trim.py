"""sets/g1_main/v9 = v8 with the standing at the start of the two walking clips cut to WALK_LEAD_SECONDS (user, 2026-12-10).

Why: in v8 the LAFAN1 walking clips stand 1.2 - 1.4 s before they start to walk (first new contact at 1.50 / 1.76 s); a long still start is
what made Stage 2 hang at the start of the stairs clips before. The beams were cut the same way in v8.

What:
- walking: the head is cut so that WALK_LEAD_SECONDS remain before the walk starts = the earlier of the pelvis moving (horizontal pelvis
  speed, 5-frame mean, above MOVE_SPEED) and the first foot lift-off. Motion and contacts are sliced together (world positions unchanged).
- The walking clip weights are scaled by (seconds before) / (seconds after), so walking keeps its time share (6 %). Everything else unchanged.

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
    os.unlink(mpath)
    with open(mpath, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"# {TARGET}: walking clips start {WALK_LEAD_SECONDS:.1f} s before the walk\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

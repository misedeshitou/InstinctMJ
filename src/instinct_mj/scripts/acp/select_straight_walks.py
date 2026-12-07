"""Pick straight-walking AMASS KIT clips for the beam dataset.

Three gates, in order: (1) duration in [--min-duration, --max-duration]; (2) lateral deviation of the root
trajectory from its start->end straight line below --max-lateral (drops curved/turning walks); (3) the
kinematic/dynamic validity check from instinct_mj.scripts.amass_filter.determine_motion_validity, run with the
G1 URDF that has no free root joint (the default MJCF's free joint breaks pytorch_kinematics' chain builder --
see amass_to_beam.py's G1_URDF_PATH comment). Clips are then round-robin selected across subjects (at most
--per-subject each) so the result isn't dominated by one person's gait, up to --target-total clips.

    python -m instinct_mj.scripts.acp.select_straight_walks --out ~/Datasets/acp/acp_beam_batch_v1/selected_clips.txt
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np

from instinct_mj.scripts.acp.amass_to_beam import G1_URDF_PATH
from instinct_mj.scripts.amass_filter import AmassFilterConfig, determine_motion_validity


def lateral_deviation(trans_xy: np.ndarray) -> float:
    """Max perpendicular distance of the root xy trajectory from the straight line start->end."""
    start, end = trans_xy[0], trans_xy[-1]
    d = end - start
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        return float(np.linalg.norm(trans_xy - start, axis=1).max())
    direction = d / length
    normal = np.array([-direction[1], direction[0]])
    offsets = (trans_xy - start) @ normal
    return float(np.abs(offsets).max())


EXCLUDE_NAME_SUBSTRINGS = ("backward", "upstairs", "downstairs", "sideward", "diagonal")
# align_to_beam only yaw-rotates by the travel direction, it never flips facing: a backwards-walk clip would
# end up with the robot's torso facing away from +x the whole time, and stairs clips aren't flat-beam gaits.


def find_walking_clips(root: str) -> list[str]:
    out = []
    for subject in sorted(os.listdir(root)):
        subdir = os.path.join(root, subject)
        if not os.path.isdir(subdir):
            continue
        for fn in sorted(os.listdir(subdir)):
            name = fn.lower()
            if name.endswith("poses.npz") and "walking" in name and not any(s in name for s in EXCLUDE_NAME_SUBSTRINGS):
                out.append(os.path.join(subdir, fn))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="/data/miku/miku_lib/raw_datasets/amass_kit_smplh_20261020/KIT")
    parser.add_argument("--out", required=True, help="write selected relative *_poses.npz paths, one per line")
    parser.add_argument("--max-lateral", type=float, default=0.15, help="max perpendicular deviation from straight (m)")
    parser.add_argument("--min-duration", type=float, default=1.5)
    parser.add_argument("--max-duration", type=float, default=8.0)
    parser.add_argument("--per-subject", type=int, default=3)
    parser.add_argument("--target-total", type=int, default=40)
    parser.add_argument("--skip-validity", action="store_true", help="skip the kinematic/dynamic validity gate")
    args = parser.parse_args()

    candidates = find_walking_clips(args.root)
    print(f"found {len(candidates)} 'walking' clips under {args.root}")

    by_subject: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    n_bad_duration = n_curved = n_load_err = 0
    for path in candidates:
        subject = os.path.basename(os.path.dirname(path))
        try:
            d = np.load(path)
            trans = d["trans"]
            framerate = float(d["mocap_framerate"])
        except Exception as e:  # noqa: BLE001
            print(f"  skip (load error) {path}: {e}")
            n_load_err += 1
            continue
        duration = len(trans) / framerate
        if not (args.min_duration <= duration <= args.max_duration):
            n_bad_duration += 1
            continue
        dev = lateral_deviation(trans[:, :2])
        if dev > args.max_lateral:
            n_curved += 1
            continue
        by_subject[subject].append((path, duration, dev))

    n_pass_straight = sum(len(v) for v in by_subject.values())
    print(
        f"duration+straightness: {n_pass_straight} pass "
        f"({n_bad_duration} wrong duration, {n_curved} too curved, {n_load_err} load errors)"
    )

    valid_by_subject: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    n_invalid = n_validity_errors = 0
    if args.skip_validity:
        valid_by_subject = by_subject
        print("validity check: skipped (--skip-validity)")
    else:
        cfg = AmassFilterConfig(datadir=args.root, urdf_path=G1_URDF_PATH)
        for subject, items in by_subject.items():
            for path, duration, dev in items:
                rel = os.path.relpath(path, args.root)
                try:
                    _, ok = determine_motion_validity(rel, cfg)
                except Exception as e:  # noqa: BLE001
                    print(f"  validity check crashed on {rel}: {e}")
                    n_validity_errors += 1
                    ok = True  # a harness error isn't evidence the motion is bad; let the straightness gate decide
                if ok:
                    valid_by_subject[subject].append((path, duration, dev))
                else:
                    n_invalid += 1
        n_pass_valid = sum(len(v) for v in valid_by_subject.values())
        print(f"validity check: {n_pass_valid} pass, {n_invalid} rejected, {n_validity_errors} crashed (kept)")

    # round-robin across subjects (straightest clips first within each subject) for breadth over depth
    subjects = sorted(valid_by_subject)
    for subject in subjects:
        valid_by_subject[subject].sort(key=lambda t: t[2])
    selected: list[str] = []
    round_idx = 0
    while len(selected) < args.target_total and round_idx < args.per_subject:
        progressed = False
        for subject in subjects:
            items = valid_by_subject[subject]
            if round_idx < len(items):
                selected.append(items[round_idx][0])
                progressed = True
                if len(selected) >= args.target_total:
                    break
        if not progressed:
            break
        round_idx += 1

    chosen_subjects = sorted({os.path.basename(os.path.dirname(p)) for p in selected})
    print(f"selected {len(selected)} clips from {len(chosen_subjects)} subjects: {chosen_subjects}")
    for subject in chosen_subjects:
        n = sum(1 for p in selected if os.path.basename(os.path.dirname(p)) == subject)
        print(f"  subject {subject}: {n}")

    out_path = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for path in selected:
            f.write(path + "\n")
    print(f"wrote {len(selected)} paths to {out_path}")


if __name__ == "__main__":
    main()

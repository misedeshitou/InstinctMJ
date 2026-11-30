"""Stepping-stone clips on a pit terrain: the ground between the stones is removed, so a robot that walks next to the stones falls.

    python -m instinct_mj.scripts.acp.stepstones_pit --data <stepstones dataset> --out <dir>

The stepstones datasets (``acp_motions_rp1_stepstones_v*``) put 5-12 cm stones on a flat ground slab, so a policy that walks on the ground next
to them stays within every tracking termination (pelvis height 0.25 m, foot 0.5 m) and an evaluation counts it as a success. Per clip:

1. Stances: the foot contacts of the sidecar (``.contacts.npz``, runs bridged over 3 frames, at least 4 frames), each on a stone (its mean
   contact point within the stone footprint + ``--margin`` and its median contact height above half the stone height) or on the ground. Heel / toe of a stance = the fore-aft extremes of the RP1 foot
   collision geoms over the middle half of the stance (``beam_onoff.Kin``; the clips walk along +x).
2. The ground stances before the first stone stance are the start, those after the last one the end. A ground stance between two stone stances
   whose heel is past the toe of every stone stance belongs to the end (also one that lasts until the last stone stance ends), one whose
   toe is before the heel of every stone stance (or that is planted when the first stone stance starts) to the start; any other one is a step onto the ground between the stones: the clip
   is reported (``mid_ground``) and left out unless ``--keep-mid-ground`` (then a ``--pad`` stone is put under that stance at ground level).
3. Terrain: a start platform from the ground's back edge to ``xa`` and an end platform from ``xb`` to its front edge (top = the ground top,
   0.5 m thick, the full ground width), a pit floor ``goal_terrains.PIT_DEPTH`` below the ground top, and every stone as a column from the pit
   floor up to its top (footprint unchanged). ``xa`` = ``--edge`` past the toe of the start stances (the first step onto a stone often lands
   beside the standing foot, so the stones next to it stand on the platform); without start stances ``--lead`` m behind the first stone
   stance heel. ``xb`` likewise (``--edge`` before the heel of the end stances).
   The motions and sidecars are linked unchanged (every stance keeps its surface at the same height).
4. Check: every contact point within ``--ground-band`` of the ground top that had the ground under it must still have it (a
   start / end stance cut by a platform edge, or a reference foot that steps beside a stone onto the ground); otherwise the clip is
   reported (``ground_points_over_pit``): a warning for up to ``--max-ground-frames`` frames (a toe / heel dipping beside a stone while
   the foot steps on or off it: it hangs over the pit now), else the clip is left out. The points of a stone stance are at the stone top and need no check (the stones are unchanged).

``<out>/stepstones_pit.yaml`` records per clip xa / xb, the stance counts and the checks.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import yaml

from instinct_mj.scripts.acp.beam_onoff import Kin, runs
from instinct_mj.scripts.acp.beam_to_train import box, write_stl
from instinct_mj.tasks.acp.goal_terrains import PIT_DEPTH


def boxes_of(geoms: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for g in geoms:
        if g["type"] != "box" or not np.allclose(g.get("quat", [1, 0, 0, 0]), [1, 0, 0, 0]):
            raise SystemExit(f"only axis-aligned boxes are expected, got {g}")
        out.append((np.asarray(g["pos"], float), np.asarray(g["size"], float)))
    return out


def top_at(boxes, xy: np.ndarray) -> float:
    """Highest box top over the point xy (-inf over nothing)."""
    tops = [p[2] + s[2] for p, s in boxes if np.all(np.abs(xy - p[:2]) <= s[:2])]
    return max(tops) if tops else -np.inf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=0.03, help="m: a stance is on a stone within its footprint + margin")
    ap.add_argument("--lead", type=float, default=0.25, help="m: platform edge behind / ahead of the stones of a clip without start / end ground stances")
    ap.add_argument("--edge", type=float, default=0.05, help="m: platform edge past the toe of the start stances / before the heel of the end stances")
    ap.add_argument("--ground-band", type=float, default=0.01, help="m: a contact point within this of the ground top is on the ground")
    ap.add_argument("--max-ground-frames", type=int, default=5, help="frames a stance may touch the ground over the pit (toe / heel beside a stone); more: the clip is left out")
    ap.add_argument("--keep-mid-ground", action="store_true", help="keep clips with a ground step between the stones (a pad stone under it)")
    ap.add_argument("--pad", type=float, default=0.12, help="m: half size of the pad stone of --keep-mid-ground")
    args = ap.parse_args()
    data, out = args.data.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(data / "metadata.yaml"))
    terr = {t["terrain_id"]: t for t in meta["terrains"]}
    (out / "terrains").mkdir(parents=True)
    (out / "motions").mkdir()
    kin = None
    new = {"terrains": [], "motion_files": []}
    report, errors, warnings = {}, [], []
    for e in meta["motion_files"]:
        name = Path(e["motion_file"]).stem
        t = terr[e["terrain_id"]]
        old = boxes_of(yaml.safe_load(open(data / t["terrain_geoms"])))
        gi = int(np.argmax([s[0] * s[1] for _, s in old]))
        gp, gs = old[gi]
        gz = gp[2] + gs[2]
        stones = [b for i, b in enumerate(old) if i != gi]
        mo = np.load(data / e["motion_file"])
        names = [str(n) for n in mo["joint_names"]]
        if kin is None:
            kin = Kin(names)
        Q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], axis=1).astype(float)
        _, ext = kin.run(Q)
        con = np.load(data / (e["motion_file"][:-4] + ".contacts.npz"))
        bodies = [str(b) for b in con["body_names"]]
        st = []
        for k, body in enumerate(("left_foot", "right_foot")):
            fi = bodies.index(body)
            for a, b in runs(con["contact_flag"][:, fi], max_gap=3, min_len=4):
                q0, q1 = a + (b - a) // 4, max(b - (b - a) // 4, a + (b - a) // 4 + 1)
                pts = con["contact_pos_w"][a:b, fi]
                xy = pts[:, :2].mean(0)
                zc = float(np.median(pts[:, 2]))
                on = [j for j, (p, s) in enumerate(stones)
                      if np.all(np.abs(xy - p[:2]) <= s[:2] + args.margin) and zc - gz > 0.5 * (p[2] + s[2] - gz)]  # over the stone and above half its height
                st.append(dict(foot=k, a=int(a), b=int(b), heel=float(ext[q0:q1, k, 0].min()), toe=float(ext[q0:q1, k, 1].max()),
                               xy=xy, pts=pts, stone=on[0] if on else -1))
        st.sort(key=lambda s: s["a"])
        si = [i for i, s in enumerate(st) if s["stone"] >= 0]
        if not si:
            errors.append(f"{name}: no stance on a stone")
            report[name] = {"skipped": "no stance on a stone"}
            continue
        stone_st = [st[i] for i in si]
        start = [s for s in st[: si[0]]]
        end = [s for s in st[si[-1] + 1:]]
        mid = [s for s in st[si[0]: si[-1] + 1] if s["stone"] < 0]
        max_stone_toe, min_stone_heel = max(s["toe"] for s in stone_st), min(s["heel"] for s in stone_st)
        mid_end = [s for s in mid if s["heel"] > max_stone_toe or s["b"] >= stone_st[-1]["b"]]
        mid_start = [s for s in mid if s["toe"] < min_stone_heel or s["a"] <= stone_st[0]["a"]]  # e.g. both feet planted at frame 0, one beside the first stone
        mid = [s for s in mid if s not in mid_end and s not in mid_start]
        start = sorted(start + mid_start, key=lambda s: s["a"])
        end = sorted(end + mid_end, key=lambda s: s["a"])
        info = dict(stances=len(st), stone_stances=len(stone_st), start_stances=len(start), end_stances=len(end), stones=len(stones),
                    stones_used=len({s["stone"] for s in stone_st}))
        if mid:
            info["mid_ground"] = [dict(frame=s["a"], foot=["left", "right"][s["foot"]], x=round(float(s["xy"][0]), 3), y=round(float(s["xy"][1]), 3)) for s in mid]
            if not args.keep_mid_ground:
                print(f"{name}: SKIP, {len(mid)} ground stance(s) between the stones")
                report[name] = {**info, "skipped": "ground stance between the stones"}
                continue
        first_lo = min(s["heel"] for s in stone_st[:2])  # heel of the first stone stance of each foot
        last_hi = max(s["toe"] for s in stone_st[-2:])
        if start:  # the platform ends just past the start feet; stones that overlap it stand on it
            toe0 = max(s["toe"] for s in start)
            xa = toe0 + args.edge
            if xa > first_lo + args.edge:
                warnings.append(f"{name}: start platform edge {xa:.3f} past the first stone stance heel {first_lo:.3f} (that stone stands on the platform)")
        else:
            xa = first_lo - args.lead
        if end:
            heel1 = min(s["heel"] for s in end)
            xb = heel1 - args.edge
            if xb < last_hi - args.edge:
                warnings.append(f"{name}: end platform edge {xb:.3f} before the last stone stance toe {last_hi:.3f} (that stone stands on the platform)")
        else:
            xb = last_hi + args.lead
        x0, x1, y0, y1 = gp[0] - gs[0], gp[0] + gs[0], gp[1] - gs[1], gp[1] + gs[1]
        zp = gz - PIT_DEPTH
        geoms = [box(x0, xa, y0, y1, gz - 0.5, gz), box(xb, x1, y0, y1, gz - 0.5, gz), box(x0, x1, y0, y1, zp - 0.5, zp)]
        for p, s in stones:
            geoms.append(box(p[0] - s[0], p[0] + s[0], p[1] - s[1], p[1] + s[1], zp, p[2] + s[2]))
        for s in mid:  # --keep-mid-ground: a pad stone at ground level under the stance
            c = s["xy"]
            geoms.append(box(c[0] - args.pad, c[0] + args.pad, c[1] - args.pad, c[1] + args.pad, zp, gz))
        # check: every contact point at ground height (a ground stance, or the part of a stance beside a stone) keeps the ground under it
        nb = boxes_of(geoms)
        lost = []
        for s in st:
            bad = [t for t, pt in enumerate(s["pts"]) if pt[2] - gz < args.ground_band and abs(top_at(old, pt[:2]) - gz) < 1e-6 and top_at(nb, pt[:2]) < gz - 1e-6]
            if bad:
                lost.append(dict(frame=s["a"] + bad[0], foot=["left", "right"][s["foot"]], frames=len(bad), of=len(s["pts"]), on_stone=s["stone"] >= 0))
        info.update(xa=round(float(xa), 4), xb=round(float(xb), 4), ground_top=round(float(gz), 4))
        if lost:
            info["ground_points_over_pit"] = lost
            worst = max(g["frames"] for g in lost)
            if worst > args.max_ground_frames:
                errors.append(f"{name}: a reference foot stands on the ground over the pit for {worst} frames: {lost}")
                print(f"{name}: SKIP, a foot on the ground over the pit for {worst} frames")
                report[name] = {**info, "skipped": f"foot on the ground over the pit for {worst} frames"}
                continue
            warnings.append(f"{name}: ground contact over the pit for <= {worst} frames (a toe / heel dipping beside a stone): {lost}")
        stem = Path(t["terrain_file"]).stem
        with open(out / "terrains" / f"{stem}.geoms.yaml", "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        write_stl(geoms, out / "terrains" / f"{stem}.stl")
        tid = len(new["terrains"])
        new["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{stem}.stl", "terrain_geoms": f"terrains/{stem}.geoms.yaml"})
        new["motion_files"].append({**e, "terrain_id": tid})
        for suffix in (".npz", ".contacts.npz"):
            src = (data / e["motion_file"][:-4]).with_name(name + suffix)
            os.symlink(os.path.realpath(src), out / "motions" / (name + suffix))
        report[name] = info
        print(f"{name}: xa {xa:+.3f} xb {xb:+.3f}  stances {len(start)} start / {len(stone_st)} stone / {len(end)} end"
              f"{'  MID ' + str(len(mid)) if mid else ''}{'  GROUND-OVER-PIT ' + str(len(lost)) if lost else ''}")
    for k in meta:
        if k not in ("terrains", "motion_files"):
            new[k] = meta[k]
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump(new, f, sort_keys=False)
    with open(out / "stepstones_pit.yaml", "w") as f:
        yaml.safe_dump(dict(source=str(data), args={k: str(v) for k, v in vars(args).items()}, errors=errors, warnings=warnings, clips=report), f, sort_keys=False)
    for name in ("human_feet.npz", "repair.yaml"):
        if (data / name).exists():
            shutil.copy(data / name, out / name)
    print(f"{len(new['motion_files'])} of {len(meta['motion_files'])} clips written, {len(errors)} left out, {len(warnings)} warning(s)")
    for m in errors:
        print("LEFT OUT", m)
    for m in warnings:
        print("WARNING", m)


if __name__ == "__main__":
    main()

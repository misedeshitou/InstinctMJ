"""Lengthen the stones of a stepping-stone pit dataset along the walking direction until every foot landing has ``--margin`` to the fore / aft edges.

    python -m instinct_mj.scripts.acp.stepstones_foreaft --data acp_motions_rp1_stepstones_v11 --out acp_motions_rp1_stepstones_v12 [--margin 0.15 --gap 0.10 --side-gap 0.05]

Why (2026-12-03): on the beam the sole centre of a loaded foot is a median 23 cm (p10 10 cm) from the beam ends, on the stones of v10 / v11 only
10-11 cm (p10 3 cm), while sideways the stones are already wider than the beam (7-8 cm vs 3.6 cm). The stones only grow fore-aft; the motions,
the stone heights and the lateral sizes stay. Per clip (the platforms and the pit floor stay):

1. Stones = the boxes standing on the pit floor (one box per stone, as ``stepstones_rect`` leaves them). Fore-aft = the world axis (x / y) the
   reference pelvis travels along from the first to the last frame.
2. Landings = the foot contact runs of the sidecar (bridged over 3 frames, at least 4) whose sole centre at mid-run is over a stone top. Loaded
   frames = those whose lowest sole point (heel / centre / toe of the collision capsules) is within 1.5 cm of the top. Target of a stone =
   [lowest, highest] fore-aft sole centre over the loaded frames of its landings, +- ``--margin``, united with the stone (it never shrinks).
3. Neighbours: the left / right stones are staggered about 0.26 m apart sideways (a 5-8 cm side gap), so lengthened ones pass each other side
   by side; that is allowed while their side gap is at least ``--side-gap`` (it does not change). Stones in line (side gap below
   ``--side-gap``) keep a fore-aft gap of ``--gap``, or the one they have if closer. The free space between two such stones (old fore-aft gap
   minus the gap kept) is shared: each gets what it asks for if both fit, otherwise the smaller demand is met up to half the space and the other
   stone gets the rest. The same for a stone and the start / end platform. A landing whose margin falls short is reported.
4. Clearance (as ``stepstones_grow``): every frame of the reference is posed and the signed distance of every collision geom of the robot to every
   stone is measured (``mj_geomDistance``). A stone the reference now enters, at a point over its new part, deeper than ``--pen`` past what it
   entered the old stone (a swing foot over a lengthened lower / higher stone) loses that end (``--clear`` beyond the point), never into the old stone.

``<out>/stepstones_foreaft.yaml`` records per stone the old / new fore-aft extent, what limited it and the margins of its landings, and per clip
the margin statistics before / after.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import yaml

from instinct_mj.scripts.acp.beam_onoff import runs
from instinct_mj.scripts.acp.beam_to_train import box, write_stl
from instinct_mj.scripts.acp.stepstones_grow import CONTACT_FEET, FOOT_BODIES, Robot, axis_gap, bounds

# sole points of the RP1 foot in the ankle-roll frame: the bottom of the collision capsules (z -0.035, radius 0.01), heel / centre / toe
SOLE = np.array([[-0.0825, 0.0, -0.045], [0.0225, 0.0, -0.045], [0.1275, 0.0, -0.045]])
LOADED = 0.015  # m: a landing frame is loaded when its lowest sole point is this close to the stone top


def gap(a: np.ndarray, b: np.ndarray) -> float:
    return max(axis_gap(a, b, 0), axis_gap(a, b, 1))


def sole_points(rob: Robot, mo: dict, cols: list[int]) -> np.ndarray:
    """(T, 2 feet, 3 points, 3) sole points of the reference."""
    T = len(mo["joint_pos"])
    out = np.zeros((T, 2, 3, 3))
    ids = [rob.m.body(b).id for b in FOOT_BODIES]
    for f in range(T):
        rob.pose(mo, cols, f)
        for k, b in enumerate(ids):
            out[f, k] = rob.d.xpos[b] + SOLE @ rob.d.xmat[b].reshape(3, 3).T
    return out


def landings(sole: np.ndarray, con, old: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(stone, loaded sole-centre xy (n, 2)) of every foot landing on a stone."""
    bodies = [str(b) for b in con["body_names"]]
    out = []
    for k, body in enumerate(CONTACT_FEET):
        for a, b in runs(con["contact_flag"][:, bodies.index(body)], max_gap=3, min_len=4):
            mid = sole[(a + b) // 2, k, 1]
            on = [j for j in range(len(old)) if old[j, 0] <= mid[0] <= old[j, 1] and old[j, 2] <= mid[1] <= old[j, 3] and abs(mid[2] - old[j, 5]) < 0.04]
            if not on:
                continue
            j = on[0]
            p = sole[a:b, k]
            load = p[:, :, 2].min(1) - old[j, 5] < LOADED
            c = p[load, 1, :2] if load.any() else p[(b - a) // 2: (b - a) // 2 + 1, 1, :2]
            out.append((j, c))
    return out


def margins(B: np.ndarray, lands: list, ax: int) -> tuple[np.ndarray, np.ndarray]:
    """Fore-aft / lateral margin of every landing: the smallest over its loaded frames of the sole-centre distance to the stone edges."""
    lx = 1 - ax
    fa = [min((c[:, ax] - B[j, 2 * ax]).min(), (B[j, 2 * ax + 1] - c[:, ax]).min()) for j, c in lands]
    la = [min((c[:, lx] - B[j, 2 * lx]).min(), (B[j, 2 * lx + 1] - c[:, lx]).min()) for j, c in lands]
    return np.array(fa), np.array(la)


def share(free: float, da: float, db: float) -> tuple[float, float]:
    """Split ``free`` metres between two demands: both met if they fit, else the smaller up to half and the larger the rest."""
    free, da, db = max(free, 0.0), max(da, 0.0), max(db, 0.0)
    if da + db <= free:
        return da, db
    if da <= db:
        a = min(da, free / 2)
        return a, free - a
    b = min(db, free / 2)
    return free - b, b


def foreaft_clip(name: str, geoms: list[dict], mo: dict, con, args, problems: list):
    bb = [bounds(g) for g in geoms]
    zp = min(b[5] for b in bb)  # pit floor top
    si = [i for i, b in enumerate(bb) if abs(b[4] - zp) < 1e-4 and b[1] - b[0] < 2 and b[3] - b[2] < 2]
    if not si:
        raise SystemExit(f"{name}: no stones on a pit floor (not a stepstones_pit terrain?)")
    plat = [bb[i] for i in range(len(bb)) if i not in si and bb[i][5] > zp + 0.1]
    old = np.array([bb[i] for i in si])
    S = len(old)
    rob = Robot(S)
    cols = [list(mo["joint_names"]).index(n) for n in rob.joints]
    sole = sole_points(rob, mo, cols)
    lands = landings(sole, con, old)
    travel = mo["base_pos_w"][-1, :2] - mo["base_pos_w"][0, :2]
    ax = int(abs(travel[1]) > abs(travel[0]))
    lo_k, hi_k = 2 * ax, 2 * ax + 1

    # 2. targets
    want = old[:, :4].copy()
    for j, c in lands:
        want[j, lo_k] = min(want[j, lo_k], c[:, ax].min() - args.margin)
        want[j, hi_k] = max(want[j, hi_k], c[:, ax].max() + args.margin)
    lim = np.tile([-np.inf, np.inf, -np.inf, np.inf], (S, 1)).astype(float)
    why: list[dict] = [{} for _ in range(S)]

    # 3. neighbours (stones and platforms): only stones in line (side gap below --side-gap) limit each other, fore-aft
    def in_line(a: np.ndarray, b: np.ndarray) -> bool:
        return axis_gap(a, b, 1 - ax) < args.side_gap - 1e-9 and axis_gap(a, b, ax) >= 0

    for i in range(S):
        for j in range(i + 1, S):
            if not in_line(old[i], old[j]):
                continue
            g = min(args.gap, axis_gap(old[i], old[j], ax))
            a, b = (i, j) if old[i, lo_k] < old[j, lo_k] else (j, i)
            free = old[b, lo_k] - old[a, hi_k] - g
            da, db = share(free, want[a, hi_k] - old[a, hi_k], old[b, lo_k] - want[b, lo_k])
            if old[a, hi_k] + da < lim[a, hi_k]:
                lim[a, hi_k], why[a]["hi"] = old[a, hi_k] + da, f"stone {b}"
            if old[b, lo_k] - db > lim[b, lo_k]:
                lim[b, lo_k], why[b]["lo"] = old[b, lo_k] - db, f"stone {a}"
    for j in range(S):
        for p in plat:
            if not in_line(old[j], p):
                continue
            g = min(args.gap, axis_gap(old[j], p, ax))
            if p[hi_k] <= old[j, lo_k] + 1e-9:
                v = min(old[j, lo_k], p[hi_k] + g)
                if v > lim[j, lo_k]:
                    lim[j, lo_k], why[j]["lo"] = v, "platform"
            elif p[lo_k] >= old[j, hi_k] - 1e-9:
                v = max(old[j, hi_k], p[lo_k] - g)
                if v < lim[j, hi_k]:
                    lim[j, hi_k], why[j]["hi"] = v, "platform"

    # 4. clearance
    z_max = float(old[:, 5].max()) + 0.05
    rob.set_stones(old)
    d0, _ = rob.distances(mo, cols, z_max)  # baseline: the reference against the old stones
    allowed = np.minimum(d0, 0.0) - args.pen
    cuts: list[list] = [[] for _ in range(S)]
    for it in range(40):
        B = old[:, :4].copy()
        B[:, lo_k] = np.minimum(old[:, lo_k], np.maximum(want[:, lo_k], lim[:, lo_k]))
        B[:, hi_k] = np.maximum(old[:, hi_k], np.minimum(want[:, hi_k], lim[:, hi_k]))
        B6 = np.concatenate([B, old[:, 4:]], axis=1)
        rob.set_stones(B6)
        dist, wit = rob.distances(mo, cols, z_max)
        new_part = (wit[:, :, ax] < old[None, :, lo_k] - 1e-3) | (wit[:, :, ax] > old[None, :, hi_k] + 1e-3)
        bad = (dist < allowed) & new_part
        if not bad.any():
            break
        for j in np.nonzero(bad.any(0))[0]:
            f = int(np.argmin(np.where(bad[:, j], dist[:, j] - allowed[:, j], np.inf)))
            w = wit[f, j, ax]
            if w > old[j, hi_k]:
                v = max(old[j, hi_k], w - args.clear)
                lim[j, hi_k], why[j]["hi"] = min(lim[j, hi_k], v), "clearance"
                side = "hi"
            else:
                v = min(old[j, lo_k], w + args.clear)
                lim[j, lo_k], why[j]["lo"] = max(lim[j, lo_k], v), "clearance"
                side = "lo"
            cuts[j].append(dict(frame=f, side=side, at=round(float(v), 4), depth=round(float(-dist[f, j]), 4)))
    else:
        raise SystemExit(f"{name}: clearance did not settle")

    fa0, la0 = margins(old, lands, ax)
    fa1, la1 = margins(B6, lands, ax)
    for (j, _), m in zip(lands, fa1):
        if m < args.margin - 1e-3:
            problems.append(f"{name}: a landing on stone {j} keeps {m * 100:.1f} cm fore-aft (limited by {why[j] or 'nothing'})")
    for i in range(S):
        for j in range(i + 1, S):
            ok = gap(B[i], B[j]) >= min(args.side_gap, gap(old[i], old[j])) - 1e-6
            if in_line(old[i], old[j]):
                ok = axis_gap(B[i], B[j], ax) >= min(args.gap, axis_gap(old[i], old[j], ax)) - 1e-6
            if not ok:
                raise SystemExit(f"{name}: stones {i}, {j} closer than allowed")
    new = [g for i, g in enumerate(geoms) if i not in si] + [box(*b) for b in B6]
    worst = float(np.where(new_part, np.minimum(dist, 0) - np.minimum(d0, 0), 0.0).min())

    def r(v: float) -> float:
        return round(float(v), 4)

    stones = []
    for j in range(S):
        mine = [k for k, (s, _) in enumerate(lands) if s == j]
        stones.append(dict(old=[r(old[j, lo_k]), r(old[j, hi_k])], new=[r(B[j, lo_k]), r(B[j, hi_k])], width=r(old[j, 2 * (1 - ax) + 1] - old[j, 2 * (1 - ax)]),
                           top=r(old[j, 5]), length_ratio=r((B[j, hi_k] - B[j, lo_k]) / (old[j, hi_k] - old[j, lo_k])), limited=why[j], cuts=cuts[j],
                           landings=len(mine), margin_before=[r(fa0[k]) for k in mine], margin_after=[r(fa1[k]) for k in mine]))
    all_g = [gap(B[i], B[j]) for i in range(S) for j in range(i + 1, S)]
    info = dict(axis="xy"[ax], stones=stones, landings=len(lands), extra_penetration_m=r(-worst), iterations=it + 1,
                min_gap_m=r(min(all_g)) if all_g else None,
                foreaft_margin_before=dict(median=r(np.median(fa0)), p10=r(np.percentile(fa0, 10)), min=r(fa0.min())),
                foreaft_margin_after=dict(median=r(np.median(fa1)), p10=r(np.percentile(fa1, 10)), min=r(fa1.min())),
                lateral_margin=dict(median=r(np.median(la1)), p10=r(np.percentile(la1, 10))))
    return new, info, (fa0, fa1, la1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=0.15, help="m: fore-aft distance of the loaded sole centre to the stone ends, every landing")
    ap.add_argument("--gap", type=float, default=0.10, help="m: smallest fore-aft gap between two stones in line / a stone and a platform (closer ones stay as close)")
    ap.add_argument("--side-gap", type=float, default=0.05, help="m: stones at least this far apart sideways may pass each other fore-aft")
    ap.add_argument("--pen", type=float, default=0.005, help="m: allowed extra penetration of the reference into a lengthened stone")
    ap.add_argument("--clear", type=float, default=0.02, help="m: a cut end stops this far from the point it clears")
    ap.add_argument("--clips", default="", help="comma-separated clip names (default: all)")
    args = ap.parse_args()
    data, out = args.data.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(data / "metadata.yaml"))
    terr = {t["terrain_id"]: t for t in meta["terrains"]}
    only = set(filter(None, args.clips.split(",")))
    (out / "terrains").mkdir(parents=True)
    (out / "motions").mkdir()
    report, problems, keep_m, keep_t, acc = {}, [], [], [], []
    for e in meta["motion_files"]:
        name = Path(e["motion_file"]).stem
        if only and name not in only:
            continue
        t = terr[e["terrain_id"]]
        geoms = yaml.safe_load(open(data / t["terrain_geoms"]))
        mo = dict(np.load(data / e["motion_file"]))
        con = np.load(data / (e["motion_file"][:-4] + ".contacts.npz"))
        new, info, m = foreaft_clip(name, geoms, mo, con, args, problems)
        acc.append(m)
        stem = Path(t["terrain_file"]).stem
        with open(out / "terrains" / f"{stem}.geoms.yaml", "w") as f:
            yaml.safe_dump(new, f, sort_keys=False)
        write_stl(new, out / "terrains" / f"{stem}.stl")
        for suffix in (".npz", ".contacts.npz"):
            os.symlink(os.path.realpath((data / e["motion_file"][:-4]).with_name(name + suffix)), out / "motions" / (name + suffix))
        tid = len(keep_t)
        keep_t.append({**t, "terrain_id": tid})
        keep_m.append({**e, "terrain_id": tid})
        report[name] = info
        st = info["stones"]
        b, a = info["foreaft_margin_before"], info["foreaft_margin_after"]
        print(f"{name}: {len(st)} stones, {info['landings']} landings, fore-aft margin p10 {b['p10'] * 100:.1f} -> {a['p10'] * 100:.1f} cm "
              f"(min {a['min'] * 100:.1f}), length x{min(s['length_ratio'] for s in st):.2f}-{max(s['length_ratio'] for s in st):.2f}, "
              f"{sum(1 for s in st if s['cuts'])} cut, {sum(1 for s in st if 'stone' in ' '.join(s['limited'].values()))} limited by a neighbour, "
              f"min gap {info['min_gap_m']} m, extra pen {info['extra_penetration_m'] * 100:.1f} cm", flush=True)
    fa0 = np.concatenate([m[0] for m in acc])
    fa1 = np.concatenate([m[1] for m in acc])
    la1 = np.concatenate([m[2] for m in acc])
    total = dict(landings=int(len(fa1)),
                 foreaft_before=dict(median=round(float(np.median(fa0)), 4), p10=round(float(np.percentile(fa0, 10)), 4)),
                 foreaft_after=dict(median=round(float(np.median(fa1)), 4), p10=round(float(np.percentile(fa1, 10)), 4),
                                    below_margin=round(float(np.mean(fa1 < args.margin - 1e-3)), 4), below_10cm=round(float(np.mean(fa1 < 0.10)), 4)),
                 lateral=dict(median=round(float(np.median(la1)), 4), p10=round(float(np.percentile(la1, 10)), 4)))
    print("TOTAL", yaml.safe_dump(total, sort_keys=False, default_flow_style=True).strip())
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump({**meta, "terrains": keep_t, "motion_files": keep_m}, f, sort_keys=False)
    with open(out / "stepstones_foreaft.yaml", "w") as f:
        yaml.safe_dump(dict(source=str(data), args={k: str(v) for k, v in vars(args).items()}, total=total, problems=problems, clips=report), f, sort_keys=False)
    for name in ("human_feet.npz", "repair.yaml", "stepstones_pit.yaml", "stepstones_grow.yaml", "stepstones_rect.yaml"):
        if (data / name).exists():
            shutil.copy(data / name, out / name)
    for p in problems:
        print("PROBLEM", p)


if __name__ == "__main__":
    main()

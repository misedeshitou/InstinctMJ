"""Make every stone of a stepping-stone pit dataset one rectangle and grow it by ``--scale`` in area, the motions unchanged.

    python -m instinct_mj.scripts.acp.stepstones_rect --data <stepstones grow dataset, e.g. acp_motions_rp1_stepstones_v10> --out <dir> [--scale 1.2]

Per clip (the platforms and the pit floor stay):

1. Stones = the boxes standing on the pit floor. Boxes that touch or overlap (in xy) are one stone: fitting left some stones as a stanced box with
   a narrow, mostly lower strip beside it (an L / T / stepped outline). Such a stone becomes the bounding rectangle of its boxes, at the top of
   its stanced box (the highest one if several / none are stanced). Its area only grows.
2. Every stone grows to ``--scale`` x its (merged) area, centred on it: both sides by sqrt(scale) first, and a stone blocked on one axis grows
   longer on the other. It never gets smaller than the merged rectangle. Two stones stay at least ``--gap`` apart (edge to edge; stones already
   closer stay as close), split half way between them along the axis they are more apart on; a stone keeps its current distance to the
   start / end platform if that is below ``--gap``.
3. Clearance (as ``stepstones_grow``): every frame of the reference is posed and the signed distance of every collision geom of the robot to every
   stone is measured (``mj_geomDistance``). A stone that the reference now enters, at a point outside the boxes it was made of, deeper than
   ``--pen`` past what it entered those boxes, loses the side facing that point (``--clear`` beyond it), the cheapest side that keeps the merged
   rectangle. A point over the merged rectangle itself (a raised strip) cannot be cut away: it is reported.

``<out>/stepstones_rect.yaml`` records per stone the boxes it was made of, the old / merged / new size and what limited it.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import yaml

from instinct_mj.scripts.acp.beam_to_train import box, write_stl
from instinct_mj.scripts.acp.stepstones_grow import Robot, axis_gap, bounds, cut, place, required_boxes


def groups(B: np.ndarray) -> list[list[int]]:
    """Boxes [x0, x1, y0, y1, ...] that touch or overlap in xy, as connected groups."""
    par = list(range(len(B)))

    def root(i: int) -> int:
        while par[i] != i:
            i = par[i]
        return i

    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            if max(axis_gap(B[i], B[j], 0), axis_gap(B[i], B[j], 1)) <= 1e-4:
                par[root(i)] = root(j)
    out: dict[int, list[int]] = {}
    for i in range(len(B)):
        out.setdefault(root(i), []).append(i)
    return list(out.values())


def gap(a: np.ndarray, b: np.ndarray) -> float:
    return max(axis_gap(a, b, 0), axis_gap(a, b, 1))


def resolve(base: np.ndarray, lim: np.ndarray, args) -> np.ndarray:
    """Grow every stone to --scale x its base area within its limits; split stones closer than --gap (or than their base gap)."""
    G = len(base)
    B = base.copy()
    k = float(np.sqrt(args.scale))
    area = (base[:, 1] - base[:, 0]) * (base[:, 3] - base[:, 2]) * args.scale

    def put(j: int, ax: int, length: float) -> None:
        B[j, 2 * ax: 2 * ax + 2] = place(tuple(base[j, 2 * ax: 2 * ax + 2]), length, tuple(lim[j, 2 * ax: 2 * ax + 2]))

    for _ in range(50):
        for j in range(G):
            put(j, 0, k * (base[j, 1] - base[j, 0]))
            put(j, 1, k * (base[j, 3] - base[j, 2]))
            for ax in (0, 1, 0):
                lx, ly = B[j, 1] - B[j, 0], B[j, 3] - B[j, 2]
                if lx * ly < area[j] - 1e-9:
                    put(j, ax, area[j] / (ly if ax == 0 else lx))
        changed = False
        for i in range(G):
            for j in range(i + 1, G):
                g = min(args.gap, gap(base[i], base[j]))
                if gap(B[i], B[j]) >= g - 1e-9:
                    continue
                ax = int(axis_gap(base[i], base[j], 1) > axis_gap(base[i], base[j], 0))
                a, b = (i, j) if base[i, 2 * ax] + base[i, 2 * ax + 1] < base[j, 2 * ax] + base[j, 2 * ax + 1] else (j, i)
                mid = (base[a, 2 * ax + 1] + base[b, 2 * ax]) / 2
                hi_a = min(lim[a, 2 * ax + 1], max(mid - g / 2, base[a, 2 * ax + 1]))
                lo_b = max(lim[b, 2 * ax], min(mid + g / 2, base[b, 2 * ax]))
                if hi_a < lim[a, 2 * ax + 1] - 1e-9 or lo_b > lim[b, 2 * ax] + 1e-9:
                    lim[a, 2 * ax + 1], lim[b, 2 * ax] = hi_a, lo_b
                    changed = True
        if not changed:
            return B
    raise SystemExit("stone split did not settle")


def rect_clip(name: str, geoms: list[dict], mo: dict, con, args, problems: list) -> tuple[list[dict], dict]:
    bb = [bounds(g) for g in geoms]
    zp = min(b[5] for b in bb)  # pit floor top
    si = [i for i, b in enumerate(bb) if abs(b[4] - zp) < 1e-4 and b[1] - b[0] < 2 and b[3] - b[2] < 2]
    if not si:
        raise SystemExit(f"{name}: no stones on a pit floor (not a stepstones_pit terrain?)")
    plat = [bb[i] for i in range(len(bb)) if i not in si and bb[i][5] > zp + 0.1]
    old = np.array([bb[i] for i in si])
    S = len(old)
    rob_old = Robot(S)
    cols = [list(mo["joint_names"]).index(n) for n in rob_old.joints]
    _, n_st = required_boxes(rob_old, mo, cols, con, old, args)
    z_max = float(old[:, 5].max()) + 0.05
    rob_old.set_stones(old)
    d_old, _ = rob_old.distances(mo, cols, z_max)  # baseline: the reference against the old boxes

    grp = groups(old)
    G = len(grp)
    M = np.zeros((G, 6))
    for g, members in enumerate(grp):
        sub = old[members]
        st = [i for i in members if n_st[i] > 0]
        tops = sorted({round(float(old[i, 5]), 3) for i in st})
        if len(tops) > 1 and tops[-1] - tops[0] > 0.01:
            problems.append(f"{name}: stone {g} (boxes {members}) has stances at heights {tops}: merged at the highest")
        top = max(old[i, 5] for i in (st or members))
        M[g] = [sub[:, 0].min(), sub[:, 1].max(), sub[:, 2].min(), sub[:, 3].max(), zp, top]
    base = M[:, :4].copy()
    allowed = np.stack([np.minimum(d_old[:, m].min(1), 0.0) for m in grp], 1) - args.pen

    lim = np.tile([-np.inf, np.inf, -np.inf, np.inf], (G, 1)).astype(float)
    for j in range(G):  # platforms: keep the current distance if below --gap
        for p in plat:
            if axis_gap(base[j], p, 1) > 0:
                continue
            if p[1] <= base[j, 0] + 1e-9:
                lim[j, 0] = max(lim[j, 0], p[1] + min(args.gap, base[j, 0] - p[1]))
            elif p[0] >= base[j, 1] - 1e-9:
                lim[j, 1] = min(lim[j, 1], p[0] - min(args.gap, p[0] - base[j, 1]))
    rob = Robot(G)
    cuts: list[list] = [[] for _ in range(G)]
    merge_pen: dict[int, float] = {}
    for it in range(40):
        B = resolve(base, lim, args)
        B6 = np.concatenate([B, M[:, 4:]], axis=1)
        rob.set_stones(B6)
        dist, wit = rob.distances(mo, cols, z_max)
        # only points outside the boxes the stone was made of count (a point inside one was already in the stone)
        inside = np.zeros(dist.shape, bool)
        for g, members in enumerate(grp):
            for i in members:
                o = old[i]
                inside[:, g] |= np.all((wit[:, g, :2] >= o[0:4:2] - 1e-3) & (wit[:, g, :2] <= o[1:4:2] + 1e-3), axis=-1)
        bad = (dist < allowed) & ~inside
        in_base = np.all((wit[:, :, :2] >= base[None, :, 0:4:2] - 1e-3) & (wit[:, :, :2] <= base[None, :, 1:4:2] + 1e-3), axis=-1)
        for g in np.nonzero((bad & in_base).any(0))[0]:  # over the merged rectangle: cannot cut, report
            merge_pen[int(g)] = round(float(-(dist[:, g] - allowed[:, g] - args.pen)[bad[:, g] & in_base[:, g]].max()), 4)
        bad &= ~in_base
        if not bad.any():
            break
        for g in np.nonzero(bad.any(0))[0]:
            f = int(np.argmin(np.where(bad[:, g], dist[:, g] - allowed[:, g], np.inf)))
            c = cut(B[g], base[g], wit[f, g], args.clear) or cut(B[g], base[g], wit[f, g], 0.0005)
            if c is None:
                raise SystemExit(f"{name}: stone {g} cannot be cleared for frame {f}")
            k, v = c
            lim[g, k] = min(lim[g, k], v) if k % 2 else max(lim[g, k], v)
            cuts[g].append(dict(frame=f, side=["x0", "x1", "y0", "y1"][k], at=round(float(v), 4), depth=round(float(-dist[f, g]), 4)))
    else:
        raise SystemExit(f"{name}: clearance did not settle")
    for g, d in merge_pen.items():
        problems.append(f"{name}: stone {g} (boxes {grp[g]}): the reference enters the merged rectangle {d * 100:.1f} cm deeper than the old boxes")
    new = [g for i, g in enumerate(geoms) if i not in si] + [box(*b) for b in B6]

    def sz(b: np.ndarray) -> list[float]:
        return [round(float(b[1] - b[0]), 3), round(float(b[3] - b[2]), 3)]

    stones = []
    for g, members in enumerate(grp):
        a_base = (base[g, 1] - base[g, 0]) * (base[g, 3] - base[g, 2])
        a_new = (B[g, 1] - B[g, 0]) * (B[g, 3] - B[g, 2])
        stones.append(dict(boxes=[dict(size=sz(old[i]), top=round(float(old[i, 5]), 4), stances=int(n_st[i])) for i in members],
                           merged=sz(base[g]), new=sz(B[g]), top=round(float(M[g, 5]), 4), area_ratio=round(float(a_new / a_base), 3),
                           cuts=cuts[g], short=bool(a_new < args.scale * a_base * 0.999), merge_extra_penetration_m=merge_pen.get(g, 0.0)))
    gaps = [gap(B[i], B[j]) for i in range(G) for j in range(i + 1, G)]
    for i in range(G):
        for j in range(i + 1, G):
            if gap(B[i], B[j]) < min(args.gap, gap(base[i], base[j])) - 1e-6:
                raise SystemExit(f"{name}: stones {i}, {j} closer than allowed")
    worst = float(np.where(~inside & ~in_base, np.minimum(dist, 0) - np.minimum(allowed + args.pen, 0), 0.0).min())
    info = dict(stones=stones, merged=sum(len(m) > 1 for m in grp), extra_penetration_m=round(-worst, 4),
                min_gap_m=round(float(min(gaps)), 3) if gaps else None, iterations=it + 1)
    return new, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=1.2, help="area factor of every (merged) stone")
    ap.add_argument("--gap", type=float, default=0.20, help="m: smallest edge-to-edge gap between two grown stones (closer stones stay as close)")
    ap.add_argument("--margin", type=float, default=0.03, help="m: a stance is on a box within its footprint + margin")
    ap.add_argument("--top-band", type=float, default=0.03, help="m: stance / foot parts within this of the box top belong to it")
    ap.add_argument("--pen", type=float, default=0.005, help="m: allowed extra penetration of the reference into a grown stone")
    ap.add_argument("--clear", type=float, default=0.02, help="m: a cut side ends this far from the point it clears")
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
    report, problems, keep_m, keep_t = {}, [], [], []
    for e in meta["motion_files"]:
        name = Path(e["motion_file"]).stem
        if only and name not in only:
            continue
        t = terr[e["terrain_id"]]
        geoms = yaml.safe_load(open(data / t["terrain_geoms"]))
        mo = dict(np.load(data / e["motion_file"]))
        con = np.load(data / (e["motion_file"][:-4] + ".contacts.npz"))
        new, info = rect_clip(name, geoms, mo, con, args, problems)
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
        r = [s["area_ratio"] for s in st]
        print(f"{name}: {len(st)} stones ({info['merged']} merged), area x{min(r):.2f}-{max(r):.2f}, {sum(1 for s in st if s['cuts'])} cut, "
              f"{sum(s['short'] for s in st)} below x{args.scale}, min gap {info['min_gap_m']} m, extra pen {info['extra_penetration_m'] * 100:.1f} cm, "
              f"{info['iterations']} it", flush=True)
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump({**meta, "terrains": keep_t, "motion_files": keep_m}, f, sort_keys=False)
    with open(out / "stepstones_rect.yaml", "w") as f:
        yaml.safe_dump(dict(source=str(data), args={k: str(v) for k, v in vars(args).items()}, problems=problems, clips=report), f, sort_keys=False)
    for name in ("human_feet.npz", "repair.yaml", "stepstones_pit.yaml", "stepstones_grow.yaml"):
        if (data / name).exists():
            shutil.copy(data / name, out / name)
    for p in problems:
        print("PROBLEM", p)


if __name__ == "__main__":
    main()

"""Grow the stones of a stepping-stone pit dataset (``stepstones_pit``) to at least two RP1 feet, the motions unchanged.

    python -m instinct_mj.scripts.acp.stepstones_grow --data <stepstones pit dataset> --out <dir> [--x 0.25 --y 0.18 --gap 0.20]

An RP1 foot (its collision capsules) is 0.23 m x 0.08 m, the stones of the AMASS stepping-stone clips are 0.04-0.26 m x 0.02-0.14 m (median 0.20 x 0.08).
Per clip (the platforms and the pit floor stay):

1. Stones = the boxes standing on the pit floor. Foot stances = the contact runs of the sidecar (bridged over 3 frames, at least 4 frames) whose mean
   contact point is within the stone footprint + ``--margin`` and whose median contact height is within ``--top-band`` of its top.
2. Required box of a stone = its footprint united with the xy extent of the foot capsules of its stances that are within ``--top-band`` of its top
   (heel / toe while the foot rolls). It gives way only to a split (3.) or a clearance cut (4.), never below the old footprint.
3. Target: at least ``--x`` (fore-aft) x ``--y`` (lateral) and ``--area`` (two RP1 feet), centred on the required box. Two stones closer than
   ``--gap`` (edge to edge) are split along the axis their old footprints are more apart on, half way between them: never into an old
   footprint (old stones closer than that stay as close), but into the stance feet around it if needed (a toe / heel then overhangs the
   edge, as on the old stone). A stone blocked on one side grows to the other; one cut short on one axis grows longer on the other to keep --area.
4. Clearance: every frame of the reference is posed and the signed distance of every collision geom of the robot to every stone is measured
   (``mj_geomDistance``). A stone that the reference now enters, at a point over its grown part, deeper than ``--pen`` past what it entered the
   original stone (a swing foot over a grown corner, a foot on a platform or a lower stone beside a grown higher one) loses the side facing that
   point (``--clear`` beyond it), the cheapest side that keeps the required box; if only a cut into the stance area grown around the old footprint
   clears it, that area is given up on that side (down to the old footprint, the point at least 0.5 mm outside). Repeated until no such frame is
   left; a stone that cannot be cleared keeps its old footprint (reported).

The motions and sidecars are linked unchanged; every stone keeps its height and its old footprint. ``<out>/stepstones_grow.yaml`` records per stone
the old / new size and what limited it.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
from instinct_mj.scripts.acp.beam_onoff import runs
from instinct_mj.scripts.acp.beam_to_train import box, write_stl

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
CONTACT_FEET = ("left_foot", "right_foot")


def bounds(g: dict) -> np.ndarray:
    """Box geom -> [x0, x1, y0, y1, z0, z1]."""
    p, s = np.asarray(g["pos"], float), np.asarray(g["size"], float)
    return np.array([p[0] - s[0], p[0] + s[0], p[1] - s[1], p[1] + s[1], p[2] - s[2], p[2] + s[2]])


def axis_gap(a: np.ndarray, b: np.ndarray, ax: int) -> float:
    """Edge-to-edge distance of two [x0, x1, y0, y1] rectangles along axis ax (negative: they overlap on it)."""
    return max(a[2 * ax], b[2 * ax]) - min(a[2 * ax + 1], b[2 * ax + 1])


def place(req: tuple[float, float], length: float, lim: tuple[float, float]) -> tuple[float, float]:
    """Interval of ``length`` (at least the required one) centred on ``req``, shifted / cut to stay within ``lim`` but never cut into ``req``."""
    lo, hi = req
    c, half = (lo + hi) / 2, max(length, hi - lo) / 2
    a, b = c - half, c + half
    if a < lim[0]:
        a, b = lim[0], b + (lim[0] - a)
    if b > lim[1]:
        a, b = a - (b - lim[1]), lim[1]
    return min(max(a, lim[0]), lo), max(min(b, lim[1]), hi)


class Robot:
    """RP1 with the stone boxes of a clip as extra (non-colliding) world geoms whose sizes can be changed in place."""

    def __init__(self, n_stones: int) -> None:
        spec = get_acp_rp1_spec()
        for i in range(n_stones):
            spec.worldbody.add_geom(name=f"stone{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], contype=0, conaffinity=0)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.stone_ids = [m.geom(f"stone{i}").id for i in range(n_stones)]
        self.centres = [np.zeros(3) for _ in range(n_stones)]
        self.coll = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] != 0]
        self.feet = [[g for g in self.coll if m.body(m.geom_bodyid[g]).name == b] for b in FOOT_BODIES]
        self.joints = [m.joint(j).name for j in range(1, m.njnt)]

    def set_stones(self, B: np.ndarray) -> None:
        for gid, b in zip(self.stone_ids, B):
            c, s = (b[0::2] + b[1::2]) / 2, (b[1::2] - b[0::2]) / 2
            self.m.geom_pos[gid], self.m.geom_size[gid] = c, s
            self.m.geom_rbound[gid] = float(np.linalg.norm(s))
            self.m.geom_aabb[gid] = np.concatenate([np.zeros(3), s])
        self.centres = [(b[0::2] + b[1::2]) / 2 for b in B]
        self.place_stones()

    def place_stones(self) -> None:
        """mj_kinematics leaves the world-body geoms where the compiled model put them (the origin), not at geom_pos: set their pose."""
        for gid, c in zip(self.stone_ids, self.centres):
            self.d.geom_xpos[gid], self.d.geom_xmat[gid] = c, np.eye(3).ravel()

    def pose(self, mo: dict, cols: list[int], f: int) -> None:
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = mo["base_pos_w"][f], mo["base_quat_w"][f], mo["joint_pos"][f, cols]
        mujoco.mj_kinematics(self.m, self.d)
        self.place_stones()

    def foot_low_xy(self, k: int, z_top: float, band: float) -> np.ndarray | None:
        """xy extent [x0, x1, y0, y1] of the capsule parts of foot k within ``band`` of ``z_top`` (None: no part that low)."""
        m, d = self.m, self.d
        pts = []
        for g in self.feet[k]:
            c, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            ends = (c + R[:, 2] * s[1], c - R[:, 2] * s[1]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else (c,)
            r = s[0]
            for e in ends:
                if e[2] - r < z_top + band:
                    pts += [e[:2] - r, e[:2] + r]
        if not pts:
            return None
        p = np.array(pts)
        return np.array([p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()])

    def distances(self, mo: dict, cols: list[int], z_max: float) -> tuple[np.ndarray, np.ndarray]:
        """Per frame and stone: the smallest signed distance of the robot collision geoms (T, S) and its witness point on the robot (T, S, 3)."""
        T, S = len(mo["joint_pos"]), len(self.stone_ids)
        dist, wit, ft = np.full((T, S), 1.0), np.zeros((T, S, 3)), np.zeros(6)
        for f in range(T):
            self.pose(mo, cols, f)
            low = [g for g in self.coll if self.d.geom_xpos[g][2] - self.m.geom_rbound[g] < z_max]
            for j, sid in enumerate(self.stone_ids):
                for g in low:
                    v = mujoco.mj_geomDistance(self.m, self.d, g, sid, 0.2, ft)
                    if v < dist[f, j]:
                        dist[f, j], wit[f, j] = v, ft[:3]
        return dist, wit


def resolve(req: np.ndarray, old: np.ndarray, B: np.ndarray, lim: np.ndarray, args) -> np.ndarray:
    """Grow every stone to the target within its limits; split stones closer than --gap along the axis they are more apart on.
    A stone cut short on one axis grows longer on the other to keep --area."""
    S = len(req)

    def put(j: int, ax: int, length: float) -> None:
        B[j, 2 * ax: 2 * ax + 2] = place(tuple(req[j, 2 * ax: 2 * ax + 2]), length, tuple(lim[j, 2 * ax: 2 * ax + 2]))

    for _ in range(50):
        for j in range(S):
            put(j, 0, args.x)
            put(j, 1, args.y)
            for ax in (0, 1, 0):  # area: the longer side first, then the other one
                lx, ly = B[j, 1] - B[j, 0], B[j, 3] - B[j, 2]
                if lx * ly < args.area - 1e-9:
                    put(j, ax, args.area / (ly if ax == 0 else lx))
        changed = False
        for i in range(S):
            for j in range(i + 1, S):
                if max(axis_gap(B[i], B[j], 0), axis_gap(B[i], B[j], 1)) >= args.gap - 1e-9:
                    continue
                # split along the axis the old stones are more apart on, half way between them; never into an old footprint (old stones
                # closer than --gap stay as close), but into the stance feet around it if needed (a toe / heel then overhangs, as on the old stones)
                ax = int(axis_gap(old[i], old[j], 1) > axis_gap(old[i], old[j], 0))
                a, b = (i, j) if old[i, 2 * ax] + old[i, 2 * ax + 1] < old[j, 2 * ax] + old[j, 2 * ax + 1] else (j, i)  # a below b on the axis
                mid = (old[a, 2 * ax + 1] + old[b, 2 * ax]) / 2
                hi_a = min(lim[a, 2 * ax + 1], max(mid - args.gap / 2, old[a, 2 * ax + 1]))
                lo_b = max(lim[b, 2 * ax], min(mid + args.gap / 2, old[b, 2 * ax]))
                if hi_a < lim[a, 2 * ax + 1] - 1e-9 or lo_b > lim[b, 2 * ax] + 1e-9:
                    lim[a, 2 * ax + 1], lim[b, 2 * ax] = hi_a, lo_b
                    req[a, 2 * ax + 1] = min(req[a, 2 * ax + 1], hi_a)
                    req[b, 2 * ax] = max(req[b, 2 * ax], lo_b)
                    changed = True
        if not changed:
            return B
    raise SystemExit("stone split did not settle")


def cut(b: np.ndarray, r: np.ndarray, w: np.ndarray, clear: float) -> tuple[int, float] | None:
    """Cheapest side of box b (xy) to move so that the point w is ``clear`` outside it, keeping the required box r: (bound index, new value)."""
    best = None
    for k in range(4):
        ax, hi = k // 2, k % 2
        v = w[ax] - clear if hi else w[ax] + clear
        if (hi and v < r[k]) or (not hi and v > r[k]):
            continue  # would cut into the required box
        if (hi and v >= b[k]) or (not hi and v <= b[k]):
            continue  # that side is not between the point and the box
        other = b[3] - b[2] if ax == 0 else b[1] - b[0]
        lost = abs(b[k] - v) * other
        if best is None or lost < best[2]:
            best = (k, v, lost)
    return None if best is None else best[:2]


def required_boxes(rob: Robot, mo: dict, cols: list[int], con, old: np.ndarray, args) -> tuple[np.ndarray, np.ndarray]:
    """Footprint of each stone united with the low foot parts of its stances; number of stances per stone."""
    tops = old[:, 5]
    req = old[:, :4].copy()
    n_st = np.zeros(len(old), int)
    bodies = [str(b) for b in con["body_names"]]
    c, h = (old[:, 0:4:2] + old[:, 1:4:2]) / 2, (old[:, 1:4:2] - old[:, 0:4:2]) / 2
    for k, body in enumerate(CONTACT_FEET):
        fi = bodies.index(body)
        for a, b in runs(con["contact_flag"][:, fi], max_gap=3, min_len=4):
            pts = con["contact_pos_w"][a:b, fi]
            xy, zc = pts[:, :2].mean(0), float(np.median(pts[:, 2]))
            on = [j for j in range(len(old)) if np.all(np.abs(xy - c[j]) <= h[j] + args.margin) and abs(zc - tops[j]) < args.top_band]
            if not on:
                continue
            j = on[0]
            n_st[j] += 1
            for f in range(a, b):
                rob.pose(mo, cols, f)
                ext = rob.foot_low_xy(k, tops[j], args.top_band)
                if ext is not None:
                    req[j] = [min(req[j, 0], ext[0]), max(req[j, 1], ext[1]), min(req[j, 2], ext[2]), max(req[j, 3], ext[3])]
    return req, n_st


def grow_clip(name: str, geoms: list[dict], mo: dict, con, args, problems: list) -> tuple[list[dict], dict]:
    bb = [bounds(g) for g in geoms]
    zp = min(b[5] for b in bb)  # pit floor top
    si = [i for i, b in enumerate(bb) if abs(b[4] - zp) < 1e-4 and b[1] - b[0] < 2 and b[3] - b[2] < 2]
    if not si:
        raise SystemExit(f"{name}: no stones on a pit floor (not a stepstones_pit terrain?)")
    S = len(si)
    old = np.array([bb[i] for i in si])
    rob = Robot(S)
    cols = [list(mo["joint_names"]).index(n) for n in rob.joints]
    req, n_st = required_boxes(rob, mo, cols, con, old, args)
    z_max = float(old[:, 5].max()) + 0.05
    rob.set_stones(old)
    d0, _ = rob.distances(mo, cols, z_max)  # baseline: the reference against the old stones
    allowed = np.minimum(d0, 0.0) - args.pen
    lim = np.tile([-np.inf, np.inf, -np.inf, np.inf], (S, 1)).astype(float)
    cuts: list[list] = [[] for _ in range(S)]
    stuck: set[int] = set()
    for it in range(40):
        B = resolve(req, old, old[:, :4].copy(), lim, args)
        for j in stuck:  # an unclearable stone keeps its old footprint
            B[j] = old[j, :4]
        B6 = np.concatenate([B, old[:, 4:]], axis=1)
        rob.set_stones(B6)
        dist, wit = rob.distances(mo, cols, z_max)
        # a robot point inside the old footprint was already in the stone (its signed distance grows with the box although it sits
        # equally deep under the top): only points over the grown part count
        new_part = np.any((wit[:, :, :2] < old[None, :, 0:4:2] - 1e-3) | (wit[:, :, :2] > old[None, :, 1:4:2] + 1e-3), axis=-1)
        bad = (dist < allowed) & new_part
        bad[:, sorted(stuck)] = False
        if not bad.any():
            break
        for j in np.nonzero(bad.any(0))[0]:
            f = int(np.argmin(np.where(bad[:, j], dist[:, j] - allowed[:, j], np.inf)))
            c = cut(B[j], req[j], wit[f, j], args.clear)
            if c is None:  # the point is over the stance area grown around the old footprint: give that up, keep the old footprint
                c = cut(B[j], old[j, :4], wit[f, j], args.clear) or cut(B[j], old[j, :4], wit[f, j], 0.0005)  # (a point within --clear of the old edge)
                if c is not None:
                    k, v = c
                    req[j, k] = v  # the required box shrinks to the cut on that side
            if c is None:
                stuck.add(int(j))
                problems.append(f"{name}: stone {j} cannot be cleared for frame {f} (depth {-dist[f, j]:.3f} m): keeps its old size")
                continue
            k, v = c
            lim[j, k] = min(lim[j, k], v) if k % 2 else max(lim[j, k], v)
            cuts[j].append(dict(frame=f, side=["x0", "x1", "y0", "y1"][k], at=round(float(v), 4), depth=round(float(-dist[f, j]), 4)))
    else:
        raise SystemExit(f"{name}: clearance did not settle")
    new = [g for i, g in enumerate(geoms) if i not in si] + [box(*b) for b in B6]
    stones = []
    for j, b in enumerate(B6):
        sz = (b[1] - b[0], b[3] - b[2])
        stones.append(dict(old=[round(float(old[j, 1] - old[j, 0]), 3), round(float(old[j, 3] - old[j, 2]), 3)], new=[round(float(s), 3) for s in sz],
                           top=round(float(old[j, 5]), 4), stances=int(n_st[j]), cuts=cuts[j], kept_old=j in stuck,
                           short=bool(sz[0] * sz[1] < args.area - 1e-4)))
    # smallest gap between grown stones whose old stones were at least --gap apart (old stones that touch, e.g. one stone split in two boxes, stay touching)
    gaps = [max(axis_gap(B[i], B[j], 0), axis_gap(B[i], B[j], 1)) for i in range(S) for j in range(i + 1, S)
            if max(axis_gap(old[i], old[j], 0), axis_gap(old[i], old[j], 1)) >= args.gap]
    worst = float(np.where(new_part, np.minimum(dist, 0) - np.minimum(d0, 0), 0.0).min())
    info = dict(stones=stones, extra_penetration_m=round(-worst, 4), min_gap_m=round(float(min(gaps)), 3) if gaps else None, iterations=it + 1)
    return new, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--x", type=float, default=0.25, help="m: smallest stone length (fore-aft); an RP1 foot is 0.23 m long")
    ap.add_argument("--y", type=float, default=0.18, help="m: smallest stone width (lateral); two RP1 feet side by side are 0.16 m")
    ap.add_argument("--area", type=float, default=2 * 0.23 * 0.08, help="m2: smallest stone area (default two RP1 feet); a stone cut short on one axis grows on the other")
    ap.add_argument("--gap", type=float, default=0.20, help="m: smallest edge-to-edge gap between two grown stones (closer old stones stay as close)")
    ap.add_argument("--margin", type=float, default=0.03, help="m: a stance is on a stone within its footprint + margin")
    ap.add_argument("--top-band", type=float, default=0.03, help="m: stance / foot parts within this of the stone top belong to it")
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
        new, info = grow_clip(name, geoms, mo, con, args, problems)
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
        print(f"{name}: {len(st)} stones, {sum(1 for s in st if s['cuts'])} cut, {sum(s['short'] for s in st)} below target, "
              f"min gap {info['min_gap_m']} m, extra pen {info['extra_penetration_m'] * 100:.1f} cm, {info['iterations']} it", flush=True)
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump({**meta, "terrains": keep_t, "motion_files": keep_m}, f, sort_keys=False)
    with open(out / "stepstones_grow.yaml", "w") as f:
        yaml.safe_dump(dict(source=str(data), args={k: str(v) for k, v in vars(args).items()}, problems=problems, clips=report), f, sort_keys=False)
    for name in ("human_feet.npz", "repair.yaml", "stepstones_pit.yaml"):
        if (data / name).exists():
            shutil.copy(data / name, out / name)
    for p in problems:
        print("PROBLEM", p)


if __name__ == "__main__":
    main()

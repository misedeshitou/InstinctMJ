"""Enlarge the stones of a stepping-stone (梅花桩) dataset toward a footprint of 2 RP1 foot lengths x 3 foot widths; the motions stay unchanged.

    python -m instinct_mj.scripts.acp.stepstones_resize --data <stepstones dataset> --out <dir> [--length-feet 2] [--width-feet 3]
    python -m instinct_mj.scripts.acp.label_contacts --dataset <dir> --robot rp1 --overwrite --workers 8   # the stones changed
    python -m instinct_mj.scripts.acp.stepstones_pit --data <dir> --out <pit dataset>

The stones of the stepstones datasets (``acp_motions_rp1_stepstones_v*``: a ground slab and the stones as axis-aligned boxes on it, the
clips walk along +x) were rebuilt from the human footholds and are mostly smaller than the RP1 foot (0.23 x 0.08 m collision footprint):
6-24 cm long, 4-10 cm wide, the robot's toe / heel hangs over the edges. The footholds of the clips are too close together for stones of
the full target size (left / right footholds 10-20 cm apart sideways, 35-45 cm along x), so every stone grows only as far as it can:

1. Stones: the boxes of the terrain other than the ground slab (the largest one); boxes that touch (<= 1 cm apart) with the same top
   (<= 1.5 cm) are one stone (its bounding box). Stances: the foot contacts of the sidecar (``.contacts.npz``, runs bridged over 3
   frames, at least 4 frames), each on the stone under its mean contact point (footprint + ``--margin``) above half the stone height,
   as in ``stepstones_pit``.
2. Core of a stone (never cut): its old footprint and every foot point of a stance on it that is at the stone top (bottom within
   ``--support-tol``), + ``--core-margin``. Foot points: the RP1 foot collision capsules sampled every ~3.5 cm (7 points per capsule).
3. Target: a ``length-feet`` x ``width-feet`` foot box (foot = the extent of the foot collision geoms) centred on the mean foot centre
   of the stances on the stone (on the old footprint for a stone nobody steps on), grown to contain the core.
4. Cuts, in this order, each side moved only as far as needed and never into the core:
   - every foot point of any frame below the stone top by more than ``--pen-tol`` (a swing foot passing low, a ground stance next
     to the stone, a toe dipping beside it) must stay outside the box (+ the capsule radius): the side with the least area lost is cut;
   - stones closer than ``--gap`` are split along x or y, whichever loses less area, at the middle of their overlap (clamped to the cores).
   A point inside the core (it penetrated the old stone already, or a foot standing half on the stone) or two cores closer than the
   gap are reported and left as they are.
5. Check per clip: the deepest foot penetration of the old and the new terrain (every frame, every foot point) and the share of the
   stance points at the stone top that the stone carries (old -> new).

Boxes keep the layout of the input (stone boxes from the ground top to the stone top, the same ground slab); ``<out>/stepstones_resize.yaml``
records per clip every stone old -> new, the cuts and the checks. The motions are copied unchanged; the sidecars are copied and must be
relabelled (``label_contacts``, the contact positions depend on the terrain).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.rl.acp.robot_profile import get_profile
from instinct_mj.scripts.acp.beam_onoff import FEET, runs
from instinct_mj.scripts.acp.beam_to_train import box, write_stl
from instinct_mj.scripts.acp.stepstones_pit import boxes_of


class FootPoints:
    """RP1 foot collision capsules as sample points: world positions per frame, radius, the foot size and centre in the foot frame."""

    def __init__(self, names: list[str]) -> None:
        m = self.model = get_profile("rp1").get_spec().compile()
        self.data = mujoco.MjData(m)
        joints = [i for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
        self.adr = np.array([m.jnt_qposadr[i] for i in joints])
        self.cols = np.array([names.index(m.joint(i).name) for i in joints])
        self.feet = [m.body(b).id for b in FEET]
        loc, rad = [], []
        for g in np.nonzero(m.geom_bodyid == self.feet[0])[0]:
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                raise SystemExit(f"foot collision geom {m.geom(g).name} is not a capsule")
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            for s in np.linspace(-1, 1, 7):
                loc.append(m.geom_pos[g] + R.reshape(3, 3)[:, 2] * s * m.geom_size[g][1])
                rad.append(m.geom_size[g][0])
        for b in self.feet[1:]:  # the right foot has the same geoms (checked here)
            n = sum(1 for g in np.nonzero(m.geom_bodyid == b)[0] if m.geom_contype[g] or m.geom_conaffinity[g])
            if n * 7 != len(loc):
                raise SystemExit("left and right foot collision geoms differ")
        self.loc, self.rad = np.array(loc), np.array(rad)
        lo, hi = (self.loc - self.rad[:, None]).min(0), (self.loc + self.rad[:, None]).max(0)
        self.length, self.width = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        self.centre = (lo + hi) / 2

    def run(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Q (T, 7 + J) [pos, quat wxyz, joints in ``names`` order] -> foot points (T, 2, N, 3), foot centres (T, 2, 3)."""
        m, d = self.model, self.data
        P = np.zeros((len(Q), 2, len(self.loc), 3))
        C = np.zeros((len(Q), 2, 3))
        for t, q in enumerate(Q):
            d.qpos[:7] = q[:7]
            d.qpos[self.adr] = q[7:][self.cols]
            mujoco.mj_kinematics(m, d)
            for k, b in enumerate(self.feet):
                R = d.xmat[b].reshape(3, 3)
                P[t, k] = d.xpos[b] + self.loc @ R.T
                C[t, k] = d.xpos[b] + R @ self.centre
        return P, C


def area(r: np.ndarray) -> float:
    return float(max(r[1] - r[0], 0) * max(r[3] - r[2], 0))


def inside(r: np.ndarray, xy: np.ndarray, pad: np.ndarray) -> np.ndarray:
    """Points xy (N, 2) within rectangle r [x0, x1, y0, y1] grown by pad (N,)."""
    return (xy[:, 0] > r[0] - pad) & (xy[:, 0] < r[1] + pad) & (xy[:, 1] > r[2] - pad) & (xy[:, 1] < r[3] + pad)


def top_at(rects: list[np.ndarray], tops: list[float], xy: np.ndarray, floor: float) -> np.ndarray:
    """Terrain top over the points xy (N, 2): the highest rectangle containing them, else ``floor``."""
    out = np.full(len(xy), floor)
    for r, z in zip(rects, tops):
        hit = inside(r, xy, np.zeros(len(xy)))
        out[hit] = np.maximum(out[hit], z)
    return out


def resize_clip(old: list, P: np.ndarray, C: np.ndarray, rad: np.ndarray, con: dict, fp: FootPoints, args) -> tuple[list[dict], dict]:
    gi = int(np.argmax([s[0] * s[1] for _, s in old]))
    gp, gs = old[gi]
    gz = float(gp[2] + gs[2])
    stones = [b for i, b in enumerate(old) if i != gi]
    # 1. stones = groups of touching boxes with the same top
    par = list(range(len(stones)))

    def root(i: int) -> int:
        while par[i] != i:
            i = par[i]
        return i

    for i in range(len(stones)):
        for j in range(i + 1, len(stones)):
            (pi, si), (pj, sj) = stones[i], stones[j]
            if np.all(np.abs(pi[:2] - pj[:2]) <= si[:2] + sj[:2] + 0.01) and abs(pi[2] + si[2] - pj[2] - sj[2]) <= 0.015:
                par[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(stones)):
        groups.setdefault(root(i), []).append(i)
    oldr, tops = [], []
    for g in groups.values():
        lo = np.min([stones[j][0][:2] - stones[j][1][:2] for j in g], 0)
        hi = np.max([stones[j][0][:2] + stones[j][1][:2] for j in g], 0)
        oldr.append(np.array([lo[0], hi[0], lo[1], hi[1]]))
        tops.append(float(max(stones[j][0][2] + stones[j][1][2] for j in g)))
    n = len(oldr)
    # stances (as stepstones_pit)
    bodies = [str(b) for b in con["body_names"]]
    stances = []
    for k, body in enumerate(("left_foot", "right_foot")):
        fi = bodies.index(body)
        for a, b in runs(con["contact_flag"][:, fi], max_gap=3, min_len=4):
            pts = con["contact_pos_w"][a:b, fi]
            xy, zc = pts[:, :2].mean(0), float(np.median(pts[:, 2]))
            on = [s for s in range(n) if np.all(xy >= oldr[s][[0, 2]] - args.margin) and np.all(xy <= oldr[s][[1, 3]] + args.margin)
                  and zc - gz > 0.5 * (tops[s] - gz)]  # fmt: skip
            q0, q1 = a + (b - a) // 4, max(b - (b - a) // 4, a + (b - a) // 4 + 1)
            stances.append(dict(foot=k, a=int(a), b=int(b), stone=on[0] if on else -1, centre=C[q0:q1, k, :2].mean(0)))
    bot = P[..., 2] - rad  # (T, 2, N) lowest point of each sample sphere

    # 2. cores
    def core_of(s: int) -> np.ndarray:
        core = oldr[s].copy()
        for st in stances:
            if st["stone"] != s:
                continue
            pts = P[st["a"]: st["b"], st["foot"]]
            sel = np.abs(bot[st["a"]: st["b"], st["foot"]] - tops[s]) <= args.support_tol
            if sel.any():
                xy = pts[sel][:, :2]
                core = np.array([min(core[0], xy[:, 0].min()), max(core[1], xy[:, 0].max()), min(core[2], xy[:, 1].min()),
                                 max(core[3], xy[:, 1].max())])  # fmt: skip
        return core + np.array([-1, 1, -1, 1]) * args.core_margin

    def near(a: np.ndarray, b: np.ndarray, g: float) -> bool:
        return a[0] < b[1] + g and b[0] < a[1] + g and a[2] < b[3] + g and b[2] < a[3] + g

    cores = [core_of(s) for s in range(n)]
    used = [any(st["stone"] == s for st in stances) for s in range(n)]
    alive = [True] * n
    merged, dropped = [], []
    # stepped-on stones of the same height whose cores are closer than the gap (two feet side by side) become one stone (the lower top)
    changed = True
    while changed:
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                if not (alive[i] and alive[j] and used[i] and used[j]) or abs(tops[i] - tops[j]) > args.merge_tol or not near(cores[i], cores[j], args.gap):
                    continue
                merged.append(dict(stones=[i, j], tops=[round(tops[i] - gz, 4), round(tops[j] - gz, 4)]))
                oldr[i] = np.array([min(oldr[i][0], oldr[j][0]), max(oldr[i][1], oldr[j][1]), min(oldr[i][2], oldr[j][2]), max(oldr[i][3], oldr[j][3])])
                tops[i] = min(tops[i], tops[j])
                for st in stances:
                    if st["stone"] == j:
                        st["stone"] = i
                alive[j] = False
                cores[i] = core_of(i)
                changed = True
    # a stone nobody steps on next to a stepped-on one (a ledge left by the heightfield -> box fit) is dropped
    for j in range(n):
        if alive[j] and not used[j] and any(alive[i] and used[i] and near(oldr[j], cores[i], args.gap) for i in range(n)):
            dropped.append(dict(stone=j, top=round(tops[j] - gz, 4), size=[round(float(oldr[j][1] - oldr[j][0]), 3), round(float(oldr[j][3] - oldr[j][2]), 3)]))
            alive[j] = False
    keep = [s for s in range(n) if alive[s]]
    remap = {s: k for k, s in enumerate(keep)}
    for st in stances:
        st["stone"] = remap.get(st["stone"], -1)
    oldr, tops, cores, used = [oldr[s] for s in keep], [tops[s] for s in keep], [cores[s] for s in keep], [used[s] for s in keep]
    n = len(keep)
    # 3. targets (a stone nobody steps on keeps its size)
    L, W = args.length_feet * fp.length, args.width_feet * fp.width
    rects = []
    for s in range(n):
        on = [st for st in stances if st["stone"] == s]
        if not on:
            rects.append(oldr[s].copy())
            continue
        c = np.mean([st["centre"] for st in on], 0)
        r = np.array([c[0] - L / 2, c[0] + L / 2, c[1] - W / 2, c[1] + W / 2])
        core = cores[s]
        rects.append(np.array([min(r[0], core[0]), max(r[1], core[1]), min(r[2], core[2]), max(r[3], core[3])]))
    # 4a. cuts for the foot points below the stone top
    allp = P.reshape(-1, 3)
    allr = np.broadcast_to(rad, P.shape[:-1]).reshape(-1)
    allb = bot.reshape(-1)
    cut_pts = [0] * n
    core_hits = [0] * n
    for s in range(n):
        low = allb < tops[s] - args.pen_tol
        xy, pad = allp[low, :2], allr[low]
        in_core = inside(cores[s], xy, pad + 2e-4)
        for _ in range(len(xy) + 1):
            hit = np.nonzero(inside(rects[s], xy, pad) & ~in_core)[0]
            if not len(hit):
                break
            # cut for the hit point nearest to the core first (it bounds the box most)
            c = cores[s]
            dist = np.max(np.stack([c[0] - xy[hit, 0], xy[hit, 0] - c[1], c[2] - xy[hit, 1], xy[hit, 1] - c[3]]), 0)
            i = hit[int(np.argmin(dist))]
            x, y, p = xy[i, 0], xy[i, 1], pad[i] + 1e-4
            best = None
            for side, v, ok in ((1, x - p, x - p >= cores[s][1]), (0, x + p, x + p <= cores[s][0]),
                                (3, y - p, y - p >= cores[s][3]), (2, y + p, y + p <= cores[s][2])):  # fmt: skip
                if ok:
                    r = rects[s].copy()
                    r[side] = v
                    if best is None or area(r) > area(best):
                        best = r
            if best is None:  # cannot happen: the point is outside the core grown by its pad
                break
            rects[s] = best
            cut_pts[s] += 1
        core_hits[s] = int(in_core.sum())
    # 4b. split stones closer than the gap
    core_clash, forced = [], set()
    for _ in range(4 * n * n):
        clash = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if rects[i][0] < rects[j][1] + args.gap and rects[j][0] < rects[i][1] + args.gap
                 and rects[i][2] < rects[j][3] + args.gap and rects[j][2] < rects[i][3] + args.gap]  # fmt: skip
        clash = [c for c in clash if c not in forced]
        if not clash:
            break
        i, j = clash[0]
        best = None
        for ax in (0, 2):  # x: sides 0 / 1, y: sides 2 / 3
            for lo_, hi_ in ((i, j), (j, i)):  # lo_ on the low side of hi_
                s0, s1 = cores[lo_][ax + 1] + args.gap / 2, cores[hi_][ax] - args.gap / 2  # split range
                if s0 > s1:
                    continue
                mid = (min(rects[lo_][ax + 1], rects[hi_][ax + 1]) + max(rects[hi_][ax], rects[lo_][ax])) / 2
                sp = float(np.clip(mid, s0, s1))
                a, b = rects[lo_].copy(), rects[hi_].copy()
                a[ax + 1] = min(a[ax + 1], sp - args.gap / 2)
                b[ax] = max(b[ax], sp + args.gap / 2)
                loss = area(rects[lo_]) - area(a) + area(rects[hi_]) - area(b)
                if best is None or loss < best[0]:
                    best = (loss, lo_, a, hi_, b)
        if best is None:  # the cores are closer than the gap (stones of different heights): split in the middle between the cores
            sep, ax, lo_, hi_ = max((cores[h][x] - cores[lw][x + 1], x, lw, h) for x in (0, 2) for lw, h in ((i, j), (j, i)))
            sp, g = (cores[lo_][ax + 1] + cores[hi_][ax]) / 2, min(args.gap, max(sep, 0.0))
            a, b = rects[lo_].copy(), rects[hi_].copy()
            a[ax + 1] = min(a[ax + 1], sp - g / 2)
            b[ax] = max(b[ax], sp + g / 2)
            forced.add((i, j))
            core_clash.append(dict(stones=[i, j], axis="xy"[ax // 2], core_gap=round(float(sep), 3), tops=[round(tops[i] - gz, 4), round(tops[j] - gz, 4)]))
            rects[lo_], rects[hi_] = a, b
            continue
        _, lo_, a, hi_, b = best
        rects[lo_], rects[hi_] = a, b
    # 5. checks
    flat = P.reshape(-1, 3)[:, :2]

    def pen(rs: list[np.ndarray]) -> float:
        t = top_at(rs, tops, flat, gz)
        return float(max(0.0, (t - allb).max()))

    sup_old, sup_new, sup_n = 0, 0, 0
    for st in stances:
        if st["stone"] < 0:
            continue
        s = st["stone"]
        sel = np.abs(bot[st["a"]: st["b"], st["foot"]] - tops[s]) <= args.support_tol
        xy = P[st["a"]: st["b"], st["foot"]][sel][:, :2]
        sup_n += len(xy)
        sup_old += int(inside(oldr[s], xy, np.zeros(len(xy))).sum())
        sup_new += int(inside(rects[s], xy, np.zeros(len(xy))).sum())
    out = [box(gp[0] - gs[0], gp[0] + gs[0], gp[1] - gs[1], gp[1] + gs[1], gp[2] - gs[2], gz)]
    for r, z in zip(rects, tops):
        out.append(box(r[0], r[1], r[2], r[3], gz, z))
    T = P.shape[0]
    frame_of = np.repeat(np.arange(T), 2 * P.shape[2])
    foot_of = np.tile(np.repeat([0, 1], P.shape[2]), T)
    per_stone = []
    for s in range(n):
        deep = {}
        for tag, r in (("old", oldr[s]), ("new", rects[s])):
            d = tops[s] - allb
            hit = inside(r, flat, np.zeros(len(flat))) & (d > args.pen_tol)
            own = np.zeros(len(flat), bool)
            for st in stances:
                if st["stone"] == s:
                    own |= (foot_of == st["foot"]) & (frame_of >= st["a"]) & (frame_of < st["b"])
            deep[tag] = dict(frames=int(len(np.unique(frame_of[hit]))), max_cm=round(float(d[hit].max() * 100), 1) if hit.any() else 0.0,
                             own_stance=int((hit & own).sum()), in_core=int((hit & inside(cores[s], flat, np.zeros(len(flat)))).sum()),
                             first_frame=int(frame_of[hit].min()) if hit.any() else -1)  # fmt: skip
        per_stone.append(dict(
            pen=deep,
            top=round(tops[s] - gz, 4), stances=sum(st["stone"] == s for st in stances),
            old=[round(float(oldr[s][1] - oldr[s][0]), 3), round(float(oldr[s][3] - oldr[s][2]), 3)],
            new=[round(float(rects[s][1] - rects[s][0]), 3), round(float(rects[s][3] - rects[s][2]), 3)],
            centre=[round(float(rects[s][0] + rects[s][1]) / 2, 3), round(float(rects[s][2] + rects[s][3]) / 2, 3)],
            point_cuts=cut_pts[s], points_in_core=core_hits[s]))  # fmt: skip
    info = dict(stones=per_stone, stance_points_on_stone=[round(sup_old / max(sup_n, 1), 3), round(sup_new / max(sup_n, 1), 3)],
                max_pen_cm=[round(pen(oldr) * 100, 2), round(pen(rects) * 100, 2)], core_clash=core_clash, merged=merged, dropped=dropped,
                stance_count=len(stances), stone_stances=sum(st["stone"] >= 0 for st in stances))  # fmt: skip
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--length-feet", type=float, default=2.0, help="target stone length (x) in RP1 foot lengths")
    ap.add_argument("--width-feet", type=float, default=3.0, help="target stone width (y) in RP1 foot widths")
    ap.add_argument("--gap", type=float, default=0.02, help="m: least gap between two stones")
    ap.add_argument("--margin", type=float, default=0.03, help="m: a stance is on a stone within its footprint + margin")
    ap.add_argument("--support-tol", type=float, default=0.015, help="m: a stance foot point within this of the stone top stands on it")
    ap.add_argument("--core-margin", type=float, default=0.01, help="m: the stone keeps its stance points + this")
    ap.add_argument("--merge-tol", type=float, default=0.015, help="m: stepped-on stones with tops this close and cores closer than the gap become one")
    ap.add_argument("--pen-tol", type=float, default=0.01, help="m: a foot point deeper than this below a stone top must stay outside it")
    args = ap.parse_args()
    data, out = args.data.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(data / "metadata.yaml"))
    terr = {t["terrain_id"]: t for t in meta["terrains"]}
    (out / "terrains").mkdir(parents=True)
    (out / "motions").mkdir()
    fp = None
    report = {}
    done_terr = set()
    for e in meta["motion_files"]:
        name = Path(e["motion_file"]).stem
        t = terr[e["terrain_id"]]
        if t["terrain_id"] in done_terr:
            raise SystemExit(f"terrain {t['terrain_id']} is shared by several clips (expected one terrain per clip)")
        done_terr.add(t["terrain_id"])
        old = boxes_of(yaml.safe_load(open(data / t["terrain_geoms"])))
        mo = np.load(data / e["motion_file"])
        if fp is None:
            fp = FootPoints([str(j) for j in mo["joint_names"]])
            print(f"RP1 foot {fp.length:.3f} x {fp.width:.3f} m -> target stone {args.length_feet * fp.length:.3f} x {args.width_feet * fp.width:.3f} m")
        Q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], axis=1).astype(float)
        P, C = fp.run(Q)
        con = dict(np.load(data / (e["motion_file"][:-4] + ".contacts.npz")))
        geoms, info = resize_clip(old, P, C, fp.rad, con, fp, args)
        geoms_path = out / t["terrain_geoms"]
        geoms_path.parent.mkdir(parents=True, exist_ok=True)
        with open(geoms_path, "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        write_stl(geoms, out / t["terrain_file"])
        for suffix in (".npz", ".contacts.npz"):
            src = data / (e["motion_file"][:-4] + suffix)
            dst = out / (e["motion_file"][:-4] + suffix)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)  # copies (not links): label_contacts --overwrite rewrites the sidecars
        report[name] = info
        st = info["stones"]
        used = [s for s in st if s["stances"]]
        print(f"{name}: {len(st)} stones ({len(used)} used), used L x W mean {np.mean([s['old'][0] for s in used]):.2f} x "
              f"{np.mean([s['old'][1] for s in used]):.2f} -> {np.mean([s['new'][0] for s in used]):.2f} x {np.mean([s['new'][1] for s in used]):.2f} m, "
              f"stance points on stone {info['stance_points_on_stone'][0]:.0%} -> {info['stance_points_on_stone'][1]:.0%}, "
              f"max pen {info['max_pen_cm'][0]:.1f} -> {info['max_pen_cm'][1]:.1f} cm"
              f"{'  merged ' + str(len(info['merged'])) if info['merged'] else ''}{'  dropped ' + str(len(info['dropped'])) if info['dropped'] else ''}"
              f"{'  split between cores ' + str([(c['stones'], c['core_gap']) for c in info['core_clash']]) if info['core_clash'] else ''}")
    shutil.copyfile(data / "metadata.yaml", out / "metadata.yaml")
    for name in ("human_feet.npz", "repair.yaml"):
        if (data / name).exists():
            shutil.copyfile(data / name, out / name)
    allst = [s for r in report.values() for s in r["stones"] if s["stances"]]
    summary = dict(foot=[round(fp.length, 4), round(fp.width, 4)],
                   target=[round(args.length_feet * fp.length, 4), round(args.width_feet * fp.width, 4)],
                   used_stones=len(allst),
                   length_old_new_p10_p50_p90=[np.percentile([s["old"][0] for s in allst], [10, 50, 90]).round(3).tolist(),
                                               np.percentile([s["new"][0] for s in allst], [10, 50, 90]).round(3).tolist()],
                   width_old_new_p10_p50_p90=[np.percentile([s["old"][1] for s in allst], [10, 50, 90]).round(3).tolist(),
                                              np.percentile([s["new"][1] for s in allst], [10, 50, 90]).round(3).tolist()])  # fmt: skip
    with open(out / "stepstones_resize.yaml", "w") as f:
        yaml.safe_dump(dict(source=str(data), args={k: str(v) for k, v in vars(args).items()}, summary=summary, clips=report), f, sort_keys=False)
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()

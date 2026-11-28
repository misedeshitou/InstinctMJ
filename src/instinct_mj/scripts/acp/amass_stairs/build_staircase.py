"""amass_stairs_oldcsv: replace the per-foothold step boxes by a real staircase (full-width treads, continuous, one box per step).

    python build_staircase.py <work dir> --src-geoms <dir> [--out-geoms <dir>] [--report <json>] [--only <name substring>]

--out-csv: the clips rotated about z by -snap (the climbing direction then IS the axis; rigid, the motion is unchanged).
<src-geoms> = the height-corrected boxes (fix_step_heights.py). Their tops are kept (the old CSV's stance heights); only the layout changes:
  * levels: step boxes whose tops are within LEVEL_TOL are one step (height = stance-weighted mean of their tops);
  * direction: stance-foot centre vs. level height, least-squares plane -> climbing direction, snapped to the nearest axis (+-x / +-y;
    the ACP terrain is axis-aligned boxes); the snap angle is reported;
  * treads: the tread centre of a step = median position (along the climbing axis) of the stance feet on it (box-owned stances, plus the
    raised stances beyond the top box for the top step); risers halfway between consecutive tread centres; the first riser half a
    median tread before the first tread centre; the top landing reaches LANDING_MARGIN past the farthest foot along the axis;
  * width: every step spans the feet's lateral range +- SIDE_MARGIN.
Levels whose tread centres are not monotonic along the axis are merged into their neighbour (reported).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
import fix_step_heights as F  # sibling script (run from this directory)

LEVEL_TOL = 0.03
SIDE_MARGIN = 0.6
LANDING_MARGIN = 0.3
DEFAULT_TREAD = 0.2
MIN_DEPTH, MAX_DEPTH = 0.12, 0.40  # m, non-landing tread depths outside this are reported (odd)


def stance_centres(csv, geoms, model):
    """owner (T, 2), gap, static, floor, foot centres xy (T, 2, 2) -- F.measure plus the centres."""
    import mujoco
    from instinct_mj.scripts.acp.r2r_to_acp import FEET, capsule_bottoms, read_r2r_csv
    owner, gap, static, floor = F.measure(csv, geoms, model)
    meta, header, rows = read_r2r_csv(csv)
    col = {n: i for i, n in enumerate(header)}
    names = [model.joint(i).name for i in range(1, model.njnt)]
    src = {n: "dof_" + n.replace("_wrist_joint", "_wrist_roll_joint") for n in names}
    jp = np.stack([rows[:, col[src[n]]] for n in names], 1)
    bp = rows[:, [col["root_x"], col["root_y"], col["root_z"]]]
    bq = rows[:, [col["root_qw"], col["root_qx"], col["root_qy"], col["root_qz"]]]
    d = mujoco.MjData(model)
    coll = [g for g in range(model.ngeom) if model.geom_contype[g]]
    feet = [[g for g in coll if model.geom_bodyid[g] == model.body(f).id] for f in FEET]
    C = np.zeros((len(rows), 2, 2))
    allpts = []
    for t in range(len(rows)):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = bp[t], bq[t], jp[t]
        mujoco.mj_kinematics(model, d)
        for k in range(2):
            p = capsule_bottoms(model, d, feet[k])
            C[t, k] = p[:, :2].mean(0)
            allpts.append(p[:, :2])
    return owner, gap, static, floor, C, np.concatenate(allpts)


def build(geoms, owner, gap, static, floor, C, pts):
    boxes = geoms[1:]
    tops = np.array([b["pos"][2] + b["size"][2] for b in boxes])
    # floor reference + raised (top-landing) stances, as in fix_step_heights
    fl = gap[static & (owner == -1)]
    fl = fl[fl <= np.percentile(fl, 5) + F.FLOOR_CLUSTER] if len(fl) else fl
    g_floor = float(np.median(fl)) if len(fl) else 0.0
    raised = static & (owner == -1) & (gap - g_floor > F.ELEVATED * (tops.max() - floor))
    # levels
    order = np.argsort(tops)
    levels = []
    for i in order:
        if levels and tops[i] - levels[-1]["tops"][-1] < LEVEL_TOL:
            levels[-1]["boxes"].append(i)
            levels[-1]["tops"].append(tops[i])
        else:
            levels.append(dict(boxes=[i], tops=[tops[i]]))
    for L in levels:
        m = static & np.isin(owner, L["boxes"])
        if tops[L["boxes"]].max() >= tops.max() - 1e-6:
            m = m | raised
        L["pts"] = C[m]
        w = np.array([max(1, int((static & (owner == i)).sum())) for i in L["boxes"]], float)
        L["h"] = float(np.average(tops[L["boxes"]], weights=w))
    # levels nobody stood on (a skipped step) stay: their tread is placed one median tread from a measured neighbour below
    if not any(len(L["pts"]) for L in levels):
        raise ValueError("no stance on any step")
    # direction: plane fit of level height over the stance centres
    P = np.concatenate([L["pts"] for L in levels] + [C[static & (owner == -1) & ~raised]])
    H = np.concatenate([np.full(len(L["pts"]), L["h"]) for L in levels] + [np.full(int((static & (owner == -1) & ~raised).sum()), floor)])
    # (levels without stances add nothing to the fit)
    A = np.c_[P, np.ones(len(P))]
    gx, gy, _ = np.linalg.lstsq(A, H, rcond=None)[0]
    ang = float(np.degrees(np.arctan2(gy, gx)))
    axis = 0 if abs(gx) >= abs(gy) else 1
    sign = 1.0 if (gx if axis == 0 else gy) > 0 else -1.0
    snap = ang - {(0, 1.0): 0.0, (1, 1.0): 90.0, (0, -1.0): 180.0, (1, -1.0): -90.0}[(axis, sign)]
    snap = (snap + 180) % 360 - 180
    # rotate the clip by -snap about z so the climbing direction IS the axis (the motion is rotated the same way by the caller)
    c_, s_ = np.cos(np.radians(-snap)), np.sin(np.radians(-snap))
    Rz = np.array([[c_, -s_], [s_, c_]])
    for L in levels:
        L["pts"] = L["pts"] @ Rz.T
    pts = pts @ Rz.T
    # tread centres along the climbing axis (s = sign * coordinate grows uphill); merge non-monotonic levels
    for L in levels:
        L["c"] = float(np.median(sign * L["pts"][:, axis])) if len(L["pts"]) else None
    known = [k for k, L in enumerate(levels) if L["c"] is not None]
    diffs = [levels[b]["c"] - levels[a]["c"] for a, b in zip(known, known[1:]) if b == a + 1 and b != len(levels) - 1]
    T0 = float(np.median(diffs)) if diffs else DEFAULT_TREAD
    filled = []
    for k, L in enumerate(levels):
        if L["c"] is None:
            below = [j for j in known if j < k]
            above = [j for j in known if j > k]
            L["c"] = levels[below[-1]]["c"] + (k - below[-1]) * T0 if below else levels[above[0]]["c"] - (above[0] - k) * T0
            L["pts"] = np.zeros((0, 2))
            filled.append(k)
    merged = 0
    while True:
        bad = [k for k in range(1, len(levels)) if levels[k]["c"] <= levels[k - 1]["c"]]
        if not bad:
            break
        k = bad[0]
        a, b = levels[k - 1], levels[k]
        n_a, n_b = len(a["pts"]), len(b["pts"])
        keep = b if n_b >= n_a else a  # the better-supported level keeps its height
        levels[k - 1] = dict(boxes=a["boxes"] + b["boxes"], tops=a["tops"] + b["tops"], pts=np.concatenate([a["pts"], b["pts"]]),
                             h=keep["h"], c=float(np.median(sign * np.concatenate([a["pts"], b["pts"]])[:, axis])))
        del levels[k]
        merged += 1
    cs = np.array([L["c"] for L in levels])
    tread = float(np.median(np.diff(cs))) if len(cs) > 1 else DEFAULT_TREAD
    risers = [cs[0] - tread / 2] + [(cs[k] + cs[k + 1]) / 2 for k in range(len(cs) - 1)]
    s_all = sign * pts[:, axis]
    end = max(float(s_all.max()) + LANDING_MARGIN, cs[-1] + tread / 2)
    edges = risers + [end]
    lat = pts[:, 1 - axis]
    lat_lo, lat_hi = float(lat.min()) - SIDE_MARGIN, float(lat.max()) + SIDE_MARGIN
    out = [geoms[0]]
    for k, L in enumerate(levels):
        s0, s1 = edges[k], edges[k + 1]
        a0, a1 = sorted([sign * s0, sign * s1])
        lo = np.zeros(2); hi = np.zeros(2)
        lo[axis], hi[axis] = a0, a1
        lo[1 - axis], hi[1 - axis] = lat_lo, lat_hi
        c = (lo + hi) / 2
        half = (hi - lo) / 2
        hz = (L["h"] - floor) / 2
        out.append({"type": "box", "pos": [round(float(c[0]), 5), round(float(c[1]), 5), round(floor + hz, 5)],
                    "size": [round(float(half[0]), 5), round(float(half[1]), 5), round(hz, 5)]})
    depths = np.diff(edges)[:-1]
    odd = [int(k) for k in np.where((depths < MIN_DEPTH) | (depths > MAX_DEPTH))[0]]
    info = dict(filled=filled, axis="xy"[axis], sign=sign, snap_deg=round(snap, 1), rot_rad=float(np.radians(-snap)), merged=merged, tread=round(tread, 3), odd_steps=odd,
                steps=[dict(h=round(L["h"] - floor, 4), depth=round(edges[k + 1] - edges[k], 3), n=int(len(L["pts"])))
                       for k, L in enumerate(levels)], width=round(lat_hi - lat_lo, 2))
    return out, info


def rotate_csv(src, dst, rot):
    """The clip rotated by rot (rad) about the world z axis: root xy and root yaw. Header gets '# staircase_rot_rad: <rot>'."""
    lines = open(src).read().splitlines()
    head = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    cols = body[0].split(",")
    a = np.array([[float(x) for x in l.split(",")] for l in body[1:]])
    ix, iy = cols.index("root_x"), cols.index("root_y")
    iq = [cols.index(c) for c in ("root_qx", "root_qy", "root_qz", "root_qw")]
    c, s = np.cos(rot), np.sin(rot)
    x, y = a[:, ix].copy(), a[:, iy].copy()
    a[:, ix], a[:, iy] = c * x - s * y, s * x + c * y
    qz = np.array([0.0, 0.0, np.sin(rot / 2), np.cos(rot / 2)])
    q = F_quat_mul_xyzw(qz, a[:, iq])
    a[:, iq] = q / np.linalg.norm(q, axis=1, keepdims=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        f.write(chr(10).join(head + [f"# staircase_rot_rad: {rot:.6f}", body[0]]) + chr(10))
        np.savetxt(f, a, delimiter=",", fmt="%.6f")


def F_quat_mul_xyzw(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--src-geoms", type=Path, required=True)
    ap.add_argument("--out-geoms", type=Path, default=None)
    ap.add_argument("--out-csv", type=Path, default=None, help="write the clips rotated by the snap angle here (<dir>/<name>/<name>.csv)")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out_dir = args.out_geoms or args.work / "geoms"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = get_acp_rp1_spec().compile()
    report = {}
    for gy in sorted(args.src_geoms.glob("*.geoms.yaml")):
        name = gy.name.removesuffix(".geoms.yaml")
        if args.only not in name:
            continue
        geoms = yaml.safe_load(open(gy))
        if len(geoms) < 2:
            print(f"{name}: SKIPPED (no step box in the source terrain)", flush=True)
            report[name] = dict(skipped="no step box")
            continue
        owner, gap, static, floor, C, pts = stance_centres(args.work / "csv" / name / f"{name}.csv", geoms, model)
        try:
            new, info = build(geoms, owner, gap, static, floor, C, pts)
        except ValueError as e:
            print(f"{name}: SKIPPED ({e})", flush=True)
            report[name] = dict(skipped=str(e))
            continue
        with open(out_dir / gy.name, "w") as f:
            yaml.safe_dump(new, f, sort_keys=False)
        if args.out_csv:
            rotate_csv(args.work / "csv" / name / f"{name}.csv", args.out_csv / name / f"{name}.csv", info["rot_rad"])
        report[name] = info
        steps = " ".join(f"{s['h']:.3f}/{s['depth']:.2f}" for s in info["steps"])
        print(f"{name}: {'+' if info['sign'] > 0 else '-'}{info['axis']} snap {info['snap_deg']:+5.1f} deg, tread {info['tread']:.3f}, "
              f"width {info['width']:.2f}, merged {info['merged']}{'  ODD ' + str(info['odd_steps']) if info['odd_steps'] else ''}{'  FILLED ' + str(info['filled']) if info['filled'] else ''}  h/depth: {steps}", flush=True)
    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)


if __name__ == "__main__":
    main()

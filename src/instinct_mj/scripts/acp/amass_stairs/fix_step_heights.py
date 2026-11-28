"""Set every step box of the amass_stairs_oldcsv terrains to the height the OLD CSV's feet actually stand at. Only box tops change:
footprints, box bottoms, the floor slab and the motion are kept.

    python fix_step_heights.py <work dir> [--out-geoms <dir>] [--report <json>] [--only <name substring>]

Why: the terrain is the interaction-mesh re-retarget's (box-fit), the motion the old flat-floor CSV. On upstairs the old retarget's stance
feet are ~12 % lower than the re-retarget's (its flat-floor IK pulls stance feet down), so its steps stood 2-7 cm above the soles.

Measured exactly like r2r_to_acp sets the root height (so the result is consistent with it): ankle_roll_link capsule bottoms of the 24-DoF
acp_rp1 model, stance = foot speed < STANCE_SPEED, on the CSV before r2r_to_acp's root shift. A stance frame belongs to the box under the
foot's centre (mean xy of its capsule bottoms; the highest box there, else the floor); its gap = lowest capsule point - that surface. Per
box, new top = old top + median(box gaps) - median(floor gaps) (heights relative to the floor, which the root shift then zeroes).
The old upstairs CSVs pull stance feet down unevenly, so two stances on one step can differ by several cm: the report lists every box's
per-stance medians (``stances``) and its ``spread``; the frame-weighted median is used anyway.
The floor reference is the lowest cluster of floor-owned stances; stances on the top landing beyond the (often cut-short) top box count
for the top box. Boxes with < MIN_FRAMES stance frames get the delta interpolated over height between the measured boxes (*).
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
from instinct_mj.scripts.acp.r2r_to_acp import FEET, FPS, capsule_bottoms, read_r2r_csv

MIN_FRAMES = 8
STANCE_SPEED = 0.15  # m/s; r2r_to_acp's 0.05 leaves the brief stances on the lower steps of upstairs clips with 1-3 frames
MIN_STANCE = 4  # frames, for the per-stance spread report
FLOOR_CLUSTER = 0.03  # m, floor stances = within this of the 5th percentile of the floor-owned stance gaps
ELEVATED = 0.5  # floor-owned stances higher than this share of the top box height stand on the (cut-short) top landing
MIN_TOP = 0.015  # m, lowest step top above the floor (stl_to_box_geoms --min-height 0.012)


def measure(csv, geoms, model):
    meta, header, rows = read_r2r_csv(csv)
    assert abs(float(meta.get("r2r_scale_ratio", 1.0)) - 1.0) < 1e-9, csv
    assert abs(float(meta.get("sample_rate", FPS)) - FPS) < 1e-6, csv
    col = {n: i for i, n in enumerate(header)}
    names = [model.joint(i).name for i in range(1, model.njnt)]
    src = {n: "dof_" + n.replace("_wrist_joint", "_wrist_roll_joint") for n in names}
    jp = np.stack([rows[:, col[src[n]]] for n in names], 1)
    bp = rows[:, [col["root_x"], col["root_y"], col["root_z"]]]
    bq = rows[:, [col["root_qw"], col["root_qx"], col["root_qy"], col["root_qz"]]]
    floor = geoms[0]["pos"][2] + geoms[0]["size"][2]
    boxes = [(np.array(g["pos"]), np.array(g["size"])) for g in geoms[1:]]
    d = mujoco.MjData(model)
    coll = [g for g in range(model.ngeom) if model.geom_contype[g]]
    feet = [[g for g in coll if model.geom_bodyid[g] == model.body(f).id] for f in FEET]
    T = len(rows)
    owner = np.full((T, 2), -1)  # -1 floor, i = box i (geoms index i + 1)
    gap = np.zeros((T, 2))
    fpos = np.zeros((T, 2, 3))
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = bp[t], bq[t], jp[t]
        mujoco.mj_kinematics(model, d)
        for k in range(2):
            pts = capsule_bottoms(model, d, feet[k])
            c = pts[:, :2].mean(0)
            top, who = floor, -1
            for i, (p, s) in enumerate(boxes):
                if abs(c[0] - p[0]) <= s[0] and abs(c[1] - p[1]) <= s[1] and p[2] + s[2] > top:
                    top, who = p[2] + s[2], i
            owner[t, k], gap[t, k] = who, pts[:, 2].min() - top
            fpos[t, k] = d.xpos[model.body(FEET[k]).id]
    static = np.linalg.norm(np.gradient(fpos, 1.0 / FPS, axis=0), axis=-1) < STANCE_SPEED
    return owner, gap, static, floor


def fix(geoms, owner, gap, static, floor):
    # Floor reference: the LOWEST cluster of floor-owned stances only. Feet that stand on the top landing beyond the (too short) top box
    # are floor-owned too, ~0.6 m higher, and must not count.
    fl = gap[static & (owner == -1)]
    if len(fl):
        fl = fl[fl <= np.percentile(fl, 5) + FLOOR_CLUSTER]
    g_floor = float(np.median(fl)) if len(fl) else 0.0
    out = [dict(g) for g in geoms]
    tops = np.array([g["pos"][2] + g["size"][2] for g in geoms[1:]])
    # Stances on the top landing beyond the top box (floor-owned but clearly raised): the top box(es) were cut short there; they
    # measure the top level too. Gap relative to the floor -> relative to the top box: gap - (top - floor).
    raised = static & (owner == -1) & (gap - g_floor > ELEVATED * (tops.max() - floor)) if len(tops) else np.zeros_like(static)
    info, measured = [], []
    for i, g in enumerate(geoms[1:]):
        top = tops[i]
        on = static & (owner == i)
        G = np.where(on, gap, np.nan)
        is_top = top > tops.max() - 0.01
        if is_top:
            G = np.where(raised, gap - (top - floor), G)
        on = np.isfinite(G)
        x = G[on]
        r = dict(box=i + 1, old_top=round(float(top), 4), n=int(len(x)), n_off_box=int((raised & ~(static & (owner == i))).sum()) if is_top else 0)
        if len(x) >= MIN_FRAMES:
            r["delta"] = float(np.median(x)) - g_floor
            r["p25_p75"] = [float(np.percentile(x, 25)) - g_floor, float(np.percentile(x, 75)) - g_floor]
            meds = []
            for k in range(2):
                a = None
                for t in range(len(on) + 1):
                    if t < len(on) and on[t, k]:
                        a = t if a is None else a
                    elif a is not None:
                        if t - a >= MIN_STANCE:
                            meds.append(float(np.median(G[a:t, k])) - g_floor - r["delta"])
                        a = None
            r["stances"] = [round(m, 4) for m in meds]
            r["spread"] = round(max(meds) - min(meds), 4) if meds else 0.0
            measured.append((top - floor, r["delta"]))
        info.append(r)
    # Unmeasured boxes: the delta interpolated over height between the measured boxes (the nearest one's beyond them).
    measured.sort()
    for i, r in enumerate(info):
        g = geoms[i + 1]
        top = g["pos"][2] + g["size"][2]
        if "delta" not in r:
            r["delta"] = float(np.interp(top - floor, [h for h, _ in measured], [d for _, d in measured])) if measured else 0.0
            r["interpolated"] = bool(measured)
        new_top = max(top + r["delta"], floor + MIN_TOP)
        bottom = g["pos"][2] - g["size"][2]
        half = (new_top - bottom) / 2
        out[i + 1] = {**g, "pos": [g["pos"][0], g["pos"][1], round(bottom + half, 5)], "size": [g["size"][0], g["size"][1], round(half, 5)]}
        r["new_top"] = round(new_top, 4)
    return out, dict(floor_gap=g_floor, n_floor=int(len(fl)), boxes=info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--out-geoms", type=Path, default=None, help="default: <work>/geoms (in place)")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out_dir = args.out_geoms or args.work / "geoms"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = get_acp_rp1_spec().compile()
    report = {}
    for gy in sorted((args.work / "geoms").glob("*.geoms.yaml")):
        name = gy.name.removesuffix(".geoms.yaml")
        if args.only not in name:
            continue
        geoms = yaml.safe_load(open(gy))
        owner, gap, static, floor = measure(args.work / "csv" / name / f"{name}.csv", geoms, model)
        new, info = fix(geoms, owner, gap, static, floor)
        with open(out_dir / gy.name, "w") as f:
            yaml.safe_dump(new, f, sort_keys=False)
        report[name] = info
        spread = max([b.get("spread", 0.0) for b in info["boxes"]] or [0.0])
        info["max_spread"] = spread
        steps = "  ".join(f"{b['old_top'] - floor:.3f}->{b['new_top'] - floor:.3f}{'*' if b.get('interpolated') else ''}(n{b['n']}{'+' + str(b['n_off_box']) if b['n_off_box'] else ''})"
                          for b in info["boxes"])
        print(f"{name}: spread {spread * 100:4.1f} cm, floor gap {info['floor_gap'] * 100:+.1f} cm (n{info['n_floor']}), {steps}", flush=True)
    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)


if __name__ == "__main__":
    main()

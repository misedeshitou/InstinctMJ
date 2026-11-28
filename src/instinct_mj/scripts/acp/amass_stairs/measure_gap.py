"""Sole-to-terrain gap of an ACP rp1 dataset (metadata.yaml + motions/*.npz + terrain geoms), per stance frame.

    python measure_gap.py <dataset dir> [name filter] [--json out.json]

For every frame: signed distance (mj_geomDistance, < 0 = penetration) from each foot's collision geoms to every terrain geom;
the nearest terrain geom says whether the foot is on the floor (geom 0) or on a step. Stance = foot body speed < 0.15 m/s.
Also the worst penetration of any non-foot body into the terrain.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def build(geoms):
    spec = get_acp_rp1_spec(simplified_collision=False)
    for i, g in enumerate(geoms):
        spec.worldbody.add_geom(name=f"terr_{i}", type=getattr(mujoco.mjtGeom, "mjGEOM_" + g["type"].upper()),
                                pos=g["pos"], quat=g.get("quat", [1, 0, 0, 0]), size=g["size"])
    m = spec.compile()
    return m


def clip_stats(m, d, mot, nterr):
    terr = [m.geom(f"terr_{i}").id for i in range(nterr)]
    jn = [str(x) for x in mot["joint_names"]]
    qadr = [m.jnt_qposadr[m.joint(n).id] for n in jn]
    foot_b = [m.body(b).id for b in FEET]
    coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] != 0]
    foot_g = [[g for g in coll if m.geom_bodyid[g] == b] for b in foot_b]
    other_g = [g for g in coll if m.geom_bodyid[g] not in foot_b]
    fps = float(mot["framerate"])
    P, Q, J = mot["base_pos_w"], mot["base_quat_w"], mot["joint_pos"]
    T = len(P)
    gap = np.full((T, 2), np.inf)
    near = np.zeros((T, 2), int)
    fpos = np.zeros((T, 2, 3))
    body_pen = np.zeros(T)
    ft = np.zeros(6)
    for f in range(T):
        d.qpos[:3], d.qpos[3:7] = P[f], Q[f]
        d.qpos[qadr] = J[f]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision  # noqa (not used; geomDistance needs only geom_xpos/xmat)
        mujoco.mj_comPos(m, d)
        for k in range(2):
            fpos[f, k] = d.xpos[foot_b[k]]
            for g in foot_g[k]:
                for ti, t in enumerate(terr):
                    dist = mujoco.mj_geomDistance(m, d, g, t, 0.3, ft)
                    if dist < gap[f, k]:
                        gap[f, k], near[f, k] = dist, ti
        if f % 2 == 0:
            worst = 0.0
            for g in other_g:
                for t in terr:
                    dist = mujoco.mj_geomDistance(m, d, g, t, 0.05, ft)
                    worst = min(worst, dist)
            body_pen[f] = worst
    v = np.linalg.norm(np.gradient(fpos, 1 / fps, axis=0), axis=-1)
    stance = v < 0.15
    out = {}
    for tag, sel in (("floor", near == 0), ("step", near > 0)):
        x = gap[stance & sel & np.isfinite(gap)]
        out[tag] = x
    return out, body_pen.min(), gap, near, stance


def main():
    root = Path(sys.argv[1])
    filt = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ""
    jout = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    meta = yaml.safe_load(open(root / "metadata.yaml"))
    terrains = {t["terrain_id"]: t for t in meta["terrains"]}
    allc = {"floor": [], "step": []}
    rows = {}
    for e in meta["motion_files"]:
        rel = e["motion_file"]
        if filt not in rel:
            continue
        geoms = yaml.safe_load(open(root / terrains[e["terrain_id"]]["terrain_geoms"]))
        m = build(geoms)
        d = mujoco.MjData(m)
        mot = np.load(root / rel)
        st, bpen, *_ = clip_stats(m, d, mot, len(geoms))
        r = {}
        for k in ("floor", "step"):
            x = st[k] * 100
            allc[k].append(x)
            r[k] = dict(n=int(len(x)), med=float(np.median(x)) if len(x) else None,
                        p10=float(np.percentile(x, 10)) if len(x) else None, min=float(x.min()) if len(x) else None)
        r["body_pen_cm"] = float(bpen * 100)
        rows[Path(rel).stem] = r
        f, s = r["floor"], r["step"]
        fmt = lambda z: "  -  " if z is None else f"{z:+5.1f}"  # noqa
        print(f"{Path(rel).stem:42s} floor n={f['n']:4d} med {fmt(f['med'])}  step n={s['n']:4d} med {fmt(s['med'])} "
              f"p10 {fmt(s['p10'])} min {fmt(s['min'])}  body {r['body_pen_cm']:+5.1f}", flush=True)
    for k in ("floor", "step"):
        x = np.concatenate(allc[k]) if allc[k] else np.zeros(0)
        if len(x):
            print(f"ALL {k}: n={len(x)} median {np.median(x):+.2f} cm  p10 {np.percentile(x, 10):+.2f}  p90 {np.percentile(x, 90):+.2f}"
                  f"  share<-1cm {np.mean(x < -1):.2f}")
    if jout:
        json.dump(rows, open(jout, "w"), indent=1)


if __name__ == "__main__":
    main()

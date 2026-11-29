"""Does the DH116S hand (robot_24dof_dh116s.xml, hand open) penetrate the terrain or the robot body on the reference motions of a dataset?

    python -m instinct_mj.scripts.acp.hand_reach_check <dataset dir> --model <robot_24dof_dh116s.xml> --out <dir> [--skip ladder] [--stride 2] [--workers 32]

Per clip and frame (every ``--stride``-th): the reference pose (root + 24 body joints; fingers open: flexion 0, distal joints at their mimic offsets, thumb
rotation locked) with the clip's terrain (``.geoms.yaml`` primitives), ``mj_collision`` with only the pairs hand-vs-terrain and hand-vs-body enabled
(margin 0: a contact is a penetration, depth = -dist). The same check is run with the 24-DoF model, whose "hand" is the wrist capsule, as the baseline:
what the hand adds is the difference. Hand geoms: palm box + phalanx capsules (new) / ``*_wrist_collision`` (old); body: every other robot collision geom
(the hand's own wrist link and its parent are excluded by MuJoCo's parent filter).
Writes ``<out>/per_clip.yaml`` (per clip: frames checked, frames with a penetration > 0.5 cm / > 1 cm into the terrain / body, max depths, for new and
old) and ``<out>/summary.md`` (per source dataset of the metadata ``dataset`` field).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path

import mujoco
import numpy as np
import yaml

TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE}
ARGS = None


def build(model_path: str, geoms: list[dict], new: bool):
    spec = mujoco.MjSpec.from_file(model_path)
    for a in list(spec.actuators):
        spec.delete(a)
    for s in list(spec.sensors):
        spec.delete(s)
    for i, g in enumerate(geoms):
        size = list(g["size"]) + [0.0] * (3 - len(g["size"]))
        spec.worldbody.add_geom(name=f"terrain{i}", type=TYPES[g["type"]], pos=g["pos"], quat=g.get("quat", [1, 0, 0, 0]), size=size, contype=1, conaffinity=4)
    for g in spec.geoms:
        n = g.name or ""
        if n.startswith("terrain"):
            continue
        if not (g.contype or g.conaffinity):
            continue
        is_hand = (n.startswith(("L_", "R_")) and n.endswith("_collision")) if new else n.endswith("_wrist_collision")
        if is_hand:
            g.contype, g.conaffinity = 4, 1 | 8
        else:
            g.contype, g.conaffinity = 8, 0
        g.margin = 0.0
    m = spec.compile()
    is_hand_geom = np.array([m.geom_contype[i] == 4 for i in range(m.ngeom)])
    is_terrain = np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("terrain") for i in range(m.ngeom)])
    return m, is_hand_geom, is_terrain


def finger_open_qpos(m) -> dict[int, float]:
    out = {}
    for e in range(m.neq):
        if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        out[m.jnt_qposadr[m.eq_obj1id[e]]] = float(m.eq_data[e, 0])  # (the proximal joints are 0: q = offset)
    return out


def check(job):
    root, entry, terrain = job
    geoms = yaml.safe_load(open(os.path.join(root, terrain["terrain_geoms"]))) if terrain.get("terrain_geoms") else []
    mo = np.load(os.path.join(root, entry["motion_file"]))
    res = {}
    for tag, path, new in (("new", ARGS.model, True), ("old", ARGS.old_model, False)):
        m, hand, ter = build(path, geoms, new)
        d = mujoco.MjData(m)
        names = [m.joint(j).name for j in range(m.njnt)]
        mcols = list(mo["joint_names"])
        adr = [(m.jnt_qposadr[j], mcols.index(names[j])) for j in range(1, m.njnt) if names[j] in mcols]
        fixed = finger_open_qpos(m) if new else {}
        T = len(mo["base_pos_w"])
        frames = range(0, T, ARGS.stride)
        dep_t, dep_b = np.zeros(len(frames)), np.zeros(len(frames))
        for k, t in enumerate(frames):
            d.qpos[:] = m.qpos0
            d.qpos[:3], d.qpos[3:7] = mo["base_pos_w"][t], mo["base_quat_w"][t]
            for a, c in adr:
                d.qpos[a] = mo["joint_pos"][t, c]
            for a, v in fixed.items():
                d.qpos[a] = v
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                if c.dist >= 0:
                    continue
                g1, g2 = c.geom1, c.geom2
                if not (hand[g1] or hand[g2]):
                    continue
                other = g2 if hand[g1] else g1
                if ter[other]:
                    dep_t[k] = max(dep_t[k], -c.dist)
                else:
                    dep_b[k] = max(dep_b[k], -c.dist)
        res[tag] = dict(frames=len(frames), terrain_gt_5mm=int((dep_t > 0.005).sum()), terrain_gt_1cm=int((dep_t > 0.01).sum()), terrain_max_cm=round(100 * float(dep_t.max()), 2),
                        body_gt_5mm=int((dep_b > 0.005).sum()), body_gt_1cm=int((dep_b > 0.01).sum()), body_max_cm=round(100 * float(dep_b.max()), 2))
    stem = Path(entry["motion_file"]).stem
    return stem, dict(dataset=str(entry.get("dataset", entry.get("group", "?"))), group=str(entry.get("group", "")), **res)


def init(a):
    global ARGS
    ARGS = a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--model", required=True)
    ap.add_argument("--old-model", default=None, help="the 24-DoF model (default: next to --model, robot_24dof.xml with its meshes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", default="ladder", help="clips whose stem / group contains this are skipped")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.old_model is None:
        from instinct_mj.assets.acp_rp1 import write_acp_rp1_mjcf

        a.old_model = write_acp_rp1_mjcf()
    root = a.root
    meta = yaml.safe_load(open(os.path.join(root, "metadata.yaml")))
    ter = {t["terrain_id"]: t for t in meta["terrains"]}
    jobs = [(root, e, ter[e["terrain_id"]]) for e in meta["motion_files"] if a.skip not in e["motion_file"] and a.skip not in str(e.get("group", ""))]
    if a.limit:
        jobs = jobs[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    per = {}
    with mp.Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        for i, (stem, r) in enumerate(pool.imap_unordered(check, jobs, chunksize=2)):
            per[stem] = r
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    yaml.safe_dump(per, open(os.path.join(a.out, "per_clip.yaml"), "w"), sort_keys=False)
    rows = ["| source | clips | frames checked | model | clips with terrain pen > 1 cm | frames terrain > 0.5 / > 1 cm | max terrain [cm] | clips with body pen > 1 cm | frames body > 0.5 / > 1 cm | max body [cm] |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    by = {}
    for stem, r in per.items():
        by.setdefault(r["dataset"], []).append((stem, r))
    for ds, items in sorted(by.items()):
        for tag in ("new", "old"):
            R = [r[tag] for _, r in items]
            rows.append(f"| {ds} | {len(items)} | {sum(x['frames'] for x in R)} | {'hand' if tag == 'new' else '24-DoF wrist capsule'} | {sum(x['terrain_gt_1cm'] > 0 for x in R)} | "
                        f"{sum(x['terrain_gt_5mm'] for x in R)} / {sum(x['terrain_gt_1cm'] for x in R)} | {max(x['terrain_max_cm'] for x in R):.1f} | {sum(x['body_gt_1cm'] > 0 for x in R)} | "
                        f"{sum(x['body_gt_5mm'] for x in R)} / {sum(x['body_gt_1cm'] for x in R)} | {max(x['body_max_cm'] for x in R):.1f} |")
    worst = sorted(per.items(), key=lambda kv: -kv[1]["new"]["terrain_gt_1cm"])[:25]
    rows += ["", "Clips with the most hand-terrain frames > 1 cm (new hand; old wrist capsule in brackets):", ""]
    rows += [f"- {s}: {r['new']['terrain_gt_1cm']} frames, max {r['new']['terrain_max_cm']} cm ({r['old']['terrain_gt_1cm']}, {r['old']['terrain_max_cm']} cm)" for s, r in worst]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

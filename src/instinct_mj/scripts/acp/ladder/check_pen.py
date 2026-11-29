"""Robot-vs-ladder penetration per clip, by geometric distance (mj_geomDistance) of every robot collision capsule to every rung / rail.

    python check_pen.py <dataset dir> [--tol 0.005] [--frames]

The robot capsules are contype 2 / conaffinity 1, so a contact-based check needs matching bits; distances avoid that. Reports per clip the
deepest penetration over the whole clip, split into the contact links (feet: ankle_roll_link, hands: wrist_link; they are expected to touch
the rungs) and the rest of the body (shanks, knees, thighs, arms, torso; must stay clear). --frames lists the frame ranges per link.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_grip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("--tol", type=float, default=0.005)
ap.add_argument("--frames", action="store_true")
ap.add_argument("--hands", default="dh116s", choices=("dh116s", "capsule"), help="dh116s (v8): hand geoms of hand_grip.py, open / closed by "
                "the hold state; a closed hand is not checked against the bar it holds")
ap.add_argument("clips", nargs="*")
args = ap.parse_args()
meta = yaml.safe_load(open(args.root / "metadata.yaml"))
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
CONTACT_LINKS = ("ankle_roll_link", "wrist_link")


def segs(fr):
    out = []
    for f in fr:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if args.clips and not any(c in stem for c in args.clips):
        continue
    geoms = yaml.safe_load(open(args.root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    spec = get_acp_rp1_spec()
    if args.hands == "dh116s":
        hand_grip.add_hands(spec)
    for i, g in enumerate(geoms[1:]):
        spec.worldbody.add_geom(name=f"lad{i}", type=TYPES[g["type"]], pos=g["pos"], quat=g["quat"],
                                size=list(g["size"]) + [0] * (3 - len(g["size"])), contype=0, conaffinity=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    lad = [m.geom(f"lad{i}").id for i in range(len(geoms) - 1)]
    # a top platform block (thick box, not the floor slab): reported on its own, hands / feet on it are support, not a ladder grip
    plat = {m.geom(f"lad{i}").id for i, g in enumerate(geoms[1:]) if g["type"] == "box" and 0.05 < g["size"][0] < 5}
    rob = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] != 0]
    mo = np.load(args.root / e["motion_file"])
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(mo["joint_names"]).index(n) for n in names]
    T = len(mo["base_pos_w"])
    worst, frames = {}, {}
    hgeo = hand_grip.hand_geom_ids(m) if args.hands == "dh116s" else {}
    closed = hand_grip.hand_closed_from(args.root, e["motion_file"], T) if args.hands == "dh116s" else np.zeros((T, 2), bool)
    hbody = [m.body(b).id for b in hand_grip.HANDS]
    fromto = np.zeros(6)
    for f in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = mo["base_pos_w"][f], mo["base_quat_w"][f], mo["joint_pos"][f, cols]
        mujoco.mj_kinematics(m, d)
        skip = hand_grip.inactive_hand_geoms(hgeo, closed[f]) if hgeo else set()
        held = {}
        for k in range(2):
            if hgeo and closed[f, k]:
                pc = d.xpos[hbody[k]] + d.xmat[hbody[k]].reshape(3, 3) @ hand_grip.CENTER[k]
                best = None
                for l in lad:
                    if l in plat:
                        continue
                    ax = d.geom_xmat[l].reshape(3, 3)[:, 2]
                    r_ = pc - d.geom_xpos[l]
                    dd = np.linalg.norm(r_ - (r_ @ ax) * ax)
                    if best is None or dd < best[0]:
                        best = (dd, l)
                if best and best[0] < 0.06:
                    held[hbody[k]] = best[1]
        for g in rob:
            if g in skip:
                continue
            for l in lad:
                if held.get(m.geom_bodyid[g]) == l:
                    continue
                dist = mujoco.mj_geomDistance(m, d, g, l, 0.05, fromto)
                if dist < -args.tol:
                    link = m.body(m.geom_bodyid[g]).name + ("@platform" if l in plat else "")
                    worst[link] = min(worst.get(link, 0.0), dist)
                    frames.setdefault(link, set()).add(f)
    body = {k: v for k, v in worst.items() if not k.split("@")[0].endswith(CONTACT_LINKS)}
    cont = {k: v for k, v in worst.items() if k.split("@")[0].endswith(CONTACT_LINKS) and "@" not in k}
    pl = {k: v for k, v in worst.items() if k.split("@")[0].endswith(CONTACT_LINKS) and "@" in k}
    fmt = lambda dd: ", ".join(f"{k.replace('_link', '')} {v * 100:.1f}" for k, v in sorted(dd.items(), key=lambda x: x[1])) or "none"
    nb = len(set().union(*[frames[k] for k in body])) if body else 0
    print(f"{stem[25:]:15s} body {min(body.values(), default=0) * 100:5.1f} cm ({nb} frames) [{fmt(body)}] | hands/feet "
          f"{min(cont.values(), default=0) * 100:5.1f} cm [{fmt(cont)}]" + (f" | on platform {min(pl.values()) * 100:5.1f} cm [{fmt(pl)}]" if pl else ""), flush=True)
    if args.frames:
        for k in sorted(frames):
            print(f"    {k}: {[tuple(s) for s in segs(sorted(frames[k]))]}")

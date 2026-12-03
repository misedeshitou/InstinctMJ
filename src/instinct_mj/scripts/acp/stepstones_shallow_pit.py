"""Stepping-stone clips over a shallow pit: the pit floor of a pit dataset is raised to ``--depth`` below the platform top.

    python -m instinct_mj.scripts.acp.stepstones_shallow_pit --data <pit dataset> --out <dir> [--depth 0.15]

The pit datasets (``stepstones_pit`` and the ones built on it, ``stepstones_grow`` / ``_rect`` / ``_foreaft``) have per clip a start and an end
platform (top = the ground top), a pit floor ``goal_terrains.PIT_DEPTH`` (1.5 m) below, and every stone as a column from the pit floor up to its top.
Per terrain (``terrains/*.geoms.yaml``, axis-aligned boxes only):

1. Pit floor = the box with the lowest top; platforms = the other boxes larger than ``--big`` m^2 (all with the same top, the ground top);
   stones = the rest (every one from the pit floor up). The old depth must be larger than ``--depth``.
2. New boxes, same order: platform from the new floor up to the ground top (footprint unchanged), pit floor 0.5 m thick with its top ``--depth``
   below the ground top, every stone from the new floor up to its unchanged top (footprint unchanged). Stone tops and platform edges stay where
   they were, so every reference stance keeps its surface; only the space below the ground top shrinks.
3. Check: the reference motion (RP1 FK, every collision geom, ``mj_geomDistance`` to a plane at the new floor) must stay above the new floor; a clip
   that goes more than ``--pen`` into it is left out.

The motions and sidecars are linked unchanged (realpath). ``<out>/stepstones_shallow_pit.yaml`` records per clip the depths and the clearance.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.rl.acp.robot_profile import get_profile
from instinct_mj.scripts.acp.beam_to_train import box, write_stl


def extents(g: dict) -> tuple[float, float, float, float, float, float]:
    if g["type"] != "box" or not np.allclose(g.get("quat", [1, 0, 0, 0]), [1, 0, 0, 0]):
        raise SystemExit(f"only axis-aligned boxes are expected, got {g}")
    p, s = np.asarray(g["pos"], float), np.asarray(g["size"], float)
    return p[0] - s[0], p[0] + s[0], p[1] - s[1], p[1] + s[1], p[2] - s[2], p[2] + s[2]


class Clearance:
    """Lowest signed distance of the RP1 collision geoms to the plane z = 0 along a motion (base height shifted by -z_floor)."""

    def __init__(self, names: list[str]) -> None:
        spec = get_profile("rp1").get_spec()
        spec.worldbody.add_geom(name="shallow_pit_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[100, 100, 0.1])
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.plane = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "shallow_pit_floor")
        joints = [i for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
        self.adr = np.array([m.jnt_qposadr[i] for i in joints])
        self.cols = np.array([names.index(m.joint(i).name) for i in joints])
        self.geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]

    def run(self, base_pos: np.ndarray, base_quat: np.ndarray, joint_pos: np.ndarray, z_floor: float) -> tuple[float, int]:
        m, d = self.model, self.data
        fromto = np.zeros(6)
        lo, lo_t = np.inf, -1
        for t in range(len(base_pos)):
            d.qpos[:3] = base_pos[t] - np.array([0.0, 0.0, z_floor])
            d.qpos[3:7] = base_quat[t]
            d.qpos[self.adr] = joint_pos[t][self.cols]
            mujoco.mj_kinematics(m, d)
            for g in self.geoms:
                dist = mujoco.mj_geomDistance(m, d, g, self.plane, 1.0, fromto)
                if dist < lo:
                    lo, lo_t = dist, t
        return float(lo), lo_t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--depth", type=float, default=0.15, help="m: new pit floor below the ground (platform) top")
    ap.add_argument("--big", type=float, default=1.0, help="m^2: boxes larger than this (other than the pit floor) are platforms")
    ap.add_argument("--pen", type=float, default=0.005, help="m: a reference that goes deeper than this into the new floor leaves its clip out")
    args = ap.parse_args()
    data, out = args.data.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    if args.depth <= 0:
        raise SystemExit("--depth must be > 0")
    meta = yaml.safe_load(open(data / "metadata.yaml"))
    terr = {t["terrain_id"]: t for t in meta["terrains"]}
    used = {}
    for e in meta["motion_files"]:
        used.setdefault(e["terrain_id"], []).append(e)
    (out / "terrains").mkdir(parents=True)
    (out / "motions").mkdir()
    clr = None
    new = {"terrains": [], "motion_files": []}
    report, errors = {}, []
    for tid in sorted(terr):
        t = terr[tid]
        geoms = yaml.safe_load(open(data / t["terrain_geoms"]))
        ext = [extents(g) for g in geoms]
        tops = np.array([x[5] for x in ext])
        fi = int(np.argmin(tops))
        area = np.array([(x[1] - x[0]) * (x[3] - x[2]) for x in ext])
        plat = [i for i in range(len(ext)) if i != fi and area[i] > args.big]
        stones = [i for i in range(len(ext)) if i != fi and i not in plat]
        name_t = t["terrain_geoms"]
        if not plat:
            raise SystemExit(f"{name_t}: no platform")
        gz = float(tops[plat].max())
        if np.ptp(tops[plat]) > 1e-4:
            raise SystemExit(f"{name_t}: platform tops differ {tops[plat]}")
        zp = float(tops[fi])
        old = gz - zp
        if old <= args.depth + 1e-6:
            raise SystemExit(f"{name_t}: pit depth {old:.3f} m is not deeper than --depth {args.depth}")
        bad = [i for i in stones if abs(ext[i][4] - zp) > 1e-4]
        if bad:
            raise SystemExit(f"{name_t}: stones {bad} do not start at the pit floor {zp:.4f}")
        zn = gz - args.depth
        low = [i for i in stones if ext[i][5] < zn + 0.01]
        if low:
            raise SystemExit(f"{name_t}: stones {low} end within 1 cm of the new floor")
        out_g = []
        for i, x in enumerate(ext):
            if i == fi:
                out_g.append(box(x[0], x[1], x[2], x[3], zn - 0.5, zn))
            else:  # platform or stone: from the new floor up to its unchanged top
                out_g.append(box(x[0], x[1], x[2], x[3], zn, x[5]))
        stem = Path(t["terrain_file"]).stem
        info = dict(old_depth=round(old, 4), depth=args.depth, ground_top=round(gz, 4), floor_top=round(zn, 4), stones=len(stones),
                    stone_top_above_ground=[round(float(tops[stones].min() - gz), 4), round(float(tops[stones].max() - gz), 4)] if stones else None)
        keep = []
        for e in used.get(tid, []):
            name = Path(e["motion_file"]).stem
            mo = np.load(data / e["motion_file"])
            if clr is None:
                clr = Clearance([str(n) for n in mo["joint_names"]])
            c, ct = clr.run(mo["base_pos_w"].astype(float), mo["base_quat_w"].astype(float), mo["joint_pos"].astype(float), zn)
            report[name] = {**info, "clearance": round(c, 4), "clearance_frame": ct}
            if c < -args.pen:
                errors.append(f"{name}: the reference goes {-c:.3f} m into the new floor at frame {ct}")
                report[name]["skipped"] = "reference below the new floor"
                print(f"{name}: SKIP, clearance {c:+.3f} m at frame {ct}")
                continue
            keep.append(e)
            print(f"{name}: depth {old:.3f} -> {args.depth:.3f} m, {len(stones)} stones, lowest geom {c:+.3f} m above the new floor (frame {ct})")
        if not keep:
            continue
        with open(out / "terrains" / f"{stem}.geoms.yaml", "w") as f:
            yaml.safe_dump(out_g, f, sort_keys=False)
        write_stl(out_g, out / "terrains" / f"{stem}.stl")
        ntid = len(new["terrains"])
        new["terrains"].append({**t, "terrain_id": ntid, "terrain_file": f"terrains/{stem}.stl", "terrain_geoms": f"terrains/{stem}.geoms.yaml"})
        for e in keep:
            name = Path(e["motion_file"]).stem
            new["motion_files"].append({**e, "terrain_id": ntid})
            for suffix in (".npz", ".contacts.npz"):
                src = (data / e["motion_file"][:-4]).with_name(name + suffix)
                if src.exists():
                    os.symlink(os.path.realpath(src), out / "motions" / (name + suffix))
    for k in meta:
        if k not in ("terrains", "motion_files"):
            new[k] = meta[k]
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump(new, f, sort_keys=False)
    with open(out / "stepstones_shallow_pit.yaml", "w") as f:
        yaml.safe_dump(dict(source=str(data), args={k: str(v) for k, v in vars(args).items()}, errors=errors, clips=report), f, sort_keys=False)
    for name in ("human_feet.npz", "repair.yaml", "stepstones_pit.yaml", "stepstones_grow.yaml", "stepstones_rect.yaml", "stepstones_foreaft.yaml"):
        if (data / name).exists():
            shutil.copy(data / name, out / name)
    print(f"{len(new['motion_files'])} of {len(meta['motion_files'])} clips written, {len(errors)} left out")
    for m in errors:
        print("LEFT OUT", m)


if __name__ == "__main__":
    main()

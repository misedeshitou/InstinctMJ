"""AMASS stairs: the OLD flat-floor Newton-backend retarget CSVs (confirmed good quality, see check_old_vs_groundtruth.py) +
terrain = the ALREADY-VALIDATED terrain mesh of the (shelved) interaction-mesh re-retarget run, transformed into the OLD CSV's
frame, then box-fit with stl_to_box_geoms.py (the same tool used for every other dataset) -- NOT a hand-rolled box heuristic
from the sparse stone footholds (that approach mis-sized adjacent steps' boundaries: see debug_gaps.py).

The terrain mesh is in the interaction-mesh run's own CSV frame; it is mapped into the OLD CSV's frame by a 2D similarity fit
between the two CSVs' root xy tracks (same source motion, same robot, so they match almost exactly: residual median ~0.5 cm
across every clip checked), then rotated by -yaw (the stones' one heading, from source_stones.json) so stl_to_box_geoms's
axis-aligned box fit applies cleanly, matching the stairs/stepstones convention.

    python prep_amass_stairs_from_old_csv.py <old csv dir> <terrain dir (mesh + source_stones.json + new csv, alignment only)> <work dir>

Writes <work>/csv/<name>/<name>.csv, <work>/geoms/<name>_raw.stl (local-frame mesh, run stl_to_box_geoms on this to get the final
<name>.geoms.yaml + <name>.stl), name = stairs_kit<subject>_<stem without _poses>.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trimesh

import stones as S

FPS = 50.0


def load_csv(path: Path):
    with open(path) as f:
        lines = [line for line in f if not line.startswith("#")]
    r = csv.reader(lines)
    header = next(r)
    rows = np.array([[float(x) for x in row] for row in r], dtype=np.float64)
    return header, rows


def sample_rate_of(path: Path) -> float:
    with open(path) as f:
        for line in f:
            if line.startswith("# sample_rate:"):
                return float(line.split(":")[1])
    return 100.0


def quat_mul_xyzw(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old_src", type=Path)
    ap.add_argument("terrain_src", type=Path)
    ap.add_argument("work", type=Path)
    args = ap.parse_args()
    (args.work / "csv").mkdir(parents=True, exist_ok=True)
    (args.work / "geoms").mkdir(parents=True, exist_ok=True)

    n = 0
    for js_path in sorted(args.terrain_src.glob("*/*/*/source_stones.json")):
        clip_dir = js_path.parent  # .../KIT/<subject>/<stem>_poses.npz
        rel = clip_dir.relative_to(args.terrain_src)
        subject = rel.parts[1]
        stem = rel.name.removesuffix(".npz").removesuffix("_poses")
        name = f"stairs_kit{subject}_{stem}"

        old_csv = args.old_src / rel.parts[0] / subject / f"{stem}_poses.csv"
        inner = clip_dir / clip_dir.name
        new_csv = inner / f"{clip_dir.name}.csv"
        obj = inner / f"{clip_dir.name}_terrain.obj"
        if not (old_csv.is_file() and new_csv.is_file() and obj.is_file()):
            print("skip (missing file)", rel)
            continue
        js = json.load(open(js_path))

        old_header, old_rows = load_csv(old_csv)
        _, new_rows = load_csv(new_csv)
        if len(old_rows) != len(new_rows) or len(old_rows) != js["frames"]:
            print(f"skip (frame count mismatch) {rel}: old={len(old_rows)} new={len(new_rows)} json={js['frames']}")
            continue

        s, R, t = S.similarity_2d(new_rows[:, 1:3], old_rows[:, 1:3])
        resid = np.linalg.norm(s * new_rows[:, 1:3] @ R.T + t - old_rows[:, 1:3], axis=1)
        if np.median(resid) > 0.03:  # 3 cm: old/new should track almost exactly (same source motion, same robot)
            print(f"skip (bad alignment, median resid {np.median(resid)*100:.1f} cm) {rel}")
            continue
        yaws = {round(st["yaw"], 6) for st in js["stones"]}
        if len(yaws) != 1:
            print(f"skip (stones with several headings {yaws})", rel)
            continue
        yaw_new = yaws.pop()
        yaw_rot = float(np.arctan2(R[1, 0], R[0, 0]))  # the mapping's own rotation
        yaw = yaw_new + yaw_rot  # the stairs' heading in the OLD csv's frame, as map_stones would report it
        floor = js["floor"]

        # mesh: new frame -> old-csv frame (similarity s,R,t; z scaled by s about the floor, same as map_stones) -> de-rotate
        # by -yaw so the steps are axis-aligned (prep_stepstones_acp.py's convention).
        mesh = trimesh.load(obj, force="mesh")
        v = np.asarray(mesh.vertices, dtype=np.float64).copy()
        v[:, :2] = s * v[:, :2] @ R.T + t
        v[:, 2] = floor + (v[:, 2] - floor) * s
        c, sn = np.cos(-yaw), np.sin(-yaw)
        rot2 = np.array([[c, -sn], [sn, c]])
        v[:, :2] = v[:, :2] @ rot2.T
        mesh.vertices = v
        mesh.export(args.work / "geoms" / f"{name}_raw.stl")

        sample_rate = sample_rate_of(old_csv)
        step = sample_rate / FPS
        if abs(step - round(step)) > 1e-6:
            raise SystemExit(f"{rel}: sample_rate {sample_rate} is not a multiple of {FPS}")
        out_rows = old_rows[:: int(round(step))].copy()
        xy = out_rows[:, 1:3].copy()
        out_rows[:, 1] = xy[:, 0] * c - xy[:, 1] * sn
        out_rows[:, 2] = xy[:, 0] * sn + xy[:, 1] * c
        qz = np.array([0.0, 0.0, np.sin(-yaw / 2), np.cos(-yaw / 2)])
        q = quat_mul_xyzw(qz, out_rows[:, 4:8])
        out_rows[:, 4:8] = q / np.linalg.norm(q, axis=1, keepdims=True)
        out_rows[:, 0] = np.arange(len(out_rows)) / FPS

        out_dir = args.work / "csv" / name
        out_dir.mkdir(exist_ok=True)
        with open(out_dir / f"{name}.csv", "w") as f:
            f.write(f"# sample_rate: {FPS:.6f}\n# stairs_yaw_removed: {yaw:.6f}\n# stairs_source: {rel}\n")
            f.write(",".join(old_header) + "\n")
            np.savetxt(f, out_rows, delimiter=",", fmt="%.6f")
        n += 1
        print(f"{name} <- {rel}  align_resid_median_cm={np.median(resid)*100:.2f}  yaw {yaw:+.3f}  {len(out_rows)} frames @ {FPS:g} Hz")
    print(n, "clips")


if __name__ == "__main__":
    main()

"""Stepping-stone clips of the raw hhtools interaction-mesh retarget (100 Hz CSV, optionally despiked, NO IK repair) -> an ACP TerrainMotion
dataset on the terrains of the existing stepstones dataset.

    python -m instinct_mj.scripts.acp.stepstones_raw_to_acp --raw <root> --terrains <dir> [<dir> ...] --work <dir> --out <dataset dir> [--workers 8]

Input: ``<raw>/<KIT|EKUT>/<subject>/<take>/<take>/<take>.csv`` (hhtools export, 28-DoF RP1, 100 Hz) and ``<raw>/.../<take>/source_stones.json``
(``yaw``: the one heading of the stones of the clip), e.g. the output of the stepping-stone retarget (``retarget_terrain.py``) or of its
despiking (``despike_raw.py``). Clip name ``ss_<set><subject>_<take>`` (lower case), e.g. ``ss_kit424_step_stones01``.

Per clip:
  * the motion is rotated about z by -yaw (about the origin; the stones become axis-aligned, as the terrains of acp_motions_rp1_stepstones_v1)
    and resampled 100 -> 50 Hz (every 2nd frame from frame 0). Nothing else: no IK, no smoothing.
  * terrain: ``<clip>_1.0000.geoms.yaml`` taken as it is from the first ``--terrains`` directory that has it (the box terrains of
    acp_motions_rp1_stepstones_v1, i.e. the obj of the retarget rotated the same way and boxed by stl_to_box_geoms; user decision 2026-12-01:
    the terrains of the existing dataset, not refitted).
  * ``r2r_to_acp`` (scene ratio 1): 24-DoF ACP RP1 joints, the root height from the stance feet on that terrain (median gap 0), the terrain STL
    rebuilt from its boxes; then ``label_contacts --robot rp1``.
Clips without a terrain are reported and left out.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from instinct_mj.scripts.acp.r2r_to_acp import read_r2r_csv


def clip_name(rel: Path) -> str:
    s, subject, take = rel.parts[-3:]
    return f"ss_{s.lower()}{subject}_{take.lower()}"


def rotate(header: list[str], rows: np.ndarray, yaw: float) -> np.ndarray:
    col = {n: i for i, n in enumerate(header)}
    out = rows.copy()
    c, s = np.cos(-yaw), np.sin(-yaw)
    x, y = rows[:, col["root_x"]], rows[:, col["root_y"]]
    out[:, col["root_x"]], out[:, col["root_y"]] = c * x - s * y, s * x + c * y
    qw, qx, qy, qz = (rows[:, col[k]] for k in ("root_qw", "root_qx", "root_qy", "root_qz"))
    hw, hz = np.cos(-yaw / 2), np.sin(-yaw / 2)  # (hw, 0, 0, hz) * q
    out[:, col["root_qw"]] = hw * qw - hz * qz
    out[:, col["root_qx"]] = hw * qx - hz * qy
    out[:, col["root_qy"]] = hw * qy + hz * qx
    out[:, col["root_qz"]] = hw * qz + hz * qw
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--terrains", type=Path, nargs="+", required=True, help="directories with <clip>_1.0000.geoms.yaml (first match wins)")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8, help="label_contacts processes")
    args = p.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists")
    r2r, geoms = args.work / "r2r", args.work / "geoms"
    r2r.mkdir(parents=True, exist_ok=True)
    geoms.mkdir(parents=True, exist_ok=True)
    pairs, missing, prep = [], [], {}
    for stones in sorted(args.raw.glob("*/*/*/source_stones.json")):
        rel = stones.parent.relative_to(args.raw)
        clip = clip_name(rel)
        src = next((d / f"{clip}_1.0000.geoms.yaml" for d in args.terrains if (d / f"{clip}_1.0000.geoms.yaml").exists()), None)
        if src is None:
            missing.append(clip)
            continue
        yaw = float(json.load(open(stones))["stones"][0]["yaw"])
        csv = stones.parent / rel.name / f"{rel.name}.csv"
        meta, header, rows = read_r2r_csv(csv)
        fps = float(meta["sample_rate"])
        if abs(fps - 100.0) > 1e-6:
            sys.exit(f"{csv}: sample_rate {fps}, expected 100")
        rows = rotate(header, rows, yaw)[::2]
        (r2r / clip).mkdir(exist_ok=True)
        with open(r2r / clip / f"{clip}.csv", "w") as f:
            for k, v in meta.items():
                f.write(f"# {k}: {'50.000000' if k == 'sample_rate' else v}\n")
            f.write(",".join(header) + "\n")
            np.savetxt(f, rows, delimiter=",", fmt="%.6f")
        shutil.copy2(src, geoms / f"{clip}.geoms.yaml")
        pairs.append(f"{clip}={clip}")
        prep[clip] = {"source": str(csv), "yaw": yaw, "frames_50hz": len(rows),
                      "terrain_from": str(src.resolve())}
        print(f"{clip}: yaw {np.degrees(yaw):+.1f} deg, {len(rows)} frames @ 50 Hz, terrain {src}", flush=True)
    if missing:
        print(f"no terrain, left out: {missing}", flush=True)
    py = sys.executable
    subprocess.run([py, "-m", "instinct_mj.scripts.acp.r2r_to_acp", "--r2r-out", str(r2r), "--geoms", str(geoms), "--clip-terrain", *pairs,
                    "--out", str(args.out)], check=True)
    subprocess.run([py, "-m", "instinct_mj.scripts.acp.label_contacts", "--dataset", str(args.out), "--robot", "rp1", "--workers", str(args.workers)],
                   check=True)
    with open(args.work / "prep.json", "w") as f:
        json.dump({"clips": prep, "missing_terrain": missing}, f, indent=1)


if __name__ == "__main__":
    main()

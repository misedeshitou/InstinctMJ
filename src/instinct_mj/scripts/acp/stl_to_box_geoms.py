"""Primitive terrain (``<terrain>.geoms.yaml``) of a scanned STL made of flat-topped, axis-aligned blocks: the floor and the boxes / steps / walls
standing on it. The ACP tasks need primitive terrains for the exact SDF contact (``rl/acp/sdf_contact.py``: the ``contact_violation`` term and
``contact_detect="sdf"``); the scanned terrain STLs of the datasets are meshes.

    python -m instinct_mj.scripts.acp.stl_to_box_geoms <terrain.stl> [--res 0.02] [--out <terrain>.geoms.yaml]

Method (2.5D): the top-surface height map of the STL (downward MuJoCo rays on a ``res`` grid over its xy bounds); the cells more than ``min_height`` above the floor are grouped into height levels (``level_tol``), every connected region of a
level is covered greedily by its largest rectangles of cells (down to ``min_area``; smaller remains are scan debris), and every rectangle becomes a
box from the floor to the level (its median height). The floor is one slab (top at the floor height, ``floor_half`` x / y half extents; the terrain
importer clips axis-aligned boxes to the tile). The floor height is the most frequent height of the scan; a scanned floor that undulates by a few cm
gets ``--min-height`` above its undulation, or its bumps become boxes. The report compares the height map of the boxes with the STL's on the scanned cells: inclined
surfaces (ramps), overhangs and curved tops are not representable and show up as large errors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy import ndimage

FLOOR_HALF_Z = 0.5  # m, half thickness of the floor slab


def height_map(stl: Path, res: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-surface heights (nx, ny) (NaN where no ray hits) and the cell centres x (nx,), y (ny,) in the STL frame."""
    lo, hi = trimesh.load(str(stl)).bounds
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><asset><mesh name="t" file="{stl.resolve()}"/></asset><worldbody><geom type="mesh" mesh="t"/></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    xs, ys = np.arange(lo[0] + res / 2, hi[0], res), np.arange(lo[1] + res / 2, hi[1], res)
    top = hi[2] + 1.0
    heights = np.full((len(xs), len(ys)), np.nan)
    geom_id = np.zeros(1, np.int32)
    down = np.array([0.0, 0.0, -1.0])
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            dist = mujoco.mj_ray(model, data, np.array([x, y, top]), down, None, 1, -1, geom_id)
            if dist >= 0:
                heights[i, j] = top - dist
    return heights, xs, ys


def largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    """Largest axis-aligned rectangle of True cells: (area, i0, i1, j0, j1), rows i0..i1-1, columns j0..j1-1 (histogram method per row)."""
    best = (0, 0, 0, 0, 0)
    run = np.zeros(mask.shape[1], dtype=int)
    for i in range(mask.shape[0]):
        run = np.where(mask[i], run + 1, 0)
        stack: list[int] = []
        for j in range(len(run) + 1):
            h = run[j] if j < len(run) else 0
            while stack and run[stack[-1]] >= h:
                top = stack.pop()
                left = stack[-1] + 1 if stack else 0
                area = run[top] * (j - left)
                if area > best[0]:
                    best = (int(area), i - run[top] + 1, i + 1, left, j)
            stack.append(j)
    return best


def fit_boxes(heights: np.ndarray, xs: np.ndarray, ys: np.ndarray, res: float, min_height: float, level_tol: float, min_area: float, floor_half: tuple[float, float]):
    """(geoms, floor height, the height map of the geoms on the grid)."""
    valid = np.isfinite(heights)
    # the floor: the most frequent height (1 cm bins; the floor is the largest surface of these scenes, its scan is not perfectly flat)
    counts, edges = np.histogram(heights[valid], bins=np.arange(np.nanmin(heights), np.nanmax(heights) + 0.02, 0.01))
    peak = int(np.argmax(counts))
    floor = float(np.median(heights[valid & (heights >= edges[peak] - 0.01) & (heights < edges[peak + 1] + 0.01)]))
    # a thick slab: a body sunk deeper than the half thickness of a thin slab is pushed out through its bottom (SDF / contact normal)
    geoms = [{"type": "box", "pos": [0.0, 0.0, round(floor - FLOOR_HALF_Z, 4)], "size": [float(floor_half[0]), float(floor_half[1]), FLOOR_HALF_Z]}]
    fitted = np.where(valid, floor, np.nan)
    raised = valid & (heights > floor + min_height)
    levels = np.round((heights - floor) / level_tol)
    min_cells = max(1, int(round(min_area / res**2)))
    for level in np.unique(levels[raised]):
        level_cells = raised & (levels == level)
        regions, num = ndimage.label(level_cells)
        for r in range(1, num + 1):
            remaining = regions == r
            while remaining.sum() >= min_cells:
                area, i0, i1, j0, j1 = largest_rectangle(remaining)
                if area < min_cells:
                    break
                top = float(np.median(heights[i0:i1, j0:j1][remaining[i0:i1, j0:j1]]))
                cx, cy = (xs[i0] + xs[i1 - 1]) / 2, (ys[j0] + ys[j1 - 1]) / 2
                hx, hy, hz = (i1 - i0) * res / 2, (j1 - j0) * res / 2, (top - floor) / 2
                r4 = lambda v: round(float(v), 4)  # noqa: E731  (plain floats for the yaml)
                geoms.append({"type": "box", "pos": [r4(cx), r4(cy), r4(floor + hz)], "size": [r4(hx), r4(hy), r4(hz)]})
                fitted[i0:i1, j0:j1] = np.fmax(fitted[i0:i1, j0:j1], top)
                remaining[i0:i1, j0:j1] = False
    return geoms, floor, fitted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stl", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <stl without .stl>.geoms.yaml")
    parser.add_argument("--res", type=float, default=0.02, help="height-map grid [m]")
    parser.add_argument("--min-height", type=float, default=0.05, help="cells this far above the floor are a block [m]")
    parser.add_argument("--level-tol", type=float, default=0.05, help="height quantum of the block levels [m]")
    parser.add_argument("--min-area", type=float, default=0.01, help="smallest block footprint [m^2]; smaller remains are dropped as scan debris")
    parser.add_argument("--floor-half", type=float, nargs=2, default=(14.0, 9.0), help="half extents of the floor slab [m]")
    args = parser.parse_args()
    heights, xs, ys = height_map(args.stl, args.res)
    geoms, floor, fitted = fit_boxes(heights, xs, ys, args.res, args.min_height, args.level_tol, args.min_area, tuple(args.floor_half))
    out = args.out or args.stl.with_suffix(".geoms.yaml")
    with open(out, "w") as f:
        yaml.safe_dump(geoms, f, sort_keys=False)
    err = np.abs(fitted - heights)[np.isfinite(heights)]
    print(f"{args.stl.name}: floor z {floor:+.3f} m, {len(geoms) - 1} boxes + floor slab -> {out}")
    print(f"  height error over {err.size} scanned cells: median {np.median(err) * 100:.1f} cm, p99 {np.quantile(err, 0.99) * 100:.1f} cm, max {err.max() * 100:.1f} cm; "
          f"cells > 2 cm off: {(err > 0.02).mean() * 100:.2f} %, > 5 cm: {(err > 0.05).mean() * 100:.2f} %")
    for g in geoms[1:]:
        print(f"  box centre {g['pos']} half extents {g['size']}")


if __name__ == "__main__":
    main()

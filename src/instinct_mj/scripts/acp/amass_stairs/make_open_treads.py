"""Staircase boxes (build_staircase.py: one box per step, floor to tread) -> open treads: every step becomes a slab of THICK under its tread
height (no riser faces, open underneath); the floor slab is kept.

    python make_open_treads.py <geoms_stairs dir> <out dir> [--thick 0.04]
"""
import argparse
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--thick", type=float, default=0.04)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(args.src.glob("*.geoms.yaml")):
    g = yaml.safe_load(open(f))
    floor = g[0]["pos"][2] + g[0]["size"][2]
    out = [g[0]]
    for b in g[1:]:
        top = b["pos"][2] + b["size"][2]
        lo = max(top - args.thick, floor)
        out.append({**b, "pos": [b["pos"][0], b["pos"][1], round((top + lo) / 2, 5)], "size": [b["size"][0], b["size"][1], round((top - lo) / 2, 5)]})
    with open(args.out / f.name, "w") as fh:
        yaml.safe_dump(out, fh, sort_keys=False)
    n += 1
print(n, "terrains ->", args.out)

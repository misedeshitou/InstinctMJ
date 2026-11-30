"""Widen the beam of the RP1 beam clips (``acp_motions_rp1_beam_v*``: floor / beam / floor over a pit, ``beam_onoff``) and keep everything else.

    python -m instinct_mj.scripts.acp.widen_beam --data <beam dataset> --out <dir> --width 0.24

The beam is the one box of a clip terrain that is neither a floor slab (top z = 0, full tile width) nor the pit floor: its half width in y is set to
``--width / 2`` around its centre line; length, height and every other box stay. The motions and sidecars are linked unchanged (the stance on the beam is
on its centre line, so every foot stays on the beam top). ``<out>/widen_beam.yaml`` records the old and new widths per clip.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from instinct_mj.scripts.acp.beam_to_train import write_stl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=float, required=True, help="m: new beam width")
    args = ap.parse_args()
    data, out = args.data.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(data / "metadata.yaml"))
    (out / "terrains").mkdir(parents=True)
    (out / "motions").mkdir()
    report = {}
    for t in meta["terrains"]:
        geoms = yaml.safe_load(open(data / t["terrain_geoms"]))
        tile_hy = max(g["size"][1] for g in geoms)
        beams = [g for g in geoms if g["size"][1] < tile_hy]
        if len(beams) != 1:
            raise SystemExit(f"{t['terrain_geoms']}: expected one beam box narrower than the tile, got {len(beams)}")
        b = beams[0]
        old = 2 * b["size"][1]
        b["size"][1] = round(args.width / 2, 5)
        stem = Path(t["terrain_file"]).stem
        with open(out / t["terrain_geoms"], "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        write_stl(geoms, out / t["terrain_file"])
        report[stem] = dict(old_width=round(old, 4), new_width=args.width, beam_length=round(2 * b["size"][0], 4), beam_height=round(2 * b["size"][2], 4))
    for e in meta["motion_files"]:
        for suffix in (".npz", ".contacts.npz"):
            src = data / (e["motion_file"][:-4] + suffix)
            os.symlink(os.path.realpath(src), out / (e["motion_file"][:-4] + suffix))
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    with open(out / "widen_beam.yaml", "w") as f:
        yaml.safe_dump(dict(source=str(data), width=args.width, terrains=report), f, sort_keys=False)
    print(f"{len(report)} terrains: beam width {sorted({r['old_width'] for r in report.values()})} -> {args.width} m, {len(meta['motion_files'])} clips linked")


if __name__ == "__main__":
    main()

"""Copy an RP1 hhtools preset and re-weight the IK so the forward bend of the human spine is done with the hips.

RP1 has no waist pitch (waist_roll + waist_yaw only), so its whole upper body has the pelvis pitch. The stock weights track the human
pelvis orientation (r_weight hips 2.0, chest 0.5): a human who leans the pelvis back and curls the spine forward (Mixamo ladder clips:
pelvis 18-28 deg back, hips->shoulders only 7 deg) gives an RP1 whose torso stays 8-24 deg further back. Here the pelvis rotation
target is mostly dropped and the chest one (canonical chest = Mixamo Spine2, robot waist_roll_link, whose pitch is the pelvis pitch)
takes over, optionally with a stronger pull of the shoulder joints to the human ones: the IK then pitches the pelvis forward and
the hip pitch joints flex to keep knees / feet on their targets.

    python hip_bend_preset.py --src ~/rp1_resources/hhtools_robots_ladder/rp1 --dst ~/rp1_resources/hhtools_robots_hipbend/rp1 \
        --hips-r 0.2 --chest-r 3.0 --shoulder-t 2.0
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ruamel.yaml import YAML


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--hips-r", type=float, required=True, help="r_weight of hips (stock 2.0)")
    ap.add_argument("--chest-r", type=float, required=True, help="r_weight of chest (stock 0.5)")
    ap.add_argument("--chest-t", type=float, default=None, help="t_weight of chest (stock 0.5)")
    ap.add_argument("--shoulder-t", type=float, default=None, help="t_weight of left/right_shoulder (stock 0.5)")
    args = ap.parse_args()
    if args.dst.resolve() == args.src.resolve():
        raise SystemExit("--dst must differ from --src")
    if args.dst.exists():
        shutil.rmtree(args.dst)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(args.src, args.dst, symlinks=True)
    yaml = YAML()
    yaml.preserve_quotes = True
    p = args.dst / "robot.yaml"
    doc = yaml.load(p.read_text())
    w = doc["weights"]
    before = {k: dict(w[k]) for k in ("t_weight", "r_weight")}
    w["r_weight"]["hips"] = args.hips_r
    w["r_weight"]["chest"] = args.chest_r
    if args.chest_t is not None:
        w["t_weight"]["chest"] = args.chest_t
    if args.shoulder_t is not None:
        w["t_weight"]["left_shoulder"] = w["t_weight"]["right_shoulder"] = args.shoulder_t
    with p.open("w") as f:
        yaml.dump(doc, f)
    for k in ("t_weight", "r_weight"):
        ch = {j: f"{before[k][j]} -> {w[k][j]}" for j in w[k] if before[k][j] != w[k][j]}
        print(f"{args.dst}: {k} {ch}")


if __name__ == "__main__":
    main()

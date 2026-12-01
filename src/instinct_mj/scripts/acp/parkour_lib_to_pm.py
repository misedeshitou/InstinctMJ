"""yzq's PartyMimic RP1 parkour library -> clips in the input format of ``partymimic_to_acp`` (50 Hz, ``terrain`` box rows, ASCII names).

    python -m instinct_mj.scripts.acp.parkour_lib_to_pm --src <rp1_parkour dir> --out <dir> [--takes PKO002 PKO003 ...] [--prefix vault]
    python -m instinct_mj.scripts.acp.parkour_lib_to_pm --src <retarget/rp1_parkour dir> --out <dir> --fit-boxes [--takes ...]
    python -m instinct_mj.scripts.acp.partymimic_to_acp --src <dir> --out <dataset dir> --group-sub '_\d+(_p\d+)?$'

Source: PartyMimic ``tools/data/rp1_terrain.py clean`` (the PARC-style parkour mocap ``hhtools_parkour_mocap`` retargeted human -> RP1 by hhtools'
interaction-mesh retargeter, cut into pieces ``<take>[_p<k>]`` of good frames): per piece ``<piece>.npz`` (``fps`` = the source rate, 120;
``body_pos_w`` / ``body_quat_w`` [T, 1, *] wxyz base pose, ``joint_pos`` [T, 28] in the joint order of rp1_28dof = ``PM_RP1_JOINTS``) and
``terrain.json`` {piece: [[cx, cy, cz, hx, hy, hz, yaw], ...]}, the upright boxes (at most 16, floor at z = 0) the piece was checked against.

Per piece:
  * name: ``D0429_PKO003_长方形越障_高_10_Sk00_035_p0`` -> ``<prefix>_pko003_rect_high_10_p0`` (``NAMES`` translates the take words).
  * rate: resampled to 50 Hz (base position and joints linear, base orientation slerp).
  * frame: rotated about z by the multiple of 90 deg that turns the pelvis travel (first -> last frame) to +x (the ACP tile is 14 m along x,
    6 m along y); the boxes stay axis-aligned (half sizes swapped at 90 / 270 deg) and are written with yaw 0, so ``partymimic_to_acp`` keeps
    this frame and only centres the clip on its first box.
  * pieces without a box (the walk before / after an obstacle) are left out (``partymimic_to_acp --flat`` would keep them).

``--fit-boxes``: the input is the uncut retarget output of ``rp1_terrain.py batch`` (``<clip>.npz``, whole clips, no penetration fix, no
``terrain.json``; the terrain as ``terrain_hf`` [nx, ny] heights at ``terrain_origin`` + (i, j) * ``terrain_dx``, i along x, floor at 0). Each
connected region higher than ``MIN_HEIGHT`` becomes one box: its cell bounding rectangle + dx / 2, its median height. Meant for the flat-topped
rectangular obstacles (PKO001-003, PKO014): a region whose heights spread by more than ``MAX_SPREAD`` (a sloped / trapezoid top) is left out.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

FPS = 50.0
MIN_HEIGHT = 0.1  # m: --fit-boxes, cells higher than this are obstacle
MAX_SPREAD = 0.05  # m: --fit-boxes, p95 - p5 of the heights of a region above this is not a flat-topped box
NAMES = {
    "长方形越障": "rect", "梯形越障": "trap", "斜面跑酷": "sloperun", "斜面空翻": "slopeflip", "过独木桥": "beam", "组合跑": "combo",
    "最低": "lowest", "低": "low", "中": "mid", "高": "high", "斜坡": "slope", "高斜坡": "highslope", "高宽": "highwide",
}  # fmt: skip
PIECE = re.compile(r"^D\d+_(PKO\d+)_(.+?)_(\d+)_Sk\d+_\d+(_p\d+)?$")


def ascii_name(piece: str, prefix: str) -> str | None:
    m = PIECE.match(piece)
    if not m:
        return None
    take, words, num, part = m.groups()
    parts = [NAMES[w] for w in words.split("_") if w]
    return "_".join([prefix, take.lower(), *parts, f"{int(num):02d}"]) + (part or "")


def quat_slerp(q0: np.ndarray, q1: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Row-wise slerp of unit quaternions (wxyz) q0, q1 [N, 4] at s [N]."""
    dot = (q0 * q1).sum(-1)
    q1 = np.where(dot[:, None] < 0, -q1, q1)
    dot = np.abs(dot).clip(-1.0, 1.0)
    th = np.arccos(dot)
    small = th < 1e-6
    sin = np.where(small, 1.0, np.sin(th))
    a = np.where(small, 1.0 - s, np.sin((1.0 - s) * th) / sin)
    b = np.where(small, s, np.sin(s * th) / sin)
    q = a[:, None] * q0 + b[:, None] * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def resample(pos: np.ndarray, quat: np.ndarray, joints: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(0.0, (len(pos) - 1) / fps + 1e-9, 1.0 / FPS) * fps
    i = np.minimum(np.floor(t).astype(int), len(pos) - 2)
    s = t - i
    lin = lambda x: x[i] + s[:, None] * (x[i + 1] - x[i])  # noqa: E731
    return lin(pos), quat_slerp(quat[i], quat[i + 1], s), lin(joints)


def fit_boxes(hf: np.ndarray, origin: np.ndarray, dx: float) -> tuple[np.ndarray, list[dict]]:
    """Boxes [cx, cy, cz, hx, hy, hz, yaw] of the regions of a height field higher than MIN_HEIGHT, and per region its fill / spread
    (a region that is not flat-topped raises ValueError)."""
    from scipy import ndimage

    lab, n = ndimage.label(hf > MIN_HEIGHT)
    boxes, info = [], []
    for k in range(1, n + 1):
        ii, jj = np.nonzero(lab == k)
        if len(ii) < 4:
            continue
        h = hf[ii, jj]
        spread = float(np.percentile(h, 95) - np.percentile(h, 5))
        fill = len(ii) / ((np.ptp(ii) + 1) * (np.ptp(jj) + 1))
        info.append({"cells": int(len(ii)), "fill": round(float(fill), 3), "spread": round(spread, 3), "height": round(float(np.median(h)), 3)})
        if spread > MAX_SPREAD:
            raise ValueError(f"region of {len(ii)} cells with heights spread over {spread:.3f} m (not a flat-topped box)")
        x0, x1 = origin[0] + ii.min() * dx - dx / 2, origin[0] + ii.max() * dx + dx / 2
        y0, y1 = origin[1] + jj.min() * dx - dx / 2, origin[1] + jj.max() * dx + dx / 2
        top = float(np.median(h))
        boxes.append([(x0 + x1) / 2, (y0 + y1) / 2, top / 2, (x1 - x0) / 2, (y1 - y0) / 2, top / 2, 0.0])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 7), info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="the library dir (<piece>.npz + terrain.json)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--takes", nargs="*", default=None, help="take ids to keep (e.g. PKO002 PKO014); default: all")
    parser.add_argument("--prefix", default="vault", help="name prefix (= start of the group: runner.clip_family maps vault* to the vault family)")
    parser.add_argument("--fit-boxes", action="store_true", help="whole uncut clips: boxes fitted to terrain_hf instead of terrain.json")
    args = parser.parse_args()
    terrain = {} if args.fit_boxes else json.loads((args.src / "terrain.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"source": str(args.src.resolve()), "takes": args.takes, "pieces": {}, "skipped": {}}
    for path in sorted(args.src.glob("*.npz")):
        piece = path.stem
        m = PIECE.match(piece)
        if not m or (args.takes and m.group(1) not in args.takes):
            continue
        d = np.load(path)
        fit = None
        if args.fit_boxes:
            try:
                boxes, fit = fit_boxes(d["terrain_hf"].astype(np.float64), np.asarray(d["terrain_origin"], dtype=np.float64), float(d["terrain_dx"]))
            except ValueError as e:
                report["skipped"][piece] = str(e)
                continue
        else:
            boxes = np.asarray(terrain.get(piece, []), dtype=np.float64).reshape(-1, 7)
        if not len(boxes):
            report["skipped"][piece] = "no box"
            continue
        if np.abs(np.sin(2 * boxes[:, 6])).max() > 1e-3:
            report["skipped"][piece] = "box not axis-aligned"
            continue
        fps = float(np.ravel(d["fps"])[0])
        pos, quat, joints = resample(d["body_pos_w"][:, 0].astype(np.float64), d["body_quat_w"][:, 0].astype(np.float64),
                                     d["joint_pos"].astype(np.float64), fps)  # fmt: skip
        travel = pos[-1, :2] - pos[0, :2]
        k = int(np.round(-np.arctan2(travel[1], travel[0]) / (np.pi / 2))) % 4  # quarter turns that take the travel to +x
        a = k * np.pi / 2
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, -s], [s, c]])
        pos[:, :2] = pos[:, :2] @ R.T
        qz = np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
        w1, x1, y1, z1 = qz
        w2, x2, y2, z2 = quat.T
        quat = np.stack((w1 * w2 - z1 * z2, w1 * x2 - z1 * y2, w1 * y2 + z1 * x2, w1 * z2 + z1 * w2), -1)  # qz * q (qz has only w, z)
        rows = np.zeros((len(boxes), 10))
        rows[:, :2] = boxes[:, :2] @ R.T
        rows[:, 2] = boxes[:, 2]
        swap = (k % 2 == 1) ^ (np.abs(np.cos(boxes[:, 6])) < 0.5)
        rows[:, 3] = np.where(swap, boxes[:, 4], boxes[:, 3])
        rows[:, 4] = np.where(swap, boxes[:, 3], boxes[:, 4])
        rows[:, 5] = boxes[:, 5]
        rows[:, 6] = 1.0
        name = ascii_name(piece, args.prefix)
        np.savez(args.out / f"{name}.npz", fps=np.array([FPS]), body_pos_w=pos[:, None].astype(np.float32),
                 body_quat_w=quat[:, None].astype(np.float32), joint_pos=joints.astype(np.float32), terrain=rows)  # fmt: skip
        report["pieces"][name] = {"source": piece, "source_frames": d["source_frames"].tolist() if "source_frames" in d.files else None,
                                  "frames": len(pos), "quarter_turns": k, "boxes": len(boxes),
                                  "top": round(float((boxes[:, 2] + boxes[:, 5]).max()), 3), "fit": fit}  # fmt: skip
        print(f"{piece} -> {name}: {len(pos)} frames, {k} quarter turns, {len(boxes)} boxes")
    (args.out / "pieces.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"{len(report['pieces'])} pieces -> {args.out}, {len(report['skipped'])} skipped")


if __name__ == "__main__":
    main()

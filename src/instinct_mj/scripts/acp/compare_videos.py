"""Side-by-side comparison video of two reference renders (render_replay --side-only): left = before, right = after, aligned in time.

    python -m instinct_mj.scripts.acp.compare_videos before.mp4 after.mp4 --out cmp.mp4 [--hold-before N] [--labels "before: ..." "after: ..."]

``--hold-before N``: the before video holds its first frame for N frames (the after clip got N extra frames at the start, e.g. the start from
rest of repair_glitch_frames: 10 frames at 50 Hz = 20 video frames at 0.5x... pass the count in video frames). The shorter side holds its last
frame at the end; a negative --hold-before drops that many frames from the start of the before video (frames cut from the after clip). A banner on top names the two sides.
"""

from __future__ import annotations

import argparse

import mediapy
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--out", required=True)
    p.add_argument("--hold-before", type=int, default=0, help="video frames the before side holds its first frame")
    p.add_argument("--labels", nargs=2, default=("BEFORE", "AFTER"))
    args = p.parse_args()
    a, b = mediapy.read_video(args.before), mediapy.read_video(args.after)
    if args.hold_before > 0:
        a = np.concatenate([np.repeat(a[:1], args.hold_before, 0), a])
    elif args.hold_before < 0:  # the after clip lost frames at the start: the before video skips them
        a = a[-args.hold_before:]
    n = max(len(a), len(b))
    pad = lambda v: np.concatenate([v, np.repeat(v[-1:], n - len(v), 0)]) if len(v) < n else v  # noqa: E731
    a, b = pad(a), pad(b)
    h, w = a.shape[1], a.shape[2]
    font = ImageFont.load_default(size=20)
    banner = Image.new("RGB", (2 * w + 6, 34), (20, 20, 24))
    dr = ImageDraw.Draw(banner)
    for k, (lab, col) in enumerate(zip(args.labels, ((255, 170, 120), (130, 230, 140)))):
        dr.text((k * (w + 6) + 10, 6), lab, fill=col, font=font)
    banner = np.asarray(banner)
    sep = np.full((h, 6, 3), 255, np.uint8)
    frames = [np.concatenate([banner, np.concatenate([a[i], sep, b[i]], axis=1)], axis=0) for i in range(n)]
    mediapy.write_video(args.out, frames, fps=25, codec="h264", crf=28)
    print(f"{args.out}: {n} frames")


if __name__ == "__main__":
    main()

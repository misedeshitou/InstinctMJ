"""Headless side+top-down GIF of a TerrainMotion clip walking across its beam, for a quick visual sanity check
without a display (EGL offscreen rendering). Mirrors the camera/pose plumbing in penetration_gallery.py.

    python -m instinct_mj.scripts.acp.render_beam_clip --dataset ~/Datasets/acp/acp_beam_smoke_v0 \
        --clip motions/walking_medium07.retargetted.npz --out /tmp/walking_medium07.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw

from instinct_mj.rl.acp.robot_profile import get_profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--clip", required=True, help="motion_file path relative to --dataset, e.g. motions/x.npz")
    parser.add_argument("--out", required=True)
    parser.add_argument("--robot", default="g1", help="ACP robot profile of the motion (g1, rp1)")
    parser.add_argument("--stride", type=int, default=2, help="keep every Nth frame")
    parser.add_argument("--panel", type=int, default=420, help="panel width in px (panel is 4:3)")
    args = parser.parse_args()

    profile = get_profile(args.robot)
    dataset = Path(args.dataset).expanduser()
    meta = yaml.safe_load((dataset / "metadata.yaml").read_text())
    entry = next(e for e in meta["motion_files"] if e["motion_file"] == args.clip)
    terrain = next(t for t in meta["terrains"] if t["terrain_id"] == entry["terrain_id"])
    motion = dict(np.load(dataset / args.clip))

    spec = profile.get_spec(simplified_collision=True)
    for i, g in enumerate(yaml.safe_load((dataset / terrain["terrain_geoms"]).read_text())):
        spec.worldbody.add_geom(
            name=f"terrain_{i}",
            type=getattr(mujoco.mjtGeom, "mjGEOM_" + g["type"].upper()),
            pos=g["pos"],
            quat=g.get("quat", [1, 0, 0, 0]),
            size=list(g["size"]) + [0.0] * (3 - len(g["size"])),
            rgba=[0.64, 0.67, 0.70, 1.0],
            group=0,
            contype=1,
            conaffinity=1,
        )
    model = spec.compile()
    data = mujoco.MjData(model)
    model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
    model.vis.headlight.diffuse[:] = [0.6, 0.6, 0.6]
    model.vis.headlight.specular[:] = [0.1, 0.1, 0.1]
    robot_ids = [g for g in range(model.ngeom) if model.geom_group[g] == 3]
    model.geom_rgba[robot_ids] = [0.18, 0.47, 0.76, 1.0]

    names = list(motion["joint_names"])
    joints = [(model.jnt_qposadr[j], names.index(model.joint(j).name)) for j in range(1, model.njnt)]

    def pose(frame: int) -> None:
        data.qpos[:3] = motion["base_pos_w"][frame]
        data.qpos[3:7] = motion["base_quat_w"][frame]
        for addr, col in joints:
            data.qpos[addr] = motion["joint_pos"][frame, col]
        mujoco.mj_forward(model, data)

    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[0] = 1
    option.geomgroup[3] = 1
    side_cam = mujoco.MjvCamera()
    side_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    side_cam.azimuth, side_cam.elevation, side_cam.distance = 90.0, -8.0, 1.8
    top_cam = mujoco.MjvCamera()
    top_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    top_cam.azimuth, top_cam.elevation, top_cam.distance = 90.0, -89.0, 1.3

    w = args.panel
    h = int(w * 0.75)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
    model.vis.global_.offheight = max(model.vis.global_.offheight, h)
    n_frames = len(motion["base_pos_w"])
    fps = float(motion["framerate"]) / args.stride
    gif_frames = []
    with mujoco.Renderer(model, width=w, height=h) as renderer:
        for frame in range(0, n_frames, args.stride):
            pose(frame)
            canvas = Image.new("RGB", (2 * w, h + 24), "white")
            draw = ImageDraw.Draw(canvas)
            for col, cam in enumerate((side_cam, top_cam)):
                cam.lookat[:] = data.body(profile.base_link).xpos
                renderer.update_scene(data, camera=cam, scene_option=option)
                canvas.paste(Image.fromarray(renderer.render().copy()), (col * w, 24))
            draw.text((8, 4), f"frame {frame}/{n_frames}  t={frame / motion['framerate']:.2f}s  side | top-down", fill="black")
            gif_frames.append(canvas)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out, save_all=True, append_images=gif_frames[1:], duration=int(1000 / fps), loop=0, optimize=True
    )
    print(f"wrote {out} ({len(gif_frames)} frames, {fps:.1f} fps, {out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

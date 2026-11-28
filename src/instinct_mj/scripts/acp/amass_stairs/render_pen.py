"""Penetration view of a staircase dataset (rp1_stairs / rp1_open): kinematic replay with the oblique stairs camera (render_stairs.py),
plus a magenta sphere at every robot collision geom that is > PEN_CM inside a step (mj_geomDistance witness point on the step), and
the worst frame (deepest body penetration) also as a close-up PNG with the depth / body written on it.

    python render_pen.py <dataset> <out_dir> <stairs_build.json> [clip_substring ...]
"""
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mediapy
import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
PEN = 0.02
root, out, build = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2]), json.load(open(sys.argv[3]))
filters = sys.argv[4:]
os.makedirs(out, exist_ok=True)
meta = yaml.safe_load(open(os.path.join(root, "metadata.yaml")))
terrains = {t["terrain_id"]: t for t in meta["terrains"]}
W, H = 640, 480
FONT = ImageFont.load_default(size=18)

for entry in meta["motion_files"]:
    name = os.path.splitext(os.path.basename(entry["motion_file"]))[0]
    if filters and not any(f in name for f in filters):
        continue
    motion = np.load(os.path.join(root, entry["motion_file"]))
    spec = get_acp_rp1_spec()
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_light(pos=[2, -2, 3], dir=[-0.5, 0.5, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.5, 0.5, 0.5])
    geoms = yaml.safe_load(open(os.path.join(root, terrains[entry["terrain_id"]]["terrain_geoms"])))
    for i, g in enumerate(geoms):
        rgba = [0.25, 0.27, 0.3, 1] if i == 0 else ([0.72, 0.68, 0.6, 1] if i % 2 else [0.64, 0.6, 0.53, 1])
        spec.worldbody.add_geom(name=f"terr_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=g["pos"], size=g["size"], rgba=rgba)
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    steps = [m.geom(f"terr_{i}").id for i in range(1, len(geoms))]
    robot = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] != 0]
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(motion["joint_names"]).index(n) for n in names]
    fps = float(motion["framerate"])
    step = max(1, int(round(fps / 30)))
    info = build.get(name, {})
    az = (90.0 if info.get("axis", "x") == "x" else 0.0) + 35.0
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.2, az, -22.0
    frames, worst = [], (0.0, None, None, None)
    ft = np.zeros(6)
    for f in range(0, len(motion["joint_pos"]), step):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = motion["base_pos_w"][f], motion["base_quat_w"][f], motion["joint_pos"][f, cols]
        mujoco.mj_kinematics(m, d)
        pens = []
        for g in robot:
            for t in steps:
                dist = mujoco.mj_geomDistance(m, d, g, t, 0.05, ft)
                if dist < -PEN:
                    pens.append((dist, g, ft[3:6].copy()))
        if pens and min(pens)[0] < worst[0]:
            dd, gg, pp = min(pens, key=lambda x: x[0])
            worst = (dd, f, m.body(m.geom_bodyid[gg]).name, pp)
        cam.lookat[:] = d.qpos[:3] - [0, 0, 0.3]
        r.update_scene(d, cam)
        for dist, g, p in pens:
            s = r.scene
            if s.ngeom < s.maxgeom:
                mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], p, np.eye(3).ravel(), [1, 0, 1, 1])
                s.ngeom += 1
        img = Image.fromarray(r.render())
        ImageDraw.Draw(img).text((8, 8), f"{name}  t={f / fps:.2f}s" + (f"  pen {min(pens)[0] * 100:.1f} cm" if pens else ""), fill=(255, 255, 255), font=FONT)
        frames.append(np.asarray(img))
    mediapy.write_video(os.path.join(out, f"{name}.mp4"), frames, fps=fps / step)
    if worst[1] is not None:
        dd, f, body, p = worst
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = motion["base_pos_w"][f], motion["base_quat_w"][f], motion["joint_pos"][f, cols]
        mujoco.mj_kinematics(m, d)
        close = mujoco.MjvCamera()
        close.distance, close.azimuth, close.elevation = 1.4, az, -15.0
        close.lookat[:] = p
        r.update_scene(d, close)
        s = r.scene
        mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], p, np.eye(3).ravel(), [1, 0, 1, 1])
        s.ngeom += 1
        img = Image.fromarray(r.render())
        ImageDraw.Draw(img).text((8, 8), f"{name}  t={f / fps:.2f}s  {body} {dd * 100:.1f} cm into a step", fill=(255, 255, 255), font=FONT)
        img.save(os.path.join(out, f"{name}_worst.png"))
        print(name, f"worst {dd * 100:.1f} cm at t={f / fps:.2f}s ({body})", flush=True)
    else:
        print(name, "no penetration >", PEN * 100, "cm", flush=True)
    r.close()

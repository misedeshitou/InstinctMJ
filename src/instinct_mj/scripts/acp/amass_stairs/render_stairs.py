"""Render every clip of a TerrainMotion dataset (metadata.yaml + motions/*.npz + terrains/*.geoms.yaml) to mp4.

Kinematic replay of the reference (no physics), RP1-24 on the clip's box terrain; red spheres = contact_flag bodies.
Staircase version (amass_stairs_oldcsv/rp1_stairs): oblique side camera across the stairs axis (from reports/stairs_build.json),
stone-coloured steps on a darker floor.
    python render_stairs.py <dataset> <out_dir> <stairs_build.json> [clip_substring ...]
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mediapy
import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

root, out = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
import json
build = json.load(open(sys.argv[3]))
filters = sys.argv[4:]
os.makedirs(out, exist_ok=True)
meta = yaml.safe_load(open(os.path.join(root, "metadata.yaml")))
terrains = {t["terrain_id"]: t for t in meta["terrains"]}
W, H = 640, 480

for entry in meta["motion_files"]:
    name = os.path.splitext(os.path.basename(entry["motion_file"]))[0]
    if filters and not any(f in name for f in filters):
        continue
    motion = np.load(os.path.join(root, entry["motion_file"]))
    cpath = os.path.join(root, entry["motion_file"].replace(".npz", ".contacts.npz"))
    contacts = np.load(cpath) if os.path.exists(cpath) else None
    spec = get_acp_rp1_spec()
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    geoms = yaml.safe_load(open(os.path.join(root, terrains[entry["terrain_id"]]["terrain_geoms"]))) or []
    spec.worldbody.add_light(pos=[2, -2, 3], dir=[-0.5, 0.5, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.5, 0.5, 0.5])
    for i, g in enumerate(geoms):
        rgba = [0.25, 0.27, 0.3, 1] if i == 0 else ([0.72, 0.68, 0.6, 1] if i % 2 else [0.64, 0.6, 0.53, 1])
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=g["pos"], size=g["size"], quat=g.get("quat", [1, 0, 0, 0]), rgba=rgba)
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(motion["joint_names"]).index(n) for n in names]
    fps = float(motion["framerate"])
    step = max(1, int(round(fps / 30)))
    cam = mujoco.MjvCamera()
    info = build.get(name, {})
    # azimuth 90 looks along +y (camera on -y): side view of stairs that climb along x; 0 for stairs along y. +35 deg oblique.
    cam.distance, cam.azimuth, cam.elevation = 3.2, (90.0 if info.get("axis", "x") == "x" else 0.0) + 35.0, -22.0
    frames = []
    for f in range(0, len(motion["joint_pos"]), step):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = motion["base_pos_w"][f], motion["base_quat_w"][f], motion["joint_pos"][f, cols]
        mujoco.mj_kinematics(m, d)
        cam.lookat[:] = d.qpos[:3] - [0, 0, 0.3]
        r.update_scene(d, cam)
        if contacts is not None:
            for p in contacts["contact_pos_w"][f][contacts["contact_flag"][f] > 0]:
                s = r.scene
                if s.ngeom < s.maxgeom:
                    mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.04, 0, 0], p, np.eye(3).ravel(), [1, 0, 0, 1])
                    s.ngeom += 1
        frames.append(r.render())
    path = os.path.join(out, f"{name}.mp4")
    mediapy.write_video(path, frames, fps=fps / step)
    r.close()
    print(path, len(frames), "frames")

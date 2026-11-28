"""Render G1 29-DoF clips (npz: base_pos_w, base_quat_w wxyz, joint_pos, joint_names, framerate) on their terrain geoms, side view.

    python render_g1.py <npz> <geoms.yaml> <out.mp4> [--azimuth 0] [--contacts <contacts.npz>]
Writes <out>.mp4 and <out>_strip.png (5 frames). Red spheres: contact_flag bodies of a contacts sidecar, if given.
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mediapy
import mujoco
import numpy as np
import yaml
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec as get_g1_spec
from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("geoms")
ap.add_argument("out")
ap.add_argument("--azimuth", type=float, default=0.0)
ap.add_argument("--robot", choices=("g1", "rp1"), default="g1")
ap.add_argument("--contacts", default=None)
ap.add_argument("--targets", default=None, help="<clip>.targets.npz of ladder_ik: green = pin target, red = the pinned limb point")
args = ap.parse_args()
LIMB_PT = {"left_ankle_roll_link": [0.07 if args.robot == "g1" else 0.08, 0, -0.035 if args.robot == "g1" else -0.045], "right_ankle_roll_link": [0.07 if args.robot == "g1" else 0.08, 0, -0.035 if args.robot == "g1" else -0.045],
           "left_wrist_yaw_link": [0.11, -0.01, 0], "right_wrist_yaw_link": [0.11, -0.01, 0],
           "left_wrist_link": [0.10, 0, 0], "right_wrist_link": [0.10, 0, 0]}
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
W, H = 640, 640
mo = np.load(args.npz)
spec = get_g1_spec() if args.robot == "g1" else get_acp_rp1_spec()
spec.worldbody.add_light(pos=[3, 2, 4], dir=[-0.5, -0.3, -0.8], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
geoms = yaml.safe_load(open(args.geoms))
for g in geoms[1:]:
    size = list(g["size"]) + [0] * (3 - len(g["size"]))
    spec.worldbody.add_geom(type=TYPES[g["type"]], pos=g["pos"], size=size, quat=g["quat"], rgba=[0.75, 0.55, 0.3, 1], contype=0, conaffinity=0)
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], rgba=[0.3, 0.32, 0.35, 1], contype=0, conaffinity=0)
m = spec.compile()
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
d = mujoco.MjData(m)
r = mujoco.Renderer(m, H, W)
names = [m.joint(j).name for j in range(1, m.njnt)]
cols = [list(mo["joint_names"]).index(n) for n in names]
fps = float(mo["framerate"])
ct = np.load(args.contacts) if args.contacts else None
tg = np.load(args.targets) if args.targets else None


def sphere(s, p, rgba, r=0.03):
    if s.ngeom < s.maxgeom:
        mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], np.asarray(p, float), np.eye(3).ravel(), np.array(rgba, np.float32))
        s.ngeom += 1
bp = mo["base_pos_w"]
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 4.2, args.azimuth, -10.0
cam.lookat[:] = [bp[:, 0].mean(), bp[:, 1].mean(), bp[:, 2].mean()]
cam.distance = max(4.0, 1.6 * float(np.ptp(bp[:, 1]) + np.ptp(bp[:, 2])) + 1.5)
frames = []
for f in range(len(bp)):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = bp[f], mo["base_quat_w"][f], mo["joint_pos"][f, cols]
    mujoco.mj_kinematics(m, d)
    r.update_scene(d, cam)
    if tg is not None and f < len(tg["pin"]):
        for li, body in enumerate(tg["limbs"]):
            if not np.isnan(tg["pin"][f, li, 0]):
                bid = m.body(str(body)).id
                sphere(r.scene, tg["pin"][f, li], [0.1, 0.9, 0.2, 1], 0.03)
                sphere(r.scene, d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ LIMB_PT[str(body)], [1, 0.15, 0.15, 1], 0.022)
    if ct is not None and f < len(ct["contact_flag"]):
        for p in ct["contact_pos_w"][f][ct["contact_flag"][f] > 0]:
            s = r.scene
            if s.ngeom < s.maxgeom:
                mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], p, np.eye(3).ravel(), np.array([1, 0, 0, 1], np.float32))
                s.ngeom += 1
    frames.append(r.render())
mediapy.write_video(args.out, frames, fps=fps)
idx = np.linspace(0, len(frames) - 1, 5).astype(int)
mediapy.write_image(args.out.replace(".mp4", "_strip.png"), np.concatenate([frames[i][:, 80:-80] for i in idx], 1))
print(args.out, len(frames), "frames")

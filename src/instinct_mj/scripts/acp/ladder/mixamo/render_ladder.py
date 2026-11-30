"""Render the RP1 ladder clips (ladder_to_acp output) side by side with the Mixamo source, marking the foot slide.

    python render_ladder.py <dataset dir> <npz50 dir> <out dir> [clips...]

Left: RP1 (kinematic replay) on the fitted ladder, side view. While the source toe is static (a human ladder contact), a green sphere marks
where the RP1 ankle was at the start of that contact and a red one where it is now (the gap = the slide); the slide in cm is in the title.
Right: the Mixamo source skeleton (joint positions, same view).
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
root, human, out = sys.argv[1:4]
filters = sys.argv[4:]
os.makedirs(out, exist_ok=True)
meta = yaml.safe_load(open(os.path.join(root, "metadata.yaml")))
terrains = {t["terrain_id"]: t for t in meta["terrains"]}
W, H = 640, 640
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
TOES = ("LeftToeBase", "RightToeBase")


def static_mask(x, fps, vmax=0.15, nmin=4):
    v = np.linalg.norm(np.gradient(x, 1.0 / fps, axis=0), axis=-1) < vmax
    m, i = np.zeros(len(x), bool), 0
    while i < len(v):
        if v[i]:
            j = i
            while j < len(v) and v[j]:
                j += 1
            if j - i >= nmin:
                m[i:j] = True
            i = j
        else:
            i += 1
    return m


def add_sphere(scn, p, rgba, r=0.03):
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], np.asarray(p, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1


def add_line(scn, a, b, rgba, w=0.012):
    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, [w, 0, 0], np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1


for entry in meta["motion_files"]:
    name = os.path.splitext(os.path.basename(entry["motion_file"]))[0]
    if filters and name not in filters:
        continue
    motion = np.load(os.path.join(root, entry["motion_file"]))
    hd = np.load(os.path.join(human, f"{name}.npz"), allow_pickle=True)
    bn = [str(n).split(":")[-1] for n in hd["bone_names"]]
    hp, parents = hd["positions"], hd["parent_indices"]
    spec = get_acp_rp1_spec()
    spec.worldbody.add_light(pos=[3, 0, 4], dir=[-0.6, 0, -0.8], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    geoms = yaml.safe_load(open(os.path.join(root, terrains[entry["terrain_id"]]["terrain_geoms"])))
    for g in geoms[1:]:
        spec.worldbody.add_geom(type=TYPES[g["type"]], pos=g["pos"], size=g["size"] + [0] * (3 - len(g["size"])), quat=g["quat"],
                                rgba=[0.85, 0.65, 0.3, 1] if g["type"] == "cylinder" else [0.55, 0.55, 0.6, 1], contype=0, conaffinity=0)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], rgba=[0.3, 0.32, 0.35, 1], contype=0, conaffinity=0)
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(motion["joint_names"]).index(n) for n in names]
    fps = float(motion["framerate"])
    T = min(len(motion["joint_pos"]), len(hp))
    feet = np.zeros((T, 2, 3))
    for f in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = motion["base_pos_w"][f], motion["base_quat_w"][f], motion["joint_pos"][f, cols]
        mujoco.mj_kinematics(m, d)
        feet[f] = [d.xpos[m.body(b).id] for b in FEET]
    st = np.stack([static_mask(hp[:T, bn.index(t)], fps) for t in TOES], 1)
    anchor = np.zeros_like(feet)
    for k in range(2):
        for f in range(T):
            anchor[f, k] = feet[f, k] if (not st[f, k] or f == 0 or not st[f - 1, k]) else anchor[f - 1, k]
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.6, 0.0, -8.0  # side view from +x: the climb (along -y) goes left/right
    lookat = np.array([float(np.mean(motion["base_pos_w"][:T, 0])), float(np.mean(motion["base_pos_w"][:T, 1])), float(np.mean(motion["base_pos_w"][:T, 2])) - 0.1])
    # the source skeleton is drawn in the same scene, shifted 1.4 m along +x... no: drawn as its own scene of lines, offset sideways in y
    hoff = np.array([0.0, 1.6, 0.0]) + np.r_[motion["base_pos_w"][0, :2] - hp[0, bn.index("Hips"), :2], 0.0]
    cam.lookat[:] = lookat + [0, 0.8, 0]
    cam.distance = 4.6
    frames = []
    for f in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = motion["base_pos_w"][f], motion["base_quat_w"][f], motion["joint_pos"][f, cols]
        mujoco.mj_kinematics(m, d)
        r.update_scene(d, cam)
        s = r.scene
        for j, pj in enumerate(parents):
            if pj >= 0:
                add_line(s, hp[f, j] + hoff, hp[f, pj] + hoff, [0.3, 0.6, 1.0, 1])
        for k, t in enumerate(TOES):
            if st[f, k]:
                add_sphere(s, hp[f, bn.index(t)] + hoff, [0.2, 0.9, 0.3, 1], 0.035)
                add_sphere(s, anchor[f, k], [0.2, 0.9, 0.3, 1])
                add_sphere(s, feet[f, k], [1.0, 0.2, 0.2, 1])
        frames.append(r.render())
    slide = [np.linalg.norm(feet[st[:, k], k] - anchor[st[:, k], k], axis=-1).max() * 100 if st[:, k].any() else 0 for k in range(2)]
    path = os.path.join(out, f"{name}.mp4")
    mediapy.write_video(path, frames, fps=fps)
    mediapy.write_image(os.path.join(out, f"{name}_mid.png"), np.concatenate([frames[T // 4], frames[T // 2], frames[3 * T // 4]], 1))
    r.close()
    print(path, T, "frames, max slide L/R %.1f / %.1f cm" % tuple(slide))

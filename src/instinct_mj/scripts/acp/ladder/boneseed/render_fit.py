"""Render the BONES-SEED ladder retargets on their fitted ladders (fit_ladder.py output), next to the source skeleton.

    CUDA_VISIBLE_DEVICES=<gpu> python render_fit.py <work dir> <out dir> --gpu <gpu> [stem ...]

Left: RP1 (28-DoF URDF meshes, exactly the hhtools CSV + the constant z shift) on the fitted terrain, side view following the pelvis.
Markers: the static contacts the fit used (green: foot on a rung, orange: foot on the platform, blue: palm, grey: unused).
Right: the source skeleton (hhtools NPZ of the BVH, its own world, toes marked green while static), same side view.
Overlay: frame / time, the fit (angle, spacing, rungs, how it was fitted) and the per-frame distance of each foot / palm to the nearest rung.
"""
import argparse
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("work")
p.add_argument("out")
p.add_argument("stems", nargs="*")
p.add_argument("--gpu", type=int, required=True)
args = p.parse_intermixed_args()
os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
import ctypes  # noqa: E402

import imageio_ffmpeg  # noqa: E402
import mediapy  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contacts import FEET, HANDS, mesh_verts, rp1_spec  # noqa: E402


def egl_device_of_gpu(gpu):
    from mujoco.egl import egl_ext
    from OpenGL import EGL

    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long))(
        ctypes.cast(EGL.eglGetProcAddress(b"eglQueryDeviceAttribEXT"), ctypes.c_void_p).value)
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    ordinal = visible.index(str(gpu)) if visible else gpu
    for i, d in enumerate(egl_ext.eglQueryDevicesEXT()):
        v = ctypes.c_long(-1)
        if query(ctypes.cast(d, ctypes.c_void_p).value, 0x323A, ctypes.byref(v)) and v.value == ordinal:
            return i
    raise SystemExit(f"no EGL device for GPU {gpu}")


os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_of_gpu(args.gpu))
mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
PW, PH = 640, 600
FONT = ImageFont.load_default(size=16)
WOOD = [0.62, 0.47, 0.32, 1]
PLAT = [0.45, 0.5, 0.6, 1]
COL = {"rung": [0.2, 0.9, 0.3, 1], "platform": [1.0, 0.6, 0.1, 1], "hand": [0.3, 0.6, 1.0, 1], "unused": [0.6, 0.6, 0.6, 1]}


def add_env(spec):
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.34, 0.36, 0.39], rgb2=[0.29, 0.31, 0.34], width=512, height=512)
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.05)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.62, 0.7], rgb2=[0.12, 0.13, 0.15], width=512, height=3072)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, 0.1], material="grid", contype=0, conaffinity=0)
    for light in list(spec.lights):
        spec.delete(light)
    spec.worldbody.add_light(pos=[0, 0, 6], dir=[0.3, 0.2, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7, 0.7, 0.7])
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = PW, PH


def add_capsule(scn, a, b, rgba, w):
    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, [w, 0, 0], np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1


def add_sphere(scn, c, rgba, r):
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], np.asarray(c, float),
                            np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1


def smooth(x, win):
    pad = np.pad(x, ((win // 2, win - 1 - win // 2), (0, 0)), mode="edge")
    k = np.ones(win) / win
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


def rung_dist(geoms, pts):
    """distance of points (N, 3) to the nearest rung axis segment (cylinder geoms), minus the rung radius."""
    best = np.full(len(pts), np.inf)
    for g in geoms:
        if g["type"] != "cylinder":
            continue
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, np.array(g["quat"], float))
        loc = (pts - np.array(g["pos"])) @ m.reshape(3, 3)
        loc[:, 2] = np.clip(loc[:, 2], -g["size"][1], g["size"][1]) - loc[:, 2]
        best = np.minimum(best, np.linalg.norm(loc, axis=1) - g["size"][0])
    return best


def render(stem):
    fit = args.work + "/fit"
    mo = np.load(f"{fit}/motions/{stem}.npz")
    fps, pos, quat, jp = float(mo["framerate"]), mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]
    geoms = yaml.safe_load(open(f"{fit}/terrains/{stem}.geoms.yaml"))
    cts = yaml.safe_load(open(f"{fit}/contacts/{stem}.yaml"))
    info = yaml.safe_load(open(f"{fit}/fit_summary.yaml"))["clips"][stem]
    src = np.load(f"{args.work}/npz50/{stem}.npz", allow_pickle=True)
    Hp, par, names = src["positions"], src["parent_indices"], [str(n) for n in src["bone_names"]]
    T = min(len(pos), len(Hp))

    spec = rp1_spec()
    add_env(spec)
    for i, g in enumerate(geoms[1:]):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX if g["type"] == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER,
                                size=list(g["size"]) + [0] * (3 - len(g["size"])), pos=g["pos"], quat=g["quat"],
                                rgba=PLAT if (g["type"] == "box" and g["size"][1] >= 0.9) else WOOD, contype=0, conaffinity=0)
    mr = spec.compile()
    dr = mujoco.MjData(mr)
    fid, hid = [mr.body(b).id for b in FEET], [mr.body(b).id for b in HANDS]
    fv = [mesh_verts(mr, b)[::3] for b in FEET]
    hcen = [mesh_verts(mr, b).mean(0) for b in HANDS]

    hs = mujoco.MjSpec()
    add_env(hs)
    mh = hs.compile()
    dh_ = mujoco.MjData(mh)
    mujoco.mj_forward(mh, dh_)

    yaw = np.radians(info["climb_dir_deg"])
    look_r = smooth(np.c_[pos[:T, :2], pos[:T, 2]], int(fps))
    hip = Hp[:T, names.index("Hips")]
    look_h = smooth(hip, int(fps))
    # source climb direction: the robot's is the source's after hhtools' heading alignment; use the source hands - hips
    hands_src = Hp[:T][:, [names.index("LeftHand"), names.index("RightHand")]]
    up = hands_src[:, :, 2] > hip[:, None, 2]
    dv = (hands_src[:, :, :2] - hip[:, None, :2])[up].mean(0) if up.any() else np.array([0.0, 1.0])
    hyaw = np.arctan2(dv[1], dv[0])
    cams = []
    for y in (yaw, hyaw):
        c = mujoco.MjvCamera()
        c.distance, c.elevation = 3.8, -15.0
        c.azimuth = float(np.degrees(y)) + 55.0  # behind-side of the climber: the platform stays behind the ladder
        cams.append(c)
    keep = [j for j in range(len(names)) if not any(k in names[j] for k in ("Thumb", "Index", "Middle", "Ring", "Pinky", "Eye", "Jaw", "End"))]
    body = [j for j in keep if par[j] >= 0 and par[j] in keep and names[j] != "Hips"]
    toes = [names.index("LeftToeBase"), names.index("RightToeBase")]
    tv = [np.linalg.norm(np.gradient(Hp[:T, t], 1 / fps, axis=0), axis=1) < 0.12 for t in toes]

    active = [[] for _ in range(T)]
    for c in cts:
        role = c["role"]
        if role in ("floor", "hand_below_pelvis_unused"):
            continue
        for f in range(c["frames"][0], min(c["frames"][1], T)):
            active[f].append((COL.get(role, COL["unused"]), c["point"]))

    rr, rh = mujoco.Renderer(mr, PH, PW, max_geom=6000), mujoco.Renderer(mh, PH, PW, max_geom=4000)
    frames = []
    for f in range(T):
        dr.qpos[:3], dr.qpos[3:7], dr.qpos[7:] = pos[f], quat[f], jp[f]
        mujoco.mj_kinematics(mr, dr)
        pts = []
        for k in range(2):
            w = fv[k] @ dr.xmat[fid[k]].reshape(3, 3).T + dr.xpos[fid[k]]
            low = w[:, 2].min()
            pts.append(np.r_[w[w[:, 2] < low + 0.015, :2].mean(0), low])
        for k in range(2):
            pts.append(dr.xmat[hid[k]].reshape(3, 3) @ hcen[k] + dr.xpos[hid[k]])
        dist = rung_dist(geoms, np.array(pts))
        cams[0].lookat[:] = [look_r[f, 0], look_r[f, 1], look_r[f, 2] - 0.1]
        cams[1].lookat[:] = [look_h[f, 0], look_h[f, 1], look_h[f, 2] - 0.1]
        rr.update_scene(dr, cams[0])
        for rgba, ptc in active[f]:
            add_sphere(rr.scene, ptc, rgba, 0.035)
        left = rr.render()
        rh.update_scene(dh_, cams[1])
        for j in body:
            add_capsule(rh.scene, Hp[f, j], Hp[f, par[j]], [0.35, 0.6, 1.0, 1], 0.02)
        for k in range(2):
            add_sphere(rh.scene, Hp[f, toes[k]], [0.2, 0.9, 0.3, 1] if tv[k][f] else [0.35, 0.6, 1.0, 1], 0.03)
        right = rh.render()
        img = Image.fromarray(np.concatenate([left, right], 1))
        d = ImageDraw.Draw(img)
        d.text((10, 8), f"RP1 hhtools retarget (no IK fix) | {stem[7:]}", fill=(255, 255, 255), font=FONT)
        d.text((10, 28), f"ladder {info['ladder_angle_deg']:.1f} deg, rungs {info['rung_spacing'] * 100:.1f} cm apart, {info['n_rungs']} rungs"
               + (f", platform {info['platform_top']:.2f} m" if info.get("platform_top") else ""), fill=(255, 255, 255), font=FONT)
        d.text((10, 48), f"fit: {info['fit']}", fill=(220, 220, 220), font=FONT)
        d.text((10, 68), f"z shift {info['z_shift']:+.2f} m (hhtools frame-0 anchor undone)", fill=(220, 220, 220), font=FONT)
        d.text((10, PH - 48), f"frame {f}/{T - 1}  t={f / fps:5.2f}s  ({fps:.0f} Hz, real time)", fill=(255, 255, 255), font=FONT)
        lab = ["footL", "footR", "palmL", "palmR"]
        d.text((10, PH - 26), "to nearest rung: " + "  ".join(f"{lab[i]} {dist[i] * 100:4.0f}" for i in range(4)) + " cm", fill=(255, 255, 255), font=FONT)
        d.text((PW + 10, 8), "source BVH (BONES-SEED, no ladder in the data)", fill=(255, 255, 255), font=FONT)
        d.text((PW + 10, PH - 26), "green toe = static", fill=(255, 255, 255), font=FONT)
        d.text((PW - 330, PH - 48), "markers: green rung foot, orange platform foot, blue palm", fill=(200, 200, 200), font=FONT)
        frames.append(np.asarray(img))
    out = os.path.join(args.out, stem + ".mp4")
    mediapy.write_video(out, frames, fps=fps)
    rr.close()
    rh.close()
    print(f"{stem}: {T} frames -> {out}", flush=True)


os.makedirs(args.out, exist_ok=True)
stems = args.stems or sorted(f[:-4] for f in os.listdir(args.work + "/fit/motions"))
for s in stems:
    render(s)

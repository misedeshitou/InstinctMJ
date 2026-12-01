"""Before / after comparison video of one ladder clip: a 2 x 2 grid (rows: before, after; columns: side view, back-oblique view), camera
following the pelvis, with the per-frame QA of ladder_qa.py --frames-dir drawn on each panel.

    python render_compare.py --before <dataset dir> --after <dataset dir> --qa-before <frames dir> --qa-after <frames dir> \
        --clip <clip stem> --out <out.mp4> [--az-side 60] [--az-back 160] [--size 480]

Per panel: hand markers (green = on the ladder by the ladder_qa rule, red = off), foot markers (blue = on a rung / the platform), text:
L/R hand ON/off, hip yaw L/R, foot-vs-rung angle L/R (90 = straight on, * = that foot on a rung), leg-rung clearance, the largest joint
excursion as a fraction of its range (0.9 = soft limit); red text = out of spec; a red bar when both hands are off during the climb;
the phase (walk / mount / climb / platform). --t-from / --t-to / --fps-out / --dist: a slowed close-up of a window (e.g. the mount). The two
versions are aligned at the frame the first foot steps onto the first rung (the shorter one is held at its ends).
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mediapy
import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_grip  # noqa: E402

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
ap = argparse.ArgumentParser()
ap.add_argument("--before", required=True)
ap.add_argument("--after", required=True)
ap.add_argument("--qa-before", required=True)
ap.add_argument("--qa-after", required=True)
ap.add_argument("--clip", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--az-side", type=float, default=15.0, help="side view: azimuth off the rung axis [deg]")
ap.add_argument("--az-back", type=float, default=30.0, help="back-oblique view: azimuth off straight behind the climber [deg]")
ap.add_argument("--size", type=int, default=480)
ap.add_argument("--label-before", default="before (v5 = ladder_v2)")
ap.add_argument("--label-after", default="after (v6)")
ap.add_argument("--max-frames", type=int, default=0, help="test: render only this many frames")
ap.add_argument("--t-from", type=float, default=None, help="window start, s relative to the first foot on a rung (aligned frame)")
ap.add_argument("--t-to", type=float, default=None, help="window end, s relative to the first foot on a rung")
ap.add_argument("--fps-out", type=float, default=50.0, help="video frame rate (25 = half speed)")
ap.add_argument("--dist", type=float, default=2.9, help="camera distance [m]")
ap.add_argument("--look-dz", type=float, default=0.05, help="camera target height above the (smoothed) pelvis [m]; the mount close-up looks lower")
ap.add_argument("--hands-before", default="capsule", choices=("capsule", "dh116s"))
ap.add_argument("--hands-after", default="dh116s", choices=("capsule", "dh116s"),
                help="dh116s: draw the hand_grip.py hand geoms (closed while the hand holds, else open) instead of the wrist capsule")
ap.add_argument("--gpu", type=int, default=None, help="physical GPU (must be in CUDA_VISIBLE_DEVICES); picks the matching EGL device")
ap.add_argument("--no-overlay", action="store_true", help="skip the bottom per-frame text box (hand/hip/foot/joint readout), to see the feet and floor unobstructed")
args = ap.parse_args()


def egl_device_of_gpu(gpu):
    """EGL device index whose EGL_CUDA_DEVICE_NV is this GPU (the CUDA ordinal, counted within CUDA_VISIBLE_DEVICES when set)."""
    import ctypes

    from mujoco.egl import egl_ext
    from OpenGL import EGL

    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long))(
        ctypes.cast(EGL.eglGetProcAddress(b"eglQueryDeviceAttribEXT"), ctypes.c_void_p).value)
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if visible and str(gpu) not in visible:
        raise SystemExit(f"GPU {gpu} is not in CUDA_VISIBLE_DEVICES={visible}")
    ordinal = visible.index(str(gpu)) if visible else gpu
    for i, dev in enumerate(egl_ext.eglQueryDevicesEXT()):
        v = ctypes.c_long(-1)
        if query(ctypes.cast(dev, ctypes.c_void_p).value, 0x323A, ctypes.byref(v)) and v.value == ordinal:
            return i
    raise SystemExit(f"no EGL device for GPU {gpu}")


if args.gpu is not None:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_of_gpu(args.gpu))
    print("EGL device", os.environ["MUJOCO_EGL_DEVICE_ID"], "for GPU", args.gpu, flush=True)
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
S = args.size
HAND_LP = np.array([0.10, 0, 0])
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
    FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
except OSError:
    FONT = FONT_B = ImageFont.load_default()


class Clip:
    def __init__(self, root, qa_dir, label, hands="capsule"):
        meta = yaml.safe_load(open(os.path.join(root, "metadata.yaml")))
        e = next(x for x in meta["motion_files"] if args.clip in x["motion_file"])
        stem = os.path.basename(e["motion_file"])[:-4]
        geoms = yaml.safe_load(open(os.path.join(root, meta["terrains"][e["terrain_id"]]["terrain_geoms"])))
        spec = get_acp_rp1_spec()
        self.dh = hands == "dh116s"
        if self.dh:
            hand_grip.add_hands(spec)
        spec.worldbody.add_light(pos=[3, 2, 5], dir=[-0.4, -0.3, -0.8], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        nr = 0
        for gi, g in enumerate(geoms[1:]):
            size = list(g["size"]) + [0] * (3 - len(g["size"]))
            plat = g["type"] == "box" and 0.05 < g["size"][0] < 5
            spec.worldbody.add_geom(name=f"rung{nr}" if g["type"] == "cylinder" else f"ter{gi}", type=TYPES[g["type"]], pos=g["pos"], size=size,
                                    quat=g["quat"], rgba=[0.55, 0.6, 0.68, 0.75] if plat else [0.8, 0.55, 0.25, 1], contype=0, conaffinity=0)
            nr += g["type"] == "cylinder"
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[8, 8, 0.1], rgba=[0.42, 0.44, 0.47, 1], contype=0, conaffinity=0)
        self.m = spec.compile()
        self.hgeo = hand_grip.hand_geom_ids(self.m) if self.dh else {}
        self.rgba0 = self.m.geom_rgba.copy()
        self.bar_g = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == 0 and (self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER
                      or (self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and self.m.geom_size[g][0] < 0.05))]
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = S, S
        self.m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
        self.m.vis.headlight.diffuse[:] = [0.55, 0.55, 0.55]
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, S, S)
        mo = np.load(os.path.join(root, e["motion_file"]))
        names = [self.m.joint(j).name for j in range(1, self.m.njnt)]
        cols = [list(mo["joint_names"]).index(n) for n in names]
        self.bp, self.bq, self.jp = mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"][:, cols]
        self.T = len(self.bp)
        self.qa = np.load(os.path.join(qa_dir, f"{stem}.npz"))
        self.closed = hand_grip.hand_closed_from(root, e["motion_file"], self.T) if self.dh else np.zeros((self.T, 2), bool)
        self.gbar = np.full((self.T, 2), np.nan)
        self.label = label
        self.hands = [self.m.body(b).id for b in ("left_wrist_link", "right_wrist_link")]
        self.feet = [self.m.body(b).id for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
        # per frame: leg (thigh / knee / shank) clearance to the rungs, and the largest joint excursion as a fraction of its range
        # (1 = hard limit, 0.9 = the task's soft limit)
        rid = [self.m.geom(f"rung{i}").id for i in range(nr)]
        leg = [g for g in range(self.m.ngeom) if self.m.geom_contype[g] and self.m.body(self.m.geom_bodyid[g]).name.endswith(
            ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link", "ankle_pitch_link"))]
        lo, hi = self.m.jnt_range[1:, 0], self.m.jnt_range[1:, 1]
        self.jfrac = (np.abs(self.jp - 0.5 * (lo + hi)) / (0.5 * (hi - lo))).max(1)
        self.jworst = [names[j].replace("_joint", "") for j in (np.abs(self.jp - 0.5 * (lo + hi)) / (0.5 * (hi - lo))).argmax(1)]
        self.legc = np.full(self.T, 9.0)
        ft = np.zeros(6)
        for f in range(self.T):
            self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = self.bp[f], self.bq[f], self.jp[f]
            mujoco.mj_kinematics(self.m, self.d)
            for g in leg:
                for r_ in rid:
                    self.legc[f] = min(self.legc[f], mujoco.mj_geomDistance(self.m, self.d, g, r_, 0.3, ft))
        # camera target: pelvis, smoothed (1 s), so the camera glides along the climb
        k = np.ones(51) / 51
        pad = np.pad(self.bp, ((25, 25), (0, 0)), mode="edge")
        self.look = np.stack([np.convolve(pad[:, i], k, "valid") for i in range(3)], 1)
        # view azimuths relative to the ladder (camera forward = (cos az, sin az)): side = along the rungs, back = from the climber
        # towards the ladder, so every clip gets the same views
        rung = next(g for g in geoms if g["type"] == "cylinder")
        m9 = np.zeros(9)
        mujoco.mju_quat2Mat(m9, np.array(rung["quat"], float))
        lat = m9.reshape(3, 3)[:, 2]
        n_c = self.bp[int(self.qa["tm"])] - np.array(rung["pos"], float)
        n_c -= (n_c @ lat) * lat
        n_c[2] = 0.0
        n_c /= np.linalg.norm(n_c)
        self.az_side = np.degrees(np.arctan2(lat[1], lat[0])) + args.az_side
        self.az_back = np.degrees(np.arctan2(-n_c[1], -n_c[0])) + args.az_back

    def render(self, f, az):
        f = int(np.clip(f, 0, self.T - 1))
        d = self.d
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = self.bp[f], self.bq[f], self.jp[f]
        mujoco.mj_kinematics(self.m, d)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = (self.az_side if az == "side" else self.az_back), -12.0, args.dist
        cam.lookat[:] = self.look[f] + np.array([0, 0, args.look_dz])
        if self.dh:
            for k in range(2):
                pc = d.xpos[self.hands[k]] + d.xmat[self.hands[k]].reshape(3, 3) @ hand_grip.CENTER[k]
                dd = [np.linalg.norm((pc - d.geom_xpos[g]) - ((pc - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)[:, 2]) * d.geom_xmat[g].reshape(3, 3)[:, 2])
                      for g in self.bar_g]
                self.gbar[f, k] = min(dd) if dd else np.nan
        if self.dh:  # only the hand state that applies is drawn
            self.m.geom_rgba[:] = self.rgba0
            for g in hand_grip.inactive_hand_geoms(self.hgeo, self.closed[f]):
                self.m.geom_rgba[g, 3] = 0.0
        self.r.update_scene(d, cam)
        sc = self.r.scene
        on = self.qa["on_lad"][f]
        for k in range(2):
            p = d.xpos[self.hands[k]] + d.xmat[self.hands[k]].reshape(3, 3) @ (hand_grip.CENTER[k] if self.dh else HAND_LP)
            if sc.ngeom < sc.maxgeom:
                rgba = np.array([0.1, 0.9, 0.2, 1] if on[k] else [1, 0.1, 0.1, 1], np.float32)
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], p, np.eye(3).ravel(), rgba)
                sc.ngeom += 1
        fon = self.qa["foot_rung"][f] | self.qa["foot_plat"][f]
        for k in range(2):  # feet: blue = on a rung / the platform (by the ladder_qa rule), grey = not
            p = d.xpos[self.feet[k]] + d.xmat[self.feet[k]].reshape(3, 3) @ np.array([0.08, 0, -0.045])
            if sc.ngeom < sc.maxgeom:
                rgba = np.array([0.15, 0.4, 1.0, 1] if fon[k] else [0.6, 0.6, 0.6, 1], np.float32)
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], p, np.eye(3).ravel(), rgba)
                sc.ngeom += 1
        img = Image.fromarray(self.r.render())
        dr = ImageDraw.Draw(img)
        q = self.qa
        tm, t0, t1 = int(q["tm"]), int(q["t0"]), int(q["t1"])
        phase = "walk" if f < tm else "mount" if f < t0 else "climb" if f < t1 else "platform"
        climb = bool(q["climb"][f])
        both_off = climb and not on.any()
        if both_off:
            dr.rectangle([0, 0, S, 26], fill=(200, 20, 20))
            dr.text((8, 4), "BOTH HANDS OFF THE LADDER", fill=(255, 255, 255), font=FONT_B)
        else:
            dr.rectangle([0, 0, S, 26], fill=(30, 30, 30))
            dr.text((8, 4), f"{self.label}", fill=(255, 255, 255), font=FONT_B)
        yaw, ang, fr = q["hip_yaw"][f], q["foot_ang"][f], q["foot_rung"][f]
        lines = [f"f {f:4d}  {phase}",
                 f"hand L {'ON ' if on[0] else 'off'}  R {'ON ' if on[1] else 'off'}",
                 f"hip yaw L {yaw[0]:4.0f}  R {yaw[1]:4.0f} deg",
                 f"foot-rung L {ang[0]:3.0f}{'*' if fr[0] else ' '} R {ang[1]:3.0f}{'*' if fr[1] else ' '}",
                 f"leg-rung gap {self.legc[f] * 100:5.1f} cm",
                 f"joint {self.jfrac[f]:.2f} of range ({self.jworst[f][:16]})"]
        if self.dh:
            lines.append(f"grip-bar L {self.gbar[f, 0] * 100:4.1f} R {self.gbar[f, 1] * 100:4.1f} cm" + (" (held)" if self.closed[f].any() else ""))
        if not args.no_overlay:
            dr.rectangle([0, S - 4 - 19 * len(lines), 340, S], fill=(0, 0, 0))
            for i, ln in enumerate(lines):
                col = (255, 255, 255)
                if i == 2 and climb and yaw.max() > 25:
                    col = (255, 90, 90)
                if i == 3 and climb and ((ang < 60) & fr).any():
                    col = (255, 90, 90)
                if i == 1 and both_off:
                    col = (255, 90, 90)
                if i == 4 and f >= tm and self.legc[f] < 0.03:
                    col = (255, 90, 90)
                if i == 5 and f >= tm and self.jfrac[f] > 0.9:
                    col = (255, 90, 90)
                dr.text((6, S - 2 - 19 * (len(lines) - i)), ln, fill=col, font=FONT)
        return np.asarray(img)


A = Clip(args.before, args.qa_before, args.label_before, args.hands_before)
B = Clip(args.after, args.qa_after, args.label_after, args.hands_after)
off_a, off_b = int(A.qa["tm"]), int(B.qa["tm"])
lead = max(off_a, off_b)
n = lead + max(A.T - off_a, B.T - off_b)
i0 = 0
if args.t_from is not None:
    i0 = max(0, lead + int(round(args.t_from * 50)))
if args.t_to is not None:
    n = min(n, lead + int(round(args.t_to * 50)))
if args.max_frames:
    n = min(n, i0 + args.max_frames)
frames = []
for i in range(i0, n):
    fa, fb = i - (lead - off_a), i - (lead - off_b)
    row_a = np.concatenate([A.render(fa, "side"), A.render(fa, "back")], 1)
    row_b = np.concatenate([B.render(fb, "side"), B.render(fb, "back")], 1)
    frames.append(np.concatenate([row_a, np.full((4, 2 * S, 3), 255, np.uint8), row_b], 0))
mediapy.write_video(args.out, frames, fps=args.fps_out)
print(args.out, len(frames), "frames")

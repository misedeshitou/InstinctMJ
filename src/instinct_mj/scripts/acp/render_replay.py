"""Videos of the tracker failure replays (``replay_episodes``) and of the reference clips themselves, with the numbers needed to tell a policy failure from a data problem.

Episode mode (``--episode <clip>__<mode>_e<k>.npz``): the robot of the episode (opaque) with the reference at the same time as a translucent green ghost on the clip
terrain, two views (side, perpendicular to the clip heading; oblique from behind), the reference feet / hands (green spheres) and the robot's (red) joined by a
line, the pelvis / foot errors next to the thresholds of the failure terminations, a strip chart of the errors over the episode and, at the end, the terminations
that fired (the last frame is held for 1.5 s). Played at half speed. ``--top`` swaps the oblique view for a top-down one with the pelvis paths (robot red,
reference green, the reference ahead faint); ``--decomp`` charts the foot error split into global drift / local pose / height (``foot_error.decompose``) and
marks the moment ``foot_pos_too_far`` fires or, in a ``--free`` replay, would fire (red frame, held for 1 s, banner). An episode recorded with the hand grasp
(``replay_episodes``: ``grasp_*`` arrays) shows the holds: a line from the grip point to its anchor on the bar coloured by the grip force (yellow -> red at the
max force), a blue grip sphere while the reference label holds a bar but the hand does not, the per-hand state and force in the text box, and a strip chart of
both grip forces (the max force dashed).

Reference mode (``--clip <name>``, ``--marks repair.yaml`` marks the frames a repair changed, ``--title`` adds a line): the reference clip alone (kinematic, no policy) on its terrain with per-frame data checks: signed distance of each foot (and
hand) collision capsule to the terrain (negative = inside), the contact flag of the sidecar, whether the foot stands on a raised block or on the ground, the
largest per-frame joint / pelvis jump. Prints a one-line summary per clip and writes it to ``--summary`` (yaml, appended).

    python -m instinct_mj.scripts.acp.render_replay --dataset <dir> --episode ep.npz --summary summary_robust.yaml --out ep.mp4 --gpu 3
    python -m instinct_mj.scripts.acp.render_replay --dataset <dir> --clip <name> --out ref.mp4 --gpu 3 [--summary data_checks.yaml]

``--gpu`` is the CUDA index (within ``CUDA_VISIBLE_DEVICES`` if set, as nvidia-smi otherwise); the EGL device of that GPU is looked up (EGL numbers them differently).
"""

from __future__ import annotations

import argparse
import ctypes
import os

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--episode", default=None, help="episode npz of replay_episodes")
parser.add_argument("--clip", default=None, help="reference mode: the clip name")
parser.add_argument("--summary", default=None, help="episode mode: summary_<mode>.yaml of replay_episodes; reference mode: yaml the data checks are added to")
parser.add_argument("--out", required=True)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--speed", type=float, default=0.5, help="playback speed")
parser.add_argument("--width", type=int, default=560, help="panel width (4:3)")
parser.add_argument("--window", default=None, help="episode mode: only the reference times t0,t1 [s] (e.g. the ladder mount)")
parser.add_argument("--marks", default=None, help="reference mode: frames to mark as modified, a repair.yaml of repair_glitch_frames (clips.<clip>.modified_frames) "
                    "or a yaml <clip>: [[a, b], ...]")
parser.add_argument("--side-only", action="store_true", help="reference mode: only the side view (one panel; for compare_videos)")
parser.add_argument("--title", default=None, help="reference mode: extra line under the clip name (e.g. the dataset version)")
parser.add_argument("--close", action="store_true", help="episode mode: close-up side view on the legs (distance 1.7 m) instead of the oblique view")
parser.add_argument("--top", action="store_true", help="episode mode: top-down view (with the pelvis paths of robot and reference) instead of the oblique view, "
                    "to see the global drift")
parser.add_argument("--decomp", action="store_true", help="episode mode: the strip chart shows the foot_pos_too_far error of the worse foot split into global drift "
                    "(pelvis xy + yaw), local pose (foot relative to the pelvis) and height (foot_error.decompose), with the threshold; and the frame turns red "
                    "where foot_pos_too_far fires / would fire (a --free replay), the moment is held for 1 s")
args = parser.parse_args()
os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"


def egl_device_of_gpu(gpu: int) -> int:
    from mujoco.egl import egl_ext
    from OpenGL import EGL

    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long))(
        ctypes.cast(EGL.eglGetProcAddress(b"eglQueryDeviceAttribEXT"), ctypes.c_void_p).value)
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    ordinal = visible.index(str(gpu)) if visible and str(gpu) in visible else gpu  # EGL_CUDA_DEVICE_NV counts within CUDA_VISIBLE_DEVICES
    for i, d in enumerate(egl_ext.eglQueryDevicesEXT()):
        v = ctypes.c_long(-1)
        if query(ctypes.cast(d, ctypes.c_void_p).value, 0x323A, ctypes.byref(v)) and v.value == ordinal:  # EGL_CUDA_DEVICE_NV
            return i
    raise SystemExit(f"no EGL device for GPU {gpu}")


os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_of_gpu(args.gpu))

import imageio_ffmpeg  # noqa: E402
import mediapy  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec  # noqa: E402

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
PW, PH = args.width, args.width * 3 // 4
CH = 130  # strip chart height
FONT = ImageFont.load_default(size=15)
FONT_BIG = ImageFont.load_default(size=22)
GROUND_RGBA, BLOCK_RGBA = [0.55, 0.57, 0.6, 1], [0.62, 0.47, 0.32, 1]
GHOST_RGBA = np.array([0.2, 0.85, 0.3, 0.32], dtype=np.float32)
FEET, HANDS = (3, 4), (7, 8)  # CONTACT_BODIES indices
LIMB_NAMES = {3: "L foot", 4: "R foot", 7: "L hand", 8: "R hand"}

meta = yaml.safe_load(open(os.path.join(args.dataset, "metadata.yaml")))
terrains = {t["terrain_id"]: t for t in meta["terrains"]}
entries = {os.path.splitext(os.path.basename(e["motion_file"]))[0]: e for e in meta["motion_files"]}
episode = dict(np.load(args.episode)) if args.episode else None
if episode is not None:
    tag = os.path.splitext(os.path.basename(args.episode))[0]
    clip = tag.rsplit("__", 1)[0]  # (clip names may contain "__")
else:
    tag = clip = args.clip
entry = entries[clip]
ref = np.load(os.path.join(args.dataset, entry["motion_file"]))
side = os.path.join(args.dataset, entry["motion_file"].replace(".npz", ".contacts.npz"))
contacts = dict(np.load(side)) if os.path.exists(side) else None
geoms = yaml.safe_load(open(os.path.join(args.dataset, terrains[entry["terrain_id"]]["terrain_geoms"]))) or []
is_ladder = clip.startswith("ladder")


def build(with_terrain: bool) -> mujoco.MjModel:
    spec = get_acp_rp1_spec()
    if with_terrain:
        spec.worldbody.add_light(pos=[0, 0, 5], dir=[0.3, 0.2, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
        for i, g in enumerate(geoms):
            size = list(g["size"]) + [0.0] * (3 - len(g["size"]))
            spec.worldbody.add_geom(name=f"terrain{i}", type=getattr(mujoco.mjtGeom, f"mjGEOM_{g['type'].upper()}"), pos=g["pos"], quat=g.get("quat", [1, 0, 0, 0]),
                                    size=size, rgba=GROUND_RGBA if i == 0 else BLOCK_RGBA, contype=0, conaffinity=0)
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = PW, PH
    m.vis.quality.shadowsize = 2048
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.35, 0.45  # the low side view sees the floor lit
    return m


m, mg = build(True), build(False)
d, dg = mujoco.MjData(m), mujoco.MjData(mg)
terrain_ids = [m.geom(f"terrain{i}").id for i in range(len(geoms))]
robot_joints = [m.joint(j).name for j in range(1, m.njnt)]
ref_cols = [list(ref["joint_names"]).index(n) for n in robot_joints]
fps = float(ref["framerate"])
T_ref = len(ref["joint_pos"])
coll = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] != 0]
limb_geoms = {k: [g for g in coll if m.body(m.geom_bodyid[g]).name.startswith(("left" if k in (3, 7) else "right")) and
                  m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link" if k in FEET else "wrist_link")] for k in (*FEET, *HANDS)}
body_geoms = [g for g in coll if not any(g in v for v in limb_geoms.values())]
assert all(limb_geoms.values()), {k: len(v) for k, v in limb_geoms.items()}


def set_pose(model_data: mujoco.MjData, model: mujoco.MjModel, p, q, j) -> None:
    model_data.qpos[:3], model_data.qpos[3:7], model_data.qpos[7:] = p, q, j
    mujoco.mj_kinematics(model, model_data)


def ref_frame(t: float) -> int:
    return int(min(max(round(t * fps), 0), T_ref - 1))


def terrain_dist(gs: list[int]) -> tuple[float, int]:
    """Signed distance of the geoms ``gs`` of the posed robot (``d``) to the terrain and the terrain geom index it is closest to."""
    best, which, ft = 1.0, -1, np.zeros(6)
    for g in gs:
        for i, tg in enumerate(terrain_ids):
            dist = mujoco.mj_geomDistance(m, d, g, tg, 0.5, ft)
            if dist < best:
                best, which = dist, i
    return best, which


# camera: heading of the clip (pelvis start -> end), side view perpendicular to it
delta = ref["base_pos_w"][-1, :2] - ref["base_pos_w"][0, :2]
heading = float(np.degrees(np.arctan2(delta[1], delta[0]))) if np.linalg.norm(delta) > 0.3 else 0.0
cams = [mujoco.MjvCamera(), mujoco.MjvCamera()]
cams[0].distance, cams[0].azimuth, cams[0].elevation = 3.2, heading + 90.0, -12.0  # side
cams[1].distance, cams[1].azimuth, cams[1].elevation = 3.0, heading + (150.0 if is_ladder else 200.0), -35.0  # oblique, from behind
if args.close:  # left: close side view at leg height; right: the usual side view
    cams[1].distance, cams[1].azimuth, cams[1].elevation = 3.2, heading + 90.0, -12.0
    cams[0].distance, cams[0].azimuth, cams[0].elevation = 1.7, heading + 90.0, -4.0
if args.top:  # right: from above, the clip heading pointing up
    cams[1].distance, cams[1].azimuth, cams[1].elevation = 5.0, heading, -89.0
renderer = mujoco.Renderer(m, PH, PW)
opt = mujoco.MjvOption()
pert = mujoco.MjvPerturb()


def add_sphere(scene, pos, radius, rgba) -> None:
    if scene.ngeom < scene.maxgeom:
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [radius, 0, 0], np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scene.ngeom += 1


def add_line(scene, a, b, width, rgba) -> None:
    if scene.ngeom < scene.maxgeom:
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
        scene.ngeom += 1


def add_ghost(scene) -> None:
    n0 = scene.ngeom
    mujoco.mjv_addGeoms(mg, dg, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    for i in range(n0, scene.ngeom):
        scene.geoms[i].rgba[:] = GHOST_RGBA
        scene.geoms[i].matid = -1


def panels(lookat, extra, lookat_close=None, extra_top=None) -> np.ndarray:
    """The two views; ``extra(scene)`` adds geoms to both, ``extra_top(scene)`` only to the top-down view (``--top``)."""
    imgs = []
    for k, cam in enumerate(cams[:1] if args.side_only else cams):
        cam.lookat[:] = lookat_close if (k == 0 and lookat_close is not None) else lookat
        renderer.update_scene(d, cam, opt)
        extra(renderer.scene)
        if k == 1 and args.top and extra_top is not None:
            extra_top(renderer.scene)
        imgs.append(renderer.render())
    return np.concatenate(imgs, axis=1)


def text_box(draw: ImageDraw.ImageDraw, xy, lines, font=FONT) -> None:
    x, y = xy
    h = font.size + 4
    w = max(draw.textlength(s, font=font) for s, _ in lines) + 12
    draw.rectangle([x, y, x + w, y + h * len(lines) + 6], fill=(0, 0, 0, 150))
    for k, (s, color) in enumerate(lines):
        draw.text((x + 6, y + 3 + k * h), s, fill=color, font=font)


def chart(series, thresholds, cursor, length, labels, marks=(), height=CH) -> Image.Image:
    """Strip chart of the error series (list of (values, rgb)) over the episode, threshold lines, the current step; ``marks``: (step, rgb, label)
    vertical lines (e.g. where a termination fires)."""
    W = 2 * PW
    img = Image.new("RGB", (W, height), (24, 24, 28))
    dr = ImageDraw.Draw(img)
    x0, x1, y0, y1, vmax = 50, W - 10, 8, height - 18, 0.8
    for i, rgb, lab in marks:
        xm = x0 + (x1 - x0) * i / max(length - 1, 1)
        dr.line([(xm, y0), (xm, y1)], fill=rgb, width=2)
        dr.text((xm + 3, y0), lab, fill=rgb, font=FONT)
    X = lambda i: x0 + (x1 - x0) * i / max(length - 1, 1)  # noqa: E731
    Y = lambda v: y1 - (y1 - y0) * min(v, vmax) / vmax  # noqa: E731
    for v in (0.0, 0.25, 0.5, 0.75):
        dr.line([(x0, Y(v)), (x1, Y(v))], fill=(60, 60, 66))
        dr.text((6, Y(v) - 8), f"{v:.2f}", fill=(150, 150, 150), font=FONT)
    for v, rgb in thresholds:
        dr.line([(x0, Y(v)), (x1, Y(v))], fill=rgb, width=1)
    for (vals, rgb), lab in zip(series, labels):
        pts = [(X(i), Y(v)) for i, v in enumerate(vals)]
        if len(pts) > 1:
            dr.line(pts, fill=rgb, width=2)
    dr.line([(X(cursor), y0), (X(cursor), y1)], fill=(255, 255, 255), width=1)
    x = x0
    for (_, rgb), lab in zip(series, labels):
        dr.text((x, height - 17), lab, fill=rgb, font=FONT)
        x += dr.textlength(lab, font=FONT) + 24
    return img


def grasp_chart(force, held, eligible, fmax, cursor, length, height=90) -> Image.Image:
    """Strip chart of the two grip forces [N] (left blue, right orange) over the episode, the max force line; a thin bar under it marks the steps where
    each hand holds (solid) / the reference holds a bar but the hand does not (dim)."""
    W = 2 * PW
    img = Image.new("RGB", (W, height), (24, 24, 28))
    dr = ImageDraw.Draw(img)
    x0, x1, y0, y1 = 50, W - 10, 6, height - 30
    vmax = 1.15 * fmax
    X = lambda i: x0 + (x1 - x0) * i / max(length - 1, 1)  # noqa: E731
    Y = lambda v: y1 - (y1 - y0) * min(v, vmax) / vmax  # noqa: E731
    for v in (0.0, 0.5 * fmax):
        dr.line([(x0, Y(v)), (x1, Y(v))], fill=(60, 60, 66))
        dr.text((6, Y(v) - 8), f"{v:.0f}", fill=(150, 150, 150), font=FONT)
    for xx in range(int(x0), int(x1), 12):
        dr.line([(xx, Y(fmax)), (xx + 6, Y(fmax))], fill=(255, 90, 80))
    dr.text((6, Y(fmax) - 8), f"{fmax:.0f}", fill=(255, 120, 110), font=FONT)
    cols = ((90, 160, 255), (255, 160, 60))
    for h in range(2):
        pts = [(X(i), Y(v)) for i, v in enumerate(force[:, h])]
        if len(pts) > 1:
            dr.line(pts, fill=cols[h], width=2)
        yb = y1 + 4 + 5 * h
        for i in range(length):
            if held[i, h] > 0.5 or eligible[i, h] > 0.5:
                c = cols[h] if held[i, h] > 0.5 else tuple(int(0.35 * x) for x in cols[h])
                dr.line([(X(i), yb), (X(i) + max(1.0, (x1 - x0) / max(length - 1, 1)), yb)], fill=c, width=3)
    dr.line([(X(cursor), y0), (X(cursor), y1 + 12)], fill=(255, 255, 255), width=1)
    dr.text((x0, height - 16), "grip force [N]: left hand", fill=cols[0], font=FONT)
    dr.text((x0 + 210, height - 16), "right hand", fill=cols[1], font=FONT)
    dr.text((x0 + 320, height - 16), "(bars: holding / reference holds, hand not)   dashed: max grip force", fill=(170, 170, 170), font=FONT)
    return img


def write(frames, out) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    mediapy.write_video(out, frames, fps=25, codec="h264", crf=28)
    print(f"{out}: {len(frames)} frames", flush=True)


def render_episode() -> None:
    e = episode
    summ = (yaml.safe_load(open(args.summary)) or {}) if args.summary else {}
    info = summ.get(tag, {})
    thr = summ.get("_meta", {}).get("thresholds", {})
    t_foot = thr.get("foot_pos_too_far", {}).get("distance_threshold", 0.5)
    t_z = thr.get("base_pos_too_far", {}).get("distance_threshold", 0.25)
    t_xy = thr.get("base_xy_too_far", {}).get("distance_threshold", 0.5)
    t_pg = thr.get("base_pg_too_far", {}).get("projected_gravity_threshold", 0.8)
    dt = float(e["control_dt"])
    L = len(e["base_pos"])
    joint_names = [str(x) for x in e["joint_names"]]
    cols = [joint_names.index(n) for n in robot_joints]
    stride = max(1, int(round(args.speed / (25 * dt))))  # control steps per video frame
    ended = info.get("ended_by", [])
    reached = info.get("reached_end", False)
    limbs = (*FEET, *HANDS) if is_ladder else FEET
    e_foot_max = e["e_foot"].max(-1)
    # ankle velocity spike of the reference per step (as in reference mode, from the recorded reference ankles)
    ank = e["ref_link_pos"][:, list(FEET)]
    vel = np.diff(ank, axis=0) / dt
    frame_spike = np.zeros((L, 2))
    if L > 3:
        a_, b_ = vel[1:-1] - vel[:-2], vel[1:-1] - vel[2:]
        sp = np.where((a_ * b_).sum(-1) > 0, np.minimum(np.linalg.norm(a_, axis=-1), np.linalg.norm(b_, axis=-1)), 0.0)
        frame_spike[1:-2] = np.maximum(frame_spike[1:-2], sp)
        frame_spike[2:-1] = np.maximum(frame_spike[2:-1], sp)
    trig, dec, rel, marks = None, None, None, []
    if args.decomp:
        from instinct_mj.scripts.acp.foot_error import decompose

        D = decompose(e["base_pos"], e["base_quat"], e["link_pos"][:, list(FEET)], e["ref_base_pos"], e["ref_base_quat"], e["ref_link_pos"][:, list(FEET)])
        worst = D["n_e"].argmax(-1)
        dec = {k: D["n_" + k][np.arange(L), worst] for k in ("e", "a", "b", "c")}
        rel = D["rel"].max(-1)
        hit = np.nonzero(e_foot_max[1:] > t_foot)[0]  # (step 0 is the reset state, before the first termination check)
        trig = int(hit[0] + 1) if len(hit) else None
        for series_, t_, rgb, lab in ((e["e_xy"], t_xy, (152, 135, 239), "base_xy"), (e["e_z"], t_z, (226, 77, 139), "base_z")):
            h = np.nonzero(series_[1:] > t_)[0]
            if len(h):
                marks.append((int(h[0] + 1), rgb, lab))
        if trig is not None:
            marks.append((trig, (255, 70, 70), "foot_pos_too_far"))
    held = False
    frames = []
    steps = list(range(0, L, stride)) + ([L - 1] if (L - 1) % stride else [])
    has_force = "contact_force" in e
    has_grasp = "grasp_held" in e
    if has_grasp:
        g_fmax = float((summ.get("_meta", {}).get("grasp") or {}).get("max_force", 250.0))
        g_force = np.linalg.norm(e["grasp_force"], axis=-1)
    lead = None
    if args.window:
        w0, w1 = (float(x) for x in args.window.split(","))
        steps = [s for s in steps if w0 - 1e-6 <= e["ref_time"][s] <= w1 + 1e-6] or steps[-1:]
        win = (e["ref_time"] >= w0) & (e["ref_time"] <= w1)
        lead = int(np.argmax(e["ref_link_pos"][win][:, list(FEET), 2].max(0))) if win.any() else 0  # the foot the reference lifts most in the window
    for s in steps:
        set_pose(d, m, e["base_pos"][s], e["base_quat"][s], e["joint_pos"][s][cols])
        rf = ref_frame(float(e["ref_time"][s]))
        set_pose(dg, mg, ref["base_pos_w"][rf], ref["base_quat_w"][rf], ref["joint_pos"][rf, ref_cols])

        def extra(scene, s=s):
            add_ghost(scene)
            for k in limbs:
                a, b = e["link_pos"][s, k], e["ref_link_pos"][s, k]
                err = float(np.linalg.norm(a - b))
                add_sphere(scene, b, 0.035, [0.1, 0.9, 0.2, 0.9 if e["ref_contact"][s, k] > 0.5 else 0.45])
                add_sphere(scene, a, 0.03, [0.95, 0.15, 0.1, 0.9 if e["contact"][s, k] > 0.5 else 0.45])
                if k in FEET:
                    add_line(scene, a, b, 0.006, [1, 0.2 if err > 0.8 * t_foot else 0.8, 0.1, 0.9])
            if has_grasp:  # grip point -> anchor, yellow (no load) .. red (max force); blue grip sphere: the reference holds a bar, the hand does not
                for h in range(2):
                    if e["grasp_held"][s, h] > 0.5:
                        u = min(1.0, g_force[s, h] / g_fmax)
                        add_line(scene, e["grip_pos"][s, h], e["grasp_anchor"][s, h], 0.008 + 0.012 * u, [1.0, 0.9 * (1 - u) + 0.1, 0.1, 1.0])
                        add_sphere(scene, e["grasp_anchor"][s, h], 0.022, [1.0, 0.85 * (1 - u) + 0.15, 0.1, 1.0])
                    elif e["grasp_eligible"][s, h] > 0.5:
                        add_sphere(scene, e["grip_pos"][s, h], 0.025, [0.2, 0.5, 1.0, 0.8])
            add_sphere(scene, e["ref_base_pos"][s], 0.04, [0.1, 0.9, 0.2, 0.6])
            add_sphere(scene, e["base_pos"][s], 0.035, [0.95, 0.15, 0.1, 0.8])

        def extra_top(scene, s=s):  # pelvis paths: robot (red) and reference (green) so far, the reference ahead faint
            pts = list(range(0, L, 4))
            for i, j in zip(pts[:-1], pts[1:]):
                if j <= s:
                    add_line(scene, e["base_pos"][i], e["base_pos"][j], 0.012, [0.95, 0.15, 0.1, 0.9])
                add_line(scene, e["ref_base_pos"][i], e["ref_base_pos"][j], 0.012, [0.1, 0.9, 0.2, 0.9 if j <= s else 0.3])

        lookat = 0.5 * (e["ref_base_pos"][s] + e["base_pos"][s]) - np.array([0, 0, 0.25])
        lookat_close = 0.5 * (e["base_pos"][s] + e["link_pos"][s, FEET[lead if lead is not None else 0]]) if args.close else None
        img = Image.fromarray(panels(lookat, extra, lookat_close, extra_top)).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(over)
        red, white, green = (255, 90, 80), (235, 235, 235), (120, 230, 120)
        col = lambda v, t: red if v > t else ((255, 200, 80) if v > 0.8 * t else white)  # noqa: E731
        ef = e["e_foot"][s]
        lines = [(f"{clip}  [{info.get('mode', '?')} ep{info.get('episode', '?')}]  {args.speed:g}x", white),
                 (f"t {e['ref_time'][s]:5.2f} s / {info.get('clip_seconds', float('nan')):.2f} s   step {s}", white),
                 (f"pelvis z err {e['e_z'][s]:.2f} m  (base_pos_too_far > {t_z})", col(e["e_z"][s], t_z)),
                 (f"pelvis xy err {e['e_xy'][s]:.2f} m  (base_xy_too_far > {t_xy})", col(e["e_xy"][s], t_xy)),
                 (f"foot err L {ef[0]:.2f}  R {ef[1]:.2f} m  (foot_pos_too_far > {t_foot})", col(ef.max(), t_foot)),
                 (f"tilt err {e['e_pg'][s]:.2f}  (base_pg_too_far > {t_pg})", col(e["e_pg"][s], t_pg))]
        if is_ladder:
            hp = [float(np.linalg.norm(e["link_pos"][s, k] - e["ref_link_pos"][s, k])) for k in HANDS]
            lines.append((f"hand err L {hp[0]:.2f}  R {hp[1]:.2f} m  (no termination)", white))
        if has_force:
            fz = np.linalg.norm(e["contact_force"][s], axis=-1)
            lines.append((f"terrain force [N] knee L {fz[0]:.0f} R {fz[1]:.0f}  foot L {fz[3]:.0f} R {fz[4]:.0f}" + (f"  hand L {fz[7]:.0f} R {fz[8]:.0f}" if is_ladder else ""),
                          (255, 200, 80) if max(fz[0], fz[1]) > 20 else white))
        lines.append(("contacts robot/ref  " + "  ".join(f"{LIMB_NAMES[k]} {int(e['contact'][s, k] > 0.5)}/{int(e['ref_contact'][s, k] > 0.5)}" for k in limbs), white))
        if has_grasp:
            st = [f"{'L' if h == 0 else 'R'} " + (f"HOLD {g_force[s, h]:3.0f} N" if e["grasp_held"][s, h] > 0.5 else ("ref holds, hand free" if e["grasp_eligible"][s, h] > 0.5 else "free"))
                  for h in range(2)]
            lines.append((f"grasp (max {g_fmax:.0f} N): " + "   ".join(st), (255, 220, 90) if e["grasp_held"][s].max() > 0.5 else white))
        first = info.get("first_exceeded_s") or {}
        if summ.get("_meta", {}).get("free"):
            lines.append(("FREE replay: only a fall ends the episode", (255, 200, 80)))
        for n, ts in first.items():
            if ts is not None and e["ref_time"][s] >= ts:
                lines.append((f"{n} exceeded at t={ts:.2f}s", red))
        fs_ = frame_spike[s]
        lines.append((f"ref ankle velocity spike L {fs_[0]:.2f}  R {fs_[1]:.2f} m/s", red if fs_.max() > 0.8 else white))
        if dec is not None:
            lines.append((f"foot err {dec['e'][s]:.2f} = global {dec['a'][s]:.2f} + local {dec['b'][s]:.2f} + height {dec['c'][s]:.2f} (vector sum)", white))
            lines.append((f"foot err in the pelvis frame {rel[s]:.2f} m", col(rel[s], t_foot)))
        strip = None
        if dec is not None:  # the numbers in a strip under the views (two columns), the views stay clear
            half = 8  # fixed rows per column: every frame has the same height (16 lines at most)
            lines = lines[:2 * half]
            hi = half * (FONT.size + 4) + 10
            strip = Image.new("RGB", (2 * PW, hi + hi % 2), (16, 16, 20))  # (even: h264)
            di = ImageDraw.Draw(strip)
            for k, (txt, c) in enumerate(lines):
                di.text((8 + (k // half) * PW, 5 + (k % half) * (FONT.size + 4)), txt, fill=c, font=FONT)
        else:
            text_box(dr, (8, 8), lines)
        dr.text((PW + 8, 8), "green ghost / spheres = reference, red = robot", fill=green, font=FONT)
        if args.top:
            dr.text((PW + 8, 28), "top view: pelvis path robot (red) / reference (green)", fill=green, font=FONT)
        if args.close:
            dr.text((8, PH - 24), "close-up side view", fill=green, font=FONT)
        if trig is not None and s >= trig:  # foot_pos_too_far fired / would have fired: red frame, a banner for the first second
            dr.rectangle([0, 0, 2 * PW - 1, PH - 1], outline=(255, 40, 40, 255), width=7)
            t_trig = float(e["ref_time"][trig])
            if e["ref_time"][s] - t_trig < 1.0:
                msg = f"foot_pos_too_far would terminate here (t={t_trig:.2f}s)" if summ.get("_meta", {}).get("free") else f"foot_pos_too_far fires (t={t_trig:.2f}s)"
                w = dr.textlength(msg, font=FONT_BIG) + 24
                dr.rectangle([PW - w / 2, PH - 100, PW + w / 2, PH - 64], fill=(190, 0, 0, 225))
                dr.text((PW - w / 2 + 12, PH - 95), msg, fill=(255, 255, 255), font=FONT_BIG)
            else:
                dr.text((2 * PW - 330, PH - 26), f"(past foot_pos_too_far at t={t_trig:.2f}s)", fill=(255, 120, 120), font=FONT)
        if s == L - 1:
            msg = f"REACHED CLIP END, final xy err {e['e_xy'][s]:.2f} m" if reached else f"TERMINATED: {', '.join(ended) or 'step limit'}  @ t={e['ref_time'][s]:.2f}s"
            dr.rectangle([PW - 330, PH - 52, PW + 330, PH - 12], fill=(0, 120, 0, 200) if reached else (170, 0, 0, 210))
            dr.text((PW - 320, PH - 46), msg, fill=(255, 255, 255), font=FONT_BIG)
        img = Image.alpha_composite(img, over).convert("RGB")
        if args.window:  # the mount window: the lead ankle height of robot and reference, the pelvis errors
            i0 = steps[0]
            sl = slice(i0, steps[-1] + 1)
            ch = chart([(e["link_pos"][sl, FEET[lead], 2], (90, 160, 255)), (e["ref_link_pos"][sl, FEET[lead], 2], (120, 230, 120)), (e["e_z"][sl], (255, 160, 60)),
                        (e["e_xy"][sl], (200, 120, 255))], [(t_z, (255, 160, 60))], s - i0, steps[-1] - i0 + 1,
                       ["lead ankle z robot [m]", "lead ankle z ref", f"pelvis z err (thr {t_z})", "pelvis xy err"])
        elif dec is not None:  # the worse foot: |e| and its parts (dark-surface steps of the categorical slots blue / orange / aqua)
            ch = chart([(dec["e"], (235, 235, 235)), (dec["a"], (51, 140, 237)), (dec["b"], (231, 102, 36)), (dec["c"], (0, 168, 136))], [(t_foot, (255, 70, 70))], s, L,
                       [f"foot err |e| (thr {t_foot})", "global drift |a| (pelvis xy + yaw)", "local pose |b| (foot vs pelvis)", "height |c|"], marks=marks, height=CH + 20)
        else:
            ch = chart([(e_foot_max, (255, 160, 60)), (e["e_z"], (90, 160, 255)), (e["e_xy"], (200, 120, 255))], [(t_foot, (255, 160, 60)), (t_z, (90, 160, 255))], s, L,
                       [f"max foot err (thr {t_foot})", f"pelvis z err (thr {t_z})", f"pelvis xy err (thr {t_xy})"])
        gch = [np.asarray(grasp_chart(g_force, e["grasp_held"], e["grasp_eligible"], g_fmax, s, L))] if has_grasp else []
        frame = np.concatenate([np.asarray(img)] + ([np.asarray(strip)] if strip is not None else []) + [np.asarray(ch)] + gch, axis=0)
        frames.append(frame)
        if trig is not None and s >= trig and not held:  # hold the moment for 1 s
            frames += [frame] * 25
            held = True
    frames += [frames[-1]] * int(1.5 * 25)
    write(frames, args.out)


def render_reference() -> None:
    T = T_ref
    flags = contacts["contact_flag"] if contacts is not None else np.zeros((T, 9))
    limbs = (*FEET, *HANDS) if is_ladder else FEET
    dist = np.zeros((T, 9))
    where = np.full((T, 9), -1)
    body_pen = np.zeros(T)
    for f in range(T):
        set_pose(d, m, ref["base_pos_w"][f], ref["base_quat_w"][f], ref["joint_pos"][f, ref_cols])
        for k in limbs:
            dist[f, k], where[f, k] = terrain_dist(limb_geoms[k])
        body_pen[f] = min(0.0, terrain_dist(body_geoms)[0])
    jq = ref["joint_pos"][:, ref_cols]
    dj = np.abs(np.diff(jq, axis=0)).max(-1) if T > 1 else np.zeros(0)
    dp = np.linalg.norm(np.diff(ref["base_pos_w"], axis=0), axis=-1) if T > 1 else np.zeros(0)
    jump_j, jump_p = 0.35 * 50 / fps, 0.08 * 50 / fps  # per frame: 17.5 rad/s, 4 m/s
    jumps = sorted(set(np.nonzero(dj > jump_j)[0].tolist() + np.nonzero(dp > jump_p)[0].tolist()))
    # velocity spike of the ankles per frame (repair_glitch_frames.spike of the step into / out of the frame, the larger)
    ank = np.zeros((T, 2, 3))
    for f in range(T):
        set_pose(d, m, ref["base_pos_w"][f], ref["base_quat_w"][f], ref["joint_pos"][f, ref_cols])
        ank[f] = [d.xpos[m.body(n).id] for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    v = np.diff(ank, axis=0) * fps
    sp = np.zeros((max(T - 1, 1), 2))
    if T > 3:
        a_, b_ = v[1:-1] - v[:-2], v[1:-1] - v[2:]
        sp[1:-1] = np.where((a_ * b_).sum(-1) > 0, np.minimum(np.linalg.norm(a_, axis=-1), np.linalg.norm(b_, axis=-1)), 0.0)
    frame_spike = np.zeros((T, 2))
    frame_spike[:-1] = np.maximum(frame_spike[:-1], sp)
    frame_spike[1:] = np.maximum(frame_spike[1:], sp)
    marked = np.zeros(T, bool)
    if args.marks:
        mk = yaml.safe_load(open(args.marks)) or {}
        runs_ = (mk.get("clips", {}).get(clip, {}) or {}).get("modified_frames", []) if "clips" in mk else mk.get(clip, [])
        for a_, b_ in runs_:
            marked[a_:b_ + 1] = True
    checks = {}
    for k in limbs:
        on = flags[:, k] > 0.5
        checks[LIMB_NAMES[k]] = dict(
            contact_frames=int(on.sum()),
            float_frames=int((on & (dist[:, k] > 0.03)).sum()),  # flagged contact, > 3 cm above the terrain
            max_float_cm=round(float(dist[on, k].max() * 100) if on.any() else 0.0, 1),
            pen_frames=int((dist[:, k] < -0.01).sum()),  # > 1 cm inside the terrain
            max_pen_cm=round(float(-dist[:, k].min() * 100), 1),
            contact_on_ground=int((on & (where[:, k] == 0)).sum()),  # flagged contact closest to the ground box (not a block / rung)
        )
    data = dict(clip=clip, frames=T, fps=fps, seconds=round((T - 1) / fps, 2), limbs=checks, body_max_pen_cm=round(float(-body_pen.min() * 100), 1),
                body_pen_frames=int((body_pen < -0.01).sum()), max_joint_step_rad=round(float(dj.max()) if len(dj) else 0.0, 3),
                max_pelvis_step_m=round(float(dp.max()) if len(dp) else 0.0, 3), jump_frames=jumps[:20], blocks=len(geoms) - 1,
                block_tops_m=sorted({round(float(g["pos"][2] + (g["size"][2] if g["type"] == "box" else 0.0)), 3) for g in geoms[1:]})[:12])
    print(yaml.safe_dump({clip: data}, sort_keys=False, width=200), flush=True)
    if args.summary:
        allc = yaml.safe_load(open(args.summary)) if os.path.exists(args.summary) else {}
        allc = allc or {}
        allc[clip] = data
        yaml.safe_dump(allc, open(args.summary, "w"), sort_keys=False, width=200)
    stride = max(1, int(round(args.speed * fps / 25)))
    frames = []
    for f in range(0, T, stride):
        set_pose(d, m, ref["base_pos_w"][f], ref["base_quat_w"][f], ref["joint_pos"][f, ref_cols])

        def extra(scene, f=f):
            for k in limbs:
                if contacts is not None and flags[f, k] > 0.5:
                    add_sphere(scene, contacts["contact_pos_w"][f, k], 0.03, [1, 0.1, 0.1, 0.9])
                    on = contacts["onset_pos_w"][f, k]
                    if np.isfinite(on).all():
                        add_sphere(scene, on, 0.018, [1, 0.9, 0.1, 0.8])

        img = Image.fromarray(panels(ref["base_pos_w"][f] - np.array([0, 0, 0.25]), extra)).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(over)
        white, red, amber = (235, 235, 235), (255, 90, 80), (255, 200, 80)
        lines = [(f"REFERENCE {clip}  {args.speed:g}x", white)] + ([(args.title, amber)] if args.title else []) + [(f"frame {f}/{T - 1}  t {f / fps:5.2f} s  ({fps:g} fps)", white)]
        for k in limbs:
            dd = dist[f, k] * 100
            on = flags[f, k] > 0.5
            surf = "ground" if where[f, k] == 0 else ("rung" if is_ladder else "block")
            c = red if (dd < -1 or (on and dd > 3)) else (amber if on else white)
            lines.append((f"{LIMB_NAMES[k]}: contact {int(on)}  dist {dd:+5.1f} cm  near {surf}", c))
        lines.append((f"body penetration {-body_pen[f] * 100:4.1f} cm", red if body_pen[f] < -0.01 else white))
        if f in jumps or (f - 1) in jumps:
            lines.append((f"JUMP: joint step {dj[min(f, len(dj) - 1)]:.2f} rad, pelvis {dp[min(f, len(dp) - 1)]:.3f} m", red))
        fs_ = frame_spike[f]
        lines.append((f"ankle velocity spike L {fs_[0]:.2f}  R {fs_[1]:.2f} m/s", red if fs_.max() > 0.8 else white))
        text_box(dr, (8, 8), lines)
        if marked[f]:
            x1 = img.size[0]
            dr.rectangle((x1 - 250, 8 if args.side_only else 34, x1 - 8, 38 if args.side_only else 64), fill=(200, 40, 200, 220))
            dr.text((x1 - 242, 14 if args.side_only else 40), "MODIFIED FRAME (repair)", fill=(255, 255, 255), font=FONT)
        if not args.side_only:
            dr.text((PW + 8, 8), "red = sidecar contact point, yellow = next onset", fill=(255, 200, 200), font=FONT)
        frames.append(np.asarray(Image.alpha_composite(img, over).convert("RGB")))
    write(frames, args.out)


if episode is not None:
    render_episode()
else:
    render_reference()
renderer.close()

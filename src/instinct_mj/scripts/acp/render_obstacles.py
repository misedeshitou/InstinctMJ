"""Side-by-side render of one reference clip on two terrains (e.g. the flat floor of lafan_v4 and the recovered obstacles of lafan_v5).

    MUJOCO_GL=egl python -m instinct_mj.scripts.acp.render_obstacles --before <dataset> --after <dataset> --clip <clip> --out x.mp4 \
        [--stride 2] [--panel 480] [--title "..."] [--egl-device N]

Layout: 2 x 2 panels, columns = before / after (same frame), rows = side view (camera on the left of the pelvis heading) and oblique
rear view (behind the pelvis heading and 35 deg to the left, 40 deg above). The cameras follow the pelvis (heading smoothed over 1 s). Contacts of the
clip's sidecar (``contact_flag`` / ``contact_pos_w``) are drawn as spheres: feet red, hands blue, knees green, pelvis / elbows
yellow. Terrain boxes are grey, the floor checkered. Reference motion only (kinematic replay, no simulation).
``--egl-device``: EGL device index (not the CUDA index; with CUDA_VISIBLE_DEVICES set, the index within the visible list).
"""

from __future__ import annotations

import argparse
import os

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

COLORS = {0: (0.2, 0.8, 0.2), 1: (0.2, 0.8, 0.2), 2: (0.95, 0.85, 0.1), 3: (0.95, 0.15, 0.1), 4: (0.95, 0.15, 0.1),
          5: (0.95, 0.85, 0.1), 6: (0.95, 0.85, 0.1), 7: (0.15, 0.4, 1.0), 8: (0.15, 0.4, 1.0)}  # fmt: skip


def entry(ds: str, clip: str) -> tuple[str, str]:
    meta = yaml.safe_load(open(os.path.join(ds, "metadata.yaml")))
    terr = {t["terrain_id"]: t for t in meta["terrains"]}
    for e in meta["motion_files"]:
        if os.path.splitext(os.path.basename(e["motion_file"]))[0] == clip:
            return os.path.join(ds, e["motion_file"]), os.path.join(ds, terr[e["terrain_id"]]["terrain_geoms"])
    raise SystemExit(f"{clip} not in {ds}")


def build(geoms_path: str):
    from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

    spec = get_acp_rp1_spec()
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.32, 0.34, 0.38], rgb2=[0.26, 0.28, 0.31], width=256, height=256)  # fmt: skip
    mat = spec.add_material(name="grid", texrepeat=[1, 1], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    del tex
    geoms = yaml.safe_load(open(geoms_path))
    for i, g in enumerate(geoms):
        kw = dict(name=f"terr{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=g["size"], pos=g["pos"], quat=g.get("quat", [1, 0, 0, 0]), contype=0, conaffinity=0)
        if i == 0:
            spec.worldbody.add_geom(material="grid", **kw)
        else:
            spec.worldbody.add_geom(rgba=[0.62, 0.6, 0.55, 1.0], **kw)
    spec.worldbody.add_light(pos=[0, 0, 6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6])
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 1280
    return spec.compile(), len(geoms) - 1


def load(motion: str, m: mujoco.MjModel):
    mo = np.load(motion)
    jn = [str(n) for n in mo["joint_names"]]
    names = [m.joint(i).name for i in range(1, m.njnt)]
    J = mo["joint_pos"][:, [jn.index(n) for n in names]]
    sc = np.load(motion.replace(".npz", ".contacts.npz"))
    return mo["base_pos_w"], mo["base_quat_w"], J, sc["contact_flag"], sc["contact_pos_w"]


def yaw_of(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--panel", type=int, default=480)
    ap.add_argument("--title", default="")
    ap.add_argument("--labels", nargs=2, default=("before: flat floor (lafan_v4)", "after: recovered obstacles (lafan_v5)"))
    ap.add_argument("--start", type=float, default=0.0, help="s")
    ap.add_argument("--end", type=float, default=None, help="s")
    args = ap.parse_args()
    import mediapy

    sides = []
    for ds in (args.before, args.after):
        mot, tg = entry(ds, args.clip)
        m, nbox = build(tg)
        sides.append(dict(m=m, d=mujoco.MjData(m), data=load(mot, m), nbox=nbox, r=mujoco.Renderer(m, height=args.panel * 3 // 4, width=args.panel)))
    P = sides[0]["data"][0]
    T = len(P)
    yaw = np.unwrap(yaw_of(sides[0]["data"][1]))
    k = 50
    pad = np.pad(yaw, (k // 2, k // 2), mode="edge")
    yaw_s = np.convolve(pad, np.ones(k) / k, mode="valid")[:T]
    look = P.copy()
    look[:, 2] = np.clip(P[:, 2] - 0.15, 0.3, None)
    lk = np.pad(look, ((k // 2, k // 2), (0, 0)), mode="edge")
    look = np.stack([np.convolve(lk[:, i], np.ones(k) / k, mode="valid")[:T] for i in range(3)], 1)
    font = ImageFont.load_default(size=16)
    big = ImageFont.load_default(size=18)
    W, H = args.panel, args.panel * 3 // 4
    frames = []
    t0, t1 = int(args.start * 50), int((args.end or T / 50) * 50)
    for t in range(max(t0, 0), min(t1, T), args.stride):
        rows = []
        for view in ("side", "rear"):
            cols = []
            for s in sides:
                m, d = s["m"], s["d"]
                p, q, j, cf, cp = s["data"]
                d.qpos[:3], d.qpos[3:7], d.qpos[7:] = p[t], q[t], j[t]
                mujoco.mj_forward(m, d)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = look[t]
                if view == "side":
                    cam.azimuth, cam.elevation, cam.distance = np.degrees(yaw_s[t]) + 90.0, -8.0, 3.6
                else:
                    cam.azimuth, cam.elevation, cam.distance = np.degrees(yaw_s[t]) + 180.0 - 35.0, -40.0, 4.6
                s["r"].update_scene(d, camera=cam)
                scn = s["r"].scene
                for b in range(cf.shape[1]):
                    if cf[t, b] and scn.ngeom < scn.maxgeom:
                        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.035, 0, 0]), cp[t, b].astype(np.float64),
                                            np.eye(3).ravel(), np.array([*COLORS[b], 0.9], np.float32))  # fmt: skip
                        scn.ngeom += 1
                img = Image.fromarray(s["r"].render())
                dr = ImageDraw.Draw(img)
                nc = int(cf[t].sum())
                dr.text((8, 6), f"{view}  t={t / 50:5.2f}s  contacts {nc}  boxes {s['nbox']}", fill=(255, 255, 255), font=font)
                cols.append(np.asarray(img))
            rows.append(np.concatenate([cols[0], np.full((H, 4, 3), 20, np.uint8), cols[1]], 1))
        frame = np.concatenate([rows[0], np.full((4, 2 * W + 4, 3), 20, np.uint8), rows[1]], 0)
        banner = Image.new("RGB", (frame.shape[1], 52), (20, 20, 24))
        dr = ImageDraw.Draw(banner)
        dr.text((10, 4), args.title or args.clip, fill=(235, 235, 235), font=big)
        dr.text((10, 28), args.labels[0], fill=(255, 170, 120), font=font)
        dr.text((W + 14, 28), args.labels[1], fill=(130, 230, 140), font=font)
        dr.text((2 * W - 380, 6), "contacts: foot red, hand blue, knee green, pelvis/elbow yellow", fill=(200, 200, 200), font=ImageFont.load_default(size=13))
        frames.append(np.concatenate([np.asarray(banner), frame], 0))
    mediapy.write_video(args.out, frames, fps=50 / args.stride)
    print(f"{args.out}: {len(frames)} frames")


if __name__ == "__main__":
    main()

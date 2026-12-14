"""Videos of ACP Stage 3 goal-reaching episodes on chosen (terrain type, level) tiles of the goal arena (``tasks/acp/goal_terrains.py``).

The env is the one of ``eval_goal`` (every env a goal env, fixed tile per episode, no terrain curriculum, the training arena of ``--arena-seed``):
``--episodes`` envs per cell run ONE episode each (``--mode paper``: the Play cfg, no randomization / noise; ``robust``: the training config plus
Gaussian action noise), the full simulator state of every env is recorded every step until its episode ends (goal time-out, a termination, a
non-finite state), then every episode is rendered offscreen (EGL) on the arena: a side view perpendicular to the spawn -> goal line that follows
the pelvis, the goal as a green sphere (pelvis height) with the 0.5 m reach radius on the ground, and a text box with the type / level / time /
goal distance, the planner's target contact points (the command the policy got at that step: translucent spheres, feet blue, hands
orange, knees purple, elbows yellow, pelvis cyan) and the actual contact points of the robot with the terrain (small red spheres; ``--no-contacts``
hides both) and, at the end, the outcome (success = the pelvis got within --xy-tol / --z-tol of the goal and the episode ended without a
failure termination, as eval_goal) and the terminations that fired (the last frame is held 1.5 s).

    python -m instinct_mj.scripts.acp.render_goal <run>/model_<it>.pt --cells stairs_up:3,ladder:0 [--episodes 2] [--mode paper] --out <dir> --gpu 0

Writes ``<out>/[<E>__<slot>_m<N>__goal__]<type>_L<level>_e<k>_<success|fail>.mp4`` and ``<out>/summary.yaml``. ``--gpu`` is the CUDA index (within CUDA_VISIBLE_DEVICES if set).
"""

from __future__ import annotations

import argparse
import ctypes
import os

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("checkpoint")
parser.add_argument("--task", default="Instinct-ACP-Stage3-RP1-v1")
parser.add_argument("--mode", default="paper", choices=("paper", "robust"))
parser.add_argument("--cells", required=True, help="comma-separated <terrain type>:<level>")
parser.add_argument("--episodes", type=int, default=2, help="episodes (envs) per cell")
parser.add_argument("--arena-seed", type=int, default=0)
parser.add_argument("--xy-tol", type=float, default=0.5)
parser.add_argument("--z-tol", type=float, default=0.1)
parser.add_argument("--noise", type=float, default=None, help="std of the Gaussian action noise (default: 0 paper, 0.1 robust)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--distance", type=float, default=4.0, help="camera distance [m]")
parser.add_argument("--out", default=None, help="output dir (default: exp/<E>/eval/<slot>_m<N>/goal of the checkpoint's experiment, see exp_paths)")
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--no-contacts", action="store_true", help="do not draw the planner target contact points and the actual contact points")
args = parser.parse_args()
from instinct_mj.scripts.acp.exp_paths import eval_dir, video_prefix  # noqa: E402

args.out = eval_dir(args.checkpoint, "goal", args.out)
VIDEO_PREFIX = video_prefix(args.checkpoint, "goal")
os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"


def egl_device_of_gpu(gpu: int) -> int:  # as render_replay: EGL numbers the devices differently from CUDA
    from mujoco.egl import egl_ext
    from OpenGL import EGL

    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long))(
        ctypes.cast(EGL.eglGetProcAddress(b"eglQueryDeviceAttribEXT"), ctypes.c_void_p).value)
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    ordinal = visible.index(str(gpu)) if visible and str(gpu) in visible else gpu
    for i, d in enumerate(egl_ext.eglQueryDevicesEXT()):
        v = ctypes.c_long(-1)
        if query(ctypes.cast(d, ctypes.c_void_p).value, 0x323A, ctypes.byref(v)) and v.value == ordinal:  # EGL_CUDA_DEVICE_NV
            return i
    raise SystemExit(f"no EGL device for GPU {gpu}")


os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_of_gpu(args.gpu))

import math  # noqa: E402

import imageio_ffmpeg  # noqa: E402
import mediapy  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import instinct_mj.tasks  # noqa: F401, E402
from instinct_mj.rl import InstinctRlVecEnvWrapper  # noqa: E402
from instinct_mj.scripts.acp.eval_goal import GOAL_COMMAND, ILLEGAL_RESET, make_arena  # noqa: E402
from instinct_mj.tasks.acp.goal_terrains import BASE_STAND_HEIGHT, REMOVED_TYPES, TERRAIN_TYPES  # noqa: E402
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls  # noqa: E402
from instinct_mj.rl.acp.mdp import targets_to_world  # noqa: E402
from instinct_mj.rl.acp.robot_profile import env_profile  # noqa: E402
from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat  # noqa: E402

# colours of the planner targets per contact link (index of ``AcpRobotProfile.contact_links``: knees, pelvis, ankles, elbows, wrists)
PLAN_RGBA = [(0.7, 0.2, 0.9, 0.55), (0.7, 0.2, 0.9, 0.55), (0.1, 0.9, 0.9, 0.55), (0.1, 0.4, 1.0, 0.55), (0.1, 0.4, 1.0, 0.55),
             (1.0, 0.9, 0.1, 0.55), (1.0, 0.9, 0.1, 0.55), (1.0, 0.55, 0.0, 0.6), (1.0, 0.55, 0.0, 0.6)]
CONTACT_RGBA = (1.0, 0.05, 0.05, 0.95)

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())


def main() -> None:
    paper = args.mode == "paper"
    device = "cuda:0"
    torch.manual_seed(args.seed)
    noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)
    cells = []
    for c in args.cells.split(","):
        t, level = c.strip().rsplit(":", 1)
        if t not in TERRAIN_TYPES or t in REMOVED_TYPES:
            raise SystemExit(f"unknown or removed terrain type {t!r}: {TERRAIN_TYPES}, removed {REMOVED_TYPES}")
        cells.append((t, int(level)))
    types = tuple(t for t in TERRAIN_TYPES if t in {c[0] for c in cells})

    cfg = load_env_cfg(args.task, play=paper)
    N = len(cells) * args.episodes
    cfg.scene.num_envs = N
    if hasattr(cfg, "seed"):
        cfg.seed = args.seed
    cfg.commands[GOAL_COMMAND].goal_env_fraction = 1.0
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.curriculum.pop("goal_terrain", None)
    difficulties = make_arena(cfg.scene, args.arena_seed, types, 0.0, 1.0)
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")

    agent = load_instinct_rl_cfg(args.task).to_dict()
    saved = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(saved):
        agent.update({k: v for k, v in yaml.safe_load(open(saved)).items() if not isinstance(v, dict) and k in agent})
    agent.update(planner_record_steps=1, compile=False, compile_policy=False)
    runner = load_runner_cls(args.task)(vec, agent, None, device)
    runner.load(args.checkpoint)
    if runner.planner is None:
        raise SystemExit("the checkpoint's runner has no contact planner (needs a Stage 2 / 3 checkpoint)")
    runner.eval_mode()
    normalizer = runner.normalizers["policy"]

    torch.set_grad_enabled(False)
    env.cfg.auto_reset = False
    gt = env.command_manager.get_term(GOAL_COMMAND)
    tm = env.termination_manager
    robot = env.scene["robot"]
    dt = env.step_dt
    max_steps = int(round(gt.cfg.goal_episode_s / dt)) + 5
    term_names = [n for n in tm.active_terms if n != ILLEGAL_RESET]

    cell_of = [k // args.episodes for k in range(N)]
    ids = torch.arange(N, device=device)
    gt.terrain_type[ids] = torch.tensor([types.index(cells[c][0]) for c in cell_of], device=device)
    gt.level[ids] = torch.tensor([cells[c][1] for c in cell_of], device=device)
    env.reset(env_ids=ids)
    obs, extras = vec.get_observations()
    planner_obs = extras["observations"]["planner"]

    qpos = [[] for _ in range(N)]
    plans = [[] for _ in range(N)]  # per step: (9, 3) planner targets in the world, (9,) validity (the command the policy got on the state of qpos[i][j])
    sensor = env.scene["height_scanner"]
    dist_log = [[] for _ in range(N)]
    goal = gt.target_pos_w.clone().cpu().numpy()
    spawn = robot.data.root_link_pos_w.clone().cpu().numpy()
    live = np.ones(N, dtype=bool)
    reached = torch.zeros(N, dtype=torch.bool, device=device)
    outcome: list[dict | None] = [None] * N
    q0 = env.sim.data.qpos.clone().cpu().numpy()
    for i in range(N):
        qpos[i].append(q0[i])
    steps = 0
    while live.any() and steps < max_steps + 5:
        x, _ = runner.plan_contacts(obs, planner_obs, 1.0)
        tgt, valid = runner.last_plan
        tgt_w = targets_to_world(sensor.estimated_pos_w.clone(), yaw_of_quat(sensor.estimated_quat_w), tgt).cpu().numpy()
        valid_np = valid.bool().cpu().numpy()
        for i in np.nonzero(live)[0]:
            plans[i].append((tgt_w[i].copy(), valid_np[i].copy()))
        a = runner.ac.act_inference(normalizer(x))
        if noise > 0:
            a = a + noise * torch.randn_like(a)
        obs, _, _, extras = vec.step(torch.clamp(a, -20, 20))
        planner_obs = extras["observations"]["planner"]
        steps += 1
        dist, _, dz, _ = gt.goal_geometry()
        ok = (dist <= args.xy_tol) & (dz.abs() <= args.z_tol)
        reached |= ok
        bad = ~(torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(robot.data.joint_pos).all(-1))
        done = (tm.dones | bad | (env.episode_length_buf >= max_steps)).cpu().numpy()
        q = env.sim.data.qpos.cpu().numpy()
        d = dist.cpu().numpy()
        failed = (env.reset_terminated | bad | (env.episode_length_buf >= max_steps)).cpu().numpy()
        fired = {n: tm.get_term(n).cpu().numpy() for n in term_names}
        rch = reached.cpu().numpy()
        for i in np.nonzero(live)[0]:
            qpos[i].append(q[i].copy())
            dist_log[i].append(float(d[i]))
            if done[i]:
                live[i] = False
                outcome[i] = dict(success=bool(rch[i] and not failed[i]), reach=bool(rch[i]), failed=bool(failed[i]),
                                  fired=[n for n in term_names if fired[n][i]] + (["nonfinite"] if bool(bad[i]) else []), length_s=len(qpos[i]) * dt)
        if done.any():  # auto_reset is off: a finished env must be reset before the next step (its later frames are not recorded)
            env.reset(env_ids=torch.as_tensor(np.nonzero(done)[0], device=device))
            obs, extras = vec.get_observations()
            planner_obs = extras["observations"]["planner"]
    m = env.sim.mj_model
    PW, PH = args.width, args.width * 9 // 16
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, PW), max(m.vis.global_.offheight, PH)
    renderer = mujoco.Renderer(m, PH, PW)
    d = mujoco.MjData(m)
    # the robot's bodies (the subtree of its root body): a contact between one of them and a non-robot geom is drawn as an actual contact point
    pelvis_name = env_profile(env).contact_links[2]
    pelvis_id = next(b for b in range(m.nbody) if m.body(b).name == pelvis_name or m.body(b).name.endswith("/" + pelvis_name))
    robot_body = m.body_rootid == m.body_rootid[pelvis_id]
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    os.makedirs(args.out, exist_ok=True)
    summary = []
    for i in range(N):
        t, level = cells[cell_of[i]]
        k = i % args.episodes
        o = outcome[i] or dict(success=False, reach=bool(reached[i]), failed=True, fired=["not_finished"], length_s=len(qpos[i]) * dt)
        g, s = goal[i], spawn[i]
        line = g[:2] - s[:2]
        az = math.degrees(math.atan2(line[1], line[0])) - 90.0  # side view: the camera looks perpendicular to spawn -> goal
        frames, look = [], None
        stride = max(1, int(round(1 / (25 * dt))))
        for j in range(0, len(qpos[i]), stride):
            d.qpos[:] = qpos[i][j]
            d.qvel[:] = 0.0
            if args.no_contacts:
                mujoco.mj_kinematics(m, d)
            else:
                mujoco.mj_forward(m, d)  # (kinematics + collision detection: the actual contacts of the recorded state)
            p = d.qpos[:3].copy()
            look = p if look is None else 0.9 * look + 0.1 * p
            cam.lookat[:] = look
            cam.distance, cam.azimuth, cam.elevation = args.distance, az, -20.0
            renderer.update_scene(d, cam, opt)
            scn = renderer.scene
            for pos, size, rgba, gtype in (
                (g, [0.08, 0, 0], [0.1, 0.9, 0.1, 0.9], mujoco.mjtGeom.mjGEOM_SPHERE),
                (np.array([g[0], g[1], g[2] - BASE_STAND_HEIGHT + 0.01]), [args.xy_tol, 0.005, 0.0], [0.1, 0.9, 0.1, 0.25], mujoco.mjtGeom.mjGEOM_CYLINDER),
            ):
                if scn.ngeom < scn.maxgeom:
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.array(size, dtype=np.float64), np.asarray(pos, dtype=np.float64),
                                        np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
                    scn.ngeom += 1
            if not args.no_contacts:
                if plans[i]:
                    pts, ok = plans[i][min(j, len(plans[i]) - 1)]
                    for b in np.nonzero(ok)[0]:
                        if scn.ngeom < scn.maxgeom:
                            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.05, 0, 0], dtype=np.float64),
                                                pts[b].astype(np.float64), np.eye(3).flatten(), np.array(PLAN_RGBA[b], dtype=np.float32))
                            scn.ngeom += 1
                for c in range(d.ncon):
                    con = d.contact[c]
                    r1, r2 = robot_body[m.geom_bodyid[con.geom1]], robot_body[m.geom_bodyid[con.geom2]]
                    if r1 != r2 and scn.ngeom < scn.maxgeom:  # robot vs terrain (not robot vs robot)
                        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.022, 0, 0], dtype=np.float64),
                                            np.asarray(con.pos, dtype=np.float64), np.eye(3).flatten(), np.array(CONTACT_RGBA, dtype=np.float32))
                        scn.ngeom += 1
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dd = dist_log[i][min(j, len(dist_log[i]) - 1)] if dist_log[i] else float("nan")
            txt = f"{t}  level {level} (d {difficulties[level]:.2f})  ep {k}  {args.mode}\nt {j * dt:5.2f} s   goal dist {dd:4.2f} m"
            dr.rectangle([8, 8, 470, 70], fill=(0, 0, 0))
            dr.multiline_text((16, 12), txt, fill=(255, 255, 255), font=font)
            if not args.no_contacts:
                legend = [("planner target:", (255, 255, 255)), ("feet", (30, 100, 255)), ("hands", (255, 140, 0)), ("knees", (180, 50, 230)),
                          ("elbows", (255, 230, 25)), ("pelvis", (25, 230, 230)), ("| actual contact", (255, 40, 40))]
                x0 = PW - 8 - sum(int(dr.textlength(s_ + "  ", font=font)) for s_, _ in legend)
                dr.rectangle([x0 - 8, 8, PW - 8, 40], fill=(0, 0, 0))
                for s_, col in legend:
                    dr.text((x0, 12), s_, fill=col, font=font)
                    x0 += int(dr.textlength(s_ + "  ", font=font))
            frames.append(np.asarray(img))
        res = "SUCCESS" if o["success"] else "FAIL"
        img = Image.fromarray(frames[-1])
        dr = ImageDraw.Draw(img)
        msg = f"{res}  ({o['length_s']:.1f} s)" + ("" if o["success"] else "  " + ", ".join(o["fired"]))
        dr.rectangle([8, PH - 50, PW - 8, PH - 10], fill=(0, 110, 0) if o["success"] else (150, 0, 0))
        dr.text((16, PH - 44), msg, fill=(255, 255, 255), font=font)
        frames += [np.asarray(img)] * int(1.5 * 25)
        name = f"{VIDEO_PREFIX}{t}_L{level}_e{k}_{'success' if o['success'] else 'fail'}.mp4"
        mediapy.write_video(os.path.join(args.out, name), frames, fps=25, codec="h264", crf=26)
        summary.append(dict(video=name, type=t, level=level, episode=k, **o))
        print(f"{name}: {msg}", flush=True)
    with open(os.path.join(args.out, "summary.yaml"), "w") as f:
        yaml.safe_dump(dict(checkpoint=os.path.abspath(args.checkpoint), mode=args.mode, action_noise=noise, episodes=summary), f, sort_keys=False)


if __name__ == "__main__":
    main()

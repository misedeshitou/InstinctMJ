"""Obstacle course of an ACP Stage 3 checkpoint: several goal terrains joined end to end into ONE course, crossed in one episode without a reset,
evaluated over many runs and rendered to video.

Course (default ``--course``, 2026-12-12 user): getup -> gap -> climb_over -> stairs_up -> stairs_down -> beam -> stepping_stones -> ladder. Every segment is the
arena tile (type, level) of ``goal_terrains`` (``--arena-seed`` 0 and difficulty d = level / 9: for the arena types exactly the tile of training;
a type not in the training arena (vault) uses its builder as is), cut from its spawn point to its goal point; the goal point of a segment is the
start point of the next one (the next tile is shifted, in z too, so that its spawn point lands on it: with different levels, e.g. stairs_down
of a higher level than stairs_up, the rest of the course ends up higher / lower than the start; fall heights move with their tile). The first segment gets ``RUN_UP`` m of ground behind the start, the last one
``TAIL`` m of its own surface behind the goal. getup keeps its tile flags: the robot is dropped lying (face up or down, as in training) whenever
it is reset to the start of the getup segment, and passes it by standing up at the goal (0 m away at level 0, 2.5 m at level 9).

Run: the robot starts at the course start (the reset of training: heading +-0.4 rad, joints +-0.2 rad around the default pose) with the goal of
segment 0; when the pelvis is within ``--xy-tol`` horizontally and ``--z-tol`` vertically of the segment's goal (eval_goal's reach test) the
segment is passed and the goal command switches to the next segment's goal at once, the robot keeps going. A segment not passed within
``--segment-timeout`` s (default 20) is cut off (``timeout``): ``--on-timeout reset`` (default; 2026-12-12, user) resets the robot to the start
of the next segment (the reset of training on that point: heading +-0.4 rad, joints +-0.2 rad, zero velocity, fresh observation history) and the
run goes on there; ``stop`` ends the run; ``next`` switches to the next goal from wherever the robot is. A failure termination of the task (``goal_fall``: pelvis below the lowest surface of the segment, or tilted /
low on the foot terrains; or a non-finite state) fails the segment (``fall``): ``--on-fall reset`` (default; 2026-12-12, user) resets the robot to
the start of the next segment as after a timeout, ``stop`` ends the run. A run ends after the last segment (passed, timed out or fallen). While a segment runs, the goal command uses that segment's tile flags
(fall height, foot terrain), as on its own tile. The terrain curriculum, the goal time-out and the episode cap are off.

Approach goal (``--pre-tol``): the previous goal is only reached within ``--xy-tol``, so the robot may arrive off the centre line of the next terrain. Before
every segment but the first (after a pass, or a ``next`` timeout) the goal command is therefore first an APPROACH POINT of that segment: ``--pre-dist`` (0.5 m)
before the first obstacle edge on the segment's centre line (tolerance ``--pre-tol`` xy, ``--z-tol`` z), and only when the robot is there it switches to
the segment's goal: every terrain is started from the same short distance in front of the obstacle, and the line through it is straight. The approach counts into the segment time and timeout (a stuck approach is a timeout of the
segment); it is drawn as a yellow sphere. A reset after a fall / timeout (``--on-fall`` / ``--on-timeout reset``) puts the robot on that approach point (not on the far segment start), so there is no approach
after it. ``--pre-tol 0`` switches all of this off (reset on the segment start, no approach goal).

Modes as eval_goal: ``paper`` = the Play cfg (no randomization / observation noise / action delay, no action noise); ``robust`` = the training
cfg plus Gaussian action noise ``--noise`` (default 0.1).

Output (``--out`` dir): ``summary.json`` (course layout, per run the result of every segment, per segment: attempted / passed / pass rate given
attempted / pass rate of all runs / median time / timeouts / falls) and ``--render`` videos ``run<k>_<passed>of<n>.mp4`` of the first runs (``--render-best``: of the best runs): side
view following the pelvis, the current goal (green sphere at pelvis height, reach radius on the ground), the later goals (grey), a text box with the
segment / its time / the total time / the goal distance and the results so far, the planner's target contact points (translucent spheres: feet
blue, hands orange, knees purple, elbows yellow, pelvis cyan) and the actual robot-terrain contacts (small red spheres; ``--no-contacts`` hides
both); the last frame (outcome) is held 1.5 s.

    python -m instinct_mj.scripts.acp.evaluate_all <run>/model_<it>.pt --out <dir> [--task Instinct-ACP-Stage3-RP1-v1] [--mode paper]
        [--course gap,climb_over,...] [--level 0] [--levels gap:3,ladder:1] [--segment-timeout 20] [--on-timeout reset|stop|next] [--on-fall reset|stop]
        [--episodes 32] [--render 2] [--gpu 0]

``--gpu`` is the CUDA index (within CUDA_VISIBLE_DEVICES if set).
"""

from __future__ import annotations

import argparse
import ctypes
import os

DEFAULT_COURSE = "getup,gap,climb_over,stairs_up,stairs_down,beam,stepping_stones,ladder"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("checkpoint")
parser.add_argument("--task", default="Instinct-ACP-Stage3-RP1-v1", help="Stage 3 task id (the G1 runs use this one too)")
parser.add_argument("--mode", default="paper", choices=("paper", "robust"))
parser.add_argument("--course", default=DEFAULT_COURSE, help="comma-separated terrain types, in course order")
parser.add_argument("--level", type=int, default=0, help="level (0 .. 9) of every segment")
parser.add_argument("--levels", default="", help="per-type level overrides, e.g. gap:3,ladder:1")
parser.add_argument("--segment-timeout", type=float, default=20.0, help="a segment not passed within this time [s] is cut off")
parser.add_argument("--on-timeout", default="reset", choices=("reset", "stop", "next"),
                    help="after a timeout: reset the robot to the next segment's start (default), end the run, or go on to the next goal from where it is")
parser.add_argument("--on-fall", default="reset", choices=("reset", "stop"),
                    help="after a fall: reset the robot to the next segment's start (default), or end the run")
parser.add_argument("--episodes", type=int, default=32, help="course runs (one env each)")
parser.add_argument("--render", type=int, default=2, help="render the first this many runs (0: none)")
parser.add_argument("--render-best", action="store_true",
                    help="record every run and render the --render best ones (most segments passed, then most cleared in a row) instead of the first ones")
parser.add_argument("--arena-seed", type=int, default=0)
parser.add_argument("--xy-tol", type=float, default=0.5)
parser.add_argument("--z-tol", type=float, default=0.1)
parser.add_argument("--pre-dist", type=float, default=0.5, help="the approach goal lies this far [m] before the first obstacle edge of the segment")
parser.add_argument("--pre-tol", type=float, default=0.3,
                    help="xy tolerance [m] of the approach goal at the start of every segment but the first (<= 0: no approach goal)")
parser.add_argument("--noise", type=float, default=None, help="std of the Gaussian action noise (default: 0 paper, 0.1 robust)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--distance", type=float, default=4.5, help="camera distance [m]")
parser.add_argument("--out", default=None, help="output dir (default: exp/<E>/eval/<slot>_m<N>/course of the checkpoint's experiment, see exp_paths)")
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--no-contacts", action="store_true", help="do not draw the planner target contact points and the actual contact points")
args = parser.parse_args()
from instinct_mj.scripts.acp.exp_paths import eval_dir, video_prefix  # noqa: E402

args.out = eval_dir(args.checkpoint, "course", args.out)
VIDEO_PREFIX = video_prefix(args.checkpoint, "course")
if args.render > 0:
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"


def egl_device_of_gpu(gpu: int) -> int:  # as render_goal / render_replay: EGL numbers the devices differently from CUDA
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


if args.render > 0:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_of_gpu(args.gpu))

import copy  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import instinct_mj.tasks  # noqa: F401, E402
from instinct_mj.rl import InstinctRlVecEnvWrapper  # noqa: E402
from instinct_mj.rl.acp.mdp import targets_to_world  # noqa: E402
from instinct_mj.rl.acp.robot_profile import env_profile  # noqa: E402
from instinct_mj.scripts.acp.eval_goal import GOAL_COMMAND, wilson  # noqa: E402
from instinct_mj.tasks.acp.goal_terrains import (  # noqa: E402
    BASE_STAND_HEIGHT, BUILDERS, HX, HY, NUM_LEVELS, REMOVED_TYPES, TERRAIN_TYPES, TILE_SIZE, Box, GoalArena, GoalTile, Patch, arena_draw_order, block,
    first_obstacle_x,
)  # fmt: skip
from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat  # noqa: E402
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls  # noqa: E402

RUN_UP = 4.0
"""Ground [m] behind the course start (the height scan reaches about 3 m)."""
TAIL = 3.0
"""Surface [m] of the last segment kept behind its goal."""
JOIN = 0.02
"""Overlap [m] of two consecutive segments at their junction (both surfaces are at the junction height there): no seam between the boxes."""
START_X = -HX + RUN_UP + 0.5
"""Course start in the frame of arena tile (0, 0) (the whole course lies in that tile's row: levels 1 .. 9 carry no geometry)."""

# colours of the planner targets per contact link (index of ``AcpRobotProfile.contact_links``: knees, pelvis, ankles, elbows, wrists), as render_goal
PLAN_RGBA = [(0.7, 0.2, 0.9, 0.55), (0.7, 0.2, 0.9, 0.55), (0.1, 0.9, 0.9, 0.55), (0.1, 0.4, 1.0, 0.55), (0.1, 0.4, 1.0, 0.55),
             (1.0, 0.9, 0.1, 0.55), (1.0, 0.9, 0.1, 0.55), (1.0, 0.55, 0.0, 0.6), (1.0, 0.55, 0.0, 0.6)]
CONTACT_RGBA = (1.0, 0.05, 0.05, 0.95)


# ----------------------------------------------------------------------------------------------------------------------------------
# course
# ----------------------------------------------------------------------------------------------------------------------------------
def crop_shift(box: Box, lo: float, hi: float, shift: np.ndarray) -> Box | None:
    """The part of ``box`` in the tile-frame x range [lo, hi], moved by ``shift``. An axis-aligned box is clipped in x; a rotated one (vault
    wall) is kept whole if its centre is in the range, dropped otherwise."""
    if np.allclose(np.abs(box.quat), (1.0, 0.0, 0.0, 0.0)):
        x0, x1 = max(box.pos[0] - box.half[0], lo), min(box.pos[0] + box.half[0], hi)
        if x1 - x0 <= 1e-6:
            return None
        pos, half = box.pos.copy(), box.half.copy()
        pos[0], half[0] = (x0 + x1) / 2, (x1 - x0) / 2
        return Box(pos + shift, half, box.quat.copy())
    if not lo <= box.pos[0] <= hi:
        return None
    return Box(box.pos + shift, box.half.copy(), box.quat.copy())


def build_course(names: list[str], levels: list[int], seed: int) -> tuple[list[Box], list[dict]]:
    """Boxes of the course (frame of arena tile (0, 0)) and its segments (name, level, start / goal xyz on the surface, tile, x range)."""
    rng = np.random.default_rng(seed)  # the tiles as eval_goal.make_arena with (seed, difficulty 0 .. 1): the training arena tiles
    all_tiles = {n: [BUILDERS[n](level / (NUM_LEVELS - 1), rng) for level in range(NUM_LEVELS)] for n in arena_draw_order()}
    cursor = np.array([START_X, 0.0, 0.0])
    boxes, segs = [], []
    for i, (name, level) in enumerate(zip(names, levels)):
        tile = all_tiles[name][level]
        sp, gl = np.array(tile.spawn[0].center), np.array(tile.goal[0].center)
        shift = cursor - sp
        if abs(cursor[2] - sp[2]) > 1e-6 and segs:  # e.g. stairs_down of a higher level than stairs_up: the tile is moved up / down to meet
            print(f"course: {name} (level {level}) moved by {shift[2]:+.2f} m in z to start where {segs[-1]['name']} ends ({cursor[2]:.2f} m)")
        lo, hi = sp[0] - (0.0 if i == 0 else JOIN), gl[0] + (TAIL if i == len(names) - 1 else JOIN)
        if i == 0:  # run-up: flat ground behind the start, the tile's own ground may be shorter
            boxes.append(block(cursor[0] - RUN_UP, cursor[0] + JOIN, -HY, HY, cursor[2] - 1.0, cursor[2]))
        for b in tile.boxes:
            c = crop_shift(b, lo, hi, shift)
            if c is not None:
                boxes.append(c)
        goal = gl + shift
        edge = first_obstacle_x(tile)  # None: no obstacle edge on the line (flat tile): no approach point, the segment start is used
        pre_pt = (np.array([max(edge - args.pre_dist, sp[0]), sp[1], sp[2]]) if edge is not None else sp.copy()) + shift  # ``--pre-dist`` before the edge
        segs.append(dict(name=name, level=level, start=cursor.tolist(), pre=pre_pt.tolist(), obstacle_x=float((edge if edge is not None else sp[0]) + shift[0]), goal=goal.tolist(), tile=tile, z_shift=float(shift[2]),
                         x_range=[float(cursor[0] - RUN_UP if i == 0 else lo + shift[0]), float(hi + shift[0])], params={k: v for k, v in tile.params.items() if np.isscalar(v)}))
        cursor = goal
    x_max = -HX + NUM_LEVELS * TILE_SIZE[0]
    if segs[-1]["x_range"][1] > x_max - 0.5:
        raise SystemExit(f"course is {segs[-1]['x_range'][1] - START_X:.1f} m long: does not fit the {NUM_LEVELS * TILE_SIZE[0]:.0f} m arena row")
    return boxes, segs


def course_arena(scene, boxes: list[Box], segs: list[dict]) -> None:
    """Replace the arena of the (not yet built) scene cfg by the course: one terrain type whose level-0 tile holds all the boxes and whose level k
    (k < number of segments) carries the flags (fall height, foot terrain, ...) of segment k and, as its spawn / goal patches, the start / goal of
    segment k (in the frame of tile k: ``reset_goal_envs`` on level k spawns the robot at the start of segment k, ``--on-timeout reset``; lying on
    the getup segment); the env
    switches the level with the segment."""
    arena_cfg = dataclasses.replace(scene.arena_cfg, types=("gap",))
    arena = GoalArena(arena_cfg, reference_bounds=scene.reference_bounds)
    tiles = []
    for k in range(NUM_LEVELS):
        s = segs[min(k, len(segs) - 1)]
        t: GoalTile = s["tile"]
        off = np.array([k * TILE_SIZE[0], 0.0, 0.0])  # tile k's origin in the frame of tile 0 (``GoalArena.tile_center``)
        # a reset after a fall / timeout puts the robot on the approach point of the segment (as the approach goal does after a pass), not on the far start
        start, goal = np.array(s["pre"] if 0 < k < len(segs) and args.pre_tol > 0 else s["start"]) - off, np.array(s["goal"]) - off
        tiles.append(dataclasses.replace(
            t, boxes=boxes if k == 0 else [], spawn=[Patch(tuple(start), (0.05, 0.1))], goal=[Patch(tuple(goal), (0.01, 0.01))],
            z_low=t.z_low + s["z_shift"], face=0.0, heading_any=False, getup=t.getup, lying=t.lying, params=copy.copy(t.params),
        ))  # fmt: skip
    arena.tiles = [tiles]
    scene.arena_cfg, scene.arena = arena_cfg, arena


# ----------------------------------------------------------------------------------------------------------------------------------
def main() -> None:
    paper = args.mode == "paper"
    device = "cuda:0"
    torch.manual_seed(args.seed)
    noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)
    names = [n.strip() for n in args.course.split(",") if n.strip()]
    for n in names:
        if n not in TERRAIN_TYPES or n in REMOVED_TYPES:
            raise SystemExit(f"course: unknown or removed terrain type {n!r} (types {TERRAIN_TYPES}, removed {REMOVED_TYPES})")
    over = {}
    for item in filter(None, (x.strip() for x in args.levels.split(","))):
        n, lv = item.rsplit(":", 1)
        over[n.strip()] = int(lv)
    levels = [over.get(n, args.level) for n in names]
    if any(not 0 <= lv < NUM_LEVELS for lv in levels):
        raise SystemExit(f"levels must be in 0 .. {NUM_LEVELS - 1}")
    if len(names) > NUM_LEVELS:
        raise SystemExit(f"at most {NUM_LEVELS} segments")
    boxes, segs = build_course(names, levels, args.arena_seed)
    S = len(segs)

    cfg = load_env_cfg(args.task, play=paper)
    N = args.episodes
    cfg.scene.num_envs = N
    if hasattr(cfg, "seed"):
        cfg.seed = args.seed
    total_s = S * args.segment_timeout + 30.0
    cfg.episode_length_s = max(cfg.episode_length_s, total_s)  # no episode cap and no goal time-out: the segment timer of this script
    cfg.commands[GOAL_COMMAND].goal_env_fraction = 1.0
    cfg.commands[GOAL_COMMAND].goal_episode_s = total_s
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.curriculum.pop("goal_terrain", None)
    course_arena(cfg.scene, boxes, segs)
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
    sensor = env.scene["height_scanner"]
    dt = env.step_dt
    origin = gt.tables.origin[0].clone()  # world position of the course frame (arena tile (0, 0))
    goals_w = torch.tensor([s["goal"] for s in segs], device=device) + origin
    goals_w[:, 2] += BASE_STAND_HEIGHT  # target base height = surface + standing height
    starts_w = torch.tensor([s["pre"] for s in segs], device=device) + origin  # approach goals: PRE_DIST before the first obstacle edge of every segment
    starts_w[:, 2] += BASE_STAND_HEIGHT
    use_pre = args.pre_tol > 0
    term_names = [n for n in tm.active_terms if n != "illegal_reset_contact"]
    timeout_steps = int(round(args.segment_timeout / dt))
    max_steps = S * timeout_steps + 10

    ids = torch.arange(N, device=device)
    gt.terrain_type[ids] = 0
    gt.level[ids] = 0
    env.reset(env_ids=ids)

    pre = torch.zeros(N, dtype=torch.bool, device=device)  # the approach goal (segment start) is the current goal

    def set_segment(e: torch.Tensor, k: torch.Tensor, approach: bool = False) -> None:
        gt.level[e] = k
        pre[e] = approach
        gt.target_pos_w[e] = starts_w[k] if approach else goals_w[k]
        gt.target_yaw[e] = 0.0  # travel direction (+x of the course)

    seg = torch.zeros(N, dtype=torch.long, device=device)
    set_segment(ids, seg)
    obs, extras = vec.get_observations()
    planner_obs = extras["observations"]["planner"]
    seg_t0 = torch.zeros(N, dtype=torch.long, device=device)
    alive = torch.ones(N, dtype=torch.bool, device=device)
    result = [[None] * S for _ in range(N)]  # per run, per segment: dict(outcome=passed|timeout|fall, time_s, ended_by) or None (not attempted)
    R = (N if args.render_best else min(args.render, N)) if args.render > 0 else 0  # runs recorded
    rec = [dict(qpos=[], plan=[], seg=[], seg_t=[], dist=[], pre=[], reset_at=[]) for _ in range(R)]
    q0 = env.sim.data.qpos.clone().cpu().numpy()
    for i in range(R):
        rec[i]["qpos"].append(q0[i]), rec[i]["seg"].append(0), rec[i]["seg_t"].append(0.0), rec[i]["dist"].append(float("nan")), rec[i]["pre"].append(False)
    end_step = [0] * N
    steps, t0 = 0, time.time()
    while bool(alive.any()) and steps < max_steps:
        x, _ = runner.plan_contacts(obs, planner_obs, 1.0)
        if R:
            tgt, valid = runner.last_plan
            tgt_w = targets_to_world(sensor.estimated_pos_w[:R].clone(), yaw_of_quat(sensor.estimated_quat_w[:R]), tgt[:R]).cpu().numpy()
            valid_np = valid[:R].bool().cpu().numpy()
        alive_np = alive.cpu().numpy()
        for i in range(R):
            if alive_np[i]:
                rec[i]["plan"].append((tgt_w[i].copy(), valid_np[i].copy()))
        a = runner.ac.act_inference(normalizer(x))
        if noise > 0:
            a = a + noise * torch.randn_like(a)
        obs, _, _, extras = vec.step(torch.clamp(a, -20, 20))
        planner_obs = extras["observations"]["planner"]
        steps += 1
        dist, _, dz, _ = gt.goal_geometry()
        at_goal = (dist <= args.xy_tol) & (dz.abs() <= args.z_tol) & alive
        ok = at_goal & ~pre
        pre_ok = (dist <= args.pre_tol) & (dz.abs() <= args.z_tol) & alive & pre  # at the segment start: switch to its goal
        bad = ~(torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(robot.data.joint_pos).all(-1))
        failed = (tm.dones | bad) & alive  # a failure termination, or (not expected: caps are off) any other term ending the episode
        t_seg = steps - seg_t0
        timeout = alive & ~ok & ~pre_ok & ~failed & (t_seg >= timeout_steps)
        if R:
            q = env.sim.data.qpos[:R].cpu().numpy()
            d_np, s_np, ts_np = dist[:R].cpu().numpy(), seg[:R].cpu().numpy(), (t_seg[:R].float() * dt).cpu().numpy()
            pre_np = pre[:R].cpu().numpy()
            for i in range(R):
                if alive_np[i]:
                    rec[i]["qpos"].append(q[i].copy()), rec[i]["dist"].append(float(d_np[i]))
                    rec[i]["seg"].append(int(s_np[i])), rec[i]["seg_t"].append(float(ts_np[i]))
                    rec[i]["pre"].append(bool(pre_np[i]))
        parked = tm.dones & ~alive  # finished runs keep stepping at the start: reset them when their episode ends again
        if bool(parked.any()):
            pk = parked.nonzero().squeeze(-1)
            env.reset(env_ids=pk)
            set_segment(pk, torch.zeros_like(pk))
        event = failed | ok | pre_ok | timeout
        if not bool(event.any()):
            if bool(parked.any()):
                obs, extras = vec.get_observations()
                planner_obs = extras["observations"]["planner"]
            continue
        fired = {n: tm.get_term(n) for n in term_names}
        finished, teleport = [], []
        for e in event.nonzero().squeeze(-1).tolist():
            k = int(seg[e])
            ts = float(t_seg[e]) * dt
            if bool(failed[e]):
                why = [n for n in term_names if bool(fired[n][e])] + (["nonfinite"] if bool(bad[e]) else [])
                fell = bool(env.reset_terminated[e]) or bool(bad[e])
                result[e][k] = dict(outcome="fall" if fell else "ended", time_s=ts, ended_by=why)
                if args.on_fall == "reset" and k + 1 < S and not bool(bad[e]):
                    seg[e], seg_t0[e] = k + 1, steps
                    teleport.append((e, "FALL"))
                else:
                    finished.append(e)
            elif bool(ok[e]):
                result[e][k] = dict(outcome="passed", time_s=ts)
                if k + 1 >= S:
                    finished.append(e)
                else:
                    seg[e], seg_t0[e] = k + 1, steps
                    set_segment(torch.tensor([e], device=device), seg[e : e + 1], use_pre)
            elif bool(pre_ok[e]):
                set_segment(torch.tensor([e], device=device), seg[e : e + 1])  # at the segment start: go for its goal
            else:
                result[e][k] = dict(outcome="timeout", time_s=ts)
                if args.on_timeout == "reset" and k + 1 < S:
                    seg[e], seg_t0[e] = k + 1, steps
                    teleport.append((e, "TIMEOUT"))
                elif args.on_timeout == "next" and k + 1 < S:
                    seg[e], seg_t0[e] = k + 1, steps
                    set_segment(torch.tensor([e], device=device), seg[e : e + 1], use_pre)
                else:
                    finished.append(e)
        if finished:
            fin = torch.tensor(finished, device=device)
            alive[fin] = False
            for e in finished:
                end_step[e] = steps
            env.reset(env_ids=fin)  # auto_reset is off: park the finished envs at the start (their later steps are not used)
            set_segment(fin, torch.zeros_like(fin))
        if teleport:  # reset on the start of the next segment: level k = segment k, its spawn patch is the segment start
            tp = torch.tensor([e for e, _ in teleport], device=device)
            gt.level[tp] = seg[tp]
            env.reset(env_ids=tp)
            set_segment(tp, seg[tp])
            for e, why in teleport:
                if e < R:
                    rec[e]["reset_at"].append((len(rec[e]["qpos"]) - 1, why))
        if finished or teleport or bool(parked.any()):
            obs, extras = vec.get_observations()
            planner_obs = extras["observations"]["planner"]
        if steps % 500 == 0:
            print(f"step {steps}: {int(alive.sum())} / {N} runs going, {time.time() - t0:.0f} s", flush=True)
    for e in alive.nonzero().squeeze(-1).tolist():  # safety cap (not reached: every segment has a timeout)
        result[e][int(seg[e])] = dict(outcome="timeout", time_s=float(steps - seg_t0[e]) * dt)
        end_step[e] = steps
    print(f"{N} runs, {steps} steps in {time.time() - t0:.0f} s", flush=True)

    # ---- summary ----
    per_seg = []
    for k, s in enumerate(segs):
        rs = [result[e][k] for e in range(N) if result[e][k] is not None]
        n_att, n_pass = len(rs), sum(r["outcome"] == "passed" for r in rs)
        times = [r["time_s"] for r in rs if r["outcome"] == "passed"]
        causes = {}
        for r in rs:
            for c in r.get("ended_by", []):
                causes[c] = causes.get(c, 0) + 1
        per_seg.append(dict(
            segment=k, type=s["name"], level=s["level"], attempted=n_att, passed=n_pass, pass_rate=n_pass / n_att if n_att else float("nan"),
            pass_rate_ci95=list(wilson(n_pass, n_att)), pass_rate_of_all=n_pass / N, timeout=sum(r["outcome"] == "timeout" for r in rs),
            fall=sum(r["outcome"] in ("fall", "ended") for r in rs), fall_causes=causes, time_median_s=float(np.median(times)) if times else float("nan"),
        ))  # fmt: skip
    cleared = [next((k for k in range(S) if result[e][k] is None or result[e][k]["outcome"] != "passed"), S) for e in range(N)]
    n_passed = [sum(r is not None and r["outcome"] == "passed" for r in result[e]) for e in range(N)]
    complete = sum(c == S for c in cleared)
    course_txt = " -> ".join(f"{s['name']}:L{s['level']}" for s in segs)
    print(f"\ncourse {course_txt}  ({segs[-1]['x_range'][1] - segs[0]['x_range'][0]:.1f} m)")
    print(f"mode {args.mode}, {N} runs, segment timeout {args.segment_timeout:g} s, on timeout {args.on_timeout}, action noise {noise:g}, "
          f"checkpoint {args.checkpoint}")
    print(f"{'#':>2s} {'segment':16s} {'lvl':>3s} {'tried':>5s} {'pass':>5s} {'rate':>6s} {'of all':>6s} {'t_med':>6s} {'tmout':>5s} {'fall':>5s}  fall causes")
    for r in per_seg:
        causes = ", ".join(f"{c} {v}" for c, v in sorted(r["fall_causes"].items(), key=lambda x: -x[1]))
        print(f"{r['segment']:2d} {r['type']:16s} {r['level']:3d} {r['attempted']:5d} {r['passed']:5d} {100 * r['pass_rate']:5.1f}% "
              f"{100 * r['pass_rate_of_all']:5.1f}% {r['time_median_s']:6.1f} {r['timeout']:5d} {r['fall']:5d}  {causes}")
    print(f"whole course: {complete} / {N} runs ({100 * complete / N:.1f} %); segments cleared in a row: mean {np.mean(cleared):.2f} of {S}; "
          f"segments passed: mean {np.mean(n_passed):.2f}")
    os.makedirs(args.out, exist_ok=True)
    runs = [dict(run=e, cleared_in_row=cleared[e], passed=n_passed[e], length_s=end_step[e] * dt,
                 segments=[dict(type=segs[k]["name"], **(result[e][k] or dict(outcome="not_attempted"))) for k in range(S)]) for e in range(N)]
    layout = [{k: v for k, v in s.items() if k != "tile"} for s in segs]
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(dict(checkpoint=os.path.abspath(args.checkpoint), task=args.task, args=vars(args), action_noise=noise, course=layout,
                       complete=complete / N, cleared_in_row_mean=float(np.mean(cleared)), per_segment=per_seg, runs=runs), f, indent=1)  # fmt: skip
    if R:
        pick = list(range(R))
        if args.render_best:  # the best runs; ties: the lower run index
            pick = sorted(range(N), key=lambda e: (-n_passed[e], -cleared[e], e))[: min(args.render, N)]
            print("render-best runs: " + ", ".join(f"{e} ({n_passed[e]}/{S})" for e in pick))
        render(env, segs, goals_w.cpu().numpy(), starts_w.cpu().numpy(), [rec[e] for e in pick], [runs[e] for e in pick], dt)
    print(f"wrote {args.out}")


# ----------------------------------------------------------------------------------------------------------------------------------
def render(env, segs: list[dict], goals: np.ndarray, starts: np.ndarray, rec: list[dict], runs: list[dict], dt: float) -> None:
    import imageio_ffmpeg
    import mediapy
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    m = env.sim.mj_model
    PW, PH = args.width, args.width * 9 // 16
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, PW), max(m.vis.global_.offheight, PH)
    renderer = mujoco.Renderer(m, PH, PW)
    d = mujoco.MjData(m)
    pelvis_name = env_profile(env).contact_links[2]
    pelvis_id = next(b for b in range(m.nbody) if m.body(b).name == pelvis_name or m.body(b).name.endswith("/" + pelvis_name))
    robot_body = m.body_rootid == m.body_rootid[pelvis_id]
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    S = len(segs)
    stride = max(1, int(round(1 / (25 * dt))))
    mark = {"passed": "ok", "timeout": "TIMEOUT", "fall": "FALL", "ended": "ENDED"}

    def add_geom(scn, gtype, size, pos, rgba) -> None:
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.array(size, dtype=np.float64), np.asarray(pos, dtype=np.float64),
                                np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
            scn.ngeom += 1

    for i, (r, run) in enumerate(zip(rec, runs)):
        frames, look = [], None
        n = len(r["qpos"])
        resets = dict(r["reset_at"])  # frame j = resets[m] is the last state before a reset to the next segment start
        banner_until, banner_txt = -1, ""
        for j in range(0, n, stride):
            jumped = [ra for ra in resets if j - stride < ra + 1 <= j]
            if jumped:
                k_new = r["seg"][min(jumped[-1] + 1, n - 1)]
                banner_until, banner_txt = j + int(round(1.2 / dt)), f"{resets[jumped[-1]]} -> reset to the start of {segs[k_new]['name']}"

            d.qpos[:] = r["qpos"][j]
            d.qvel[:] = 0.0
            if args.no_contacts:
                mujoco.mj_kinematics(m, d)
            else:
                mujoco.mj_forward(m, d)
            p = d.qpos[:3].copy()
            look = p if look is None or jumped else 0.9 * look + 0.1 * p
            cam.lookat[:] = look
            cam.distance, cam.azimuth, cam.elevation = args.distance, 90.0, -18.0  # side view from -y: the +x course runs left to right
            renderer.update_scene(d, cam, opt)
            scn = renderer.scene
            k = r["seg"][j]
            for kk in range(S):
                g = goals[kk]
                cur = kk == k
                app = cur and r["pre"][j]  # approach goal: the segment start
                if app:
                    g = starts[kk]
                col = [1.0, 0.9, 0.1, 0.9] if app else [0.1, 0.9, 0.1, 0.9]
                add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.08 if cur else 0.05, 0, 0], g, col if cur else [0.6, 0.6, 0.6, 0.5])
                if cur:
                    add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [args.pre_tol if app else args.xy_tol, 0.005, 0.0],
                             [g[0], g[1], g[2] - BASE_STAND_HEIGHT + 0.01], col[:3] + [0.25])
            if not args.no_contacts:
                if r["plan"]:
                    pts, ok = r["plan"][min(j, len(r["plan"]) - 1)]
                    for b in np.nonzero(ok)[0]:
                        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.05, 0, 0], pts[b], PLAN_RGBA[b])
                for c in range(d.ncon):
                    con = d.contact[c]
                    if robot_body[m.geom_bodyid[con.geom1]] != robot_body[m.geom_bodyid[con.geom2]]:  # robot vs terrain
                        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.022, 0, 0], con.pos, CONTACT_RGBA)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            s = segs[k]
            done = "  ".join(f"{segs[kk]['name']} {mark[run['segments'][kk]['outcome']]}" for kk in range(k) if run["segments"][kk]["outcome"] in mark)
            txt = (f"run {run['run']}  {args.mode}   segment {k + 1}/{S}: {s['name']}  L{s['level']}\n"
                   f"segment t {r['seg_t'][j]:5.1f} / {args.segment_timeout:g} s   total t {j * dt:6.1f} s   {'approach' if r['pre'][j] else 'goal'} dist {r['dist'][j]:4.2f} m\n{done}")
            dr.rectangle([8, 8, PW - 8, 82], fill=(0, 0, 0))
            dr.multiline_text((16, 10), txt, fill=(255, 255, 255), font=font)
            if not args.no_contacts:
                legend = [("planner target:", (255, 255, 255)), ("feet", (30, 100, 255)), ("hands", (255, 140, 0)), ("knees", (180, 50, 230)),
                          ("elbows", (255, 230, 25)), ("pelvis", (25, 230, 230)), ("| actual contact", (255, 40, 40)), ("| goal", (30, 230, 30))]
                x0 = PW - 8 - sum(int(dr.textlength(s_ + "  ", font=font)) for s_, _ in legend)
                dr.rectangle([x0 - 8, 86, PW - 8, 114], fill=(0, 0, 0))
                for s_, col in legend:
                    dr.text((x0, 89), s_, fill=col, font=font)
                    x0 += int(dr.textlength(s_ + "  ", font=font))
            if j <= banner_until:
                dr.rectangle([8, PH - 50, PW - 8, PH - 10], fill=(170, 110, 0))
                dr.text((16, PH - 42), banner_txt, fill=(255, 255, 255), font=font)
            frames.append(np.asarray(img))
        img = Image.fromarray(frames[-1])
        dr = ImageDraw.Draw(img)
        last = next((sg for sg in reversed(run["segments"]) if sg["outcome"] != "not_attempted"), None)
        attempted = sum(sg["outcome"] != "not_attempted" for sg in run["segments"])
        if run["passed"] == S:
            msg, col = f"COURSE COMPLETE  ({run['length_s']:.1f} s)", (0, 110, 0)
        elif attempted == S:
            msg, col = f"course end reached, {run['passed']}/{S} segments passed  ({run['length_s']:.1f} s)", (150, 90, 0)
        else:
            why = f"{last['type']}: {last['outcome']}" + (" (" + ", ".join(last.get("ended_by", [])) + ")" if last.get("ended_by") else "")
            msg, col = f"{run['passed']}/{S} segments passed  ({run['length_s']:.1f} s)   ended at {why}", (150, 0, 0)
        dr.rectangle([8, PH - 50, PW - 8, PH - 10], fill=col)
        dr.text((16, PH - 42), msg, fill=(255, 255, 255), font=font)
        frames += [np.asarray(img)] * int(1.5 * 25)
        name = f"{VIDEO_PREFIX}run{run['run']}_{run['passed']}of{S}.mp4"
        mediapy.write_video(os.path.join(args.out, name), frames, fps=25, codec="h264", crf=26)
        print(f"{name}: {msg}", flush=True)


if __name__ == "__main__":
    main()

"""Checks of the ACP Stage 3 task (``Instinct-ACP-Stage3-G1-v1``, ``--task Instinct-ACP-Stage3-RP1-v1``) on the live env (small: 64 envs by default).

0. arena layout (P0 of the env audit): the arena rectangle and every compiled terrain geom of the arena are disjoint from the reference tile grid and its geoms
   (AABB), and mujoco ray casts at the sampled spawn / goal points of every arena tile hit the analytic surface height of that tile (no foreign geometry),
1. env layout: reference / goal-reaching envs, the spawn of every goal env on its tile (surface height from the boxes), the goal on the surface,
2. the two-region analytic heightmap (``RegionHeightScanner``) against mujoco ray casts on the arena and on the reference terrains,
3. goal reward terms: the env's reward manager vs the analytic ``ACPStage3MDP.reward_mixed`` (indicators exact) on real states, including
   envs teleported next to their goal so that the gates of ``move2goal`` / ``standatgoal`` switch on; soft (sigmoid) vs hard gates,
4. terminations: the env's goal fall / time-out vs the analytic hard termination,
5. terrain curriculum: EMA, promotion (success and s > 0.5), demotion (> 1.0 m), clipping; the retention replay of the learned tiles.

    python -m instinct_mj.scripts.acp.check_stage3 [--num-envs 64] [--steps 200]
"""

from __future__ import annotations

import argparse
import math

import mujoco
import numpy as np
import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.mdp import freeze_targets, make_xi, planned_contact_reward
from instinct_mj.rl.acp.motion import PELVIS
from instinct_mj.rl.acp.sim import ACPSimReader
from instinct_mj.rl.acp.stage3_config import ACPStage3Cfg
from instinct_mj.rl.supermimic.rotations import mm, so3_exp
from instinct_mj.rl.acp.stage3_mdp import GOAL_TERMS, REF_ONLY_TERMS, build_stage3_mdp
from instinct_mj.tasks.acp.goal_terrains import (
    ARENA_GEOM_PREFIX,
    BASE_STAND_HEIGHT,
    LADDER_GOAL_MIN_HEIGHT,
    NUM_LEVELS,
    TERRAIN_TYPES,
    TILE_SIZE,
    surface_height,
)
from instinct_mj.tasks.acp.terrain_layout import grid_bounds, tile_corner
from instinct_mj.tasks.acp.mdp import goal as goal_mdp
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls

TASK = "Instinct-ACP-Stage3-G1-v1"


def _world_aabb_xy(model, data, ids) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) lo / hi world xy of the AABBs of the geoms ``ids`` (box of the local geom AABB rotated into the world)."""
    centre, half = model.geom_aabb[ids, :3], model.geom_aabb[ids, 3:]
    R = data.geom_xmat[ids].reshape(-1, 3, 3)
    c = data.geom_xpos[ids] + np.einsum("nij,nj->ni", R, centre)
    h = np.einsum("nij,nj->ni", np.abs(R), half)
    return (c - h)[:, :2], (c + h)[:, :2]


def check_arena_layout(env, failures: list, samples: int = 64) -> None:
    """Arena vs reference tile grid (rectangles and compiled geoms), and ray-cast heights at sampled spawn / goal points of every arena tile."""
    print("\n== arena layout: no overlap with the reference tiles, ray heights at spawn / goal ==")
    arena = env.cfg.scene.arena
    generator = env.cfg.scene.terrain.terrain_generator
    n_ref = generator.num_rows * generator.num_cols
    size = tuple(generator.size)
    ref_lo, ref_hi = grid_bounds(n_ref, size)
    lo, hi = arena.bounds
    print(f"reference grid x [{ref_lo[0]:.1f}, {ref_hi[0]:.1f}] y [{ref_lo[1]:.1f}, {ref_hi[1]:.1f}] ({n_ref} tiles of {size[0]:g} x {size[1]:g}); arena x [{lo[0]:.1f}, {hi[0]:.1f}] y [{lo[1]:.1f}, {hi[1]:.1f}]; "
          f"gap {max(lo[0] - ref_hi[0], ref_lo[0] - hi[0], lo[1] - ref_hi[1], ref_lo[1] - hi[1]):.1f} m")  # fmt: skip
    if np.all(lo < ref_hi) and np.all(ref_lo < hi):
        failures.append("arena rectangle overlaps the reference tile grid")
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    terrain = model.body("terrain").id
    names = np.array([mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(model.ngeom)])
    is_arena = np.char.startswith(names, ARENA_GEOM_PREFIX)
    ref_ids = np.flatnonzero((model.geom_bodyid == terrain) & ~is_arena & (model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE))
    arena_ids = np.flatnonzero((model.geom_bodyid == terrain) & is_arena)
    a_lo, a_hi = _world_aabb_xy(model, data, arena_ids)
    r_lo, r_hi = _world_aabb_xy(model, data, ref_ids)
    print(f"{len(ref_ids)} reference geoms x [{r_lo[:, 0].min():.1f}, {r_hi[:, 0].max():.1f}] y [{r_lo[:, 1].min():.1f}, {r_hi[:, 1].max():.1f}]; {len(arena_ids)} arena geoms x [{a_lo[:, 0].min():.1f}, {a_hi[:, 0].max():.1f}] y [{a_lo[:, 1].min():.1f}, {a_hi[:, 1].max():.1f}]")  # fmt: skip
    if (a_lo.min(0) < lo - 1e-3).any() or (a_hi.max(0) > hi + 1e-3).any():
        failures.append("arena geoms outside the arena rectangle")
    overlap = np.all(r_lo[:, None] < a_hi[None], -1) & np.all(a_lo[None] < r_hi[:, None], -1)
    if overlap.any():
        failures.append(f"{int(overlap.any(1).sum())} reference geoms overlap an arena geom (AABB)")
    if (r_hi.max(0) > ref_hi + 1e-3).any() or (r_lo.min(0) < ref_lo - 1e-3).any():
        failures.append("reference geoms outside the reference grid rectangle")
    print("reference grid / arena geoms disjoint:", "OK" if not overlap.any() else "OVERLAP")
    # ray heights at the spawn / goal points of the tables against the analytic surface of the tile
    group = np.zeros(6, dtype=np.uint8)
    group[0] = 1
    geomid = np.zeros(1, dtype=np.int32)
    tables = env.command_manager.get_term("acp_goal").tables
    worst, bad = 0.0, 0
    for tile_id in range(tables.num_tiles):
        i, level = divmod(tile_id, NUM_LEVELS)
        tile, c = arena.tiles[i][level], arena.tile_center(i, level)
        ids = torch.full((samples,), tile_id, device=tables.device)
        for pts in (tables.sample_spawn(ids), tables.sample_goal(ids)[0]):
            for p in pts.cpu().numpy().astype(np.float64):
                truth = float(surface_height(tile.boxes, (p[:2] - c[:2])[None])[0])
                d = mujoco.mj_ray(model, data, np.array([p[0], p[1], 20.0]), np.array([0.0, 0.0, -1.0]), group, 1, -1, geomid)
                hit = 20.0 - d if d >= 0 else -100.0
                err = abs(hit - truth)
                worst = max(worst, err)
                if err > 1e-3:
                    bad += 1
                    if bad <= 3:
                        failures.append(f"{TERRAIN_TYPES[i]}[{level}]: ray at ({p[0]:.2f}, {p[1]:.2f}) hits z {hit:.3f}, arena surface {truth:.3f}")
    print(f"{tables.num_tiles} tiles x {samples} spawn + {samples} goal points: worst |ray - arena surface| {worst:.2e} m, {bad} points off by > 1 mm")
    if bad:
        failures.append(f"{bad} spawn / goal points see a different height than the arena surface")


def check_layout(env, failures: list) -> None:
    gt = env.command_manager.get_term("acp_goal")
    arena = env.cfg.scene.arena
    goal = gt.is_goal
    robot = env.scene["robot"]
    print(f"\n== layout: {int(goal.sum())} goal envs of {env.num_envs}; types {gt.terrain_type[goal].unique().tolist()} ==")
    pos = robot.data.root_link_pos_w
    for e in goal.nonzero().flatten().tolist():
        t, level = int(gt.terrain_type[e]), int(gt.level[e])
        tile = arena.tiles[t][level]
        c = arena.tile_center(t, level)
        local = lambda p: np.asarray(p.cpu() if torch.is_tensor(p) else p, dtype=np.float64) - c  # noqa: E731
        surf = surface_height(tile.boxes, local(pos[e])[None, :2])[0]
        lying = bool(gt.tables.lying[gt.tile_id[e]])
        z_over = float(pos[e, 2]) - surf
        lo, hi = (0.2, 0.40) if lying else (BASE_STAND_HEIGHT - 0.01, BASE_STAND_HEIGHT + 0.06)
        # the reset height is relative to the patch surface: the surface under the pelvis may be higher (uneven tops)
        if not lo <= z_over <= hi + 0.15 and TERRAIN_TYPES[t] not in ("uneven_climb",):
            failures.append(f"env {e} ({TERRAIN_TYPES[t]}[{level}]): pelvis {z_over:.3f} m over the surface at the reset")
        g = gt.target_pos_w[e]
        # ladder, training, not a retention episode: the goal is the per-env sub-goal of ``AcpStage3GoalCommand._ladder_subgoal``, not the
        # platform (``goal_mdp.ladder_subgoal_height`` / ``ladder_x_of_height``, the same functions ``sample_reset`` calls: this checks the
        # wiring (tile, origin, retain mask), not the formula again).
        ladder_sub = TERRAIN_TYPES[t] == "ladder" and gt._ladder_goal_enabled and gt._ladder_curriculum_active and not bool(gt.retain[e])
        if ladder_sub:
            height_full = torch.tensor([float(tile.params["height"])], device=g.device)
            ema = gt.success_ema[e : e + 1]
            h = goal_mdp.ladder_subgoal_height(height_full, ema)
            x = goal_mdp.ladder_x_of_height(height_full, h)
            exp = c + np.array([float(x[0]), 0.0, float(h[0])])
            if (abs(float(g[0]) - exp[0]) > 1e-3 or abs(float(g[1]) - exp[1]) > 1e-3 or abs(float(g[2]) - BASE_STAND_HEIGHT - exp[2]) > 1e-3):
                failures.append(f"env {e} (ladder[{level}], ema {float(ema[0]):.2f}): sub-goal {g.tolist()} vs expected "
                                 f"({exp[0]:.3f}, {exp[1]:.3f}, {exp[2] + BASE_STAND_HEIGHT:.3f})")  # fmt: skip
        else:
            g_surf = surface_height(tile.boxes, local(g)[None, :2])[0]
            if abs(float(g[2]) - BASE_STAND_HEIGHT - g_surf) > 0.5 * tile.params.get("roughness", 0.0) + 0.02:
                failures.append(f"env {e} ({TERRAIN_TYPES[t]}[{level}]): goal z {float(g[2]):.3f} vs surface {g_surf:.3f} + {BASE_STAND_HEIGHT}")
        d = (g[:2].cpu().numpy() - c[:2])
        if abs(d[0]) > TILE_SIZE[0] / 2 or abs(d[1]) > TILE_SIZE[1] / 2:
            failures.append(f"env {e}: goal outside its tile")
    print("spawn and goal on the surface of the tile:", "OK" if not failures else failures[-3:])


def check_ladder_goal(env, failures: list) -> None:
    """Ladder goal-height curriculum (``ACP_S3_LADDER_GOAL``, ``goal_mdp.AcpStage3GoalCommand._ladder_subgoal``): the per-env sub-goal height
    rises monotonically with ``success_ema`` from ``LADDER_GOAL_MIN_HEIGHT`` (level 0-1 ladders: a genuine climb, ~1.1 - 1.7 m, see
    ``LADDER_GOAL_MIN_RUNGS``) to the tile's full platform height, and the eval / check-script isolation (``_ladder_curriculum_active``: no
    scaling, always the platform, when the terrain curriculum is absent, as ``eval_goal`` / ``render_goal`` / ``check_goal_grasp`` /
    ``eval_planner_use`` build their envs) holds even if ``ACP_S3_LADDER_GOAL`` is on and ``success_ema`` is 0."""
    print("\n== ladder goal-height curriculum ==")
    gt = env.command_manager.get_term("acp_goal")
    if gt._ladder_type_idx < 0:
        print("no ladder tiles in this arena: skipped")
        return
    ladder = gt.is_goal & (gt.terrain_type == gt._ladder_type_idx)
    ids = ladder.nonzero().flatten()
    if len(ids) == 0:
        print("no ladder goal envs: skipped")
        return
    ids = ids[:16]
    gt.level[ids], gt.retain[ids] = 0, False  # level 0-1 claim of the task; a fixed level isolates the ema sweep
    emas = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    heights = []
    for ema in emas:
        gt.success_ema[ids] = ema
        gt.sample_reset(ids)
        origin_z = gt.tables.origin[gt.tile_id[ids], 2]
        heights.append((gt.target_pos_w[ids, 2] - BASE_STAND_HEIGHT - origin_z).clone())
    full = heights[-1]  # ema 1.0: LADDER_GOAL_EMA_SPAN = 0.5, already the platform height
    mono = all(bool((heights[i + 1] >= heights[i] - 1e-5).all()) for i in range(len(heights) - 1))
    floor_ok = bool((heights[0] <= LADDER_GOAL_MIN_HEIGHT + 1e-3).all() and (heights[0] >= LADDER_GOAL_MIN_HEIGHT - 1e-3).all())
    below_full = bool((heights[0] < full - 1e-3).all())  # level 0-1 has headroom above the floor (6-7 rungs > LADDER_GOAL_MIN_RUNGS = 4)
    print(f"level 0 sub-goal height by success_ema {emas}: " + ", ".join(f"{float(h.mean()):.3f}" for h in heights) + " m "
          f"(LADDER_GOAL_MIN_HEIGHT {LADDER_GOAL_MIN_HEIGHT:.3f} m, full {float(full.mean()):.3f} m)")  # fmt: skip
    print(f"monotonic in success_ema: {'OK' if mono else 'FAIL'}; floor at ema 0: {'OK' if floor_ok else 'FAIL'}; "
          f"floor below the full height: {'OK' if below_full else 'FAIL'}")
    if not (mono and floor_ok and below_full):
        failures.append("ladder goal-height curriculum (monotonicity / floor)")

    # eval / check-script isolation: simulate the terrain curriculum being absent (as cfg.curriculum.pop("goal_terrain", None)) without
    # building a second env, since sample_reset only ever reads this one cached flag.
    cached = gt._ladder_curriculum_active_cache
    gt._ladder_curriculum_active_cache = False
    gt.success_ema[ids] = 0.0  # a fresh env's curriculum would start here too: the failure mode this check guards against
    gt.sample_reset(ids)
    origin_z = gt.tables.origin[gt.tile_id[ids], 2]
    eval_heights = gt.target_pos_w[ids, 2] - BASE_STAND_HEIGHT - origin_z
    gt._ladder_curriculum_active_cache = cached
    eval_ok = bool(torch.allclose(eval_heights, full, atol=1e-4))
    print(f"with the terrain curriculum absent (eval_goal etc.): sub-goal height == full height at ema 0: {'OK' if eval_ok else 'FAIL'}")
    if not eval_ok:
        failures.append("ladder goal-height curriculum: not isolated from eval (curriculum-absent) envs")
    gt.success_ema[ids], gt.level[ids] = 0.0, 0


def check_scanner(env, scanner, failures: list, n: int = 4000) -> None:
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    group = np.zeros(6, dtype=np.uint8)
    group[0] = 1
    arena = env.cfg.scene.arena
    rng = np.random.default_rng(0)
    print(f"\n== analytic heightmap vs ray casts ({n} points per region) ==")
    geomid = np.zeros(1, dtype=np.int32)

    def cast(x, y):
        z0 = 20.0
        d = mujoco.mj_ray(model, data, np.array([x, y, z0]), np.array([0.0, 0.0, -1.0]), group, 1, -1, geomid)
        return z0 - d if d >= 0 else -100.0

    for name, pts in (("arena", None), ("reference terrains", "ref")):
        errs, types = [], []
        for _ in range(n):
            if pts is None:
                i, level = rng.integers(arena.num_types), rng.integers(NUM_LEVELS)
                c = arena.tile_center(i, level)
                x, y = c[0] + rng.uniform(-TILE_SIZE[0] / 2, TILE_SIZE[0] / 2), c[1] + rng.uniform(-TILE_SIZE[1] / 2, TILE_SIZE[1] / 2)
                types.append(i)
            else:
                generator = env.cfg.scene.terrain.terrain_generator
                n_ref = generator.num_rows * generator.num_cols
                tile = rng.integers(n_ref)
                x, y = tile_corner(tile, n_ref, tuple(generator.size)) + np.array(generator.size) / 2 + rng.uniform(-6, 6, 2)
            truth = cast(x, y)
            est = float(scanner.ground_height(torch.tensor([[[x, y]]], dtype=torch.float32, device=scanner.heights.device)))
            errs.append(abs(est - truth) if truth > -50 else 0.0)
        errs = np.array(errs)
        print(f"{name:20s} median |err| {np.median(errs):.4f} m   95 % {np.percentile(errs, 95):.4f} m   > 5 cm: {100 * (errs > 0.05).mean():.2f} %")
        if pts is None:
            types = np.array(types)
            worst = sorted(((float((errs[types == i] > 0.05).mean()), TERRAIN_TYPES[i]) for i in range(arena.num_types)), reverse=True)[:5]
            print("  share of points > 5 cm off (edges of boxes, thin rungs) by type:", ", ".join(f"{n_}: {100 * s:.1f} %" for s, n_ in worst))
        if np.percentile(errs, 95) > 0.1:
            failures.append(f"heightmap of the {name}: 95 % error {np.percentile(errs, 95):.3f} m")


def check_exact_scan(env, failures: list, device: str, n: int = 128) -> None:
    """The exact ray-cast scanner (``exact_scan``) on the arena vs mujoco ray casts, and its straight-through gradient."""
    print("\n== exact ray-cast height scan on the arena ==")
    cfg = ACPStage3Cfg().to_dict()
    _, _, exact, _ = build_stage3_mdp(env, 0.05, "~/.cache/instinct_mj/supermimic_heightmaps", device, cfg, exact_scan=True)
    arena = env.cfg.scene.arena
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    group = np.zeros(6, dtype=np.uint8)
    group[0] = 1
    rng = np.random.default_rng(1)
    centers = []
    for _ in range(n):
        i, level = rng.integers(arena.num_types), rng.integers(NUM_LEVELS)
        c = arena.tile_center(i, level)
        centers.append([c[0] + rng.uniform(-4, 4), c[1] + rng.uniform(-1.5, 1.5), 1.0, rng.uniform(-math.pi, math.pi)])
    centers = np.array(centers)
    p = torch.tensor(centers[:, :3], dtype=torch.float32, device=device, requires_grad=True)
    yaw = torch.tensor(centers[:, 3], dtype=torch.float32, device=device)
    c_, s_ = torch.cos(yaw), torch.sin(yaw)
    R = torch.zeros(n, 3, 3, device=device)
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c_, -s_, s_, c_, 1.0
    scan = exact.height_scan(p, R)
    offs = exact.offsets.cpu().numpy()
    bad = total = 0
    geomid = np.zeros(1, dtype=np.int32)
    for b in range(n):
        for k in range(offs.shape[0]):
            x = centers[b, 0] + math.cos(centers[b, 3]) * offs[k, 0] - math.sin(centers[b, 3]) * offs[k, 1]
            y = centers[b, 1] + math.sin(centers[b, 3]) * offs[k, 0] + math.cos(centers[b, 3]) * offs[k, 1]
            d = mujoco.mj_ray(model, data, np.array([x, y, centers[b, 2] + 5.0]), np.array([0.0, 0.0, -1.0]), group, 1, -1, geomid)
            if d < 0:
                continue
            total += 1
            bad += abs(float(scan[b, k]) - (d - 5.0)) > 2e-3
    scan.sum().backward()
    ok_grad = bool(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    print(f"exact scan vs mj_ray: {bad} of {total} rays differ by > 2 mm; gradient w.r.t. the pelvis position finite and non-zero: {ok_grad}")
    if bad > 0.002 * total or not ok_grad:
        failures.append(f"exact scan: {bad} of {total} rays differ, gradient {ok_grad}")


def check_rewards(env, vec, mdp, args, failures: list) -> None:
    unwrapped = env
    device = env.device
    N = env.num_envs
    gt = unwrapped.command_manager.get_term("acp_goal")
    reader = ACPSimReader(unwrapped)
    static = reader.static_context(mdp)
    rm, tm = unwrapped.reward_manager, unwrapped.termination_manager
    robot = unwrapped.scene["robot"]
    ids = unwrapped.action_manager.get_term("joint_pos").target_ids
    goal_envs = gt.is_goal.nonzero().flatten()
    teleport = goal_envs[: len(goal_envs) // 2]  # these goal envs are put next to their goal, standing
    names = [n for n in rm.active_terms["rewards"]]
    gap = {n: [] for n in names}
    gap_stale = {n: [] for n in names}
    scale = {n: [] for n in names}
    since_tp = torch.full((N,), 99, device=device)  # control steps since the env was teleported (finite differences are polluted)
    gap_soft_hard = []
    reached = 0
    lp_prev, contact_prev = None, torch.zeros(N, 9, device=device)
    # track_planned_contact "surface" (the default form): the env holds a body in contact to its frozen landing target (``rewards.track_planned_contact``,
    # state on the command term). ``reward_mixed`` without planner targets has no frozen targets (a body in contact is left out), so the term is
    # evaluated here with frozen targets advanced as the env does; the comparison without them is printed for reference (not a failure).
    surface_form = mdp.planned_form == "surface"
    frz, frz_len, gap_nofrz = None, None, []
    obs, _ = vec.reset()
    unwrapped.cfg.auto_reset = False
    fall_mismatch, fall_count, fall_debug = 0, 0, []
    for step in range(args.steps):
        if step % 40 == 0:  # teleport the chosen goal envs to the goal (default pose), heading at the goal heading
            z = gt.target_pos_w[teleport, 2:3]
            pose = torch.cat((gt.target_pos_w[teleport, :2] + 0.2 * torch.randn(len(teleport), 2, device=device), z + 0.01 * torch.randn(len(teleport), 1, device=device)), -1)
            yaw = gt.target_yaw[teleport]
            quat = torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), -1)
            robot.write_root_link_pose_to_sim(torch.cat((pose, quat), -1), env_ids=teleport)
            robot.write_root_link_velocity_to_sim(torch.zeros(len(teleport), 6, device=device), env_ids=teleport)
            robot.write_joint_state_to_sim(robot.data.default_joint_pos[teleport], torch.zeros_like(robot.data.default_joint_pos[teleport]), env_ids=teleport)
            unwrapped.sim.forward()
            since_tp[teleport] = 0
        S = reader.state()
        f, phase, origin = mdp.motion.current_frame()
        a_prev, a_prev2 = reader.last_action(), unwrapped.action_manager.prev_action.clone()
        ep = unwrapped.episode_length_buf.clone()
        xi = make_xi(static, reader.dynamic_context())
        lp0 = mdp.kin.forward(*S)[2 if mdp.contact_acc_vel else 0]  # link positions, or the link velocities with contact_acc "vel1" (the SM tasks)
        lp_hist = torch.stack((lp0 if lp_prev is None else lp_prev, lp0), 0)
        lp_prev = lp0
        a = args.action_noise * torch.randn(N, vec.num_actions, device=device)
        obs1, rew, dones, _ = vec.step(a)
        a_env = unwrapped.action_manager.action.clone()
        S1 = reader.state()
        contact = reader.contact()
        goal1 = reader.goal(mdp.motion.framerate)
        f1, phase1, origin1 = mdp.motion.current_frame()
        tile = gt.tile_id.clone()
        stumble = goal_mdp.stumbling(unwrapped)
        _, t_hard = mdp.reward_mixed(S1, S[5], f1, phase1, origin1, a_env, a_prev, a_prev2, xi, contact, contact_prev, lp_hist, ep, 1, gt.is_goal,
                                     goal1[:, :3], goal1[:, 3], tile, hard=True, stumbling=stumble,
                                     progress_prev=getattr(gt, "_progress_prev_used", None))  # fmt: skip
        # (the plain InstinctRlEnv would evaluate rewards on derived quantities one physics substep stale: the stale-corrected column is kept for that comparison)
        dt_p = unwrapped.physics_dt
        p1, R1, v1, w1, q1, qd1 = S1
        S1_stale = (p1 - dt_p * v1, mm(so3_exp(-dt_p * w1), R1), v1, w1, q1 - dt_p * qd1, qd1)
        _, t_stale = mdp.reward_mixed(S1_stale, S[5], f1, phase1, origin1, a_env, a_prev, a_prev2, xi, contact, contact_prev, lp_hist, ep, 1, gt.is_goal,
                                      goal1[:, :3], goal1[:, 3], tile, hard=True, stumbling=stumble,
                                      progress_prev=getattr(gt, "_progress_prev_used", None))  # fmt: skip
        if surface_form:
            n = "track_planned_contact"
            bp1, bR1 = mdp.kin.forward(*S1)[:2]
            _, m1 = mdp.targets(bp1[:, PELVIS], bR1[:, PELVIS], f1, phase1, origin1)
            tgt1 = mdp.motion.next_pos(f1, phase1) + origin1.unsqueeze(1)
            length = unwrapped.episode_length_buf.clone()
            if frz is not None:  # new episodes (the length did not grow) start without frozen targets
                frz = (frz[0], frz[1] & (length > frz_len).unsqueeze(-1))
            frz, frz_len = freeze_targets(frz, tgt1, m1, contact), length
            scale_n = float(mdp.w[n]) * (~gt.is_goal).float()  # (weight; reference envs only, as ``reward_mixed`` without planner targets)
            gap_nofrz.append((t_hard[n] - rm._termwise_reward_buf["rewards"][n]).abs()[since_tp >= 3])
            for t_, S_x in ((t_hard, S1), (t_stale, S1_stale)):
                bp_x, bR_x = mdp.kin.forward(*S_x)[:2]
                t_[n] = scale_n * planned_contact_reward(bp_x, bR_x, bR_x[:, PELVIS], tgt1, m1, mdp.p[n]["sigma"], "surface", mdp.link_surface, frz, contact)
        valid = since_tp >= 3
        _, t_soft = mdp.reward_mixed(S1, S[5], f1, phase1, origin1, a_env, a_prev, a_prev2, xi, contact, contact_prev, lp_hist, ep, 1, gt.is_goal,
                                     goal1[:, :3], goal1[:, 3], tile, hard=False, stumbling=stumble,
                                     progress_prev=getattr(gt, "_progress_prev_used", None))  # fmt: skip
        for n in names:
            env_v = rm._termwise_reward_buf["rewards"][n]
            gap[n].append(((t_hard[n] - env_v).abs())[valid]), gap_stale[n].append(((t_stale[n] - env_v).abs())[valid]), scale[n].append(env_v.abs()[valid])
        gap_soft_hard.append(torch.stack([(t_soft[n] - t_hard[n]).abs() for n in GOAL_TERMS]).sum(0))
        reached += int(((gt.target_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]).norm(dim=-1) < 0.5)[gt.is_goal].sum())
        fall_env = tm.get_term("goal_fall")
        fall_mine = mdp.goal_termination(S1, tile, hard=True) > 0.5
        fall_stale = mdp.goal_termination(S1_stale, tile, hard=True) > 0.5
        bad = (fall_env != fall_mine) & gt.is_goal
        if bad.any() and len(fall_debug) < 6:
            for e in bad.nonzero().flatten().tolist()[:2]:
                fall_debug.append(f"env {e} {TERRAIN_TYPES[int(gt.terrain_type[e])]}[{int(gt.level[e])}] z {float(S1[0][e, 2]):.3f} env {bool(fall_env[e])} mine {bool(fall_mine[e])} stale {bool(fall_stale[e])}")
        fall_mismatch += int(bad.sum())
        fall_count += int(fall_env.sum())
        since_tp += 1
        contact_prev = torch.where(dones.bool()[:, None], torch.zeros_like(contact), contact)
        done_ids = dones.bool().nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            unwrapped.reset(env_ids=done_ids)
    cat = lambda xs: torch.cat(xs)  # noqa: E731
    print(f"\n== rewards (hard gates) vs the env, {args.steps} steps; goal-env samples within 0.5 m of the goal: {reached} ==")
    print(f"{'term':26s} {'weight':>9s} {'mean|env|':>11s} {'mean|gap|':>11s} {'max|gap|':>11s} {'gap/mean|env|':>14s} {'(plain env: stale-corrected)':>28s}")
    for n in names:
        g, gs, s = cat(gap[n]), cat(gap_stale[n]), cat(scale[n])
        rel, rel_s = float(g.mean() / s.mean().clamp(min=1e-12)), float(gs.mean() / s.mean().clamp(min=1e-12))
        w = rm.get_term_cfg(n).weight
        print(f"{n:26s} {w:9.3g} {float(s.mean()):11.3e} {float(g.mean()):11.3e} {float(g.max()):11.3e} {rel:14.3e} {rel_s:28.3e}")
        # tolerance: the indicator terms flip at their thresholds (e.g. feet moving at ~0.5 m/s)
        tol = 0.25 if n == "slippage" else 0.15 if n in ("ang_vel_xy", "track_base_vel", "joint_torque", "contact_acc") else 0.05  # slippage: rare indicator flips (11 - 19 % between runs)
        if n in (*GOAL_TERMS, *REF_ONLY_TERMS, "contact_acc", "joint_torque") and rel > tol and float(s.mean()) > 1e-6:
            failures.append(f"reward term {n}: analytic vs env relative gap {rel:.3f}")
    if surface_form:
        rel = float(cat(gap_nofrz).mean() / cat(scale["track_planned_contact"]).mean().clamp(min=1e-12))
        print(f"track_planned_contact without the frozen landing targets (plain reward_mixed, not the env's term): gap/mean|env| {rel:.3e}")
    print(f"soft vs hard gates (tau = {mdp.tau}): mean |sum of goal terms diff| {float(cat(gap_soft_hard).mean()):.4f}")
    print(f"goal fall: {fall_mismatch} mismatches of {fall_count} env terminations (analytic hard vs env; the AcpRlEnv terminations see fresh kinematics)")
    for line in fall_debug:
        print("   ", line)
    saved = dict(mdp.tau)
    mdp.tau = {k: 1e-6 for k in saved}  # sigmoid gates -> indicators
    S_ = reader.state()
    kw = (S_[5], f1, phase1, origin1, a_env, a_prev, a_prev2, xi, contact, contact_prev, lp_hist, ep, 1, gt.is_goal, goal1[:, :3], goal1[:, 3], tile)
    r_soft = mdp.reward_mixed(S_, *kw, hard=False, stumbling=stumble)[0]
    r_hard = mdp.reward_mixed(S_, *kw, hard=True, stumbling=stumble)[0]
    mdp.tau = saved
    print(f"soft gates with tau -> 0 vs indicators: max |diff| {float((r_soft - r_hard).abs().max()):.2e}")
    if float((r_soft - r_hard).abs().max()) > 1e-3:
        failures.append("soft gates do not reduce to the indicators for tau -> 0")
    if fall_mismatch > 0.05 * max(fall_count, 1) + 2:
        failures.append(f"goal fall mismatches: {fall_mismatch} of {fall_count}")


def check_formulas(mdp, device, failures: list) -> None:
    """Direct check of the gate logic of the goal terms on constructed states (standing robot with set velocities)."""
    print("\n== formulas on constructed states (hard gates) ==")
    gt_tables = mdp.tables
    ids = mdp.act_ids
    q0 = mdp.default_q.clone()
    n = 8
    p = torch.zeros(n, 3, device=device)
    R = torch.eye(3, device=device).expand(n, 3, 3).clone()
    v = torch.zeros(n, 3, device=device)
    w = torch.zeros(n, 3, device=device)
    q = q0.expand(n, -1).clone()
    qd = torch.zeros_like(q)
    p[:, 2] = 0.78
    # goal 3 m ahead (x), v toward goal 0.5 m/s in row 0, away in row 1, too fast in row 2 (stairs cap 0.8), in the goal circle in row 3
    goal_pos = torch.tensor([3.0, 0.0, 0.78], device=device).expand(n, 3).clone()
    goal_yaw = torch.zeros(n, device=device)
    v[0, 0], v[1, 0], v[2, 0] = 0.5, -0.5, 1.5
    p[3, 0] = 2.8
    p[4, 0], p[4, 2] = 2.8, 0.5  # in the circle but 0.28 m too low: no stand reward
    p[5, 0], goal_yaw[5] = 2.8, 1.0  # heading error 1 rad: no stand reward
    contact = torch.ones(n, 9, device=device)
    tile = torch.full((n,), TERRAIN_TYPES.index("platform") * NUM_LEVELS, dtype=torch.long, device=device)
    tile[2] = TERRAIN_TYPES.index("stairs_up") * NUM_LEVELS  # speed cap 0.8 m/s
    S = (p, R, v, w, q, qd)
    t = {k: x / mdp.w[k] for k, x in mdp.goal_terms(S, contact, contact, goal_pos, goal_yaw, tile, hard=True).items()}
    exp_move = torch.tensor([0.5, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], device=device)  # (1 - g_xy) g_v + g_xy g_z, g_v = 0.5 / min(1.0, 2.0), g_z = 1 off the get-up terrains
    ok_move = torch.allclose(t["move2goal"], exp_move)
    # standatgoal: rows 3 standing in the circle at the right height and heading, upright, both feet in contact, default pose: 1
    stand = t["standatgoal"]
    ok_stand = torch.allclose(stand[3], torch.tensor(1.0, device=device), atol=1e-3) and stand[4] == 0 and stand[5] == 0 and (stand[[0, 1, 2]] == 0).all()
    # feet without contact: d_foot = 1 -> exp(-1/3)
    S2 = (p[3:4], R[3:4], v[3:4], w[3:4], q[3:4], qd[3:4])
    stand_nc = mdp.goal_terms(S2, torch.zeros(1, 9, device=device), torch.zeros(1, 9, device=device), goal_pos[3:4], goal_yaw[3:4], tile[3:4], hard=True)["standatgoal"] / mdp.w["standatgoal"]
    ok_nc = abs(float(stand_nc) - math.exp(-1 / 3)) < 1e-3
    print(f"move2goal gates: {'OK' if ok_move else 'FAIL ' + str(t['move2goal'].tolist())}; standatgoal gates/kernel: {'OK' if ok_stand and ok_nc else 'FAIL'} "
          f"({stand.tolist()}, no-contact {float(stand_nc):.4f} vs {math.exp(-1 / 3):.4f})")
    if not (ok_move and ok_stand and ok_nc):
        failures.append("goal reward formulas on constructed states")
    # get-up g_z: below the height tolerance without vertical speed -> 0 away from the goal ring, with rise speed -> 1
    if not bool(mdp.tables.getup.any()):  # the arena has no get-up tiles (``goal_terrains.ARENA_TYPES``)
        print("get-up g_z: no get-up tiles in the arena, skipped")
    else:
        getup = torch.full((n,), int(mdp.tables.getup.nonzero()[0, 0]), dtype=torch.long, device=device)
        p2, v2 = p.clone(), v.clone()
        p2[:, :2], p2[:, 2] = 0.0, 0.3
        goal_g = torch.tensor([0.1, 0.0, 0.78], device=device).expand(n, 3).clone()  # inside the ring, 0.48 m below the target height
        v2[:, 2] = torch.tensor([0.0, 0.3, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0], device=device)
        mg = mdp.goal_terms((p2, R, v2, w, q, qd), contact, contact, goal_g, goal_yaw, getup, hard=True)["move2goal"] / mdp.w["move2goal"]
        ok_getup = bool(mg[0] == 0 and mg[1] == 1 and mg[2] == 0)
        print(f"get-up g_z (rising towards the target height): {'OK' if ok_getup else 'FAIL ' + str(mg.tolist())}")
        if not ok_getup:
            failures.append("get-up g_z")


def check_curriculum(env, failures: list) -> None:
    print("\n== terrain curriculum ==")
    gt = env.command_manager.get_term("acp_goal")
    cur = env.curriculum_manager.get_term_cfg("goal_terrain").func
    goal = gt.is_goal.nonzero().flatten()[:6]
    gt.level[goal] = torch.tensor([0, 3, 3, 9, 5, 5], device=env.device)
    gt.success_ema[goal] = torch.tensor([0.6, 0.6, 0.0, 0.9, 0.0, 0.9], device=env.device)
    # env 0: success, s -> 0.8 * 0.6 + 0.2 = 0.68 > 0.5 -> level 1. env 1: success but early termination -> s = 0.48, min distance far (3 m) -> demoted to 2.
    # env 2: success, s -> 0.2 < 0.5 -> stays 3. env 3: success at the top level -> stays 9. env 4: min distance 2 m -> demoted to 4.
    # env 5: reached (0.4 m) but terminated early -> not a success: s = 0.72, distance <= 1 m -> unchanged.
    gt.min_xy_ok[goal] = torch.tensor([0.3, 3.0, 0.4, 0.1, 2.0, 0.4], device=env.device)
    terminated = torch.tensor([False, True, False, False, False, True], device=env.device)
    success = cur.update(goal, terminated)
    exp_level = [1, 2, 3, 9, 4, 5]
    exp_ema = [0.68, 0.48, 0.2, 0.92, 0.0, 0.72]
    ok = gt.level[goal].tolist() == exp_level and np.allclose(gt.success_ema[goal].cpu().numpy(), exp_ema, atol=1e-6)
    print(f"levels {gt.level[goal].tolist()} (expected {exp_level}), success {success.tolist()}, EMA {[round(x, 3) for x in gt.success_ema[goal].tolist()]}: {'OK' if ok else 'FAIL'}")
    if not ok:
        failures.append("terrain curriculum update")
    gt.level[goal] = torch.tensor([0, 0, 0, 0, 0, 0], device=env.device)
    gt.success_ema[goal] = 0.0
    gt.min_xy_ok[goal] = 5.0
    cur.update(goal, torch.zeros(6, dtype=torch.bool, device=env.device))
    ok0 = (gt.level[goal] == 0).all()
    print("demotion at level 0 clips at 0:", "OK" if ok0 else "FAIL")
    if not ok0:
        failures.append("curriculum clip at 0")
    gt.level[goal] = 0
    gt.success_ema[goal] = 0.0
    gt.max_level[:] = 0


def check_retention(env, failures: list) -> None:
    """Retention replay of the learned tiles: only promoted envs are drawn, at a level below their highest one, the tile follows the retention
    level, and a retention episode leaves the curriculum (level, EMA, highest level) unchanged while a curriculum episode updates it."""
    print("\n== retention replay of the learned tiles ==")
    gt = env.command_manager.get_term("acp_goal")
    cur = env.curriculum_manager.get_term_cfg("goal_terrain").func
    prob0 = cur.retention_prob
    goal = gt.is_goal.nonzero().flatten()
    ok = True
    cur.retention_prob = 1.0
    gt.max_level[goal] = torch.arange(len(goal), device=env.device) % NUM_LEVELS
    gt.level[goal] = gt.max_level[goal]
    for _ in range(20):
        cur.draw_retention(goal)
        learned, r = gt.max_level[goal], gt.retain[goal]
        ok &= bool((r == (learned > 0)).all())
        ok &= bool((gt.retain_level[goal][r] < learned[r]).all() and (gt.retain_level[goal][r] >= 0).all())
        ok &= bool((gt.tile_id[goal] == gt.tables.tile_id(gt.terrain_type[goal], torch.where(r, gt.retain_level[goal], gt.level[goal]))).all())
    print(f"draw (p = 1): only promoted envs, level in [0, max_level), tile of the retention level: {'OK' if ok else 'FAIL'}")
    cur.retention_prob = 0.0
    cur.draw_retention(goal)
    ok0 = not bool(gt.retain[goal].any())
    print(f"draw (p = 0): no retention episode: {'OK' if ok0 else 'FAIL'}")
    # the curriculum call on ended episodes: every other one a retention episode, all far from the goal (a curriculum episode is demoted)
    gt.level[goal], gt.max_level[goal], gt.success_ema[goal] = 5, 5, 0.3
    gt.retain[goal] = torch.arange(len(goal), device=env.device) % 2 == 0
    gt.retain_level[goal] = 2
    gt.min_xy_ok[goal] = 5.0
    length0 = env.episode_length_buf[goal].clone()
    env.episode_length_buf[goal] = 10
    kept = gt.retain[goal].clone()
    out = cur(env, goal)
    env.episode_length_buf[goal] = length0
    lv, ema = gt.level[goal], gt.success_ema[goal]
    ok1 = bool((lv[kept] == 5).all() and (lv[~kept] == 4).all() and torch.allclose(ema[kept], torch.full_like(ema[kept], 0.3))
               and torch.allclose(ema[~kept], torch.full_like(ema[~kept], 0.24)) and (gt.max_level[goal] == 5).all())
    ok1 &= out.get("retention_success") == 0.0 and out.get("episode_success") == 0.0
    print(f"retention episodes keep level 5 / EMA 0.3, curriculum episodes demoted to 4 / EMA 0.24: {'OK' if ok1 else 'FAIL ' + str(out)}")
    if not (ok and ok0 and ok1):
        failures.append("retention replay")
    cur.retention_prob = prob0
    gt.level[goal], gt.max_level[goal], gt.success_ema[goal], gt.retain[goal] = 0, 0, 0.0, False


def check_curriculum_wiring(env, vec, failures: list, steps: int = 820) -> None:
    """The curriculum through the env's reset (the manager call with the real episode statistics): goal envs of the even terrain types are
    held at their goal (teleported back to it, in the default pose, after every step: the RP1 does not stand on a zero action, its default-pose
    PD falls over in ~1.3 s), the odd types start where they spawn and get a zero action; at every episode end the new level / EMA must follow
    the supplement's rule applied to the pre-reset ``min_xy_ok`` / termination."""
    print("\n== curriculum through the env resets (zero action, 15 s episodes) ==")
    device = env.device
    cur = env.curriculum_manager.get_term_cfg("goal_terrain").func
    prob0, cur.retention_prob = cur.retention_prob, 0.0  # the plain rule (the retention replay: ``check_retention``)
    gt = env.command_manager.get_term("acp_goal")
    robot = env.scene["robot"]
    obs, _ = vec.reset()
    env.cfg.auto_reset = False
    goal = gt.is_goal
    gt.level[goal] = 3
    gt.success_ema[goal] = torch.where(gt.terrain_type[goal] % 4 == 0, 0.45, 0.0)  # 0.45 -> 0.56 after a success: promoted
    even = goal & (gt.terrain_type % 2 == 0)
    seen = {"promoted": 0, "demoted": 0, "kept": 0, "success": 0}
    bad = 0
    ids = even.nonzero().flatten()
    gt.sample_reset(ids)  # (the goal itself stays; this only re-draws it for the teleport below)
    def teleport(ids):
        pos = torch.cat((gt.target_pos_w[ids, :2], gt.target_pos_w[ids, 2:3]), -1)
        yaw = gt.target_yaw[ids]
        quat = torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), -1)
        robot.write_root_link_pose_to_sim(torch.cat((pos, quat), -1), env_ids=ids)
        robot.write_root_link_velocity_to_sim(torch.zeros(len(ids), 6, device=device), env_ids=ids)
        robot.write_joint_state_to_sim(robot.data.default_joint_pos[ids], torch.zeros_like(robot.data.default_joint_pos[ids]), env_ids=ids)
        env.sim.forward()
    teleport(ids)
    for step in range(steps):
        obs, rew, dones, _ = vec.step(torch.zeros(env.num_envs, vec.num_actions, device=device))
        done_all = dones.bool()
        if not done_all.any():
            continue
        d = (done_all & goal).nonzero().flatten()
        min_xy, term = gt.min_xy_ok[d].clone(), env.reset_terminated[d].clone()
        level0, ema0 = gt.level[d].clone(), gt.success_ema[d].clone()
        env.reset(env_ids=done_all.nonzero().flatten())
        if len(d) > 0:
            success = (min_xy <= 0.5) & ~term
            ema1 = 0.8 * ema0 + 0.2 * success.float()
            level1 = (level0 + (success & (ema1 > 0.5)).long() - (min_xy > 1.0).long()).clamp(0, NUM_LEVELS - 1)
            bad += int((gt.level[d] != level1).sum()) + int(((gt.success_ema[d] - ema1).abs() > 1e-5).sum())
            seen["success"] += int(success.sum())
            seen["promoted"] += int((level1 > level0).sum())
            seen["demoted"] += int((level1 < level0).sum())
            seen["kept"] += int((level1 == level0).sum())
        teleport(ids)  # the even goal envs stay at their goal (after a reset: at the new goal)
    print(f"episode ends of goal envs {sum(seen[k] for k in ('promoted', 'demoted', 'kept'))}: promoted {seen['promoted']}, demoted {seen['demoted']}, kept {seen['kept']}, "
          f"successes {seen['success']}; mismatches with the rule: {bad}")
    if bad or seen["promoted"] == 0 or seen["demoted"] == 0:
        failures.append(f"curriculum through env resets: {seen}, mismatches {bad}")
    cur.retention_prob = prob0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default=TASK)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--action-noise", type=float, default=0.05)
    parser.add_argument("--motion-folder", type=str, default=None)
    args = parser.parse_args()
    if args.motion_folder is not None:  # another dataset folder for this process
        import os

        import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1

        buf = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
        buf.path = os.path.expanduser(args.motion_folder)
        buf.metadata_yaml = os.path.join(buf.path, "metadata.yaml")
    device = "cuda:0"
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.disable_randomization()
    for actuator in cfg.scene.entities["robot"].articulation.actuators:
        actuator.delay_max_lag = 0
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    obs, _ = vec.reset()
    failures: list[str] = []
    check_arena_layout(env, failures)
    check_layout(env, failures)
    check_ladder_goal(env, failures)
    mdp_cfg = ACPStage3Cfg().to_dict()
    motion, kin, scanner, mdp = build_stage3_mdp(env, 0.05, "~/.cache/instinct_mj/supermimic_heightmaps", device, mdp_cfg)
    check_scanner(env, scanner, failures)
    check_exact_scan(env, failures, device)
    check_formulas(mdp, device, failures)
    check_rewards(env, vec, mdp, args, failures)
    check_curriculum(env, failures)
    check_retention(env, failures)
    check_curriculum_wiring(env, vec, failures)
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  ", f)
        raise SystemExit(1)
    print("\nOK")


if __name__ == "__main__":
    main()

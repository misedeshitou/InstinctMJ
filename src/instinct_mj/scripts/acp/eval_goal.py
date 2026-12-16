"""Goal-reaching evaluation of an ACP Stage 3 checkpoint on the procedural terrains of ``tasks/acp/goal_terrains.py``: a success-rate matrix
over (terrain type x difficulty level), at a FIXED difficulty per episode (the terrain curriculum of training is removed).

    python -m instinct_mj.scripts.acp.eval_goal <run>/model_<it>.pt [--task Instinct-ACP-Stage3-RP1-v1] [--mode paper|robust]
        [--episodes 100] [--num-envs 2048] [--arena-seed 0] [--difficulty-range 0 1] [--types regex] [--levels 0,1,..] [--out eval.json]

Terrain types: the training arena (``goal_terrains.ARENA_TYPES``) by default; ``--types`` selects by regex among all builders except
``REMOVED_TYPES`` (box_ascent, box_descent, double_stones: removed from Stage 3 training and evaluation, 2026-12-12).

Episodes: every env is a goal-reaching env (``goal_env_fraction`` = 1) with the goal, joint / height reset noise of training (Table S2,
``reset_goal_envs``) and, by default (``--spawn-dist`` 0.5), a spawn 0.5 m before the first obstacle edge of the tile on its centre line with a fixed
heading (``--spawn-dist 0``: the spawn patch and heading noise of training); an episode ends at the goal time-out (``goal_episode_s``, 20 s; 15 s before 2026-12-12) or at a termination of the task. ``--episodes`` episodes per (type, level)
cell are queued and stream through the envs: an env that finishes starts the next queued episode, so every cell gets exactly ``--episodes``
counted episodes, whatever the length of its episodes (no re-run of fast failures, no censoring of long successes). An episode ended by the
reset guard ``illegal_reset_contact`` (a start inside the terrain) is not counted and queued again (at most ``--max-retries`` times, then it
counts as a failure).

Per episode (``reach`` condition = pelvis within ``--xy-tol`` of the goal horizontally and ``|dz| <= --z-tol`` vertically, as the curriculum):
  success  the reach condition held at some step and the episode ended without a failure termination (the training curriculum's success,
           ``GoalTerrainCurriculum.update``);
  reach    the reach condition held at some step (a later fall allowed);
  hold     success and the reach condition still holds at the end of the episode (the robot stays at the goal);
  fall     the episode ended by a failure termination (``goal_fall``, ``contact_violation``, ...) or a non-finite state;
  t_reach  the time of the first step with the reach condition [s];  min_xy  the smallest horizontal goal distance over the steps within the
           vertical tolerance (10 m if none);  heading  |goal heading error| at the end of the hold episodes [rad].
  low      the pelvis was lower than ``--low-floor`` (0.45 m, ``LADDER_FALL_FLOOR``) above the floor of the tile (``z_low``, as ``goal_fall``) at
           some step: on the ground. Only the ladder terminates on it, so elsewhere a robot that fell and got up again still succeeds. Meaningful
           on the tiles crossed on or above their floor (climb_over, ladder, stairs up); get-up tiles start below it;
  retreats the times the pelvis came back more than ``--retreat-margin`` (0.15 m) before the first obstacle edge of the tile
           (``first_obstacle_x``) after having been that far past it: attempts given up or fallen back from (tiles without an edge: 0);
  clean    success with neither ``low`` nor a retreat (crossed in one go).

Modes: ``paper`` = the task's Play config (no domain randomization, no observation noise, no action delay) and no action noise; ``robust`` =
the training config (domain randomization, observation noise, action delay) plus Gaussian action noise ``--noise`` (default 0.1).

Terrain variations (generalization): ``--arena-seed`` (0 = the arena of training; any other seed draws new random instances of every tile: platform
size / place / orientation, stone and vault jitter, ladder angle and rung distance, uneven-climb heights, ...); ``--difficulty-range lo hi``: level l
of every type is built at difficulty d = lo + (hi - lo) l / 9 (training: 0 1). A range beyond [0, 1] extrapolates the builders past the training
terrains; that geometry is not covered by ``check_goal_terrains`` (check it in the viewer first).

Prints the success matrix (rows terrain types, columns levels), a per-type summary (mean over the levels; ``L50`` / ``L80`` = the highest level up
to which every level reaches 50 % / 80 % success, -1 if level 0 does not) and the overall means, and writes a JSON (per cell, per type, overall,
termination causes, Wilson 95 % intervals of the success rate). Default output: ``<run>/eval_goal_<it>_<mode>_seed<arena seed>.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import time
from collections import deque

import numpy as np
import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.acp.goal_terrains import (
    BUILDERS, LADDER_FALL_FLOOR, NUM_LEVELS, GoalArena, Patch, arena_draw_order, first_obstacle_x, select_eval_types,
)
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls
from instinct_mj.scripts.acp.exp_paths import eval_dir, find_exp  # noqa: E402

GOAL_COMMAND = "acp_goal"
ILLEGAL_RESET = "illegal_reset_contact"


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95 % interval of a rate k / n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def make_arena(scene, seed: int, types: tuple[str, ...], d_lo: float, d_hi: float) -> list[float]:
    """Replace the arena of the (not yet built) scene cfg: the terrain types ``types``, tile randomization ``seed`` and the difficulty of every
    level from [d_lo, d_hi]. The tiles of all types are drawn from one generator in ``arena_draw_order()`` (``ARENA_TYPES`` first, as ``GoalArena``,
    then the other types) and the selected ones kept, so with (0, 1) every arena tile is exactly the one of the arena of that seed in training,
    whatever ``types`` (until 2026-12-12 the draw followed ``TERRAIN_TYPES``, which differs from training for the random builders). Returns the
    difficulty per level."""
    arena_cfg = dataclasses.replace(scene.arena_cfg, seed=seed, types=types)
    arena = GoalArena(arena_cfg, reference_bounds=scene.reference_bounds)
    difficulties = [d_lo + (d_hi - d_lo) * level / (NUM_LEVELS - 1) for level in range(NUM_LEVELS)]
    rng = np.random.default_rng(seed)
    all_tiles = {name: [BUILDERS[name](d, rng) for d in difficulties] for name in arena_draw_order()}
    arena.tiles = [all_tiles[name] for name in arena.types]
    scene.arena_cfg, scene.arena = arena_cfg, arena  # ``AcpStage3SceneCfg.edit_spec`` adds ``scene.arena`` to the terrain when the env is built
    return difficulties


def level_threshold(rates: list[float], threshold: float) -> int:
    """Highest level up to which every level reaches ``threshold`` (-1 if level 0 does not); NaN levels (not evaluated) end the run."""
    top = -1
    for level, r in enumerate(rates):
        if not (r >= threshold):
            break
        top = level
    return top


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Instinct-ACP-Stage3-RP1-v1", help="Stage 3 task id (G1: Instinct-ACP-Stage3-G1-v1)")
    parser.add_argument("--mode", default="paper", choices=("paper", "robust"))
    parser.add_argument("--episodes", type=int, default=100, help="counted episodes per (terrain type, level) cell")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--arena-seed", type=int, default=0, help="tile randomization seed (0: the arena of training)")
    parser.add_argument("--difficulty-range", type=float, nargs=2, default=(0.0, 1.0), metavar=("LO", "HI"))
    parser.add_argument("--types", default=None, help="regex over the terrain types (default: the training arena, ARENA_TYPES; "
                        "box_ascent / box_descent / double_stones are never evaluated, REMOVED_TYPES)")
    parser.add_argument("--levels", default=None, help="comma-separated levels (default: all 10)")
    parser.add_argument("--spawn-dist", type=float, default=0.5,
                        help="spawn this far [m] before the first obstacle edge of the tile, on the centre line, heading fixed to the travel direction, no spawn "
                        "position jitter (2026-12-16, user); <= 0: the tile's own spawn patch and heading noise of training. Tiles without an obstacle edge on the "
                        "line (get-up) keep their own spawn")
    parser.add_argument("--xy-tol", type=float, default=0.5, help="reach: horizontal pelvis distance to the goal below this [m] (curriculum 0.5)")
    parser.add_argument("--z-tol", type=float, default=0.1, help="reach: |pelvis height - goal height| below this [m] (curriculum 0.1)")
    parser.add_argument("--low-floor", type=float, default=LADDER_FALL_FLOOR,
                        help="low: pelvis lower than this [m] above the floor of the tile at some step (default: the fall floor of the ladder)")
    parser.add_argument("--retreat-margin", type=float, default=0.15, help="retreat: the pelvis this far [m] past the first obstacle edge, then this far before it")
    parser.add_argument("--noise", type=float, default=None, help="std of the Gaussian action noise (default: 0 in paper mode, 0.1 in robust mode)")
    parser.add_argument("--max-retries", type=int, default=3, help="re-queues of an episode ended by illegal_reset_contact")
    parser.add_argument("--seed", type=int, default=0, help="torch seed (spawn / goal sampling, reset and action noise)")
    parser.add_argument("--out", default=None, help="json path (default: exp/<E>/eval/<slot>_m<N>/terrain/<mode>_seed<arena>.json when the "
                        "checkpoint is in an experiment, else eval_goal_<N>_<mode>_seed<arena>.json next to it)")
    args = parser.parse_args()
    paper = args.mode == "paper"
    device = "cuda:0"
    torch.manual_seed(args.seed)
    noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)

    # ---- env: all envs reach goals, fixed tiles, the arena of the requested seed / difficulties ----
    cfg = load_env_cfg(args.task, play=paper)  # the Play cfg: no randomization / observation noise / action delay, goal_env_fraction 1, one reference tile
    cfg.scene.num_envs = args.num_envs
    if hasattr(cfg, "seed"):
        cfg.seed = args.seed
    cfg.commands[GOAL_COMMAND].goal_env_fraction = 1.0
    cfg.scene.terrain.terrain_generator.num_rows = 1  # the reference tiles are unused (no reference envs): one tile, as the Play cfg
    cfg.curriculum.pop("goal_terrain", None)  # fixed level per episode
    types = select_eval_types(args.types)
    levels = list(range(NUM_LEVELS)) if args.levels is None else [int(x) for x in args.levels.split(",")]
    if any(not 0 <= level < NUM_LEVELS for level in levels):
        raise SystemExit(f"levels must be in 0 .. {NUM_LEVELS - 1}")
    difficulties = make_arena(cfg.scene, args.arena_seed, types, *args.difficulty_range)
    edges = [[None if tile.getup else first_obstacle_x(tile) for tile in row] for row in cfg.scene.arena.tiles]
    if args.spawn_dist > 0:
        for row, row_edges in zip(cfg.scene.arena.tiles, edges):
            for i, (tile, edge) in enumerate(zip(row, row_edges)):
                if edge is not None:
                    sp = tile.spawn[0].center
                    row[i] = dataclasses.replace(tile, spawn=[Patch((max(edge - args.spawn_dist, sp[0]), sp[1], sp[2]), (0.0, 0.0))])
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")

    # ---- policy: tracker + planner of the checkpoint (planner in the loop, as play / deployment) ----
    agent = load_instinct_rl_cfg(args.task).to_dict()
    saved = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(saved):  # the runner options of the run the checkpoint comes from
        import yaml

        agent.update({k: v for k, v in yaml.safe_load(open(saved)).items() if not isinstance(v, dict) and k in agent})
    agent.update(planner_record_steps=1, compile=False, compile_policy=False)
    runner = load_runner_cls(args.task)(vec, agent, None, device)
    runner.load(args.checkpoint)
    if runner.planner is None:
        raise SystemExit("the checkpoint's runner has no contact planner: eval_goal needs a Stage 3 (or Stage 2) checkpoint")
    runner.eval_mode()
    normalizer = runner.normalizers["policy"]

    def act(obs: torch.Tensor, planner_obs: torch.Tensor) -> torch.Tensor:
        x, _ = runner.plan_contacts(obs, planner_obs, 1.0)  # the whole contact command from the planner
        return runner.ac.act_inference(normalizer(x))

    torch.set_grad_enabled(False)
    env.cfg.auto_reset = False
    gt = env.command_manager.get_term(GOAL_COMMAND)
    if args.spawn_dist > 0:  # fixed spawn heading = the tile's travel direction (the goal heading keeps its own range)
        sample_reset = gt.sample_reset

        def sample_reset_fixed(ids):
            spawn, _, lying, face_up = sample_reset(ids)
            return spawn, gt.tables.face[gt.tile_id[ids]], lying, face_up

        gt.sample_reset = sample_reset_fixed
    tm = env.termination_manager
    robot = env.scene["robot"]
    dt = env.step_dt
    max_steps = int(round(gt.cfg.goal_episode_s / dt)) + 5  # safety cap per episode (the goal time-out ends it at goal_episode_s)
    term_names = [n for n in tm.active_terms if n != ILLEGAL_RESET]
    has_illegal = ILLEGAL_RESET in tm.active_terms

    # ---- the queue: (cell, retries); cell = index into ``cells`` ----
    cells = [(ti, level) for ti in range(len(types)) for level in levels]
    queue: deque[tuple[int, int]] = deque((c, 0) for _ in range(args.episodes) for c in range(len(cells)))
    total = len(queue)
    N = args.num_envs
    cell_of = torch.full((N,), -1, dtype=torch.long, device=device)  # -1: idle (the queue is empty)
    retries_of = [0] * N
    reached = torch.zeros(N, dtype=torch.bool, device=device)
    t_reach = torch.full((N,), float("nan"), device=device)
    min_xy = torch.full((N,), 10.0, device=device)
    low = torch.zeros(N, dtype=torch.bool, device=device)
    past = torch.zeros(N, dtype=torch.bool, device=device)  # the pelvis is past the first obstacle edge (with the margin)
    retreats = torch.zeros(N, dtype=torch.long, device=device)
    edge_x = torch.tensor([[float("nan") if e is None else e for e in row] for row in edges], device=device).flatten()  # per tile, tile frame
    cell_type = torch.tensor([c[0] for c in cells], device=device)
    cell_level = torch.tensor([c[1] for c in cells], device=device)
    episodes: list[dict] = []
    invalid = [0] * len(cells)

    def start(env_ids: list[int]) -> None:
        """Give every env of ``env_ids`` the next queued episode (or make it idle) and reset it on its tile."""
        for i in env_ids:
            if queue:
                c, r = queue.popleft()
                cell_of[i], retries_of[i] = c, r
            else:
                cell_of[i], retries_of[i] = -1, 0
        ids = torch.tensor(env_ids, device=device, dtype=torch.long)
        c = cell_of[ids].clamp(min=0)  # idle envs run on the first cell, ignored
        gt.terrain_type[ids] = cell_type[c]
        gt.level[ids] = cell_level[c]
        env.reset(env_ids=ids)  # ``reset_goal_envs``: spawn and goal on the tile of (terrain_type, level)
        reached[ids], t_reach[ids], min_xy[ids] = False, float("nan"), 10.0
        low[ids], past[ids], retreats[ids] = False, False, 0

    start(list(range(N)))
    obs, extras = vec.get_observations()
    planner_obs = extras["observations"]["planner"]
    steps, t0, last_print = 0, time.time(), 0
    while bool((cell_of >= 0).any()):
        a = act(obs, planner_obs)
        if noise > 0:
            a = a + noise * torch.randn_like(a)
        obs, _, _, extras = vec.step(torch.clamp(a, -20, 20))
        planner_obs = extras["observations"]["planner"]
        steps += 1
        ep_len = env.episode_length_buf
        dist, _, dz, dpsi = gt.goal_geometry()
        z_ok = dz.abs() <= args.z_tol
        ok = (dist <= args.xy_tol) & z_ok
        t_reach = torch.where(ok & ~reached, ep_len.float() * dt, t_reach)
        reached |= ok
        min_xy = torch.where(z_ok, torch.minimum(min_xy, dist), min_xy)
        tile, pos = gt.tile_id, gt.base_pos_w
        origin = gt.tables.origin[tile]
        low |= pos[:, 2] < gt.tables.z_low[tile] + origin[:, 2] + args.low_floor
        x_edge = pos[:, 0] - origin[:, 0] - edge_x[tile]  # NaN (no edge): never past, never back
        back = past & (x_edge < -args.retreat_margin)
        retreats += back
        past = (past | (x_edge > args.retreat_margin)) & ~back
        bad = ~(torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(robot.data.joint_pos).all(-1))
        done = tm.dones | bad | (ep_len >= max_steps)
        if not bool(done.any()):
            continue
        ids = done.nonzero().squeeze(-1)
        live = ids[cell_of[ids] >= 0]
        if len(live) > 0:
            failed = env.reset_terminated[live] | bad[live] | (ep_len[live] >= max_steps)
            illegal = tm.get_term(ILLEGAL_RESET)[live] & ~failed if has_illegal else torch.zeros_like(failed)
            success = reached[live] & ~failed
            fired = torch.stack([tm.get_term(n)[live] for n in term_names] + [bad[live]], -1)
            rows = dict(
                cell=cell_of[live].tolist(), failed=failed.tolist(), illegal=illegal.tolist(), success=success.tolist(), reach=reached[live].tolist(),
                hold=(success & ok[live]).tolist(), t_reach=t_reach[live].tolist(), min_xy=min_xy[live].tolist(), final_xy=dist[live].tolist(),
                final_dz=dz[live].tolist(), heading=dpsi[live].abs().tolist(), length=(ep_len[live].float() * dt).tolist(), fired=fired.tolist(),
                low=low[live].tolist(), retreats=retreats[live].tolist(), clean=(success & ~low[live] & (retreats[live] == 0)).tolist(),
            )  # fmt: skip
            for k, i in enumerate(live.tolist()):
                c = rows["cell"][k]
                if rows["illegal"][k] and retries_of[i] < args.max_retries:
                    invalid[c] += 1
                    queue.appendleft((c, retries_of[i] + 1))  # not counted: run the episode again
                    continue
                episodes.append({key: rows[key][k] for key in rows if key != "illegal"} | {"retried": retries_of[i]})
        start(ids.tolist())
        obs, extras = vec.get_observations()
        planner_obs = extras["observations"]["planner"]
        if len(episodes) - last_print >= max(1, total // 20):
            last_print = len(episodes)
            print(f"{len(episodes)} / {total} episodes, {steps} steps, {time.time() - t0:.0f} s", flush=True)
    print(f"{len(episodes)} / {total} episodes, {steps} steps, {time.time() - t0:.0f} s", flush=True)

    # ---- summary ----
    cause_names = [*term_names, "nonfinite"]
    per_cell = []
    for c, (ti, level) in enumerate(cells):
        eps = [e for e in episodes if e["cell"] == c]
        n = len(eps)
        k = sum(e["success"] for e in eps)
        t_r = [e["t_reach"] for e in eps if e["reach"]]
        hold_heading = [e["heading"] for e in eps if e["hold"]]
        lo, hi = wilson(k, n)
        per_cell.append(dict(
            type=types[ti], level=level, difficulty=difficulties[level], episodes=n, invalid_retried=invalid[c],
            success=k / n if n else float("nan"), success_ci95=[lo, hi],
            reach=sum(e["reach"] for e in eps) / n if n else float("nan"), hold=sum(e["hold"] for e in eps) / n if n else float("nan"),
            fall=sum(e["failed"] for e in eps) / n if n else float("nan"),
            clean=sum(e["clean"] for e in eps) / n if n else float("nan"), low=sum(e["low"] for e in eps) / n if n else float("nan"),
            retreat=sum(e["retreats"] > 0 for e in eps) / n if n else float("nan"),
            success_low=sum(e["success"] and e["low"] for e in eps) / n if n else float("nan"),
            success_retreat=sum(e["success"] and e["retreats"] > 0 for e in eps) / n if n else float("nan"),
            t_reach_median=float(np.median(t_r)) if t_r else float("nan"), min_xy_median=float(np.median([e["min_xy"] for e in eps])) if n else float("nan"),
            final_xy_median=float(np.median([e["final_xy"] for e in eps])) if n else float("nan"),
            hold_heading_median=float(np.median(hold_heading)) if hold_heading else float("nan"),
            ended_by={name: sum(e["fired"][j] for e in eps) / n for j, name in enumerate(cause_names)} if n else {},
        ))  # fmt: skip

    def rate(t: str, level: int, key: str = "success") -> float:
        row = next((r for r in per_cell if r["type"] == t and r["level"] == level), None)
        return row[key] if row is not None else float("nan")

    print(f"\nmode {args.mode}, checkpoint {args.checkpoint}, arena seed {args.arena_seed}, difficulty {args.difficulty_range[0]:g} .. "
          f"{args.difficulty_range[1]:g}, {args.episodes} episodes per cell, action noise {noise:g}")
    print("success [%] per terrain type (rows) and level (columns; difficulty " + " ".join(f"{difficulties[level]:.2f}" for level in levels) + ")")
    print(f"{'type':20s} " + " ".join(f"{level:>4d}" for level in levels)
          + f" {'mean':>6s} {'reach':>6s} {'hold':>6s} {'fall':>6s} {'clean':>6s} {'s+low':>6s} {'s+retr':>6s} {'L50':>4s} {'L80':>4s}")
    per_type = {}
    for t in types:
        rows = [r for r in per_cell if r["type"] == t]
        rates = [rate(t, level) for level in range(NUM_LEVELS)] if args.levels is None else None
        per_type[t] = dict(
            success=float(np.mean([r["success"] for r in rows])), reach=float(np.mean([r["reach"] for r in rows])),
            hold=float(np.mean([r["hold"] for r in rows])), fall=float(np.mean([r["fall"] for r in rows])),
            **{key: float(np.mean([r[key] for r in rows])) for key in ("clean", "low", "retreat", "success_low", "success_retreat")},
            L50=level_threshold(rates, 0.5) if rates else None, L80=level_threshold(rates, 0.8) if rates else None,
            ended_by={name: float(np.mean([r["ended_by"].get(name, 0.0) for r in rows])) for name in cause_names},
        )  # fmt: skip
        s = per_type[t]
        l50 = f"{s['L50']:4d}" if s["L50"] is not None else "   -"
        l80 = f"{s['L80']:4d}" if s["L80"] is not None else "   -"
        print(f"{t:20s} " + " ".join(f"{100 * rate(t, level):4.0f}" for level in levels)
              + f" {100 * s['success']:6.1f} {100 * s['reach']:6.1f} {100 * s['hold']:6.1f} {100 * s['fall']:6.1f} {100 * s['clean']:6.1f}"
              + f" {100 * s['success_low']:6.1f} {100 * s['success_retreat']:6.1f} {l50} {l80}")  # fmt: skip
    for t in types:
        causes = ", ".join(f"{name} {v:.2f}" for name, v in per_type[t]["ended_by"].items() if v > 0 and name not in ("goal_time_out", "time_out"))
        if causes:
            print(f"  {t}: ended by {causes}")
    overall = {key: float(np.mean([r[key] for r in per_cell])) for key in ("success", "reach", "hold", "fall", "clean", "low", "retreat", "success_low", "success_retreat")}
    print(f"overall (mean over {len(per_cell)} cells, {len(episodes)} episodes, {sum(invalid)} re-run after {ILLEGAL_RESET}): "
          f"success {overall['success']:.3f} reach {overall['reach']:.3f} hold {overall['hold']:.3f} fall {overall['fall']:.3f} "
          f"clean {overall['clean']:.3f} (success with low {overall['success_low']:.3f}, with a retreat {overall['success_retreat']:.3f})")
    print(f"{steps} steps in {time.time() - t0:.0f} s; peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

    out = args.out
    if out is None and find_exp(args.checkpoint) is not None:
        out = os.path.join(eval_dir(args.checkpoint, "terrain"), f"{args.mode}_seed{args.arena_seed}.json")
    if out is None:
        it = re.search(r"model_(\d+)\.pt$", args.checkpoint)
        out = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), f"eval_goal_{it.group(1) if it else 'x'}_{args.mode}_seed{args.arena_seed}.json")
    with open(out, "w") as f:
        json.dump(dict(checkpoint=os.path.abspath(args.checkpoint), task=args.task, args=vars(args), action_noise=noise, difficulties=difficulties,
                       types=list(types), levels=levels, overall=overall, per_type=per_type, cells=per_cell), f, indent=1)  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

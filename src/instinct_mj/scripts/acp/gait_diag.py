"""Gait of an ACP Stage 3 checkpoint on flat ground: does the policy lift its feet or drag them? (2026-12-14, user: "walking on flat ground
drags the feet, does not lift them".)

    python -m instinct_mj.scripts.acp.gait_diag <run>/model_<it>.pt [--cells gap:0,climb_over:0] [--episodes 64] --out x.json

One episode per env (Play cfg, the arena of training, goal envs only). The statistics use only the steps while the pelvis is inside the flat
window of the tile (tile frame x; default: gap -4.0 ... -0.8 m, before the gap; climb_over -3.0 ... -0.9 m, before the box; the spawn is at
-4.5 / -3.5 +- 0.8 m), per foot, from the measured contact flag of the env (``measured_contact_flags``):
  steps_per_m      contact onsets (touchdowns) of both feet per metre of pelvis travel (a walk of 0.5 m steps: ~2 / m)
  air_frac         fraction of the window steps a foot is off the ground (a walk: ~0.3 - 0.4)
  swing_height     per swing (lift-off -> touchdown) the highest foot-link z above its z at lift-off [m], median / p90
  slide_frac       foot horizontal travel while in contact / foot horizontal travel (dragging: close to 1; walking: small)
  v_fwd            mean forward pelvis speed in the window [m/s]
  plan_stride      at every lift-off, the horizontal distance of the foot to its planner target (when valid) [m], median: the step the
                   planner asks for; plan_valid: fraction of the lift-offs with a valid target
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.mdp import targets_to_world
from instinct_mj.rl.acp.robot_profile import FEET
from instinct_mj.scripts.acp.eval_goal import GOAL_COMMAND, make_arena
from instinct_mj.tasks.acp.goal_terrains import Patch
from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat
from instinct_mj.tasks.acp.mdp.rewards import measured_contact_flags
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls

WINDOWS = {"gap": (-4.0, -0.8), "climb_over": (-3.0, -0.9), "stairs_up": (-4.6, -2.3), "beam": (-4.2, -2.3), "stepping_stones": (-4.2, -2.3)}
FAR_SPAWN_X = {"gap": -4.5, "beam": -4.7, "stepping_stones": -4.7}
"""Spawn x [m] (+- 0.8) of these types here, before their window: in training they spawn ``goal_terrains.SPAWN_DIST`` before the obstacle, past it."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--task", default="Instinct-ACP-Stage3-RP1-v1")
    ap.add_argument("--cells", default="gap:0,climb_over:0")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda:0"
    torch.manual_seed(args.seed)
    cells = [(c.split(":")[0], int(c.split(":")[1])) for c in args.cells.split(",")]
    types = tuple(dict.fromkeys(t for t, _ in cells))
    cfg = load_env_cfg(args.task, play=True)
    N = args.episodes * len(cells)
    cfg.scene.num_envs = N
    if hasattr(cfg, "seed"):
        cfg.seed = args.seed
    cfg.commands[GOAL_COMMAND].goal_env_fraction = 1.0
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.curriculum.pop("goal_terrain", None)
    make_arena(cfg.scene, 0, types, 0.0, 1.0)
    for name, row in zip(cfg.scene.arena.types, cfg.scene.arena.tiles):
        if name in FAR_SPAWN_X:
            for tile in row:
                p = tile.spawn[0]
                tile.spawn = [Patch((FAR_SPAWN_X[name], p.center[1], p.center[2]), (0.8, p.half[1]), p.yaw, p.weight)]
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(args.task).to_dict()
    saved = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(saved):
        import yaml

        # (a Stage 2 checkpoint: keep the Stage 3 planner settings of the task)
        agent.update({k: v for k, v in yaml.safe_load(open(saved)).items() if not isinstance(v, dict) and k in agent and k not in ("contact_source", "train_planner")})
    agent.update(planner_record_steps=1, compile=False, compile_policy=False)
    runner = load_runner_cls(args.task)(vec, agent, None, device)
    runner.load(args.checkpoint)
    runner.eval_mode()
    normalizer = runner.normalizers["policy"]
    torch.set_grad_enabled(False)
    env.cfg.auto_reset = False
    gt = env.command_manager.get_term(GOAL_COMMAND)
    tm = env.termination_manager
    robot = env.scene["robot"]
    sensor = env.scene["height_scanner"]
    contacts = env.command_manager.get_term("acp_reference_contacts")
    foot_ids = [contacts.contact_body_ids[f] for f in FEET]
    dt = env.step_dt

    cell_of = torch.arange(N, device=device) // args.episodes
    t_idx = torch.tensor([types.index(c[0]) for c in cells], device=device)[cell_of]
    l_idx = torch.tensor([c[1] for c in cells], device=device)[cell_of]
    win = torch.tensor([WINDOWS[c[0]] for c in cells], device=device)[cell_of]  # (N, 2)
    ids = torch.arange(N, device=device)
    gt.terrain_type[ids] = t_idx
    gt.level[ids] = l_idx
    env.reset(env_ids=ids)
    origin = gt.tables.origin[gt.tile_id].clone()
    obs, extras = vec.get_observations()
    planner_obs = extras["observations"]["planner"]

    alive = torch.ones(N, dtype=torch.bool, device=device)
    n_win = torch.zeros(N, device=device)
    air = torch.zeros(N, 2, device=device)
    onsets = torch.zeros(N, 2, device=device)
    slide = torch.zeros(N, 2, device=device)
    travel = torch.zeros(N, 2, device=device)
    x_first = torch.full((N,), float("nan"), device=device)
    x_last = torch.full((N,), float("nan"), device=device)
    prev_c = measured_contact_flags(env, "acp_reference_contacts")[:, list(FEET)]
    prev_p = robot.data.body_link_pos_w[:, foot_ids].clone()
    lift_z = prev_p[..., 2].clone()
    peak = prev_p[..., 2].clone()
    swings = []  # (env, foot, height)
    strides = []  # (env, foot, planned stride or nan)
    max_steps = int(round(gt.cfg.goal_episode_s / dt)) + 5
    step, t0 = 0, time.time()
    while bool(alive.any()) and step < max_steps:
        x, _ = runner.plan_contacts(obs, planner_obs, 1.0)
        tgt, valid = runner.last_plan
        tgt_w = targets_to_world(sensor.estimated_pos_w.clone(), yaw_of_quat(sensor.estimated_quat_w), tgt)[:, list(FEET)]
        valid = valid[:, list(FEET)].bool()
        a = runner.ac.act_inference(normalizer(x))
        obs, _, _, extras = vec.step(torch.clamp(a, -20, 20))
        planner_obs = extras["observations"]["planner"]
        step += 1
        px = robot.data.root_link_pos_w[:, 0] - origin[:, 0]
        inw = alive & (px >= win[:, 0]) & (px <= win[:, 1])
        c = measured_contact_flags(env, "acp_reference_contacts")[:, list(FEET)]
        p = robot.data.body_link_pos_w[:, foot_ids]
        dxy = (p[..., :2] - prev_p[..., :2]).norm(dim=-1)
        w2 = inw[:, None].float()
        n_win += inw.float()
        air += (~c).float() * w2
        onsets += (c & ~prev_c).float() * w2
        slide += dxy * (c & prev_c).float() * w2
        travel += dxy * w2
        x_first = torch.where(inw & torch.isnan(x_first), px, x_first)
        x_last = torch.where(inw, px, x_last)
        lift = ~c & prev_c
        if bool((lift & inw[:, None]).any()):
            d = (tgt_w[..., :2] - prev_p[..., :2]).norm(dim=-1)
            for e, f in (lift & inw[:, None]).nonzero().tolist():
                strides.append((e, f, float(d[e, f]) if bool(valid[e, f]) else float("nan")))
        lift_z = torch.where(lift, p[..., 2], lift_z)
        peak = torch.where(lift, p[..., 2], torch.maximum(peak, p[..., 2]))
        land = c & ~prev_c & inw[:, None]
        if bool(land.any()):
            h = peak - lift_z
            for e, f in land.nonzero().tolist():
                swings.append((e, f, float(h[e, f])))
        prev_c, prev_p = c, p.clone()
        bad = ~(torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(robot.data.joint_pos).all(-1))
        done = (tm.dones | bad) & alive
        alive &= ~done
        rs = tm.dones | bad
        if bool(rs.any()):  # (auto_reset off: finished envs are reset and ignored from then on)
            env.reset(env_ids=rs.nonzero().squeeze(-1))
            obs, extras = vec.get_observations()
            planner_obs = extras["observations"]["planner"]
            prev_c = measured_contact_flags(env, "acp_reference_contacts")[:, list(FEET)]
            prev_p = robot.data.body_link_pos_w[:, foot_ids].clone()
    print(f"{step} steps, {time.time() - t0:.0f} s")

    res = {"checkpoint": os.path.abspath(args.checkpoint), "cells": []}
    print(f"{'cell':16s} {'eps':>4s} {'v_fwd':>6s} {'steps/m':>7s} {'air':>5s} {'swing_h50':>9s} {'swing_h90':>9s} {'slide':>6s} {'no_step_ep':>10s} {'plan_str':>8s} {'plan_ok':>7s}")
    for ci, (tname, lv) in enumerate(cells):
        es = torch.arange(ci * args.episodes, (ci + 1) * args.episodes, device=device)
        ok = es[n_win[es] > 10]
        dist = (x_last[ok] - x_first[ok]).clamp(min=1e-3)
        T = n_win[ok] * dt
        v = float((dist / T).mean())
        spm = float((onsets[ok].sum(-1) / dist).median())
        airf = float((air[ok].sum(-1) / (2 * n_win[ok])).mean())
        sl = float(slide[ok].sum() / travel[ok].sum().clamp(min=1e-6))
        okset = set(ok.tolist())
        hs = np.array([h for e, f, h in swings if e in okset])
        nostep = float((onsets[ok].sum(-1) == 0).float().mean())
        st = np.array([d for e, f, d in strides if e in okset])
        pv = float(np.mean(~np.isnan(st))) if st.size else float("nan")
        ps = float(np.nanmedian(st)) if st.size and pv > 0 else float("nan")
        row = dict(type=tname, level=lv, episodes=len(ok), v_fwd=v, steps_per_m=spm, air_frac=airf,
                   swing_height_median=float(np.median(hs)) if hs.size else float("nan"),
                   swing_height_p90=float(np.percentile(hs, 90)) if hs.size else float("nan"), n_swings=int(hs.size), slide_frac=sl,
                   no_step_episodes=nostep, plan_stride_median=ps, plan_valid=pv)  # fmt: skip
        res["cells"].append(row)
        print(f"{tname + ':' + str(lv):16s} {len(ok):4d} {v:6.2f} {spm:7.2f} {airf:5.2f} {row['swing_height_median']:9.3f} "
              f"{row['swing_height_p90']:9.3f} {sl:6.2f} {nostep:10.2f} {ps:8.3f} {pv:7.2f}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

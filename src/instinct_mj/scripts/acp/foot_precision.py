"""Foot-placement precision of an ACP Stage 3 checkpoint on the precision terrains (beam, stepping_stones): does the policy cross by placing
its feet on the surface or by speed? (2026-12-12, user: "beam / stones are crossed by speeding up, not by accurate footholds; worse with
more training".)

    python -m instinct_mj.scripts.acp.foot_precision <run>/model_<it>.pt [--cells beam:0,stepping_stones:0,stepping_stones:1] [--episodes 64] --out x.json

One episode per env (Play cfg, paper mode, the arena of training, goal time-out of the task), all cells at once. Per episode: success (reach
held without a failure termination), fall, the crossing of the obstacle span (beam: the beam; stones: first stone edge to last stone edge,
tile frame): its duration and the mean forward pelvis speed, the touchdowns of each foot inside the span (rising edge of the measured
contact flag of the env, ``measured_contact_flags``) with
  support   the fraction of the sole (a grid over the foot's collision-geom footprint, at the foot's yaw) above the top of an obstacle box
            within 6 cm below the sole: 1 = the whole sole on the beam / stone, 0 = nothing under it;
  center    whether the sole centre is over the top;
  plan_err  the horizontal distance of the sole centre to the planner's target for that foot at the touchdown step (when the target is valid);
and the number of touchdowns per crossing (steps on the obstacle).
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
from instinct_mj.rl.acp.robot_profile import CONTACT_BODIES, FEET
from instinct_mj.rl.acp.mdp import planned_contact_error  # noqa: F401  (import check: same module as targets_to_world)
from instinct_mj.scripts.acp.eval_goal import GOAL_COMMAND, make_arena
from instinct_mj.tasks.acp.goal_terrains import NUM_LEVELS
from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat
from instinct_mj.tasks.acp.mdp.rewards import measured_contact_flags
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls

DROP = 0.06  # a top counts as support if it is at most this far below the sole [m]


def obstacle(tile, name: str) -> tuple[float, float, list[np.ndarray]]:
    """x span of the obstacle and the top rectangles (x0, x1, y0, y1, z_top) of its boxes, tile frame."""
    p = tile.params
    if name == "beam":
        lo, hi = -p["length"] / 2, p["length"] / 2
    else:
        s, pitch, n = p["size"], p["pitch"], p["num_stones"]
        x0 = -(n + 1) * pitch / 2
        lo, hi = x0 + pitch - s / 2, x0 + n * pitch + s / 2
    tops = []
    for b in tile.boxes:
        top = b.pos[2] + b.half[2]
        if top < -0.5:  # pit floor
            continue
        tops.append(np.array([b.pos[0] - b.half[0], b.pos[0] + b.half[0], b.pos[1] - b.half[1], b.pos[1] + b.half[1], top]))
    return lo, hi, tops


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--task", default="Instinct-ACP-Stage3-RP1-v1")
    ap.add_argument("--cells", default="beam:0,stepping_stones:0,stepping_stones:1")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--xy-tol", type=float, default=0.5)
    ap.add_argument("--z-tol", type=float, default=0.1)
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
    arena = cfg.scene.arena
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(args.task).to_dict()
    saved = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(saved):
        import yaml

        agent.update({k: v for k, v in yaml.safe_load(open(saved)).items() if not isinstance(v, dict) and k in agent})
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

    # sole footprint in the foot body frame: AABB of the collision geoms of the foot body (spheres / boxes / capsules, approximate)
    import mujoco

    m = env.sim.mj_model
    names = [robot.body_names[i] for i in foot_ids]
    soles = []
    for nm in names:
        bid = next(i for i in range(m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i).split("/")[-1] == nm)
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
                continue
            p, s = m.geom_pos[g], m.geom_size[g]
            r = s[0] if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0
            hx, hy = (s[0], s[1]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else (r, r)
            hz = s[2] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else r
            pts += [(p[0] - hx, p[1] - hy, p[2] - hz), (p[0] + hx, p[1] + hy, p[2] - hz)]
        pts = np.array(pts)
        soles.append((pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(), pts[:, 2].min()))
    print("foot bodies", names, "sole AABB (x0, x1, y0, y1, z_bottom) in body frame:", [tuple(round(float(v), 3) for v in s) for s in soles])
    sole = soles[0]
    gx, gy = np.meshgrid(np.linspace(sole[0], sole[1], 9), np.linspace(sole[2], sole[3], 5))
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], -1), dtype=torch.float32, device=device)  # (G, 2)
    sole_cx, sole_cy, sole_z = (sole[0] + sole[1]) / 2, (sole[2] + sole[3]) / 2, sole[4]

    # obstacle per env
    cell_of = torch.arange(N, device=device) // args.episodes
    t_idx = torch.tensor([types.index(c[0]) for c in cells], device=device)[cell_of]
    l_idx = torch.tensor([c[1] for c in cells], device=device)[cell_of]
    obst = [obstacle(arena.tiles[types.index(t)][lv], t) for t, lv in cells]
    K = max(len(o[2]) for o in obst)
    tops = torch.full((len(cells), K, 5), float("nan"), device=device)
    for c, o in enumerate(obst):
        tops[c, : len(o[2])] = torch.tensor(np.stack(o[2]), dtype=torch.float32, device=device)
    span = torch.tensor([[o[0], o[1]] for o in obst], device=device)[cell_of]
    ids = torch.arange(N, device=device)
    gt.terrain_type[ids] = t_idx
    gt.level[ids] = l_idx
    env.reset(env_ids=ids)
    origin = gt.tables.origin[gt.tile_id].clone()  # (N, 3) tile frame origin
    obs, extras = vec.get_observations()
    planner_obs = extras["observations"]["planner"]

    alive = torch.ones(N, dtype=torch.bool, device=device)
    reached = torch.zeros(N, dtype=torch.bool, device=device)
    failed = torch.zeros(N, dtype=torch.bool, device=device)
    t_in = torch.full((N,), float("nan"), device=device)
    t_out = torch.full((N,), float("nan"), device=device)
    prev_c = torch.zeros(N, 2, dtype=torch.bool, device=device)
    touch = []  # (env, foot, step, support, center_ok, plan_err, x)
    max_steps = int(round(gt.cfg.goal_episode_s / dt)) + 5
    step, t0 = 0, time.time()
    while bool(alive.any()) and step < max_steps:
        x, _ = runner.plan_contacts(obs, planner_obs, 1.0)
        tgt, valid = runner.last_plan
        tgt_w = targets_to_world(sensor.estimated_pos_w.clone(), yaw_of_quat(sensor.estimated_quat_w), tgt)
        a = runner.ac.act_inference(normalizer(x))
        obs, _, _, extras = vec.step(torch.clamp(a, -20, 20))
        planner_obs = extras["observations"]["planner"]
        step += 1
        t = step * dt
        dist, _, dz, _ = gt.goal_geometry()
        reached |= (dist <= args.xy_tol) & (dz.abs() <= args.z_tol) & alive
        px = robot.data.root_link_pos_w[:, 0] - origin[:, 0]
        t_in = torch.where(alive & torch.isnan(t_in) & (px >= span[:, 0]), torch.full_like(t_in, t), t_in)
        t_out = torch.where(alive & torch.isnan(t_out) & (px >= span[:, 1]), torch.full_like(t_out, t), t_out)
        c = measured_contact_flags(env, "acp_reference_contacts")[:, list(FEET)]
        down = c & ~prev_c & alive[:, None]
        prev_c = c
        if bool(down.any()):
            pos = robot.data.body_link_pos_w[:, foot_ids] - origin[:, None]  # (N, 2, 3) tile frame
            yaw = yaw_of_quat(robot.data.body_link_quat_w[:, foot_ids].reshape(-1, 4)).reshape(N, 2)
            cs, sn = torch.cos(yaw), torch.sin(yaw)
            gxw = pos[..., None, 0] + cs[..., None] * grid[:, 0] - sn[..., None] * grid[:, 1]  # (N, 2, G)
            gyw = pos[..., None, 1] + sn[..., None] * grid[:, 0] + cs[..., None] * grid[:, 1]
            zs = pos[..., 2] + sole_z  # sole height (foot roughly flat)
            T = tops[cell_of]  # (N, K, 5)
            inside = ((gxw[..., None] >= T[:, None, None, :, 0]) & (gxw[..., None] <= T[:, None, None, :, 1])
                      & (gyw[..., None] >= T[:, None, None, :, 2]) & (gyw[..., None] <= T[:, None, None, :, 3])
                      & (T[:, None, None, :, 4] >= zs[..., None, None] - DROP) & (T[:, None, None, :, 4] <= zs[..., None, None] + 0.03))
            sup = inside.any(-1).float().mean(-1)  # (N, 2)
            cx = pos[..., 0] + cs * sole_cx - sn * sole_cy
            cy = pos[..., 1] + sn * sole_cx + cs * sole_cy
            cin = ((cx[..., None] >= T[:, None, :, 0]) & (cx[..., None] <= T[:, None, :, 1]) & (cy[..., None] >= T[:, None, :, 2])
                   & (cy[..., None] <= T[:, None, :, 3])).any(-1)
            tw = tgt_w[:, list(FEET)] - origin[:, None]
            perr = torch.where(valid[:, list(FEET)].bool(), (tw[..., :2] - torch.stack([cx, cy], -1)).norm(dim=-1), torch.full_like(cx, float("nan")))
            on = down & (cx >= span[:, 0:1] - 0.05) & (cx <= span[:, 1:2] + 0.05)
            for e, f in on.nonzero().tolist():
                touch.append((e, f, step, float(sup[e, f]), bool(cin[e, f]), float(perr[e, f]), float(cx[e, f])))
        bad = ~(torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(robot.data.joint_pos).all(-1))
        done = (tm.dones | bad) & alive
        if bool(done.any()):
            failed |= done & (env.reset_terminated | bad)
            alive &= ~done
        rs = tm.dones | bad
        if bool(rs.any()):  # (auto_reset off: finished envs are reset and ignored from then on; a parked env that terminates again is reset again)
            env.reset(env_ids=rs.nonzero().squeeze(-1))
            obs, extras = vec.get_observations()
            planner_obs = extras["observations"]["planner"]
    print(f"{step} steps, {time.time() - t0:.0f} s")

    res = {"checkpoint": os.path.abspath(args.checkpoint), "cells": []}
    print(f"{'cell':22s} {'succ':>5s} {'fall':>5s} {'cross_s':>7s} {'v_fwd':>6s} {'steps':>5s} {'support':>7s} {'sup<0.5':>7s} {'ctr_off':>7s} {'plan_err':>8s}")
    for ci, (tname, lv) in enumerate(cells):
        es = list(range(ci * args.episodes, (ci + 1) * args.episodes))
        succ = (reached & ~failed)[es].float().mean().item()
        fall = failed[es].float().mean().item()
        tin, tout = t_in[es].cpu().numpy(), t_out[es].cpu().numpy()
        crossed = ~np.isnan(tin) & ~np.isnan(tout)
        dur = tout[crossed] - tin[crossed]
        length = obst[ci][1] - obst[ci][0]
        tt = [r for r in touch if r[0] in set(es) and crossed[r[0] - es[0]] and tin[r[0] - es[0]] - 0.3 <= r[2] * dt <= tout[r[0] - es[0]] + 0.3]
        sup = np.array([r[3] for r in tt]) if tt else np.array([np.nan])
        cin = np.array([r[4] for r in tt]) if tt else np.array([np.nan])
        pe = np.array([r[5] for r in tt if not np.isnan(r[5])]) if tt else np.array([np.nan])
        nsteps = len(tt) / max(1, crossed.sum())
        row = dict(type=tname, level=lv, episodes=len(es), success=succ, fall=fall, crossed=int(crossed.sum()), span_m=length,
                   cross_s_median=float(np.median(dur)) if len(dur) else float("nan"), v_fwd_mean=float(length / np.median(dur)) if len(dur) else float("nan"),
                   touchdowns_per_crossing=nsteps, support_mean=float(np.nanmean(sup)), support_lt_half=float(np.nanmean(sup < 0.5)),
                   center_off=float(1 - np.nanmean(cin)), plan_err_median=float(np.median(pe)) if pe.size else float("nan"), n_touch=len(tt))  # fmt: skip
        res["cells"].append(row)
        print(f"{tname + ':' + str(lv):22s} {succ:5.2f} {fall:5.2f} {row['cross_s_median']:7.2f} {row['v_fwd_mean']:6.2f} {nsteps:5.1f} "
              f"{row['support_mean']:7.2f} {row['support_lt_half']:7.2f} {row['center_off']:7.2f} {row['plan_err_median']:8.3f}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

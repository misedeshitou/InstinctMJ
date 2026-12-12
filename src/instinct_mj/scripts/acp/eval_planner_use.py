"""Does the Stage 3 policy cross the terrains by FOLLOWING the planner's contact targets, or with its own 9 x 7 height scan and the goal command
(an end-to-end terrain policy that ignores the planner)? Interventions on what the policy reads, on the goal-reaching episodes of ``eval_goal``
(same env, spawn / goal sampling and success test), one run of the episode queue per intervention with the same torch seed:

  planner       the planner's whole contact command (the deployment pipeline; the baseline)
  none          no contact target at all (9 zero vectors = "no upcoming contact")
  feet_none     the targets of the two feet removed, the others kept          feet_only   only the targets of the two feet kept
  arms_none     the targets of the elbows and the hands removed               arms_only   only the targets of the elbows and the hands kept
  shuffle       the command of another env (a real command of the planner, for another terrain / state)
  shift_x / shift_y / shift_xn / shift_yn
                the valid foot targets moved by +-``--shift`` m along x (forward) / y (left) of the base-yaw frame
  scan_center   the policy's 9 x 7 height scan replaced by its centre cell (the height below the pelvis: no terrain shape), the planner keeps the true scan
  ``a+b``       both, e.g. ``scan_center+none`` (blind: neither the terrain shape nor the planner)

Reading: success of ``none`` ~ ``planner`` and ``scan_center`` << ``planner``: the policy uses its own scan, the planner is decoration; the opposite:
the policy follows the planner. Foot landings (the direct test): at every foot touchdown (measured contact on after >= ``--min-air`` steps off) the
horizontal offset d = landing position of the ankle link - the planner's ORIGINAL (not intervened) target of that foot ``lag`` steps earlier,
in the base-yaw frame of that earlier step. ``follow gain`` of a shift run = (mean d along the shifted axis - that of the baseline) / shift:
1 = the foot lands where the shifted target says, 0 = the landing does not depend on the target.

    python eval_planner_use.py <stage3 run>/model_<it>.pt [--task Instinct-ACP-Stage3-RP1-v1] [--mode paper|robust] [--episodes 20] [--num-envs 2048]
        [--types regex] [--levels 0,..] [--interventions planner,none,...] [--shift 0.15] [--out planner_use.json]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque

import numpy as np
import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.mdp import targets_to_world
from instinct_mj.rl.acp.planner import AttentionContactPlanner
from instinct_mj.rl.acp.robot_profile import env_profile
from instinct_mj.rl.acp.runner import SCAN_DIM
from instinct_mj.rl.acp.sim import CONTACTS_COMMAND, GOAL_COMMAND, ACPSimReader
from instinct_mj.scripts.acp.eval_goal import ILLEGAL_RESET, make_arena
from instinct_mj.tasks.acp.goal_terrains import NUM_LEVELS, select_eval_types
from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat
from instinct_mj.tasks.acp.mdp.observations import TRACKER_X_SLICE, TRACKER_Y_SLICE
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls

DEFAULT = "planner,none,feet_none,feet_only,arms_none,arms_only,shuffle,shift_x,shift_y,scan_center,scan_center+none"
SHIFTS = {"shift_x": (0, 1.0), "shift_xn": (0, -1.0), "shift_y": (1, 1.0), "shift_yn": (1, -1.0)}
LAGS = (3, 8, 15)  # control steps before the touchdown at which the planner's target is read (0.06 / 0.16 / 0.30 s)
HIST = 16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Instinct-ACP-Stage3-RP1-v1")
    parser.add_argument("--mode", default="paper", choices=("paper", "robust"))
    parser.add_argument("--episodes", type=int, default=20, help="counted episodes per (terrain type, level) cell and intervention")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--types", default=None, help="regex over the terrain types (default: ARENA_TYPES; never REMOVED_TYPES)")
    parser.add_argument("--levels", default=None)
    parser.add_argument("--interventions", default=DEFAULT)
    parser.add_argument("--shift", type=float, default=0.15, help="shift of the foot targets [m]")
    parser.add_argument("--min-air", type=int, default=5, help="touchdown: the foot contact was off for at least this many control steps")
    parser.add_argument("--xy-tol", type=float, default=0.5)
    parser.add_argument("--z-tol", type=float, default=0.1)
    parser.add_argument("--noise", type=float, default=None)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="planner_use.json")
    args = parser.parse_args()
    paper = args.mode == "paper"
    device = "cuda:0"
    noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)
    kinds = args.interventions.split(",")
    for kind in kinds:
        for part in kind.split("+"):
            if part not in ("planner", "none", "feet_none", "feet_only", "arms_none", "arms_only", "shuffle", "scan_center", *SHIFTS):
                raise SystemExit(f"unknown intervention {part!r}")

    # ---- env and policy: as eval_goal ----
    torch.manual_seed(args.seed)
    cfg = load_env_cfg(args.task, play=paper)
    cfg.scene.num_envs = args.num_envs
    if hasattr(cfg, "seed"):
        cfg.seed = args.seed
    cfg.commands[GOAL_COMMAND].goal_env_fraction = 1.0
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.curriculum.pop("goal_terrain", None)
    types = select_eval_types(args.types)
    levels = list(range(NUM_LEVELS)) if args.levels is None else [int(x) for x in args.levels.split(",")]
    make_arena(cfg.scene, 0, types, 0.0, 1.0)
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
    if runner.planner is None:
        raise SystemExit("the checkpoint's runner has no contact planner")
    runner.eval_mode()
    normalizer = runner.normalizers["policy"]
    torch.set_grad_enabled(False)
    env.cfg.auto_reset = False

    links = env_profile(env).contact_links
    FEET = [i for i, n in enumerate(links) if "ankle" in n]
    ARMS = [i for i, n in enumerate(links) if "elbow" in n or "wrist" in n]
    REST = [i for i in range(len(links)) if i not in FEET and i not in ARMS]
    assert len(FEET) == 2 and len(ARMS) == 4, links
    ts, n_scan = runner.targets_slice, (TRACKER_X_SLICE.stop - TRACKER_X_SLICE.start) * (TRACKER_Y_SLICE.stop - TRACKER_Y_SLICE.start)
    scan_slice = slice(ts.start - n_scan, ts.start)
    assert scan_slice.start == runner.planner_proprio, (scan_slice, runner.planner_proprio)
    nx = TRACKER_X_SLICE.stop - TRACKER_X_SLICE.start
    centre = ((TRACKER_Y_SLICE.stop - TRACKER_Y_SLICE.start) // 2) * nx + nx // 2  # y-major: the cell below the pelvis
    print(f"[planner use] contact links {links}; feet {FEET} arms {ARMS}; scan obs {scan_slice.start}:{scan_slice.stop} (centre {centre}), "
          f"targets {ts.start}:{ts.stop}; shift {args.shift} m; lags {LAGS}", flush=True)

    gt = env.command_manager.get_term(GOAL_COMMAND)
    contacts = env.command_manager.get_term(CONTACTS_COMMAND)
    reader = ACPSimReader(env)
    sensor = env.scene["height_scanner"]
    tm = env.termination_manager
    robot = env.scene["robot"]
    dt = env.step_dt
    max_steps = int(round(gt.cfg.goal_episode_s / dt)) + 5
    has_illegal = ILLEGAL_RESET in tm.active_terms
    cells = [(ti, level) for ti in range(len(types)) for level in levels]
    cell_type = torch.tensor([c[0] for c in cells], device=device)
    cell_level = torch.tensor([c[1] for c in cells], device=device)
    N = args.num_envs
    foot_ids = [contacts.contact_body_ids[i] for i in FEET]

    def act(obs: torch.Tensor, planner_obs: torch.Tensor, kind: str):
        """Action under the intervention ``kind``; also the planner's original targets (N, 9, 3) and validity."""
        points = planner_obs.view(-1, SCAN_DIM, 3)
        tgt, valid = AttentionContactPlanner.decode(runner.planner(obs[:, : runner.planner_proprio], obs[:, runner.goal_slice], points), points, occ_threshold=runner.planner_occ_threshold)
        cmd = tgt.clone()
        x = obs.clone()
        for part in kind.split("+"):
            if part == "none":
                cmd.zero_()
            elif part == "feet_none":
                cmd[:, FEET] = 0.0
            elif part == "feet_only":
                cmd[:, ARMS + REST] = 0.0
            elif part == "arms_none":
                cmd[:, ARMS] = 0.0
            elif part == "arms_only":
                cmd[:, FEET + REST] = 0.0
            elif part == "shuffle":
                cmd = cmd.roll(1, 0)
            elif part in SHIFTS:
                axis, sign = SHIFTS[part]
                cmd[:, FEET, axis] += sign * args.shift * valid[:, FEET].float()
            elif part == "scan_center":
                x[:, scan_slice] = x[:, scan_slice][:, centre : centre + 1].expand(-1, n_scan)
        x[:, ts] = cmd.flatten(1)
        return runner.ac.act_inference(normalizer(x)), tgt, valid

    def run(kind: str) -> dict:
        torch.manual_seed(args.seed)
        queue: deque[tuple[int, int]] = deque((c, 0) for _ in range(args.episodes) for c in range(len(cells)))
        total = len(queue)
        cell_of = torch.full((N,), -1, dtype=torch.long, device=device)
        retries_of = [0] * N
        reached = torch.zeros(N, dtype=torch.bool, device=device)
        n_ep, n_succ, n_fall = (torch.zeros(len(cells), device=device) for _ in range(3))
        # the planner's foot targets of the last HIST steps as world points, their validity and the yaw of their frame
        h_tgt, h_valid, h_yaw = torch.zeros(N, HIST, 2, 2, device=device), torch.zeros(N, HIST, 2, dtype=torch.bool, device=device), torch.zeros(N, HIST, device=device)
        air = torch.zeros(N, 2, device=device)
        rows: list[torch.Tensor] = []  # per touchdown: cell, foot, then per lag (valid, dx, dy)
        valid_steps, live_steps = torch.zeros(len(links), device=device), 0.0

        def start(env_ids: list[int]) -> None:
            for i in env_ids:
                if queue:
                    cell_of[i], retries_of[i] = queue.popleft()
                else:
                    cell_of[i], retries_of[i] = -1, 0
            ids = torch.tensor(env_ids, device=device, dtype=torch.long)
            c = cell_of[ids].clamp(min=0)
            gt.terrain_type[ids] = cell_type[c]
            gt.level[ids] = cell_level[c]
            env.reset(env_ids=ids)
            reached[ids] = False
            h_valid[ids] = False
            air[ids] = 0.0

        start(list(range(N)))
        obs, extras = vec.get_observations()
        planner_obs = extras["observations"]["planner"]
        steps, t0, done_eps, last_print = 0, time.time(), 0, 0
        while bool((cell_of >= 0).any()):
            a, tgt, valid = act(obs, planner_obs, kind)
            est_yaw = yaw_of_quat(sensor.estimated_quat_w)
            tgt_w = targets_to_world(sensor.estimated_pos_w.clone(), est_yaw, tgt)
            p = steps % HIST
            h_tgt[:, p], h_valid[:, p], h_yaw[:, p] = tgt_w[:, FEET, :2], valid[:, FEET], est_yaw
            live = cell_of >= 0
            valid_steps += (valid & live[:, None]).float().sum(0)
            live_steps += float(live.sum())
            if noise > 0:
                a = a + noise * torch.randn_like(a)
            obs, _, _, extras = vec.step(torch.clamp(a, -20, 20))
            planner_obs = extras["observations"]["planner"]
            steps += 1
            ep_len = env.episode_length_buf
            dist, _, dz, _ = gt.goal_geometry()
            reached |= (dist <= args.xy_tol) & (dz.abs() <= args.z_tol)
            bad = ~(torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(robot.data.joint_pos).all(-1))
            done = tm.dones | bad | (ep_len >= max_steps)
            # foot touchdowns of the envs that go on
            c = reader.contact()[:, FEET] > 0.5
            td = c & (air >= args.min_air) & (live & ~done)[:, None] & (ep_len > max(LAGS))[:, None]
            air = (air + 1.0) * (~c).float()
            if bool(td.any()):
                e, f = td.nonzero(as_tuple=True)
                land = robot.data.body_link_pos_w[e][:, foot_ids][torch.arange(len(e), device=device), f, :2]
                cols = [cell_of[e].float(), f.float()]
                for lag in LAGS:
                    q = (p - (lag - 1)) % HIST
                    d = land - h_tgt[e, q, f]
                    yaw = h_yaw[e, q]
                    cs, sn = torch.cos(yaw), torch.sin(yaw)
                    cols += [h_valid[e, q, f].float(), cs * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + cs * d[:, 1]]
                rows.append(torch.stack(cols, -1).cpu())
            if not bool(done.any()):
                continue
            ids = done.nonzero().squeeze(-1)
            lv = ids[cell_of[ids] >= 0]
            requeue: list[tuple[int, int]] = []
            if len(lv) > 0:
                failed = env.reset_terminated[lv] | bad[lv] | (ep_len[lv] >= max_steps)
                illegal = tm.get_term(ILLEGAL_RESET)[lv] & ~failed if has_illegal else torch.zeros_like(failed)
                retry = illegal & torch.tensor([retries_of[i] < args.max_retries for i in lv.tolist()], device=device)
                for i in lv[retry].tolist():
                    requeue.append((int(cell_of[i]), retries_of[i] + 1))
                keep = lv[~retry]
                n_ep.index_add_(0, cell_of[keep], torch.ones(len(keep), device=device))
                n_succ.index_add_(0, cell_of[keep], (reached[lv] & ~failed)[~retry].float())
                n_fall.index_add_(0, cell_of[keep], failed[~retry].float())
                done_eps += len(keep)
            queue.extendleft(requeue)
            start(ids.tolist())
            obs, extras = vec.get_observations()
            planner_obs = extras["observations"]["planner"]
            if done_eps - last_print >= max(1, total // 5):
                last_print = done_eps
                print(f"  [{kind}] {done_eps} / {total} episodes, {steps} steps, {time.time() - t0:.0f} s", flush=True)

        succ = (n_succ / n_ep.clamp(min=1)).view(len(types), len(levels)).cpu()
        fall = (n_fall / n_ep.clamp(min=1)).view(len(types), len(levels)).cpu()
        td_all = torch.cat(rows) if rows else torch.zeros(0, 2 + 3 * len(LAGS))
        td_type = cell_type.cpu()[td_all[:, 0].long()] if len(td_all) else torch.zeros(0, dtype=torch.long)

        def landing(sel: torch.Tensor) -> dict:
            out = {"touchdowns": int(sel.sum())}
            for j, lag in enumerate(LAGS):
                v = sel & (td_all[:, 2 + 3 * j] > 0.5)
                d = td_all[v][:, 3 + 3 * j : 5 + 3 * j]
                n = len(d)
                out[f"lag{lag}"] = dict(
                    n=n, valid_share=n / max(1, int(sel.sum())),
                    mean_dx=float(d[:, 0].mean()) if n else float("nan"), mean_dy=float(d[:, 1].mean()) if n else float("nan"),
                    sem_dx=float(d[:, 0].std() / n**0.5) if n > 1 else float("nan"), sem_dy=float(d[:, 1].std() / n**0.5) if n > 1 else float("nan"),
                    median_abs=float(d.norm(dim=-1).median()) if n else float("nan"),
                )  # fmt: skip
            return out

        every = torch.ones(len(td_all), dtype=torch.bool)
        result = dict(
            kind=kind, episodes=int(n_ep.sum()), success=float(succ.mean()), fall=float(fall.mean()),
            per_type={t: dict(success=float(succ[i].mean()), fall=float(fall[i].mean()), per_level=succ[i].tolist(), landing=landing(td_type == i)) for i, t in enumerate(types)},
            landing=landing(every), target_valid_share={links[i]: float(valid_steps[i] / max(1.0, live_steps)) for i in range(len(links))},
            steps=steps, seconds=time.time() - t0,
        )  # fmt: skip
        print(f"[{kind}] success {result['success']:.3f} fall {result['fall']:.3f} | touchdowns {len(td_all)} | " + " ".join(
            f"lag{lag}: n {result['landing'][f'lag{lag}']['n']} d ({result['landing'][f'lag{lag}']['mean_dx']:+.3f}, {result['landing'][f'lag{lag}']['mean_dy']:+.3f}) "
            f"|d| med {result['landing'][f'lag{lag}']['median_abs']:.3f}" for lag in LAGS) + f" | {steps} steps {result['seconds']:.0f} s", flush=True)  # fmt: skip
        return result

    results = {}
    for kind in kinds:
        results[kind] = run(kind)
        with open(args.out, "w") as f:
            json.dump(dict(checkpoint=os.path.abspath(args.checkpoint), task=args.task, args=vars(args), action_noise=noise, types=list(types), levels=levels,
                           lags=LAGS, feet=FEET, arms=ARMS, contact_links=list(links), results=results), f, indent=1)  # fmt: skip

    # ---- summary ----
    base = results.get("planner")
    print(f"\nmode {args.mode}, {args.checkpoint}, {args.episodes} episodes per cell, levels {levels}, action noise {noise:g}")
    print("success [%] per terrain type (rows) and intervention (columns)")
    print(f"{'type':20s} " + " ".join(f"{k[:11]:>11s}" for k in kinds))
    for t in types:
        print(f"{t:20s} " + " ".join(f"{100 * results[k]['per_type'][t]['success']:11.0f}" for k in kinds))
    print(f"{'ALL':20s} " + " ".join(f"{100 * results[k]['success']:11.1f}" for k in kinds))
    print("planner target valid share of the steps: " + ", ".join(f"{n} {v:.2f}" for n, v in (base or results[kinds[0]])["target_valid_share"].items()))
    if base is not None:
        for kind in kinds:
            part = next((p for p in kind.split("+") if p in SHIFTS), None)
            if part is None:
                continue
            axis, sign = SHIFTS[part]
            key = "mean_dx" if axis == 0 else "mean_dy"
            print(f"follow gain of {kind} (landing shift along the shifted axis / {sign * args.shift:+.2f} m):")
            for scope, a, b in [("ALL", results[kind]["landing"], base["landing"])] + [(t, results[kind]["per_type"][t]["landing"], base["per_type"][t]["landing"]) for t in types]:
                print(f"  {scope:20s} " + " ".join(
                    f"lag{lag}: {(a[f'lag{lag}'][key] - b[f'lag{lag}'][key]) / (sign * args.shift):+5.2f} (n {a[f'lag{lag}']['n']})" for lag in LAGS))  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

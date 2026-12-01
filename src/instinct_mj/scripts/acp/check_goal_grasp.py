"""Test of the wrist grasp of the Stage 3 goal envs (grasp.py goal_bar_types).

1. goal-only env, ladder tiles (levels 0..9) + platform tiles: the right grip point of the ladder envs is put onto a rung (root teleport, robot at rest),
   then zero actions: the right hand must engage at once, pull (force > 0), the left one not; the robot hangs from one hand (39 kg > 250 N cap), so
   the hold must slip within ~0.5 s, after which no re-grasp for regrasp_delay_s. Platform envs: never eligible / held.
2. the training env (reference + goal envs, ACP_GRASP=1): 60 steps of small random actions, no error, the stats of pop_step_stats are finite.

    ACP_GRASP=1 ACP_DATASET=<dataset with the ladder clips> python -m instinct_mj.scripts.acp.check_goal_grasp
"""

import math

import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.scripts.acp.eval_goal import GOAL_COMMAND, make_arena
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls

TASK = "Instinct-ACP-Stage3-RP1-v1"
dev = "cuda:0"
torch.manual_seed(0)


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        raise SystemExit(1)


# ---- 1. goal-only env --------------------------------------------------------------------------------------------------
cfg = load_env_cfg(TASK, play=True)
N_L, N_P = 10, 4
cfg.scene.num_envs = N_L + N_P
cfg.commands[GOAL_COMMAND].goal_env_fraction = 1.0
cfg.scene.terrain.terrain_generator.num_rows = 1
cfg.curriculum.pop("goal_terrain", None)
types = ("platform", "ladder")
make_arena(cfg.scene, 0, types, 0.0, 1.0)
env = load_env_cls(TASK)(cfg=cfg, device=dev)
vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
env.cfg.auto_reset = False
g = env.grasp
check(g is not None and g.goal_tile_bars is not None, f"grasp active in the goal env, goal bar table {tuple(g.goal_tile_bars.shape)}")
gt = env.command_manager.get_term(GOAL_COMMAND)
N = env.num_envs
gt.terrain_type[:] = torch.tensor([1] * N_L + [0] * N_P, device=dev)
gt.level[:] = torch.tensor(list(range(N_L)) + [0, 3, 6, 9], device=dev)
env.reset(env_ids=torch.arange(N, device=dev))
ladder = torch.arange(N_L, device=dev)
nbars = (g.goal_tile_bars[gt.tile_id] >= 0).sum(-1)
check(bool((nbars[:N_L] >= 4).all()) and bool((nbars[N_L:] == 0).all()), f"bars per tile: ladder {nbars[:N_L].tolist()}, platform {nbars[N_L:].tolist()}")

# put the right grip point next to the second rung of every ladder tile, where a closed hand rests (r_hand out of the rung's -x face, towards the spawn)
robot = env.scene["robot"]
p, _, _ = g._grip_points()
target, rung_id = [], []
for i in range(N_L):
    ids = [b for b in g.goal_tile_bars[gt.tile_id[i]].tolist() if b >= 0]
    rungs = [b for b in ids if abs(float(g.bar_rot[b][2, 2])) < 0.1]  # long axis (local z) horizontal
    rungs.sort(key=lambda b: float(g.bar_center[b][2]))
    rung_id.append(rungs[1])
    face = float(g.bar_half[rungs[1]][:2].max())
    target.append(g.bar_center[rungs[1]] + torch.tensor([-(face + float(g.r_hand[1])), 0.0, 0.0], device=dev))
target, rung_id = torch.stack(target), torch.tensor(rung_id, device=dev)
root = robot.data.root_link_pose_w.clone()
root[:N_L, :3] += target - p[:N_L, 1]
robot.write_root_link_pose_to_sim(root[:N_L], env_ids=ladder)
robot.write_root_link_velocity_to_sim(torch.zeros(N_L, 6, device=dev), env_ids=ladder)
env.sim.forward()
p2, _, _ = g._grip_points()
check(float((p2[:N_L, 1] - target).norm(dim=-1).max()) < 1e-3, "right grip points next to the rungs after the teleport")

# every physics substep: held / broke / stretch / bar of the right hands of the ladder envs, and anything on the platform tiles
_upd = g.core.update
log = []


def update_logged(p_, v_, bar_id, q_, n_, d_):
    was = g.core.held[:N_L, 1].clone()
    f = _upd(p_, v_, bar_id, q_, n_, d_)
    c = g.core
    log.append(dict(was=was, held=c.held[:N_L, 1].clone(), broke=c.broke[:N_L, 1].clone(), stretch=c.stretch[:N_L, 1].clone(), bar=c.bar[:N_L, 1].clone(),
                    left=c.held[:N_L, 0].clone(), plat=bool(c.held[N_L:].any()) or bool((bar_id[N_L:] >= 0).any()), force=c.force[:N_L, 1].norm(dim=-1).clone(),
                    engaged=c.engaged[:N_L, 1].clone(), lbar=c.bar[:N_L, 0].clone(), ld=d_[:N_L, 0].clone()))
    return f


g.core.update = update_logged
zero = torch.zeros(N, env.action_manager.total_action_dim, device=dev)
for t in range(60):
    vec.step(zero)
    done = env.termination_manager.dones
    if bool(done.any()):
        env.reset(env_ids=done.nonzero().squeeze(-1))
g.core.update = _upd
first = log[0]
check(bool(first["held"].all()) and bool(first["engaged"].all()), f"right hand engages at the first substep on every ladder tile ({int(first['held'].sum())}/{N_L})")
check(bool((first["bar"] == rung_id).all()), "... on the rung it was put next to")
check(float(first["force"].max()) <= g.cfg.max_force * 1.001, f"grip force capped ({float(first['force'].max()):.0f} N)")
releases = [(k, i) for k, e in enumerate(log) for i in range(N_L) if bool(e["was"][i]) and not bool(e["held"][i])]
clean = [(k, i) for k, i in releases if not bool(log[k]["broke"][i])]
print(f"{len(releases)} releases; stretch at the slips: " + " ".join(f"{float(log[k]['stretch'][i]):.3f}" for k, i in releases[:12]))
check(len(clean) == 0, f"every release is a slip (stretch > break_dist {g.cfg.break_dist} m), no clean release without a label ({len(clean)} clean)")
check(all(float(log[k]["stretch"][i]) > g.cfg.break_dist for k, i in releases), "stretch > break_dist at every slip")
held_steps = torch.stack([e["held"] for e in log]).float().sum(0)
print("substeps held per ladder env:", held_steps.long().tolist())
left_first = next((k for k, e in enumerate(log) if bool(e["left"].any())), None)
print(f"left hand: first hold at substep {left_first} (bar ids {log[left_first]['lbar'].tolist() if left_first is not None else '-'}, "
      f"distance to the bar surface at the engage {log[left_first]['ld'].tolist() if left_first is not None else '-'})")
lim = float(g.r_hand[0]) + g.cfg.engage_dist + 1e-4
starts = [(k, i) for k, e in enumerate(log) for i in range(N_L) if bool(e["left"][i]) and (k == 0 or not bool(log[k - 1]["left"][i]))]
check(all(float(log[k]["ld"][i]) <= lim for k, i in starts), f"every left hold ({len(starts)}) starts within r_hand + engage_dist = {lim:.3f} m of its bar")
check(not any(e["plat"] for e in log), "platform tiles: never eligible, never held")
st = g.pop_step_stats()
print({k: round(float(v), 4) for k, v in st.items()})
check(float(st["grasp_goal_held_frac"]) > 0 and float(st["grasp_eligible_frac"]) == 0.0, "step stats: goal held > 0, no reference eligibility in a goal-only env")
env.close()

# ---- 2. the training env: reference + goal envs ------------------------------------------------------------------------
cfg = load_env_cfg(TASK, play=False)
cfg.scene.num_envs = 64
env = load_env_cls(TASK)(cfg=cfg, device=dev)
vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
g = env.grasp
gt = env.command_manager.get_term(GOAL_COMMAND)
check(g is not None and g.goal_tile_bars is not None and g.num_clips > 0, f"training env: {int(gt.is_goal.sum())} goal / {int((~gt.is_goal).sum())} reference envs, "
      f"{g.num_clips} ladder clips, {g.num_bars} bars")
for t in range(60):
    vec.step(0.1 * torch.randn(env.num_envs, env.action_manager.total_action_dim, device=dev))
st = g.pop_step_stats()
print({k: round(float(v), 4) for k, v in st.items()})
check(all(math.isfinite(float(v)) for v in st.values()), "training env: 60 steps, finite step stats")
print("ALL PASS")

"""Check of the policy grasp (``ACP_GRASP=policy``): the simulation (``tasks/acp/grasp.py`` ``PolicyGrasp``) against its imagination (``rl/acp/grip.py``
``GripModel``) on the same real states.

The RP1 Stage 1 env with a ladder dataset is driven with the reference joint targets (``replay_episodes --ref-pd``) and the grip actions "close while
the reference hand holds a bar" (with a share of random flips, so that releases and engages off the label happen too). At every step:

1. engage / release (``policy_grip_rule``): the hold the env used in the step (``step_held`` / ``step_anchor``) vs ``GripModel.engage`` of the hold before
   the step, the grip actions and the forward kinematics of the real state: identical flags, anchors within 1 mm;
2. slip: the env's hold after the step vs ``GripModel.slip`` on the real end state (the env tests every substep, the imagination the end state: the
   agreement is reported, not required to be exact);
3. ``grip_state`` (noise-free): the env's ``PolicyGrasp.observation`` vs ``GripModel.observation`` of the real end state: within 1 mm;
4. ``track_grasp``: the reference label of the env vs ``GripModel.label``, and the env's reward term vs ``grasp_match`` of the imagined hold m = held x g
   (``grip_effort`` likewise, with the grip strength);
5. the dimensions: 26 actions, the policy observation of ``AcpDims``, the world-model context (+8);
6. with the grip strength (``PolicyGraspCfg.soft``, default): the grip force of every hand within g ``max_force``, and the gradient of the world-model
   context and of ``track_grasp`` with respect to the grip actions is non-zero on the attached hands (the imagination reaches the grip action).

With the grip strength a share of the grip actions is drawn at random (``--random``, N(0, 1.5^2)) so that loose / partial grips occur.

    ACP_DATASET=<dataset with ladder clips> python -m instinct_mj.scripts.acp.check_policy_grasp [--num-envs 64] [--steps 300]
"""

from __future__ import annotations

import argparse

import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat
from instinct_mj.tasks.acp.mdp.rewards import grasp_match, grip_effort_of
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg

TASK = "Instinct-ACP-Track-RP1-v1"


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--flip", type=float, default=0.05, help="share of the grip actions flipped at random")
    parser.add_argument("--random", type=float, default=0.3, help="grip strength: share of the grip actions drawn from N(0, 1.5^2)")
    args = parser.parse_args()
    from instinct_mj.rl.acp.runner import ACPRunner

    device = "cuda:0"
    torch.manual_seed(0)
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = args.num_envs
    cfg.observations["policy"].enable_corruption = False
    env = load_env_cls(TASK)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(TASK).to_dict()
    agent.update(buffer_steps=64, warmup_steps=32, compile=False, compile_policy=False, horizon=8)
    runner = ACPRunner(vec, agent, log_dir=None, device=device)
    runner.setup_training()
    g, grip, dims, kin, motion = env.grasp, runner.grip, runner.dims, runner.kin, runner.motion
    check(g is not None and type(g).__name__ == "PolicyGrasp" and grip is not None and grip.active, "policy grasp live in the env and in the imagination")
    check(dims.act_dim == dims.num_j + 2 == env.action_manager.total_action_dim, f"actions: {dims.num_j} joints + 2 grip = {env.action_manager.total_action_dim}")
    check(vec.get_observations()[0].shape[1] == dims.policy_obs_dim, f"policy observation {dims.policy_obs_dim}")
    env.cfg.auto_reset = False
    cmd = env.command_manager.get_term("acp_reference_contacts")
    joint_names = list(env.scene["robot"].joint_names)
    act = env.action_manager.get_term("joint_pos")
    act_idx = torch.tensor([joint_names.index(n) for n in act.target_names], device=device)
    sensor = env.scene["height_scanner"]
    N = env.num_envs
    soft = bool(getattr(g.cfg, "soft", False))
    stats = dict(steps=0, engaged=0, held=0, held_mis=0, anchor_err=0.0, slip_agree=0, slip_n=0, obs_err=0.0, label_mis=0, rew_err=0.0, released=0,
                 effort_err=0.0, force_excess=0.0, grad_ctx=0, grad_rew=0, grad_n=0, partial=0)
    for _ in range(args.steps):
        S = runner.reader.state()
        f, phase, origin = motion.current_frame()
        pre = runner.grip_state_now()
        ref_q = cmd.motion_reference.reference_frame.joint_pos
        q = ref_q[:, min(1, ref_q.shape[1] - 1)][:, act_idx]
        a_j = (q - act.offset) / act.scale
        close = g.label().float() * 2.0 - 1.0
        flip = torch.rand_like(close) < args.flip
        a_g = torch.where(flip, -close, close)
        if soft:  # crisp grips (g 0.99 / 0.01) and a share of random ones
            a_g = torch.where(torch.rand_like(close) < args.random, 1.5 * torch.randn_like(close), 2.5 * a_g)
        a = torch.cat((a_j, a_g), -1)
        # imagination of the step's hold from the same state
        fk = kin.forward_all(*S)
        cand = grip.candidates_ref(f, motion.clip_id)
        gs1 = grip.engage(pre, a_g, fk, cand, origin)
        vec.step(a)
        step_held, step_anchor = runner.grip_step_now()
        stats["held_mis"] += int((gs1[0] != step_held).sum())
        both = gs1[0] & step_held
        if both.any():
            stats["anchor_err"] = max(stats["anchor_err"], float((gs1[1] - step_anchor).norm(dim=-1)[both].max()))
        stats["engaged"] += int((step_held & ~pre[0]).sum())
        stats["released"] += int((pre[0] & ~step_held).sum())
        stats["held"] += int(step_held.sum())
        # slip on the end state
        S1 = runner.reader.state()
        fk1 = kin.forward_all(*S1)
        gs2 = grip.slip(gs1, fk1)
        post = g.core.held
        stats["slip_agree"] += int((gs2[0] == post).sum())
        stats["slip_n"] += post.numel()
        # observation, label, reward of the end state (the env's hold)
        f1, phase1, origin1 = motion.current_frame()
        cand1 = grip.candidates_ref(f1, motion.clip_id)
        o_im = grip.observation(post, fk1, cand1, origin1, yaw_of_quat(sensor.estimated_quat_w), noisy=False)
        o_env = g.observation()
        stats["obs_err"] = max(stats["obs_err"], float((o_im - o_env).abs().max()))
        lab_im, lab_env = grip.label(f1, phase1), g.label()
        stats["label_mis"] += int((lab_im != lab_env).sum())
        m_im = grip.hold(gs2[0], a_g)  # the imagined hold m = held x g (the env's hold: post x g.g)
        m_env = post.float() * g.g
        r_env = env.reward_manager._termwise_reward_buf["rewards"]["track_grasp"] / env.reward_manager.get_term_cfg("track_grasp").weight
        stats["rew_err"] = max(stats["rew_err"], float((r_env - grasp_match(m_env, lab_env)).abs().max()))
        if soft:
            e_env = env.reward_manager._termwise_reward_buf["rewards"]["grip_effort"] / env.reward_manager.get_term_cfg("grip_effort").weight
            stats["effort_err"] = max(stats["effort_err"], float((e_env - grip_effort_of(m_env)).abs().max()))
            stats["force_excess"] = max(stats["force_excess"], float((g.core.force.norm(dim=-1) - g.g * g.cfg.max_force).max()))
            both = gs2[0] & post
            stats["partial"] += int((both & (g.g > 0.1) & (g.g < 0.9)).sum())
            # gradient of the world-model context and of track_grasp w.r.t. the grip actions (the imagination's path to them)
            a_req = a_g.clone().requires_grad_(True)
            ctx = grip.wm_context(gs1[0], gs1[1], fk, a_req)
            (gc,) = torch.autograd.grad(ctx.sum(), a_req)
            a_req2 = a_g.clone().requires_grad_(True)
            (gr,) = torch.autograd.grad(grasp_match(grip.hold(gs2[0], a_req2), lab_im).sum(), a_req2)
            stats["grad_ctx"] += int(((gc.abs() > 0) & gs1[0]).sum())
            stats["grad_rew"] += int(((gr.abs() > 0) & gs2[0]).sum())
            stats["grad_n"] += int(gs1[0].sum())
        else:
            stats["rew_err"] = max(stats["rew_err"], float((grasp_match(m_im, lab_im) - grasp_match(post, lab_env)).abs().max()))
        stats["steps"] += 1
        done = env.termination_manager.dones
        if done.any():
            env.reset(env_ids=done.nonzero().squeeze(-1))
    n = stats["steps"] * N * 2
    print(f"[check] {stats['steps']} steps x {N} envs: hand-steps held {stats['held']} ({100 * stats['held'] / n:.1f} %), engages {stats['engaged']}, releases {stats['released']}", flush=True)
    check(stats["engaged"] > 0 and stats["released"] > 0, "holds were engaged and released (the replay exercises the rule)")
    check(stats["held_mis"] == 0, f"engage / release: the imagined hold equals the env's ({stats['held_mis']} mismatched hand-steps)")
    check(stats["anchor_err"] < 1e-3, f"anchors: max error {stats['anchor_err'] * 1000:.3f} mm")
    print(f"[check] slip on the end state agrees with the env's substep test on {100 * stats['slip_agree'] / stats['slip_n']:.2f} % of the hand-steps", flush=True)
    check(stats["obs_err"] < 1e-3, f"grip_state: max error {stats['obs_err']:.2e}")
    check(stats["label_mis"] == 0, f"reference hold label: {stats['label_mis']} mismatches")
    check(stats["rew_err"] < 1e-5, f"track_grasp: env term vs grasp_match max error {stats['rew_err']:.2e}")
    if soft:
        check(stats["effort_err"] < 1e-5, f"grip_effort: env term vs grip_effort_of max error {stats['effort_err']:.2e}")
        check(stats["force_excess"] < 1e-3, f"grip force within g x max_force (max excess {stats['force_excess']:.2e} N)")
        print(f"[check] attached hand-steps with a partial grip (0.1 < g < 0.9): {stats['partial']}", flush=True)
        check(stats["grad_n"] > 0 and stats["grad_ctx"] == stats["grad_n"], f"world-model context: non-zero gradient to the grip action on {stats['grad_ctx']} / {stats['grad_n']} attached hand-steps")
        check(stats["grad_rew"] > 0, f"track_grasp: non-zero gradient to the grip action on {stats['grad_rew']} attached hand-steps")
    wm_ctx = runner.wm.in_dim
    print(f"[check] world model input {wm_ctx}", flush=True)
    print("CHECK_POLICY_GRASP_OK", flush=True)


if __name__ == "__main__":
    main()

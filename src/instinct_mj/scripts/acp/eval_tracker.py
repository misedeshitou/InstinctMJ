"""Per-clip evaluation of an ACP tracker checkpoint (the decision to stop Stage 1): every clip of the dataset from the clip START (phase 0), episodes of the full clip length
(no episode cap), a FIXED COHORT per clip: ``--episodes`` envs run exactly one episode of the clip each, only the first completion of every env is counted and a batch of clips is
finished when its whole cohort is (no re-runs of the early failures, which would over-weight the fast failures and censor the long successful episodes).

``--mode robust``: the training settings (domain randomization, observation noise, action delay, Gaussian action noise ``--noise``, reset noise).
``--mode paper``: the ACP evaluation: no sensor noise, no physics randomization, no action delay, no action noise, no reset noise.

The failure test is the ONE of training (``acp_env_cfg.apply_eval_terminations``, the tests of ``tasks/acp/mdp/failure.py``), applied to the env in both modes (also for a
task built with ``ACP_EVAL_TERMS=0``): a fall, the pelvis further than 1.0 m horizontally or vertically from the reference at any time, or further than 0.5 m
horizontally / 0.25 m vertically at the clip end (``ACP_EVAL_Z=0``: without the two height terms, the set of the runs started before 2026-12-02). The thresholds are
printed and written to the JSON (``failure``).

Per episode: survive = the clip end is reached without a fall / non-finite state (the other failure terms do not count here); success (both modes, the ACP
paper criterion) = survive and the horizontal pelvis error at the end below ``--xy-end``, for the get_up clips INSTEAD the vertical error below ``--z-end``
(the ACP text; ``--get-up-xy``: both); strict success = success and the largest height deviation of the
nine contact links from the reference stays below ``--strict-eps``. Per clip and family: the pelvis height error at the end, the climb ratio (pelvis height gain of the
robot over the episode / that of the reference, the episodes whose reference gains more than 0.3 m), the rates, the median (over episodes) of the largest horizontal
pelvis error, the agreement of the measured contact with the reference flags and the position error of a contact link at the moment its measured contact starts
(median / p90), the termination terms that ended the episodes. Prints a table and writes a JSON.

Stepping (PartyMimic A.73: a tracker that keeps both feet down instead of stepping): per clip and family the foot touchdowns of the robot against those of
the reference over the same steps (a touchdown = a foot contact flag that has stayed on for ``--step-min-steps`` control steps, the measured contact of the
robot / the reference contact flag; ratio < 1 = fewer steps than the reference) and the share of the steps with both feet in contact (robot / reference).
Both signals are debounced the same way first (a foot is down once its flag has been on for ``--step-min-steps`` steps and up again once it has been off as
long), so that a chattering measured contact does not count as steps.

Per clip also the clip progress (0..1) at the end of every episode that did not reach the clip end (``fail_progress``: where the tracker drops out).
``--contact-source reference|planner``: the contact targets of the observation (a Stage 2 / 3 checkpoint follows its planner by default; ``reference``
measures whether it still tracks the reference contacts, ``planner`` puts the planner of the checkpoint in front of a Stage 1 tracker).

    ACP_DATASET=<dir> python -m instinct_mj.scripts.acp.eval_tracker <checkpoint> [--task sm|xy|bm|c|ch5|<id>] [--mode paper|robust] [--num-envs 128] [--episodes 8] [--clip-regex .*] [--contact-source reference|planner] [--out eval.json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

import torch

import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1

if os.environ.get("ACP_DATASET"):  # otherwise the motion folder of the task config (``MOTION_FOLDER`` in acp_tracking_cfg.py)
    dataset = os.path.expanduser(os.environ["ACP_DATASET"])
    buffer = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buffer.path, buffer.metadata_yaml = dataset, os.path.join(dataset, "metadata.yaml")

import instinct_mj.tasks  # noqa: E402,F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper  # noqa: E402
from instinct_mj.rl.acp.runner import clip_family  # noqa: E402
from instinct_mj.tasks.acp import acp_env_cfg as acp_cfg  # noqa: E402
from instinct_mj.tasks.acp.mdp import failure  # noqa: E402
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls  # noqa: E402

def ppo_policy(ppo_task: str, vec, checkpoint: str, device: str):
    """The inference policy of a PPO checkpoint (``--ppo-task``)."""
    from instinct_rl.runners import OnPolicyRunner

    ppo = OnPolicyRunner(vec, load_instinct_rl_cfg(ppo_task).to_dict(), None, device)
    ppo.load(checkpoint)
    return ppo.get_inference_policy(device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Instinct-ACP-Track-G1-v1", help="task id (the terminations of the run the checkpoint comes from)")
    parser.add_argument("--mode", default="robust", choices=("robust", "paper"))
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=8, help="cohort size: envs (episodes) per clip")
    parser.add_argument("--max-steps", type=int, default=1500, help="control steps per batch of clips (a cohort member that is not finished by then counts as a failure)")
    parser.add_argument("--strict-eps", type=float, default=0.35)
    parser.add_argument("--xy-end", type=float, default=0.5, help="success: horizontal pelvis error at the episode end below this [m]")
    parser.add_argument("--z-end", type=float, default=0.1, help="get_up clips: success needs the pelvis height error at the episode end below this [m] (ACP: vertical error < 0.1 m)")
    parser.add_argument("--get-up-xy", action="store_true", help="the get_up clips also need the horizontal error below --xy-end (ACP: instead the vertical error below --z-end only)")
    parser.add_argument("--noise", type=float, default=None, help="std of the Gaussian action noise (default: 0.1 in robust mode, 0 in paper mode)")
    parser.add_argument("--clip-regex", default=".*", help="only the clips whose name matches")
    parser.add_argument("--ppo-task", default=None, help="the checkpoint is of this PPO task (instinct_rl OnPolicyRunner, e.g. Instinct-ACP-Track-RP1-PPO-v1): its policy acts; the ACP runner of --task is built only for the kinematics / reference / contact readers (no checkpoint)")
    parser.add_argument("--step-min-steps", type=int, default=3, help="stepping metric: a foot is down (up) once its contact flag has been on (off) for this many control steps; touchdown = up -> down")
    parser.add_argument("--contact-source", default=None, choices=("reference", "planner"), help="contact targets of the observation (default: the runner option of the run the checkpoint comes from)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    paper = args.mode == "paper"
    device = "cuda:0"
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = 120.0  # the episodes last until the clip end
    if not getattr(cfg, "eval_terminations", False) or getattr(cfg, "stage1_terms", False):  # the failure set of Stages 2 / 3 (the robust evaluation), also for a task built with the tracking / Stage 1 terminations
        print(f"[eval] {args.task}: the task has the tracking / Stage 1 terminations (ACP_EVAL_TERMS=0 or ACP_STAGE1_TERMS); evaluating with the failure set of Stages 2 / 3 instead", flush=True)
        acp_cfg.apply_eval_terminations(cfg)
    if paper:
        cfg.disable_randomization()  # no physics / sensor / odometry randomization, no pose and joint reset noise
        for actuator in cfg.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0
        cfg.events["reset_robot"].params["randomize_velocity_range"] = {}
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(args.task).to_dict()
    _saved = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(_saved) and args.ppo_task is None:  # the runner options of the run the checkpoint comes from (world-model inputs, critic size, termination source)
        import yaml
        agent.update({k: v for k, v in yaml.safe_load(open(_saved)).items() if not isinstance(v, dict) and k in agent})
    agent.update(planner_record_steps=1, compile=False, compile_policy=False, buffer_steps=64, warmup_steps=32)
    if args.contact_source is not None:
        agent.update(contact_source=args.contact_source, train_planner=args.contact_source == "planner")
    runner = load_runner_cls(args.task)(vec, agent, None, device)
    print(f"[eval] contact source {runner.cfg['contact_source']}, planner {runner.planner is not None}", flush=True)
    if args.ppo_task is None:
        runner.load(args.checkpoint)
    runner.resume_path = None  # the policy only: the sidecar (world model, critic, bins) is not needed and its DR-range xi encoding does not match a --mode paper env (no DR)
    runner.setup_training()
    policy = runner.get_inference_policy(device=device) if args.ppo_task is None else ppo_policy(args.ppo_task, vec, args.checkpoint, device)
    torch.set_grad_enabled(False)
    start = env.curriculum_manager.get_term_cfg("episode_start").func
    start.mode = "start"  # every episode starts at phase 0 of its clip
    mb, mdp, reader, motion = start.motion_buffer, runner.mdp, runner.reader, runner.motion
    names = runner.motion_names
    families = [clip_family(e.get("group", "")) for e in mb.yaml_data["motion_files"]]
    num_clips, N, E = len(names), args.num_envs, args.episodes
    noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)
    weights0 = mb._motion_weights.clone()
    env.cfg.auto_reset = False
    get_up = torch.tensor([f == "get_up" for f in families], device=device)
    per_batch = max(1, N // E)  # clips per batch: E envs each
    selected = [k for k, n in enumerate(names) if re.search(args.clip_regex, n)]
    survive, succ, strict, agree_n, agree_d, count, unfinished = (torch.zeros(num_clips, device=device) for _ in range(7))
    fail_params = failure.term_params_of(env.termination_manager)  # the failure set of the env = training's (printed, written to the JSON)
    thresholds = {n: {k: v for k, v in p.items() if k != "command_name"} for n, p in fail_params.items()}
    print("[eval] failure terms: " + "; ".join(f"{n} {v}" for n, v in thresholds.items()), flush=True)
    z_end_episodes: list[list[float]] = [[] for _ in range(num_clips)]  # per clip: the vertical pelvis error (robot - reference) at the end of every finished episode
    climb_episodes: list[list[float]] = [[] for _ in range(num_clips)]  # per clip: robot / reference pelvis height gain of every finished episode whose reference gains > 0.3 m
    term_names = [n for n in env.termination_manager.active_terms if n not in ("time_out", "dataset_exhausted")]
    cause = torch.zeros(len(term_names) + 1, num_clips, device=device)  # episodes ended by every failure termination (last row: non-finite state); an episode can have several
    final_xy_episodes: list[list[float]] = [[] for _ in range(num_clips)]  # horizontal pelvis error at the end of every finished episode
    onsets: list[list[torch.Tensor]] = [[] for _ in range(num_clips)]
    max_xy_episodes: list[list[float]] = [[] for _ in range(num_clips)]  # per clip: the largest horizontal pelvis error of every finished episode
    fail_prog: list[list[float]] = [[] for _ in range(num_clips)]  # per clip: the clip progress at the end of every episode that did not reach the clip end
    from instinct_mj.rl.acp.robot_profile import env_profile

    feet = [i for i, n in enumerate(env_profile(env).contact_links) if "ankle" in n]
    assert len(feet) == 2, env_profile(env).contact_links
    td_robot, td_ref, both_robot, both_ref, live_steps = (torch.zeros(num_clips, device=device) for _ in range(5))

    def reset_cohort(env_ids: torch.Tensor, clip: int) -> None:
        mb._motion_weights[:] = 0.0
        mb._motion_weights[clip] = 1.0
        env.reset(env_ids=env_ids)

    for first in range(0, len(selected), per_batch):
        batch = selected[first : first + per_batch]
        env_clip = torch.full((N,), batch[0], device=device, dtype=torch.long)
        active = torch.zeros(N, dtype=torch.bool, device=device)  # the cohort members that have not finished their episode yet
        for i, k in enumerate(batch):
            ids = torch.arange(i * E, (i + 1) * E, device=device)
            env_clip[ids] = k
            active[ids] = True
            reset_cohort(ids, k)
        if len(batch) * E < N:
            reset_cohort(torch.arange(len(batch) * E, N, device=device), batch[0])  # the idle envs run along and are ignored
        obs, _ = vec.get_observations()
        maxdev, maxxy, prev_c = torch.zeros(N, device=device), torch.zeros(N, device=device), torch.zeros(N, 9, device=device)
        # debounced foot state (down / up) and the length of the current run of the raw flag disagreeing with it, robot and reference
        down_robot, down_ref = torch.zeros(N, 2, dtype=torch.bool, device=device), torch.zeros(N, 2, dtype=torch.bool, device=device)
        run_robot, run_ref = torch.zeros(N, 2, device=device), torch.zeros(N, 2, device=device)
        z0 = torch.zeros(N, 2, device=device)  # pelvis height of the robot and of the reference at the first step of the episode
        steps = 0
        while steps < args.max_steps and bool(active.any()):
            S0 = reader.state()
            a = policy(obs)
            a = torch.clamp(a + noise * torch.randn_like(a), -20, 20)
            obs, _, _, _ = vec.step(a)
            steps += 1
            S1 = reader.state()
            bad = ~torch.stack([torch.isfinite(x).flatten(1).all(-1) for x in S1]).all(0)
            S1 = tuple(torch.where(bad.view(-1, *[1] * (x0.dim() - 1)), x0, x1) for x0, x1 in zip(S0, S1))
            f1, phase1, origin1 = motion.current_frame()
            c = reader.contact()
            maxdev = torch.maximum(maxdev, mdp.link_deviation(S1, f1, origin1))
            ref_p = mdp.reference_state(f1, origin1)[0]
            pelvis_err = S1[0] - ref_p
            if steps == 1:
                z0 = torch.stack([S1[0][:, 2], ref_p[:, 2]], -1)
            xy = failure.xy_error(S1[0], ref_p)  # horizontal pelvis error to the reference (diagnostics; the failure test is the env's)
            maxxy = torch.maximum(maxxy, xy)
            err = (mdp.kin.forward(*S1)[0] - (motion.link_p[f1] + origin1.unsqueeze(1))).norm(dim=-1)
            new = (c > 0.5) & (prev_c < 0.5) & active[:, None]
            live = active.float()
            agree_n.index_add_(0, env_clip, (c == motion.flag(f1, phase1).float()).float().sum(-1) * live)
            agree_d.index_add_(0, env_clip, 9.0 * live)
            for k in env_clip[new.any(-1)].unique().tolist():
                rows = (env_clip == k) & new.any(-1)
                onsets[k].append(err[rows][new[rows]].cpu())
            prev_c = c.clone()
            foot_robot, foot_ref = c[:, feet] > 0.5, motion.flag(f1, phase1)[:, feet].float() > 0.5
            run_robot, run_ref = (run_robot + 1) * (foot_robot != down_robot), (run_ref + 1) * (foot_ref != down_ref)
            flip_robot, flip_ref = run_robot >= args.step_min_steps, run_ref >= args.step_min_steps
            td_robot.index_add_(0, env_clip, (flip_robot & ~down_robot).sum(-1).float() * live)
            td_ref.index_add_(0, env_clip, (flip_ref & ~down_ref).sum(-1).float() * live)
            down_robot, down_ref = down_robot ^ flip_robot, down_ref ^ flip_ref
            run_robot, run_ref = run_robot * ~flip_robot, run_ref * ~flip_ref
            both_robot.index_add_(0, env_clip, down_robot.all(-1).float() * live)
            both_ref.index_add_(0, env_clip, down_ref.all(-1).float() * live)
            live_steps.index_add_(0, env_clip, live)
            tm = env.termination_manager
            done = tm.dones | bad
            if done.any():
                ids = done.nonzero().squeeze(-1)
                first_ids = ids[active[ids]]  # only the first completion of an env counts
                if len(first_ids) > 0:
                    fell = tm.get_term("pelvis_fall")[first_ids] | bad[first_ids]
                    at_end = (f1 >= motion.clip_end[motion.clip_id[f1]])[first_ids] | tm.get_term("dataset_exhausted")[first_ids] | tm.get_term("time_out")[first_ids]
                    reached = at_end & ~fell  # survive: the clip end reached without a fall (also when a clip-end failure term fired there)
                    clip = env_clip[first_ids]
                    # success, both modes (the ACP paper criterion): no fall and within --xy-end horizontally at the end (get-up / sit / stand: within --z-end vertically instead)
                    z_ok = pelvis_err[first_ids, 2].abs() < args.z_end
                    xy_ok = xy[first_ids] < args.xy_end
                    ok = reached & (torch.where(get_up[clip], z_ok & xy_ok, xy_ok) if args.get_up_xy else torch.where(get_up[clip], z_ok, xy_ok))
                    count.index_add_(0, clip, torch.ones(len(first_ids), device=device))
                    survive.index_add_(0, clip, reached.float())
                    succ.index_add_(0, clip, ok.float())
                    strict.index_add_(0, clip, (ok & (maxdev[first_ids] < args.strict_eps)).float())
                    z_err = pelvis_err[first_ids, 2]
                    gain_robot, gain_ref = S1[0][first_ids, 2] - z0[first_ids, 0], ref_p[first_ids, 2] - z0[first_ids, 1]
                    for k, ze, gr, gf in zip(clip.tolist(), z_err.tolist(), gain_robot.tolist(), gain_ref.tolist()):
                        z_end_episodes[k].append(ze)
                        if abs(gf) > 0.3:
                            climb_episodes[k].append(gr / gf)
                    cid = motion.clip_id[f1[first_ids]]
                    prog = (f1[first_ids] - motion.clip_start[cid]).float() / (motion.clip_end[cid] - motion.clip_start[cid]).float().clamp(min=1)
                    for k, pr, r_ in zip(clip.tolist(), prog.tolist(), reached.tolist()):
                        if not r_:
                            fail_prog[k].append(pr)
                    for k, v, v_end in zip(clip.tolist(), maxxy[first_ids].tolist(), xy[first_ids].tolist()):
                        max_xy_episodes[k].append(v)
                        final_xy_episodes[k].append(v_end)
                    fired = torch.stack([tm.get_term(n)[first_ids] for n in term_names] + [bad[first_ids]]).float()
                    cause.index_add_(1, clip, fired)
                    active[first_ids] = False
                reset_cohort(ids, batch[0])  # (the finished envs run along, ignored)
                obs, _ = vec.get_observations()
                maxdev[ids], maxxy[ids], prev_c[ids] = 0.0, 0.0, 0.0
                run_robot[ids], run_ref[ids], down_robot[ids], down_ref[ids] = 0.0, 0.0, False, False
        if bool(active.any()):  # cohort members that did not finish within the step limit
            unfinished.index_add_(0, env_clip[active], torch.ones(int(active.sum()), device=device))
            count.index_add_(0, env_clip[active], torch.ones(int(active.sum()), device=device))
        print(f"batch {first // per_batch + 1} of {-(-len(selected) // per_batch)}: {steps} steps, unfinished {int(active.sum())}", flush=True)
    mb._motion_weights[:] = weights0
    rows, fam, fam_xy, fam_onset, fam_final_xy = [], defaultdict(lambda: defaultdict(float)), defaultdict(list), defaultdict(list), defaultdict(list)
    fam_z, fam_climb = defaultdict(list), defaultdict(list)
    fam_cause = defaultdict(lambda: torch.zeros(len(term_names) + 1, device=device))
    fam_step = defaultdict(lambda: defaultdict(float))  # per family: touchdowns of the robot / the reference, steps with both feet down (robot / reference), live steps
    for k, name in enumerate(names):
        if k not in selected:
            continue
        o = torch.cat(onsets[k]) if onsets[k] else torch.zeros(0)
        row = dict(clip=name, family=families[k], episodes=int(count[k]), unfinished=int(unfinished[k]), survive=float(survive[k] / count[k].clamp(min=1)), success=float(succ[k] / count[k].clamp(min=1)),
                   strict_success=float(strict[k] / count[k].clamp(min=1)),
                   z_end_median=float(torch.tensor(z_end_episodes[k]).median()) if z_end_episodes[k] else float("nan"),
                   climb_median=float(torch.tensor(climb_episodes[k]).median()) if climb_episodes[k] else float("nan"), max_xy_median=float(torch.tensor(max_xy_episodes[k]).median()) if max_xy_episodes[k] else float("nan"),
                   label_agreement=float(agree_n[k] / agree_d[k].clamp(min=1)), onset_err_median=float(o.median()) if len(o) else float("nan"),
                   onset_err_p90=float(torch.quantile(o, 0.9)) if len(o) else float("nan"), onsets=len(o),
                   touchdowns=float(td_robot[k]), touchdowns_ref=float(td_ref[k]), both_feet=float(both_robot[k] / live_steps[k].clamp(min=1)),
                   both_feet_ref=float(both_ref[k] / live_steps[k].clamp(min=1)), fail_progress=sorted(round(x, 2) for x in fail_prog[k]))
        rows.append(row)
        if row["episodes"] > 0:
            for key in ("survive", "success", "strict_success", "label_agreement"):
                fam[row["family"]][key] += row[key]
            fam_z[row["family"]] += z_end_episodes[k]
            fam_climb[row["family"]] += climb_episodes[k]
            fam[row["family"]]["clips"] += 1
            fam_xy[row["family"]] += max_xy_episodes[k]
            fam_final_xy[row["family"]] += final_xy_episodes[k]
            fam_onset[row["family"]].append(o)
            fam_cause[row["family"]] += cause[:, k]
            for key, v in (("td", td_robot[k]), ("td_ref", td_ref[k]), ("both", both_robot[k]), ("both_ref", both_ref[k]), ("live", live_steps[k])):
                fam_step[row["family"]][key] += float(v)
    print(f"\nmode {args.mode}, checkpoint {args.checkpoint}")
    print(f"{'clip':56s} {'n':>3s} {'surv':>5s} {'succ':>5s} {'strict':>6s} {'z_end':>6s} {'climb':>6s} {'xy_max':>6s} {'agree':>6s} {'onset med/p90 [m]':>18s}")
    for r in rows:
        print(f"{r['clip'][:56]:56s} {r['episodes']:3d} {r['survive']:5.2f} {r['success']:5.2f} {r['strict_success']:6.2f} {r['z_end_median']:6.2f} {r['climb_median']:6.2f} {r['max_xy_median']:6.2f} {r['label_agreement']:6.3f} {r['onset_err_median']:9.3f}/{r['onset_err_p90']:.3f}")
    print(f"\n{'family':12s} {'clips':>5s} {'surv':>6s} {'succ':>6s} {'strict':>7s} {'agree':>6s} {'max pelvis xy error [m]: median p90 p99 (episodes)':>52s}")
    summary = {}
    for name, v in sorted(fam.items()):
        xy_q = torch.quantile(torch.tensor(fam_xy[name]), torch.tensor([0.5, 0.9, 0.99])).tolist()
        final_med = float(torch.tensor(fam_final_xy[name]).median())
        onset = torch.cat(fam_onset[name])
        onset_q = torch.quantile(onset, torch.tensor([0.5, 0.9])).tolist() if len(onset) else [float("nan")] * 2
        z_q = torch.quantile(torch.tensor(fam_z[name]).abs(), torch.tensor([0.5, 0.9])).tolist()
        climb_q = torch.quantile(torch.tensor(fam_climb[name]), torch.tensor([0.1, 0.5])).tolist() if fam_climb[name] else [float("nan")] * 2
        summary[name] = {key: v[key] / v["clips"] for key in ("survive", "success", "strict_success", "label_agreement")} | {"z_end_abs_median_p90": z_q, "climb_p10_median": climb_q, "clips": int(v["clips"]), "max_xy_median_p90_p99": xy_q, "episodes": len(fam_xy[name]), "onset_err_median_p90": onset_q, "final_xy_median": final_med,
                                                                                                                       "ended_by": {n: float(c) / len(fam_xy[name]) for n, c in zip([*term_names, "nonfinite"], fam_cause[name])}}
        st = fam_step[name]
        summary[name]["stepping"] = {"touchdowns": st["td"], "touchdowns_ref": st["td_ref"], "touchdown_ratio": st["td"] / max(st["td_ref"], 1.0),
                                     "both_feet": st["both"] / max(st["live"], 1.0), "both_feet_ref": st["both_ref"] / max(st["live"], 1.0)}
        print(f"{name:12s} {int(v['clips']):5d} {summary[name]['survive']:6.3f} {summary[name]['success']:6.3f} {summary[name]['strict_success']:7.3f} {summary[name]['label_agreement']:6.3f} {xy_q[0]:20.2f} {xy_q[1]:.2f} {xy_q[2]:.2f} ({len(fam_xy[name])})  final xy median {final_med:.2f}  onset err med/p90 {onset_q[0]:.3f}/{onset_q[1]:.3f}")
        print(f"{'':12s} height: |pelvis z error| at the end median/p90 {z_q[0]:.2f}/{z_q[1]:.2f} m, climb ratio p10/median {climb_q[0]:.2f}/{climb_q[1]:.2f} ({len(fam_climb[name])} episodes)")
        sp = summary[name]["stepping"]
        print(f"{'':12s} stepping: foot touchdowns robot/reference {sp['touchdowns']:.0f}/{sp['touchdowns_ref']:.0f} = {sp['touchdown_ratio']:.2f}, both feet down {sp['both_feet']:.2f} (reference {sp['both_feet_ref']:.2f})")
        print(f"{'':12s} ended by: " + ", ".join(f"{n} {float(c) / len(fam_xy[name]):.2f}" for n, c in zip([*term_names, "nonfinite"], fam_cause[name]) if float(c) > 0))
    valid = [r for r in rows if r["episodes"] > 0]
    overall = {key: sum(r[key] for r in valid) / len(valid) for key in ("survive", "success", "strict_success", "label_agreement")}
    T = {key: sum(st[key] for st in fam_step.values()) for key in ("td", "td_ref", "both", "both_ref", "live")}
    overall["stepping"] = {"touchdown_ratio": T["td"] / max(T["td_ref"], 1.0), "both_feet": T["both"] / max(T["live"], 1.0), "both_feet_ref": T["both_ref"] / max(T["live"], 1.0)}
    print(f"overall stepping: foot touchdowns robot/reference {overall['stepping']['touchdown_ratio']:.2f}, both feet down {overall['stepping']['both_feet']:.2f} (reference {overall['stepping']['both_feet_ref']:.2f})")
    print(f"overall (mean over {len(valid)} clips, {int(count.sum())} episodes, {int(unfinished.sum())} unfinished): survive {overall['survive']:.3f} success {overall['success']:.3f} strict {overall['strict_success']:.3f} label agreement {overall['label_agreement']:.3f}")
    print(f"peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    if args.out:
        json.dump(dict(checkpoint=args.checkpoint, task=args.task, mode=args.mode, contact_source=runner.cfg["contact_source"], failure=thresholds, overall=overall, families=summary, clips=rows, max_xy_episodes={names[k]: v for k, v in enumerate(max_xy_episodes) if v}), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Record a few tracker episodes per clip with the per-step diagnostics of the failure terminations, for the failure replay videos (``render_replay``).

The env settings are those of ``eval_tracker`` (``--mode robust``: training DR, observation noise, action delay, Gaussian action noise, reset noise;
``--mode paper``: none of these, only the fall terminations end an episode). Every episode starts at phase 0 of its clip and runs until the clip end or a
termination; ``--episodes`` envs per clip. Per episode ``<out>/<clip>__<mode>_e<k>.npz`` has, per control step (terrain frame of the clip, i.e. the env origin
subtracted): the robot pose (``base_pos``, ``base_quat`` (w, x, y, z), ``joint_pos`` in ``joint_names`` order), the reference pose at the same time
(``ref_base_pos``, ``ref_base_quat``, ``ref_joint_pos``), the nine contact links of robot and reference (``link_pos``, ``ref_link_pos``, ``CONTACT_BODIES``
order), the measured and reference contact flags, the reference clip time ``ref_time`` [s] and the quantities of the failure terminations (``e_z`` pelvis
height error, ``e_xy`` horizontal pelvis error, ``e_foot`` (T, 2) 3-D foot errors, ``e_pg`` tilt error). ``<out>/summary_<mode>.yaml`` has per episode the
outcome, the last step and the terminations that fired, and the thresholds.

``--start-times`` starts the episodes of each clip at a given clip time instead of phase 0 (the robot is reset to the reference state of that
frame, with the reset noise of the mode), e.g. to test a hard section without the error accumulated before it. ``--extra`` records the
diagnostics of the contact / perception analysis as well: ``contact_force`` (T, 9, 3) world net terrain force on the contact links,
``contact_point`` (T, 9, 3) point of the strongest terrain contact (NaN without contact), ``tau`` (T, J) actuator joint torques,
``action`` (T, J) the policy action (before the noise), ``targets`` (T, 9, 3) / ``targets_valid`` (T, 9) the contact targets of the policy
observation (estimated pelvis yaw frame, before the observation noise), ``ref_target`` (T, 9, 3) their world position, ``scan`` (T, 63) the
tracker height scan of the observation, ``scan_hit`` (T, 187, 3) the hit points of the 17 x 11 critic scan (true pose; NaN for a miss).

``--ref-pd``: no policy; every step the joint position targets are the reference joint positions of the current reference frame (the action that makes
the action term's target equal to them; one control step behind with num_frames = 1), so the robot is driven by its PD actuators along the reference (no feedforward torque, the root is not
actuated): a feasibility test of a clip in this simulation (with the hand grasp of the task), e.g. whether the ladder can be climbed at all.
Use with ``--mode paper`` (no action delay / noise); the mode tag gets ``_refpd``.

With the hand grasp of the ladder clips (``tasks/acp/grasp.py``; ``--grasp cfg`` keeps the task's setting, ``on`` / ``off`` force it) every episode also has
``grasp_eligible`` (T, 2) (the reference label of the hand holds a bar), ``grasp_held`` (T, 2), ``grasp_force`` (T, 2, 3) world grip force [N] of the last
substep, ``grasp_anchor`` (T, 2, 3) and ``grip_pos`` (T, 2, 3) (terrain frame), hands in the order left / right; the summary adds the hold share, the force and
the slips (``render_replay`` draws them).

    ACP_DATASET=<dir> python -m instinct_mj.scripts.acp.replay_episodes <checkpoint> --task Instinct-ACP-Track-RP1-v1 --mode robust --clips a,b,c --episodes 2 --out <dir>
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import yaml

import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1

if os.environ.get("ACP_DATASET"):
    dataset = os.path.expanduser(os.environ["ACP_DATASET"])
    buffer = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buffer.path, buffer.metadata_yaml = dataset, os.path.join(dataset, "metadata.yaml")

import instinct_mj.tasks  # noqa: E402,F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper  # noqa: E402
from instinct_mj.rl.acp.robot_profile import CONTACT_BODIES, FEET  # noqa: E402
from instinct_mj.tasks.acp.acp_env_cfg import CONTACTS_COMMAND  # noqa: E402
from instinct_mj.tasks.acp.mdp.observations import tracker_height_scan  # noqa: E402
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Instinct-ACP-Track-RP1-v1")
    parser.add_argument("--mode", default="robust", choices=("robust", "paper"))
    parser.add_argument("--clips", required=True, help="comma-separated clip names")
    parser.add_argument("--episodes", type=int, default=2, help="episodes (envs) per clip")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--noise", type=float, default=None, help="std of the Gaussian action noise (default: 0.1 robust, 0 paper)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--free", action="store_true", help="only a FALL ends an episode: the tracking terminations (pelvis height / xy, foot, tilt to the reference, contact "
                        "violation) get unreachable thresholds; fall = pelvis below --fall-z (terrain frame) or tilted more than --fall-tilt deg from upright. The summary lists when "
                        "each tracking termination WOULD have fired (its training threshold).")
    parser.add_argument("--fall-z", type=float, default=0.4)
    parser.add_argument("--fall-tilt", type=float, default=70.0)
    parser.add_argument("--start-times", default=None, help="comma-separated clip times [s], one per clip of --clips (default: 0 = phase 0 for all)")
    parser.add_argument("--extra", action="store_true", help="also record the contact forces / points, torques, actions, contact targets and scans (see the docstring)")
    parser.add_argument("--ref-pd", action="store_true", help="no policy: the joint targets are the reference joint positions (feasibility test, see the docstring)")
    parser.add_argument("--ppo-task", default=None, help="the checkpoint is of this PPO task (instinct_rl OnPolicyRunner, e.g. Instinct-ACP-Track-RP1-PPO-v1): its policy acts; the ACP runner of --task is built only for the kinematics / reference / contact readers (no checkpoint)")
    parser.add_argument("--tag", default="", help="suffix of the mode tag of the output files (e.g. the start time)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--grasp", default="cfg", choices=("cfg", "on", "force", "finger", "off"),
                        help="hand grasp of the ladder clips: the task's setting (ACP_GRASP), on / force (external force), finger (DH116S hands) or off")
    args = parser.parse_args()
    paper = args.mode == "paper"
    device = "cuda:0"
    torch.manual_seed(args.seed)
    clips = args.clips.split(",")
    start_times = [float(x) for x in args.start_times.split(",")] if args.start_times else [0.0] * len(clips)
    assert len(start_times) == len(clips), "--start-times needs one time per clip"
    E = args.episodes
    N = len(clips) * E
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = N
    cfg.seed = args.seed
    cfg.episode_length_s = 120.0
    if paper:  # as eval_tracker --mode paper
        cfg.disable_randomization()
        for actuator in cfg.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0
        cfg.events["reset_robot"].params["randomize_velocity_range"] = {}
    train_thresholds = {n: {k: v for k, v in cfg.terminations[n].params.items() if isinstance(v, (int, float, bool))}
                        for n in ("base_pos_too_far", "base_pg_too_far", "base_xy_too_far", "foot_pos_too_far") if cfg.terminations.get(n) is not None}
    if args.free:  # (the terms stay registered: the runner reads their parameters)
        for n, key in (("base_pos_too_far", "distance_threshold"), ("base_xy_too_far", "distance_threshold"), ("foot_pos_too_far", "distance_threshold"),
                       ("base_pg_too_far", "projected_gravity_threshold"), ("contact_violation", "threshold")):
            if cfg.terminations.get(n) is not None:
                cfg.terminations[n].params[key] = 1e9
    if args.grasp == "off":
        cfg.grasp = None
    elif args.grasp in ("on", "force") and type(getattr(cfg, "grasp", None)).__name__ != "GraspCfg":
        from instinct_mj.tasks.acp.grasp import GraspCfg

        assert getattr(cfg, "grasp", None) is None, "--grasp force: run with ACP_GRASP=1 / unset (the finger hands are already in the cfg)"
        cfg.grasp = GraspCfg()
    elif args.grasp == "finger" and type(getattr(cfg, "grasp", None)).__name__ != "FingerGraspCfg":
        raise SystemExit("--grasp finger: set ACP_GRASP=finger (the hand entities are added when the task cfg is built)")
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    grasp = getattr(env, "grasp", None)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(args.task).to_dict()
    saved = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(saved) and args.ppo_task is None:
        agent.update({k: v for k, v in yaml.safe_load(open(saved)).items() if not isinstance(v, dict) and k in agent})
    agent.update(planner_record_steps=1, compile=False, compile_policy=False, buffer_steps=64, warmup_steps=32)
    runner = load_runner_cls(args.task)(vec, agent, None, device)
    if args.ppo_task is None:
        runner.load(args.checkpoint)
    runner.resume_path = None  # the policy only (as eval_tracker)
    runner.setup_training()
    if args.ppo_task is None:
        policy = runner.get_inference_policy(device=device)
    else:
        from instinct_mj.scripts.acp.eval_tracker import ppo_policy

        policy = ppo_policy(args.ppo_task, vec, args.checkpoint, device)
    torch.set_grad_enabled(False)
    start = env.curriculum_manager.get_term_cfg("episode_start").func
    start.mode = "start"
    mb, reader, motion = start.motion_buffer, runner.reader, runner.motion
    names = list(runner.motion_names)
    ids = [names.index(c) for c in clips]
    noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)
    env.cfg.auto_reset = False
    cmd = env.command_manager.get_term(CONTACTS_COMMAND)
    tm = env.termination_manager
    term_names = [n for n in tm.active_terms if n not in ("time_out", "dataset_exhausted")]
    thresholds = train_thresholds  # the training thresholds (also in --free mode, for the would-have-fired analysis)
    mode_tag = args.mode + ("_free" if args.free else "") + ("_refpd" if args.ref_pd else "") + args.tag
    joint_names = list(env.scene["robot"].joint_names)
    if args.ref_pd:  # the action that puts the joint targets on the reference: target = scale * a + offset (mjlab JointPositionAction)
        act_term = env.action_manager.get_term("joint_pos")
        act_idx = torch.tensor([joint_names.index(n) for n in act_term.target_names], device=device)

        def ref_action() -> torch.Tensor:
            ref_q = cmd.motion_reference.reference_frame.joint_pos  # (N, frames, J), robot joint order
            q = ref_q[:, min(1, ref_q.shape[1] - 1)][:, act_idx]  # the next control step when the reference carries it
            a = (q - act_term.offset) / act_term.scale
            if "grip" in env.action_manager.active_terms:  # policy grasp: close a hand while its reference hand holds a bar (+1 / -1)
                close = grasp.label() if hasattr(grasp, "label") else torch.zeros(a.shape[0], 2, dtype=torch.bool, device=a.device)
                a = torch.cat((a, (close.float() * 2.0 - 1.0) * 4.0), -1)  # (+-4: g = 0.9997 / 0.0003 with the grip strength, tau 0.5)
            return a
    free_q, joint_q = reader.free_q, reader.joint_q
    weights0 = mb._motion_weights.clone()

    env_clip = torch.tensor([k for k in ids for _ in range(E)], device=device)
    env_start = torch.tensor([t for t in start_times for _ in range(E)], device=device)
    set_start_phase = start.set_start_phase

    def set_start_time(env_ids: torch.Tensor) -> None:  # phase 0, then the requested clip time (clamped to the clip)
        set_start_phase(env_ids)
        assigned = mb.env_ids_to_assigned_ids(env_ids)
        length = start.motion_reference.complete_motion_lengths[env_ids]
        mb.motion_buffer_start_time_s[assigned] = torch.minimum(env_start[env_ids], 0.98 * length)

    if args.start_times:
        start.set_start_phase = set_start_time
    for i, k in enumerate(ids):
        mb._motion_weights[:] = 0.0
        mb._motion_weights[k] = 1.0
        env.reset(env_ids=torch.arange(i * E, (i + 1) * E, device=device))
    mb._motion_weights[:] = weights0
    obs, _ = vec.get_observations()
    origin = motion.current_frame()[2].clone()
    T = args.max_steps + 1
    rec = {key: [] for key in ("base_pos", "base_quat", "joint_pos", "ref_base_pos", "ref_base_quat", "ref_joint_pos", "link_pos", "ref_link_pos", "contact",
                               "ref_contact", "ref_time", "e_z", "e_xy", "e_foot", "e_pg")}
    if args.extra:
        rec.update({key: [] for key in ("contact_force", "contact_point", "tau", "action", "targets", "targets_valid", "ref_target", "scan", "scan_hit")})
        force_sensor, point_sensor = env.scene["acp_contact_forces"], env.scene["acp_contact_points"]
        point_ids = [point_sensor.primary_names.index(n) for n in cmd.profile.contact_links]
        critic_scanner = env.scene["critic_height_scanner"]
        joint_v = reader.joint_v
        last_action = [torch.zeros(N, env.action_manager.total_action_dim, device=device)]
    if grasp is not None:
        rec.update({key: [] for key in ("grasp_eligible", "grasp_held", "grasp_force", "grasp_anchor", "grip_pos")})
        if hasattr(grasp, "finger_q"):  # finger grasp: the command u and the mean flexion of the fingers over 1.40 rad (0 open .. 1 closed), per hand
            rec.update({key: [] for key in ("grasp_u", "finger_q")})
    gravity = torch.tensor([0.0, 0.0, -1.0], device=device).expand(N, 3)

    def record() -> None:
        f, phase, _ = motion.current_frame()
        clip = motion.clip_id[f]
        qpos = env.sim.data.qpos
        rec["base_pos"].append(qpos[:, free_q[:3]] - origin)
        rec["base_quat"].append(qpos[:, free_q[3:7]].clone())
        rec["joint_pos"].append(qpos[:, joint_q].clone())
        ref = cmd.motion_reference.reference_frame
        rec["ref_base_pos"].append(cmd.ref_base_pos_w - origin)
        rec["ref_base_quat"].append(cmd.ref_base_quat_w.clone())
        rec["ref_joint_pos"].append(ref.joint_pos[:, 0].clone() if getattr(ref, "joint_pos", None) is not None else torch.zeros_like(qpos[:, joint_q]))
        link = cmd.robot.data.body_link_pos_w[:, cmd.contact_body_ids]
        rec["link_pos"].append(link - origin[:, None])
        rec["ref_link_pos"].append(cmd.ref_link_pos_w - origin[:, None])
        rec["contact"].append(reader.contact().clone())
        rec["ref_contact"].append(motion.flag(f, phase).float())
        rec["ref_time"].append(((f - motion.clip_start[clip]).double() + phase.double()) / motion.framerate)
        d = cmd.base_pos_w - cmd.ref_base_pos_w
        rec["e_z"].append(d[:, 2].abs())
        rec["e_xy"].append(d[:, :2].norm(dim=-1))
        rec["e_foot"].append((link[:, list(FEET)] - cmd.ref_link_pos_w[:, list(FEET)]).norm(dim=-1))
        pg = quat_apply_inverse(cmd.base_quat_w, gravity)
        ref_pg = quat_apply_inverse(cmd.ref_base_quat_w, gravity)
        rec["e_pg"].append((pg - ref_pg)[:, 2].abs())
        if grasp is not None:
            rec["grasp_eligible"].append((grasp.bar_id >= 0).float())
            rec["grasp_held"].append(grasp.core.held.float())
            rec["grasp_force"].append(grasp.core.force.clone())
            rec["grasp_anchor"].append(grasp.core.anchor - origin[:, None])
            rec["grip_pos"].append(grasp.grip_pos - origin[:, None])
            if hasattr(grasp, "finger_q"):
                rec["grasp_u"].append(grasp.u.clone())
                rec["finger_q"].append(grasp.finger_q.clone())
        if args.extra:
            rec["contact_force"].append(force_sensor.data.force[:, cmd.contact_sensor_ids].clone())
            pdata = point_sensor.data
            found = pdata.found[:, point_ids] > 0
            rec["contact_point"].append(torch.where(found.unsqueeze(-1), pdata.pos[:, point_ids] - origin[:, None], torch.full_like(pdata.pos[:, point_ids], float("nan"))))
            rec["tau"].append(env.sim.data.qfrc_actuator[:, joint_v].clone())
            rec["action"].append(last_action[0].clone())
            pos_b, valid = cmd.targets(estimated=True)
            rec["targets"].append(pos_b.clone())
            rec["targets_valid"].append(valid.float())
            rec["ref_target"].append(cmd.ref_target_pos_w - origin[:, None])
            rec["scan"].append(tracker_height_scan(env, "height_scanner", 0.5).clone())
            hit = critic_scanner.data.hit_pos_w - origin[:, None]
            rec["scan_hit"].append(torch.where((critic_scanner.data.distances < 0).unsqueeze(-1), torch.full_like(hit, float("nan")), hit))

    record()
    active = torch.ones(N, dtype=torch.bool, device=device)
    last = torch.full((N,), -1, dtype=torch.long, device=device)
    fired = torch.zeros(N, len(term_names) + 2, dtype=torch.bool, device=device)
    reached = torch.zeros(N, dtype=torch.bool, device=device)
    steps = 0
    while steps < args.max_steps and bool(active.any()):
        S0 = reader.state()
        a = ref_action() if args.ref_pd else policy(obs)
        if args.extra:
            last_action[0] = a.clone()
        obs, _, _, _ = vec.step(a + noise * torch.randn_like(a) if args.ref_pd else torch.clamp(a + noise * torch.randn_like(a), -20, 20))
        steps += 1
        S1 = reader.state()
        bad = ~torch.stack([torch.isfinite(x).flatten(1).all(-1) for x in S1]).all(0)
        record()
        fall = torch.zeros(N, dtype=torch.bool, device=device)
        if args.free:
            up = quat_apply_inverse(cmd.base_quat_w, gravity)[:, 2]  # -cos(tilt from upright)
            fall = ((cmd.base_pos_w[:, 2] - origin[:, 2]) < args.fall_z) | (up > -np.cos(np.radians(args.fall_tilt)))
        done = (tm.dones | bad | fall) & active
        if done.any():
            d_ids = done.nonzero().squeeze(-1)
            failed = env.reset_terminated[d_ids] | bad[d_ids] | fall[d_ids]
            reached[d_ids] = (tm.get_term("dataset_exhausted")[d_ids] | tm.get_term("time_out")[d_ids]) & ~failed
            fired[d_ids] = torch.stack([tm.get_term(n)[d_ids] for n in term_names] + [bad[d_ids], fall[d_ids]], -1)
            last[d_ids] = steps
            active[d_ids] = False
        ended_now = (tm.dones | bad | fall).nonzero().squeeze(-1)
        if len(ended_now) > 0:  # (auto_reset is off: a finished env must be reset before the next step; it runs along, its recording past ``last`` is ignored)
            env.reset(env_ids=ended_now)
            obs, _ = vec.get_observations()
    last[active] = steps
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    arrays = {key: torch.stack(v, 1).cpu().numpy() for key, v in rec.items()}
    summary_path = os.path.join(out, f"summary_{mode_tag}.yaml")
    summary = yaml.safe_load(open(summary_path)) if os.path.exists(summary_path) else {}
    summary["_meta"] = dict(checkpoint=args.checkpoint, task=args.task, dataset=dataset, mode=mode_tag, noise=noise, thresholds=thresholds, control_dt=float(env.step_dt),
                            free=args.free, fall_z=args.fall_z, fall_tilt=args.fall_tilt, start_times=dict(zip(clips, start_times)),
                            grasp=None if grasp is None else {k: v for k, v in vars(grasp.cfg).items() if isinstance(v, (int, float, str))})
    for i in range(N):
        k, e = int(env_clip[i]), i % E
        L = int(last[i]) + 1
        tag = f"{names[k]}__{mode_tag}_e{e}"
        np.savez_compressed(os.path.join(out, tag + ".npz"), joint_names=np.array(joint_names), contact_bodies=np.array(CONTACT_BODIES), control_dt=env.step_dt,
                            **{key: v[i, :L] for key, v in arrays.items()})
        ended = [n for n, f in zip([*term_names, "nonfinite", "fall"], fired[i].tolist()) if f]
        ef = arrays["e_foot"][i, :L]
        summary[tag] = dict(clip=names[k], mode=mode_tag, episode=e, start_time=float(env_start[i]), steps=L - 1, clip_seconds=float(motion.clip_len[k] - 1) / float(motion.framerate), reached_end=bool(reached[i]),
                            unfinished=bool(active[i]), ended_by=ended, end_time=float(arrays["ref_time"][i, L - 1]), end_e_z=float(arrays["e_z"][i, L - 1]),
                            end_e_xy=float(arrays["e_xy"][i, L - 1]), end_e_foot=[float(x) for x in ef[-1]], max_e_foot=float(ef.max()), max_e_z=float(arrays["e_z"][i, :L].max()),
                            max_e_xy=float(arrays["e_xy"][i, :L].max()))
        series = {"base_pos_too_far": arrays["e_z"][i, :L], "base_xy_too_far": arrays["e_xy"][i, :L], "foot_pos_too_far": ef.max(-1), "base_pg_too_far": arrays["e_pg"][i, :L]}
        first = {}
        for n, v in series.items():
            if n in thresholds:
                t = thresholds[n].get("distance_threshold", thresholds[n].get("projected_gravity_threshold"))
                hit = np.nonzero(v[1:] > t)[0]  # (step 0 is the reset state, before the first termination check)
                first[n] = float(arrays["ref_time"][i, hit[0] + 1]) if len(hit) else None
        summary[tag]["first_exceeded_s"] = first  # reference time at which every tracking termination fires / would fire (training thresholds)
        summary[tag]["end_final_xy_ok"] = bool(arrays["e_xy"][i, L - 1] < 0.5)
        if grasp is not None:  # hold share of the steps whose reference label holds a bar, force of the holding hand, holds started / lost (per hand)
            el, he, fn = arrays["grasp_eligible"][i, :L], arrays["grasp_held"][i, :L], np.linalg.norm(arrays["grasp_force"][i, :L], axis=-1)
            starts = ((he[1:] > 0.5) & (he[:-1] < 0.5)).sum(0)
            summary[tag]["grasp"] = dict(eligible_steps=[int(x) for x in el.sum(0)], held_of_eligible=[float(x) for x in (he * el).sum(0) / np.maximum(el.sum(0), 1)],
                                         held_steps=[int(x) for x in he.sum(0)], mean_force_N=[float(x) for x in (fn * he).sum(0) / np.maximum(he.sum(0), 1)],
                                         max_force_N=[float(x) for x in fn.max(0)], holds=[int(x) for x in starts])
        print(f"{tag:70s} steps {L - 1:4d} end {'reached' if reached[i] else ','.join(ended) or 'unfinished'}  e_z {summary[tag]['end_e_z']:.2f} e_xy {summary[tag]['end_e_xy']:.2f} "
              f"e_foot {ef[-1][0]:.2f}/{ef[-1][1]:.2f}", flush=True)
    yaml.safe_dump(summary, open(summary_path, "w"), sort_keys=False)


if __name__ == "__main__":
    main()

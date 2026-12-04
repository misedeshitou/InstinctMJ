"""Instinct-RL configuration of the RP1 ACP tracking task: the G1 runner cfgs with the RP1 experiment names."""

from __future__ import annotations

import os
from dataclasses import dataclass

from instinct_mj.rl import InstinctRlActorCriticCfg, InstinctRlOnPolicyRunnerCfg, InstinctRlPpoAlgorithmCfg
from instinct_mj.tasks.acp.config.g1.rl_cfg import G1AcpStage2RunnerCfg, G1AcpTrackRunnerCfg
from instinct_mj.tasks.config.rl_utils import default_policy_critic_normalizers


@dataclass(kw_only=True)
class RP1AcpTrackRunnerCfg(G1AcpTrackRunnerCfg):
    experiment_name: str = "rp1AcpTrackV1"
    return_clip_weights: bool = True  # sample the sources in the time shares of the metadata clip weights (weight x duration, build_v23.sh), not by clip length alone


def rp1_acp_track_instinct_rl_cfg() -> RP1AcpTrackRunnerCfg:
    return RP1AcpTrackRunnerCfg()


@dataclass(kw_only=True)
class RP1AcpStage2RunnerCfg(G1AcpStage2RunnerCfg):
    experiment_name: str = "rp1AcpStage2V1"
    return_clip_weights: bool = True


def rp1_acp_stage2_instinct_rl_cfg() -> RP1AcpStage2RunnerCfg:
    return RP1AcpStage2RunnerCfg()


def rp1_acp_track_ppo_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
    """Model-free baseline of the ACP tracker (2026-12-03): PPO (instinct_rl ``OnPolicyRunner``) on the RP1 ACP tracking env, trained on the env's
    rewards (the reward terms and weights the ACP runner imagines), the policy / critic observation groups of the env; PPO settings of the
    BeyondMimic task. Without the ACP runner the episode start of the env is uniform over the clip (``EpisodeStart`` "bins" without bins)."""
    run_name = f"_GPU{os.environ['CUDA_VISIBLE_DEVICES']}" if "CUDA_VISIBLE_DEVICES" in os.environ else ""
    return InstinctRlOnPolicyRunnerCfg(
        policy=InstinctRlActorCriticCfg(class_name="ActorCritic", init_noise_std=1.0, actor_hidden_dims=(512, 256, 128), critic_hidden_dims=(512, 256, 128), activation="elu"),
        algorithm=InstinctRlPpoAlgorithmCfg(class_name="PPO", value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005, num_learning_epochs=5,
                                            num_mini_batches=4, learning_rate=1e-3, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0),
        normalizers=default_policy_critic_normalizers(),
        num_steps_per_env=24,
        max_iterations=30000,
        save_interval=500,
        log_interval=10,
        experiment_name="rp1AcpTrackPPO",
        run_name=run_name,
        resume=False,
        load_run=".*",
        policy_observation_group="policy",
        critic_observation_group="critic",
    )  # fmt: skip

"""Register Instinct Mj ACP RP1 tasks (Stages 1, 2 and 3)."""

from instinct_mj.tasks.acp.config.g1 import ACP_RUNNER_ENTRY_POINT, ACP_STAGE3_RUNNER_ENTRY_POINT
from instinct_mj.tasks.acp.env import ACP_ENV_ENTRY_POINT
from instinct_mj.tasks.registry import register_instinct_task


def rp1_acp_track_instinct_rl_cfg():
    from .rl_cfg import rp1_acp_track_instinct_rl_cfg as _cfg

    return _cfg()


def rp1_acp_track_ppo_instinct_rl_cfg():
    from .rl_cfg import rp1_acp_track_ppo_instinct_rl_cfg as _cfg

    return _cfg()


def rp1_acp_stage2_instinct_rl_cfg():
    from .rl_cfg import rp1_acp_stage2_instinct_rl_cfg as _cfg

    return _cfg()


def rp1_acp_stage3_instinct_rl_cfg():
    from .rl_stage3_cfg import rp1_acp_stage3_instinct_rl_cfg as _cfg

    return _cfg()


def _acp_track_env_cfg():
    from .acp_tracking_cfg import RP1AcpTrackV1EnvCfg

    return RP1AcpTrackV1EnvCfg()


def _acp_track_play_env_cfg():
    from .acp_tracking_cfg import RP1AcpTrackV1EnvCfg_PLAY

    return RP1AcpTrackV1EnvCfg_PLAY()


def _acp_stage2_env_cfg():
    from .acp_tracking_cfg import RP1AcpStage2V1EnvCfg

    return RP1AcpStage2V1EnvCfg()


def _acp_stage3_env_cfg():
    from .acp_stage3_cfg import RP1AcpStage3V1EnvCfg

    return RP1AcpStage3V1EnvCfg()


def _acp_stage3_play_env_cfg():
    from .acp_stage3_cfg import RP1AcpStage3V1EnvCfg_PLAY

    return RP1AcpStage3V1EnvCfg_PLAY()


# Stage 1: the tracker follows the reference contact targets.
register_instinct_task(
    task_id="Instinct-ACP-Track-RP1-v1",
    env_cfg_factory=_acp_track_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=rp1_acp_track_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

# Model-free baseline of Stage 1: PPO on the same env and rewards (no runner entry point: instinct_rl OnPolicyRunner).
register_instinct_task(
    task_id="Instinct-ACP-Track-RP1-PPO-v1",
    env_cfg_factory=_acp_track_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=rp1_acp_track_ppo_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Track-RP1-Play-v1",
    env_cfg_factory=_acp_track_play_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=rp1_acp_track_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

# Stage 2: the tracker follows the planner's contact commands, the planner trains on hindsight labels.
register_instinct_task(
    task_id="Instinct-ACP-Stage2-RP1-v1",
    env_cfg_factory=_acp_stage2_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=rp1_acp_stage2_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

# Stage 3: reference tracking + goal reaching on the procedural terrains.
register_instinct_task(
    task_id="Instinct-ACP-Stage3-RP1-v1",
    env_cfg_factory=_acp_stage3_env_cfg,
    play_env_cfg_factory=_acp_stage3_play_env_cfg,
    instinct_rl_cfg_factory=rp1_acp_stage3_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Stage3-RP1-Play-v1",
    env_cfg_factory=_acp_stage3_play_env_cfg,
    play_env_cfg_factory=_acp_stage3_play_env_cfg,
    instinct_rl_cfg_factory=rp1_acp_stage3_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_RUNNER_ENTRY_POINT,
)

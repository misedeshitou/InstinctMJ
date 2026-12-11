"""Instinct-RL configuration of the RP1 ACP Stage 3 task: the G1 Stage 3 runner cfg (``ACPStage3Runner``) with the RP1 experiment name."""

from __future__ import annotations

from dataclasses import dataclass

from instinct_mj.tasks.acp.config.g1.rl_stage3_cfg import G1AcpStage3RunnerCfg


@dataclass(kw_only=True)
class RP1AcpStage3RunnerCfg(G1AcpStage3RunnerCfg):
    """Starts from an RP1 Stage 2 checkpoint (``--agent.load-run <abs run dir> --agent.load-checkpoint model_<it>.pt``)."""

    experiment_name: str = "rp1AcpStage3V1"
    return_clip_weights: bool = True  # as RP1 Stages 1 / 2: the reset bins of the reference envs (``ACP_S3_REF_START=bins``) start from the metadata clip weights (weight x duration)


def rp1_acp_stage3_instinct_rl_cfg() -> RP1AcpStage3RunnerCfg:
    return RP1AcpStage3RunnerCfg()

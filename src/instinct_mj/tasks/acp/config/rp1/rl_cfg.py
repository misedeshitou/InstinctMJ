"""Instinct-RL configuration of the RP1 ACP tracking task: the G1 runner cfgs with the RP1 experiment names."""

from __future__ import annotations

from dataclasses import dataclass

from instinct_mj.tasks.acp.config.g1.rl_cfg import G1AcpStage2RunnerCfg, G1AcpTrackRunnerCfg


@dataclass(kw_only=True)
class RP1AcpTrackRunnerCfg(G1AcpTrackRunnerCfg):
    experiment_name: str = "rp1AcpTrackV1"
    return_clip_weights: bool = True  # sample the sources in the shares of the metadata clip weights (merge_datasets.py), not by clip length


def rp1_acp_track_instinct_rl_cfg() -> RP1AcpTrackRunnerCfg:
    return RP1AcpTrackRunnerCfg()


@dataclass(kw_only=True)
class RP1AcpStage2RunnerCfg(G1AcpStage2RunnerCfg):
    experiment_name: str = "rp1AcpStage2V1"
    return_clip_weights: bool = True


def rp1_acp_stage2_instinct_rl_cfg() -> RP1AcpStage2RunnerCfg:
    return RP1AcpStage2RunnerCfg()

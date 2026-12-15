"""Instinct-RL configuration of the G1 ACP Stage 3 task (SuperMimic ``ACPStage3Runner``)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from instinct_mj.rl.acp.stage3_config import ACPStage3Cfg

from .rl_cfg import G1AcpTrackRunnerCfg


@dataclass(kw_only=True)
class G1AcpStage3RunnerCfg(G1AcpTrackRunnerCfg, ACPStage3Cfg):
    """Stage 3: reference tracking + goal reaching with the planner throughout (eta_obs = eta_rew = 1, paper "Stage 3 uses predicted
    contacts throughout"), the planner keeps training on the partitioned replay. Starts from a Stage 2 checkpoint (``--agent.load-run <abs
    run dir> --agent.load-checkpoint model_<it>.pt``: actor, normalizer, world model, critic Vm, planner) and counts its
    iterations from 0."""

    experiment_name: str = "g1AcpStage3V1"
    contact_source: str = "planner"
    train_planner: bool = True
    restart_iteration: bool = True
    planner_updates_per_iter: int = 1  # one planner optimizer step per iteration, as Stage 2
    wm_only_iters: int = 0  # the world model comes from Stage 2 (it keeps training on all data)
    lazy_exact_heightmap: bool = False  # Stage 3 keeps the eager auxiliary heightmap (the global default is True)
    # 2026-12-12 (user): the S3ARM-EO75 settings are the Stage 3 default: reference envs keep the reference command w.p. 0.25 (EO75) and the
    # planner trains in bursts (5 kept episodes per goal tile, 200 steps, >= 200 iterations apart, half of every batch new, <= 5 passes)
    eta_obs_max: float = 0.75
    planner_burst_episodes: int = 5
    # 2026-12-15 (user): the Stage 3 of SCAN-G1-S3D3K is the default: 8000 iterations from the Stage 2 m10000, the planner replay of the
    # Stage 2 run restored (``replay_<it>_planner.pt`` beside the loaded checkpoint), planner bursts from 3000 (the controller alone before),
    # command labels on the reference episodes (goal episodes: hindsight), a checkpoint every 500, the replays saved at the end (a resume
    # restores them the same way).
    max_iterations: int = 8000
    save_interval: int = 500
    planner_update_start_iter: int = 3000
    planner_label_source: str = "command"
    planner_replay_init: str = "auto"
    transition_replay_init: str = "auto"
    save_replays_on_finish: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "stage3" + (f"_GPU{os.environ['CUDA_VISIBLE_DEVICES']}" if "CUDA_VISIBLE_DEVICES" in os.environ else "")


def g1_acp_stage3_instinct_rl_cfg() -> G1AcpStage3RunnerCfg:
    return G1AcpStage3RunnerCfg()

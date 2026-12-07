"""RP1 Stage-3 environment of ACP on the G1 robot (branch ``acp_origin_reconstruct_g1``): the G1 Stage 3 (``config/g1/acp_stage3_cfg.py``) with the
RP1 training settings (``acp_tracking_cfg.apply_rp1_terms``, the evaluation terminations of the reference envs), the G1 robot and the G1 motion dataset
(``acp_tracking_cfg.MOTION_FOLDER``)."""

from dataclasses import dataclass, field

from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.tasks.acp.acp_env_cfg as acp_cfg
from instinct_mj.rl.acp.robot_profile import G1
from instinct_mj.tasks.acp.acp_stage3_env_cfg import AcpStage3EnvCfg, AcpStage3SceneCfg, apply_stage3_eval_terminations
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import _set_motion_terrain

from .acp_tracking_cfg import apply_rp1_terms, make_scene_cfg


@dataclass(kw_only=True)
class RP1AcpStage3V1EnvCfg(AcpStage3EnvCfg):
    """Stage 3 (``Instinct-ACP-Stage3-RP1-v1``): ``G1AcpStage3V1EnvCfg`` with the RP1 training settings. ``goal_env_fraction`` of the envs reach goals
    on the procedural terrains, the rest tracks the reference motions from phase 0. The goal base height (``goal_terrains.BASE_STAND_HEIGHT`` 0.78 m)
    equals the G1 spawn height of ``G1_CFG``."""

    scene: AcpStage3SceneCfg = field(default_factory=lambda: make_scene_cfg(AcpStage3SceneCfg, num_envs=2048))
    robot_profile: str = G1.name
    simplified_collision: bool = True
    """As ``G1AcpStage3V1EnvCfg`` (analytic collision primitives for the upper body, sidecar labels not relabelled)."""
    eval_terminations: bool = field(default_factory=acp_cfg.eval_terminations_from_env)
    """``ACP_EVAL_TERMS`` (default on), as Stages 1 / 2: the reference envs fail on a fall, pelvis xy or height > 1.0 m or xy >= 0.5 m / height >= 0.25 m at the clip end
    (``apply_stage3_eval_terminations``); the goal envs keep their own terminations."""
    run_name: str = "rp1AcpStage3V1"

    def __post_init__(self):
        apply_rp1_terms(self)
        if self.eval_terminations:
            apply_stage3_eval_terminations(self)
        _set_motion_terrain(self)


@dataclass(kw_only=True)
class RP1AcpStage3V1EnvCfg_PLAY(RP1AcpStage3V1EnvCfg):
    """Evaluation: one goal-reaching env, no domain randomization / observation noise / action delay; the camera follows the torso."""

    scene: AcpStage3SceneCfg = field(default_factory=lambda: make_scene_cfg(AcpStage3SceneCfg, num_envs=1, env_spacing=2.5, num_tiles=1))
    run_name: str = "rp1AcpStage3V1_play"
    viewer: ViewerConfig = field(
        default_factory=lambda: ViewerConfig(
            lookat=(0.0, 0.0, 0.0), distance=3.0, elevation=-15.0, azimuth=90.0,
            origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name=G1.torso_link,
        )
    )  # fmt: skip

    def __post_init__(self):
        super().__post_init__()
        self.disable_randomization()
        self.commands[acp_cfg.GOAL_COMMAND].goal_env_fraction = 1.0
        for actuator in self.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0

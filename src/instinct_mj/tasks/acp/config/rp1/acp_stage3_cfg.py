"""RP1 Stage-3 environment of ACP: the G1 Stage 3 (``config/g1/acp_stage3_cfg.py``) with the RP1 robot, its link names and limits
(``acp_tracking_cfg.apply_rp1_terms``) and the RP1 motion dataset (``acp_tracking_cfg.MOTION_FOLDER``)."""

from dataclasses import dataclass, field

from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.tasks.acp.acp_env_cfg as acp_cfg
from instinct_mj.rl.acp.robot_profile import RP1
from instinct_mj.tasks.acp.acp_stage3_env_cfg import AcpStage3EnvCfg, AcpStage3SceneCfg, apply_stage3_eval_terminations
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import _set_motion_terrain

from instinct_mj.tasks.acp.grasp import FingerGraspCfg, GraspCfg, PolicyGraspCfg, apply_finger_grasp, apply_policy_grasp

from .acp_tracking_cfg import apply_rp1_terms, make_scene_cfg, rp1_grasp_cfg


@dataclass(kw_only=True)
class RP1AcpStage3V1EnvCfg(AcpStage3EnvCfg):
    """Stage 3 on RP1 (``Instinct-ACP-Stage3-RP1-v1``): ``G1AcpStage3V1EnvCfg`` with the RP1 robot. ``goal_env_fraction`` of the envs reach goals on
    the procedural terrains, the rest tracks the RP1 reference motions from phase 0. The RP1 collision geometry is capsules only, so there is no
    simplified-collision switch. The goal base height (``goal_terrains.BASE_STAND_HEIGHT`` 0.78 m) equals the RP1 spawn height of ``RP1_CFG``."""

    scene: AcpStage3SceneCfg = field(default_factory=lambda: make_scene_cfg(AcpStage3SceneCfg, num_envs=2048))
    robot_profile: str = RP1.name
    grasp: GraspCfg | None = field(default_factory=rp1_grasp_cfg)
    """The hand grasp (``ACP_GRASP``, default ``policy``: the policy closes / opens the hands; the reference envs can hold the bars of their clip's terrain,
    the goal-reaching envs on a ladder tile the rungs / rails of the tile, ``GraspCfg.goal_bar_types``)."""
    eval_terminations: bool = field(default_factory=acp_cfg.eval_terminations_from_env)
    """``ACP_EVAL_TERMS`` (default on), as Stages 1 / 2: the reference envs fail on a fall, pelvis xy or height > 1.0 m or xy >= 0.5 m / height >= 0.25 m at the clip end
    (``apply_stage3_eval_terminations``); the goal envs keep their own terminations."""
    run_name: str = "rp1AcpStage3V1"

    def __post_init__(self):
        apply_rp1_terms(self)
        if self.eval_terminations:
            apply_stage3_eval_terminations(self)
        _set_motion_terrain(self)
        if isinstance(self.grasp, FingerGraspCfg):
            apply_finger_grasp(self)
        if isinstance(self.grasp, PolicyGraspCfg):
            apply_policy_grasp(self, stage3=True)


@dataclass(kw_only=True)
class RP1AcpStage3V1EnvCfg_PLAY(RP1AcpStage3V1EnvCfg):
    """Evaluation: one goal-reaching env, no domain randomization / observation noise / action delay; the camera follows the torso."""

    scene: AcpStage3SceneCfg = field(default_factory=lambda: make_scene_cfg(AcpStage3SceneCfg, num_envs=1, env_spacing=2.5, num_tiles=1))
    run_name: str = "rp1AcpStage3V1_play"
    viewer: ViewerConfig = field(
        default_factory=lambda: ViewerConfig(
            lookat=(0.0, 0.0, 0.0), distance=3.0, elevation=-15.0, azimuth=90.0,
            origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name=RP1.torso_link,
        )
    )  # fmt: skip

    def __post_init__(self):
        super().__post_init__()
        self.disable_randomization()
        self.commands[acp_cfg.GOAL_COMMAND].goal_env_fraction = 1.0
        for actuator in self.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0

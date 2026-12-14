"""The RP1 ACP tracking task with the G1 robot (branch ``acp_origin_reconstruct_g1``, 2026-12-07): the training settings of the RP1 tasks (26 s
episodes, the ``ACP_EVAL_TERMS`` / ``ACP_STAGE1_TERMS`` terminations, ``foot_pos_too_far`` in the pelvis frame, the clip-weight sampling of the runner)
on the robot and dataset of the G1 task (``config/g1/acp_tracking_cfg.py``): the ACP playground G1 (23 DoF, wrists welded, simplified collision as the
G1 v1 default), its PD gains, default pose, action joints, velocity limits and link names (``rl/acp/robot_profile.G1``), and the G1 motion dataset."""

import os
from copy import deepcopy
from dataclasses import dataclass, field

from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.tasks.acp.acp_env_cfg as acp_cfg
import instinct_mj.tasks.acp.scene_cfg as scene_cfg
from instinct_mj.motion_reference.motion_reference_cfg import MotionReferenceManagerCfg
from instinct_mj.rl.acp.robot_profile import G1
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import ACP_G1_MJCF_PATH, G1_CFG, _set_motion_terrain, apply_simplified_collision
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import TerrainMotionCfg as _G1TerrainMotionCfg

# NOTE: Change this if your local G1 ACP motion dataset lives elsewhere. acp_origin_reconstruct_g1_v2 (2026-12-07, docs/datasets/g1_mix.md): 9
# categories of the ACP G1 23-DoF pack (295 clips, 285 terrains, 50 Hz), clip weights by time share stairs : climbing : steps : stepping_stones :
# gaps : balance_beams : ground_recovery : walking_running : ladder_climbing = 1 : 1.5 : 1 : 2 : 1.2 : 2 : 1.5 : 0.5 : 2.5 (``merge_datasets
# --categories``, the runner's ``return_clip_weights``). Master copy on 5090D-17 /data/miku/datasets/acp/. v1 = the same without ladder_climbing;
# the whole pack (863 clips) was ``~/Datasets/acp/acp_motions_g1_parkour_v1``. ``ACP_DATASET`` overrides it (``motion_folder``).
# 2026-12-07 dataset layout (docs/datasets/README.md on acp_origin_reconstruct): acp_origin_reconstruct_g1_v2 = sets/g1_main/v2 (same files),
# v1 = _archive/sets/g1_main/v1. v3 (12-08) = v2 with the knee contact labels of the 45 stairs clips cleared (they rammed the riser).
# v4 (12-08) = v3 with only the 12 BONES-SEED clips kept in stairs (weights rescaled to keep the stairs time share).
# v5 (12-08) = v4 trimmed: climbing climb_*/forward_walk* only, beams 01-03 only, stepping_stones with Stage 1 success > 0,
# no steps / walking_running (120 clips). v3 / v4 are retired (_archive/).
# v6 (12-08) = v5 with ladder_climbing = the 7 clips with Stage 1 strict successes (117 clips).
# v7 (12-08) = v6 with balance_beams = beam_01/02/03/06, all widened to 0.17 m (118 clips).
# v8 (12-10) = v7 cut to the clips the user picked (ladder 4, beams 3 with 0.5 s of standing, climbing 5 with climb_76_00 / climb_94_00 at 7 s,
# stairs 4, ground_recovery 3, stepping_stones 9, gaps 39) + walking (2 LAFAN1 stand-walk-stand clips on flat ground, 6 %), frame-0 contacts
# filled; ladder -> stairs 4 points of time share (69 clips).
# v9 (12-10) = v8 with the walking clips starting 0.5 s before the walk and climb_58_00 (1.7 s pause on the box) replaced by
# climb_58_02 (69 clips).
# v10 (12-14) = v9 + each of the 9 stepping-stone clips again over three other pits, one in each of 0.5-0.8 / 0.8-1.2 / 1.2-1.5 m (27 different
# depths; same motion / contacts, stepping-stone weights / 4, same time share) (96 clips).
MOTION_FOLDER = "~/Datasets/sets/g1_main/v10"


def motion_folder() -> str:
    """The motion dataset of the task: ``ACP_DATASET`` if set (for this process only, e.g. a split of ``scripts/acp/split_holdout.py``),
    else ``MOTION_FOLDER``. Read when the config is built (the module-level ``motion_reference_cfg`` at import)."""
    return os.path.expanduser(os.environ.get("ACP_DATASET") or MOTION_FOLDER)


# The robot is the G1 of the G1 task (``G1_CFG``: the authors' deploy PD gains, the G1 default pose, 23 controlled joints = ``acp_cfg.ACTION_JOINT_NAMES``,
# the G1 velocity limits of ``acp_cfg.make_rewards``); ``ACP_G1_MJCF_PATH`` is the kinematics of the motion reference.


@dataclass(kw_only=True)
class TerrainMotionCfg(_G1TerrainMotionCfg):
    path: object = field(default_factory=lambda: motion_folder())

    metadata_yaml: object = field(default_factory=lambda: os.path.join(motion_folder(), "metadata.yaml"))


motion_reference_cfg = MotionReferenceManagerCfg(
    name="motion_reference",
    entity_name="robot",
    robot_model_path=ACP_G1_MJCF_PATH,
    # the nine contact links (CONTACT_BODIES order) first, then the other SuperMimic tracked bodies (the G1 task's 14 bodies)
    link_of_interests=list(G1.tracked_links),
    symmetric_augmentation_link_mapping=None,
    symmetric_augmentation_joint_mapping=None,
    symmetric_augmentation_joint_reverse_buf=None,
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=1,
    data_start_from="current_time",
    visualizing_robot_offset=(2.0, 0.0, 0.0),
    visualizing_robot_from="reference_frame",
    visualizing_marker_types=["links"],
    motion_buffers={
        "TerrainMotion": TerrainMotionCfg(),
    },
    mp_split_method="None",
)


def make_scene_cfg(scene_class: type, *, num_envs: int, env_spacing: float = 4.0, num_tiles: int = scene_cfg.NUM_TILES_PER_DATASET_TERRAIN):
    """The scene: the G1 robot, the ACP sensors on the G1 links with the motion reference of ``MOTION_FOLDER``, the terrain of ``scene_cfg.make_acp_terrain``."""
    return scene_class(
        num_envs=num_envs,
        env_spacing=env_spacing,
        entities={"robot": deepcopy(G1_CFG)},
        sensors=scene_cfg.make_acp_scene_sensors(motion_reference=deepcopy(motion_reference_cfg), profile=G1),
        terrain=scene_cfg.make_acp_terrain(num_tiles),
    )


def apply_rp1_terms(cfg: acp_cfg.AcpTrackEnvCfg) -> None:
    """The settings the RP1 tasks add to the ``acp_env_cfg.make_*`` terms, on the G1 robot. The robot-specific terms (action / observed joints,
    velocity limits, torso, contact violation, reset guard) keep the G1 defaults of ``make_*``; the collision model is the G1 v1 default
    (``simplified_collision``: analytic primitives, the mesh-labelled sidecars accepted, as ``G1AcpTrackV1EnvCfg``)."""
    cfg.robot_profile = G1.name
    if getattr(cfg, "simplified_collision", False):
        apply_simplified_collision(cfg)
        cfg.commands[acp_cfg.CONTACTS_COMMAND].allow_label_collision_mismatch = True
    # foot_pos_too_far in the pelvis yaw frame (0.5 m): in the world frame the pelvis lag (0.1-0.3 s) and the heading drift (~54 % of the error) end
    # most LAFAN episodes although the legs track (only 9 % of the triggers exceed 0.5 m relative to the pelvis; scripts/acp/foot_error.py);
    # base_xy_too_far (0.5 m) still ends the episodes that lose the reference globally
    cfg.terminations["foot_pos_too_far"].params["frame"] = "pelvis"


@dataclass(kw_only=True)
class RP1AcpTrackV1EnvCfg(acp_cfg.AcpTrackEnvCfg):
    """Stage 1 (``Instinct-ACP-Track-RP1-v1``): the RP1 training settings on the G1 robot and dataset (module docstring)."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=4096))
    robot_profile: str = G1.name
    simplified_collision: bool = True
    """As ``G1AcpTrackV1EnvCfg``: the upper body as analytic primitives, the sidecar labels not relabelled; False = the authors' meshes."""
    episode_length_s: float = 26.0
    """26 s (10 s until 2026-12-02), as Stage 2: the episodes start at a 1 s reset bin anywhere in the clip (``ReturnBins``), so 10 s covered
    every part of a clip but never tracked more than 10 s in one go; with 26 s an episode can run on to the clip end of the longest clips
    (ladder_v5, 19.8-24.5 s: from the walk-up over the rungs to the step-over onto the platform)."""
    commands: dict = field(default_factory=lambda: acp_cfg.make_commands(require_full_clip=False))
    eval_terminations: bool = field(default_factory=acp_cfg.eval_terminations_from_env)
    """The terminations are the robust evaluation's success test: fall, pelvis xy or height > 1.0 m, xy >= 0.5 m or height >= 0.25 m at the clip end (``ACP_EVAL_TERMS``, on by default; 0 = the tracking terminations; the height
    since 2026-12-02, ``ACP_EVAL_Z=0`` drops it,
    ``acp_cfg.apply_eval_terminations``). Stage 2 inherits it and Stage 3 applies it to its reference envs (2026-12-02: one failure definition in all three stages)."""
    stage1_terms: bool = field(default_factory=acp_cfg.stage1_terminations_from_env)
    """Stage 1 only (2026-12-04, ``ACP_STAGE1_TERMS``, on by default; Stage 2 sets it off, Stage 3 never reads it): with ``eval_terminations`` the terminations are the
    colleague's PartyMimic ones (``acp_cfg.apply_stage1_terminations``: height 0.25 m, tilt 0.8, pelvis xy 0.5 m) instead of the robust evaluation's failure set."""
    run_name: str = "rp1AcpTrackV1"

    def __post_init__(self):
        apply_rp1_terms(self)
        if self.eval_terminations:
            if self.stage1_terms:
                acp_cfg.apply_stage1_terminations(self)
            else:
                acp_cfg.apply_eval_terminations(self)
        _set_motion_terrain(self)


@dataclass(kw_only=True)
class RP1AcpStage2V1EnvCfg(RP1AcpTrackV1EnvCfg):
    """Stage 2 (``Instinct-ACP-Stage2-RP1-v1``): Stage 1 with 2048 envs (the same 26 s episode cap). The terminations are Stage 1's
    (``eval_terminations`` from ``ACP_EVAL_TERMS``, inherited; until 2026-12-02 Stage 2 forced the tracking terminations)."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=2048))
    stage1_terms: bool = False
    """Stage 2 fails as Stage 3 and the robust evaluation (``apply_eval_terminations``), not as Stage 1 (``ACP_STAGE1_TERMS`` is not read)."""
    episode_length_s: float = 26.0
    """26 s (20 s until 2026-12-02): the planner learns from episodes that start in the first 10 % of a clip and reach 90 % of it
    (``hindsight.episode_success_reference``); the longest v14 clips (ladder, up to 24.5 s; 25 clips > 20 s) need 22.1 s for that. The planner
    record follows the cap (``ACPRunner.planner_record_steps``: min(cap, longest clip + 1) steps)."""
    run_name: str = "rp1AcpStage2V1"


@dataclass(kw_only=True)
class RP1AcpTrackV1EnvCfg_PLAY(RP1AcpTrackV1EnvCfg):
    """Evaluation, as ``G1AcpTrackV1EnvCfg_PLAY``."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=1, env_spacing=2.5))

    # the camera follows the torso (the G1 play cfg looks at the world origin, away from the robot on the motion tile); side view
    viewer: ViewerConfig = field(
        default_factory=lambda: ViewerConfig(
            lookat=(0.0, 0.0, 0.0),
            distance=3.0,
            elevation=-15.0,
            azimuth=90.0,
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=G1.torso_link,
        )
    )

    episode_length_s: float = 120.0
    run_name: str = "rp1AcpTrackV1_play"

    def __post_init__(self):
        super().__post_init__()
        self.disable_randomization()
        self.curriculum["episode_start"].params["mode"] = "start"
        for actuator in self.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0
        self.events["reset_robot"].params["randomize_velocity_range"] = {}

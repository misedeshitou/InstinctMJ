"""Stage-3 environment of ACP: reference tracking mixed with goal reaching on procedural terrains (paper Fig. 3, Table 3 Stage-3 column).

A fixed fraction of the envs follows a reference motion on the reference-anchored terrains (the Stage 2 setup, initial phase 0) and the rest
reaches goals on the procedural terrains of ``goal_terrains.py`` (10 difficulty levels per terrain type, success-gated promotion). The
mimic tracking terms are masked to the reference envs, the goal terms (``move2goal``, ``standatgoal`` and the goal style terms) to the goal
envs; the reference-contact terms are disabled and ``track_planned_contact`` keeps its weight 1.5 (the planner targets are supplied by the
runner). ``arm_posture`` (ACP-unspecified, default on, ``ACP_ARM_POSTURE``) holds the free arms of the goal envs near the default pose.
Values the paper does not give are marked ``# ACP-unspecified``.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field

import os

import numpy as np
from mjlab.managers import CurriculumTermCfg, EventTermCfg
from mjlab.managers import RewardTermCfg as RewTermCfg
from mjlab.managers import SceneEntityCfg
from mjlab.managers import TerminationTermCfg as DoneTermCfg

import instinct_mj.tasks.acp.acp_env_cfg as acp_cfg
import instinct_mj.tasks.acp.mdp as acp_mdp
from instinct_mj.managers import MultiRewardCfg
from instinct_mj.tasks.acp.goal_terrains import GoalArena, GoalArenaCfg
from instinct_mj.tasks.acp.mdp import goal as goal_mdp
from instinct_mj.tasks.acp.scene_cfg import AcpSceneCfg, _edit_acp_scene_spec
from instinct_mj.tasks.acp.terrain_layout import grid_bounds


@dataclass(kw_only=True)
class AcpStage3SceneCfg(AcpSceneCfg):
    """ACP scene with the arena of procedural goal-reaching terrains added to the terrain body, beside the motion-matched reference tiles.

    The arena is placed from the actual reference tile grid (``terrain_layout.grid_bounds`` of the terrain generator's final tile count and size, read when the
    layout is used), so the simulated geometry, the arena tables (spawn / goal), and the analytic height maps (built from the compiled model) share one layout."""

    arena_cfg: GoalArenaCfg = field(default_factory=GoalArenaCfg)
    # ``self.arena`` (a ``GoalArena``) is built in ``__post_init__`` and deliberately not a dataclass field: the command-line parser would rebuild a field
    # from the signature of ``GoalArena`` and lose the link to the reference tile grid.

    def __post_init__(self):
        super().__post_init__()
        self.arena = GoalArena(self.arena_cfg, reference_bounds=self.reference_bounds)
        self.spec_fn = self.edit_spec

    def reference_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) xy rectangle of the reference tile grid."""
        generator = self.terrain.terrain_generator
        if generator.num_rows <= 0:
            raise ValueError("The reference terrain has no tile count yet (the task cfg resolves it from the dataset).")
        return grid_bounds(generator.num_rows * generator.num_cols, tuple(generator.size))

    def edit_spec(self, spec) -> None:
        self.arena.add_to_spec(spec)  # before the terrain edits (friction, geom group of the ray-cast sensors)
        _edit_acp_scene_spec(spec)


def make_stage3_commands() -> dict:
    return {
        acp_cfg.CONTACTS_COMMAND: acp_cfg.reference_contacts_cfg(),
        acp_cfg.GOAL_COMMAND: goal_mdp.AcpStage3GoalCommandCfg(),
    }


def make_stage3_rewards() -> dict[str, RewTermCfg]:
    """Paper Table 3, Stage 3: the reference tracking terms of ``acp_cfg.make_rewards`` (the same definition as Stages 1 / 2, incl. the SuperMimic
    body terms) on the reference envs, the three reference-contact terms disabled (``1 - eta_rew = 0``; ``track_body_pos_anchor`` fades with them
    in the runner, ``ACPMDP.weights``), ``track_planned_contact`` 1.5 (evaluated against the reference targets by the env, the runner's reward
    uses the planner targets), the goal terms on the goal envs and the goal style terms."""
    rewards = acp_cfg.make_rewards()
    for name, func in (
        ("track_base_pos", goal_mdp.track_base_pos_ref), ("track_base_vel", goal_mdp.track_base_vel_ref),
        ("track_joint_pos", goal_mdp.track_joint_pos_ref), ("track_joint_vel", goal_mdp.track_joint_vel_ref),
        ("track_contact_label", goal_mdp.track_contact_label_ref), ("track_contact_pos_base", goal_mdp.track_contact_pos_base_ref),
        ("track_contact_pos_global", goal_mdp.track_contact_pos_global_ref), ("track_planned_contact", goal_mdp.track_planned_contact_ref),
        ("track_contact_target", goal_mdp.track_contact_target_ref),
        ("track_body_pos_anchor", goal_mdp.track_body_pos_anchor_ref), ("track_body_ori", goal_mdp.track_body_ori_ref),
        ("track_body_lin_vel", goal_mdp.track_body_lin_vel_ref), ("track_body_ang_vel", goal_mdp.track_body_ang_vel_ref),
    ):  # fmt: skip
        if name in rewards:  # (plan B ``ACP_CONTACT_TERMS=commanded``: no track_contact_target)
            rewards[name].func = func
    from instinct_mj.tasks.acp import planb

    for name in ("track_contact_label", "track_contact_pos_base", "track_contact_pos_global", "track_contact_target"):
        if name in rewards and not (name == "track_contact_label" and planb.label_keep(default=True)):  # (``ACP_LABEL_KEEP``, Stage 3 default on: the reference labels keep their weight)
            rewards[name].weight = 0.0
    # plan B: the commanded-contact terms replace the planned-contact term (the runner evaluates them with the planner targets on every row)
    rewards["track_planned_contact"].weight = 0.0 if "commanded_contact_label" in rewards else 1.5
    # 2026-12-12 (user): Stage 3 options of the commanded-contact terms, default on with the plan-B commanded terms (``planb.S3_DEFAULTS``): arm body weight / sigma / clip (``ACP_S3_ARM_CMD``), the label
    # without the off-target penalty (``ACP_S3_LABEL_NONEG``), the missed-arm-contact penalty (``ACP_S3_MISS``); recorded in params/env.yaml
    arm, noneg, miss = planb.s3_arm_cmd(), planb.s3_label_noneg(), planb.s3_miss()
    if arm is not None or noneg or miss is not None:
        if "commanded_contact_label" not in rewards:
            raise ValueError("ACP_S3_ARM_CMD / ACP_S3_LABEL_NONEG / ACP_S3_MISS need the plan-B commanded-contact terms (ACP_PLANB)")
        extra = {**(arm or {}), "label_noneg": noneg, **({"miss_move": miss[1]} if miss is not None and miss[1] is not None else {})}
        for name in planb.COMMANDED_WEIGHTS:
            rewards[name].params.update(extra)
        if miss is not None:  # (the env reward is weight x value x dt: a weight of -penalty / dt costs <penalty> per missed contact)
            dt = 0.02  # (policy step: AcpTrackEnvCfg.decimation 4 x 0.005 s)
            rewards["commanded_contact_miss"] = RewTermCfg(func=acp_mdp.commanded_contact_miss, weight=-miss[0] / dt,
                                                           params=dict(rewards["commanded_contact_label"].params, foot_miss=planb.s3_foot_miss()))
            # (``foot_miss``: ``ACP_S3_FOOT_MISS``, 2026-12-12 user, recorded in params/env.yaml: missed footholds on the GoalTile.foot_miss tiles count too)
    rewards.update({
        "move2goal": RewTermCfg(func=goal_mdp.move2goal, weight=40.0, params={"radius": 0.5, "min_speed": 0.1, "z_speed": 0.1,
                                                                              "z_tolerance": 0.2, "stair_speed_cap": 0.8, "speed_cap": 2.0}),
        "standatgoal": RewTermCfg(func=goal_mdp.standatgoal, weight=20.0, params={
            "force_threshold": 1.0, "radius": 0.5, "z_tolerance": 0.2, "heading_tolerance": 0.5,
            "asset_cfg": SceneEntityCfg("robot", joint_names=acp_cfg.ACTION_JOINT_NAMES)}),
        "flat_orientation": RewTermCfg(func=goal_mdp.flat_orientation, weight=-10.0),
        "stumbling": RewTermCfg(func=goal_mdp.stumbling, weight=-10.0),
        "slippage": RewTermCfg(func=goal_mdp.slippage, weight=-10.0, params={"force_threshold": 1.0, "min_contact_time": 0.026, "max_speed": 0.5}),
        "ang_vel_xy": RewTermCfg(func=goal_mdp.ang_vel_xy, weight=-0.1),
        # ACP-unspecified (2026-12-03): the arms of the goal envs held near the default pose unless the elbow / hand is in contact or has a planner target
        # (``ACP_ARM_POSTURE``: the weight, 0 / off disables)
        "arm_posture": RewTermCfg(func=goal_mdp.arm_posture, weight=goal_mdp.arm_posture_weight(), params={"force_threshold": 1.0}),
        # 2026-12-05: 3D progress toward the goal on every goal terrain (``move2goal`` keeps its horizontal term); the vertical component gives
        # ladders / stairs a gradient where the horizontal one is blind (``ACP_S3_PROGRESS``: the weight, 0 / off disables;
        # ``ACP_S3_PROGRESS_GAMMA``: default 1 = the plain progress difference, 0.99 = the first, potential-shaping form)
        "goal_progress": RewTermCfg(func=goal_mdp.goal_progress, weight=goal_mdp.progress_weight(),
                                    params={"command_name": acp_cfg.GOAL_COMMAND, "gamma": goal_mdp.progress_gamma()}),
    })  # fmt: skip
    # 2026-12-10: dead-zone joint-speed penalty of the goal envs (yzq's ``--w_qdx``; ``ACP_S3_QDX=<weight>[,<qd_soft>]``, default 10,8 since 2026-12-11; 0 / off: no term)
    qdx_w, qdx_soft = goal_mdp.qd_excess_cfg()
    if qdx_w > 0:
        rewards["qd_excess"] = RewTermCfg(func=goal_mdp.qd_excess, weight=-qdx_w, params={
            "command_name": acp_cfg.GOAL_COMMAND, "qd_soft": qdx_soft, "knee": goal_mdp.QD_EXCESS_KNEE,
            "asset_cfg": SceneEntityCfg("robot", joint_names=acp_cfg.ACTION_JOINT_NAMES)})
    return rewards


def make_stage3_events() -> dict[str, EventTermCfg]:
    """The Stage 2 events with the reference reset restricted to the reference envs and the goal-env reset (tile, spawn, goal) after it."""
    events = acp_cfg.make_events()
    out: dict[str, EventTermCfg] = {}
    for name, event in events.items():
        if name == "reset_robot":
            event = EventTermCfg(func=goal_mdp.reset_reference_envs, mode="reset", params={**event.params, "command_name": acp_cfg.GOAL_COMMAND})
            out[name] = event
            out["reset_goal"] = EventTermCfg(func=goal_mdp.reset_goal_envs, mode="reset", params={"command_name": acp_cfg.GOAL_COMMAND, "asset_cfg": SceneEntityCfg("robot")})
        else:
            out[name] = event
    return out


def s3_ref_start_mode() -> str:
    """``ACP_S3_REF_START``: episode start of the Stage 3 reference envs. "bins" (default since 2026-12-11, user): the reset bins of Stage 2 (``ReturnBins``,
    any phase of the clip, focused on the low-return bins, the clip-weight prior), fed by the reference envs only. "start": phase 0 (the paper setup and the
    default before): the S2EXP-G1 runs lost the ladder with it -- the same S2 controller ended .90 of its ladder reference episodes at S3 it 20 (S2 .52),
    so the climbing phases were hardly reached and the tracker forgot them (ladder clip success 1.0 -> 0 by S3 it 3000 with reference targets)."""
    mode = os.environ.get("ACP_S3_REF_START", "bins").strip().lower() or "bins"
    if mode not in ("bins", "start"):
        raise ValueError(f"ACP_S3_REF_START must be 'bins' or 'start' (got {mode!r})")
    return mode


def make_stage3_curriculum() -> dict[str, CurriculumTermCfg]:
    """Episode start of the reference envs (``s3_ref_start_mode``: the Stage 2 reset bins by default, "start" = phase 0) and the terrain curriculum of the goal
    envs (with the retention replay of the learned tiles: 20 % of the episodes of a promoted goal env run on a level below its highest one, ``ACP_S3_RETENTION``
    overrides)."""
    curriculum = acp_cfg.make_curriculum()
    curriculum[acp_cfg.CURRICULUM_NAME].params["mode"] = s3_ref_start_mode()
    curriculum["goal_terrain"] = CurriculumTermCfg(
        func=goal_mdp.GoalTerrainCurriculum,
        params={"command_name": acp_cfg.GOAL_COMMAND, "ema_weight": 0.2, "promote_ema": 0.5, "promote_distance": 0.5, "demote_distance": 1.0,
                "retention_prob": 0.2, "terrain_adapt": "on"},  # ACP-unspecified: adaptive terrain allocation (ACP_S3_TERRAIN_ADAPT)  # ACP-unspecified: retention replay of the learned tiles (``GoalTerrainCurriculum``)
    )
    return curriculum


def make_stage3_terminations() -> dict[str, DoneTermCfg]:
    """The v1 reference terminations (``acp_cfg.make_terminations``) masked to the reference envs; goal envs: the ``goal_episode_s`` (20 s) time-out, the fall and the
    episode cap (``time_out``, 120 s, never reached by them). ``contact_violation`` and ``illegal_reset_contact`` are masked too: the get-up tiles
    start lying, torso and pelvis on the floor, and the goal rows of the imagination end on the fall only (``goal_termination``)."""
    terminations = acp_cfg.make_terminations()
    terminations["dataset_exhausted"].func = goal_mdp.dataset_exhausted_ref_only
    terminations["base_pos_too_far"].func = goal_mdp.pos_far_from_ref_ref_only
    terminations["base_pg_too_far"].func = goal_mdp.projected_gravity_far_from_ref_ref_only
    terminations["base_xy_too_far"].func = goal_mdp.pos_xy_far_from_ref_ref_only
    terminations["foot_pos_too_far"].func = goal_mdp.feet_far_from_ref_ref_only
    terminations["contact_violation"].func = goal_mdp.contact_violation_ref_only
    terminations["illegal_reset_contact"].func = goal_mdp.illegal_reset_contact_ref_only
    terminations["goal_time_out"] = DoneTermCfg(func=goal_mdp.goal_time_out, time_out=True)
    terminations["goal_fall"] = DoneTermCfg(func=goal_mdp.goal_fall, time_out=False)
    return terminations


@dataclass(kw_only=True)
class AcpStage3EnvCfg(acp_cfg.AcpTrackEnvCfg):
    scene: AcpStage3SceneCfg = MISSING
    commands: dict = field(default_factory=make_stage3_commands)
    rewards: dict = field(default_factory=lambda: MultiRewardCfg({"rewards": make_stage3_rewards()}))
    events: dict = field(default_factory=make_stage3_events)
    curriculum: dict = field(default_factory=make_stage3_curriculum)
    terminations: dict = field(default_factory=make_stage3_terminations)


def apply_stage3_eval_terminations(cfg: AcpStage3EnvCfg) -> None:
    """``ACP_EVAL_TERMS`` in Stage 3 (as Stages 1 / 2, 2026-12-02): the reference envs fail as in the robust evaluation (``acp_cfg.apply_eval_terminations``:
    fall, pelvis xy or height > 1.0 m, xy >= 0.5 m or height >= 0.25 m at the clip end; the other tracking thresholds unreachable, no contact violation).
    ``pelvis_fall`` / ``clip_end_xy_far`` / ``clip_end_z_far`` are (``base_pos_too_far`` is already)
    masked to the reference envs; the goal envs keep ``goal_fall`` / ``goal_time_out``. The imagination of the reference starts mirrors the terms (``ACPMDP``
    reads the active terminations), the goal starts keep ``goal_termination``."""
    acp_cfg.apply_eval_terminations(cfg)
    cfg.terminations["pelvis_fall"].func = goal_mdp.pelvis_fall_ref_only
    cfg.terminations["clip_end_xy_far"].func = goal_mdp.clip_end_xy_far_ref_only
    if "clip_end_z_far" in cfg.terminations:
        cfg.terminations["clip_end_z_far"].func = goal_mdp.clip_end_z_far_ref_only

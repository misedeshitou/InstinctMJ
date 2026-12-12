"""Goal-reaching part of the ACP Stage 3 task (paper "Three-Stage Training Pipeline", Fig. 3, Table 3 Stage-3 column, Supplementary
"Terrains and Curriculum"): the mixed reference / goal environment type, the goal command on the procedural terrains, the terrain
curriculum, the reset events, the goal rewards and the terminations of the goal-reaching environments.

A fixed fraction of the envs follows a reference motion on the reference-anchored terrains (the Stage 2 setup, the reference terms are
masked to these envs); the others reach a goal on the procedural terrains of ``instinct_mj.tasks.acp.goal_terrains`` (the goal terms are
masked to these envs). The type of an env (reference / goal) never changes; a goal env keeps its terrain type and moves along the 10
difficulty levels of the curriculum, unless the adaptive terrain allocation (``ACP_S3_TERRAIN_ADAPT``, ``GoalTerrainCurriculum``) moves it
to another terrain type at a reset. The reference motion machinery keeps running for the goal envs (it only supplies the unused reference of the env); every
reference reward / termination is masked off for them.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers import ManagerTermBase, SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, wrap_to_pi

from instinct_mj.envs.mdp.events.motion_reference import reset_robot_state_by_reference
from instinct_mj.envs.mdp.terminations.general import dataset_exhausted, illegal_reset_contact
from instinct_mj.rl.acp.robot_profile import CONTACT_BODIES, FEET, env_profile
from instinct_mj.tasks.acp.goal_terrains import BASE_STAND_HEIGHT, NUM_LEVELS, GoalArena, GoalArenaTables, ladder_subgoal, ladder_x_of_height

from . import rewards as acp_rewards
from . import terminations as acp_terminations
from .commands import AcpGoalCommand, AcpGoalCommandCfg, AcpReferenceContacts, yaw_of_quat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import CurriculumTermCfg, RewardTermCfg

GOAL_COMMAND = "acp_goal"
# ``FEET``: indices of the feet in the contact bodies (feet without contact count in ``standatgoal``).
ARMS = (
    (CONTACT_BODIES.index("left_elbow"), CONTACT_BODIES.index("left_hand")),
    (CONTACT_BODIES.index("right_elbow"), CONTACT_BODIES.index("right_hand")),
)
"""Contact-body indices (elbow, hand) of the left / right arm: an arm whose elbow or hand is in contact (or, in the imagination, has a planner target) is not
held to the default pose by ``arm_posture``."""
ARM_POSTURE_WEIGHT = -2.0
"""Default weight of ``arm_posture`` (``ACP_ARM_POSTURE`` overrides; 0 / off disables). 2026-12-03: without it the goal-reaching envs have no term on the arm pose
while walking and the trained policies hold both arms stretched backwards; a 1.5 rad shoulder deviation costs -4.5 per arm and step (move2goal: +40)."""


def arm_joint_ids(joint_names, act_ids) -> tuple[list[int], list[int]]:
    """Joint indices (of the robot's joint list) of the controlled left / right arm joints: shoulder, elbow, wrist (G1: the welded wrists are no action joints)."""
    act = {int(i) for i in act_ids}

    def side(s: str) -> list[int]:
        return [i for i, n in enumerate(joint_names) if i in act and re.fullmatch(rf"{s}_(shoulder_[a-z]+|elbow|wrist(_[a-z]+)?)_joint", n)]

    left, right = side("left"), side("right")
    if not left or len(left) != len(right):
        raise ValueError(f"arm joints not found / not symmetric: left {left}, right {right} of {list(joint_names)}")
    return left, right


def arm_posture_weight(default: float = ARM_POSTURE_WEIGHT) -> float:
    """Weight of ``arm_posture``: ``ACP_ARM_POSTURE`` if set ("0" / "off" disables: the behaviour before 2026-12-03), else ``default``."""
    raw = os.environ.get("ACP_ARM_POSTURE", "").strip().lower()
    if raw == "":
        return float(default)
    if raw in ("off", "false", "no"):
        return 0.0
    w = float(raw)
    if w > 0:
        raise ValueError(f"ACP_ARM_POSTURE is a penalty weight (<= 0), got {raw!r}")
    return w


def ladder_goal_enabled() -> bool:
    """Whether the ladder terrain's per-env goal-height curriculum is active (``ACP_S3_LADDER_GOAL``; default OFF since 2026-12-12, user, after the
    LGOAL A/B: with it on, the ladder success_ema stays ~0, so every ladder goal env trains toward the lowest sub-goal (a point on the ladder at
    0.99 m that no reference clip ends at) and goal-ladder L0 falls from 34 % (S2 start) to 1 % by S3 it 750; with it off L0 dips and recovers to
    22 % at it 1000). Off: the goal is always the platform at the top of the climb, every level; on / 1 restores the sub-goal curriculum (the
    default of the runs started before 2026-12-12); see :class:`AcpStage3GoalCommand`."""
    raw = os.environ.get("ACP_S3_LADDER_GOAL", "").strip().lower()
    if raw == "":
        return False
    if raw in ("off", "0", "false", "no"):
        return False
    if raw in ("on", "1", "true", "yes"):
        return True
    raise ValueError(f"ACP_S3_LADDER_GOAL must be a boolean flag (on/off, 1/0, true/false), got {raw!r}")


LADDER_GOAL_EMA_SPAN = 0.5
"""ACP-unspecified (2026-12-05): ``success_ema`` (of the ladder terrain's own curriculum level) at which a ladder's training sub-goal reaches
the tile's full (platform) height; above it the sub-goal stays at the full height. Chosen equal to ``GoalTerrainCurriculum``'s default
``promote_ema`` (not read from it: a separate constant, so a future change of one does not silently move the other) so that an env is
promoted to a harder level only once it is already climbing to the platform, not easing on a sub-goal; a freshly promoted env can still
fall back to an eased sub-goal within a few episodes (``success_ema`` reacts to the new level's actual success, ``LADDER_GOAL_EMA_SPAN``
itself is not reset on promotion)."""


def ladder_subgoal_height(height_full: torch.Tensor, success_ema: torch.Tensor) -> torch.Tensor:
    """Height [m] of a ladder's training sub-goal from the env's own ``success_ema`` (``goal_terrains.ladder_subgoal``, ``frac`` = clamp(ema /
    ``LADDER_GOAL_EMA_SPAN``, 0, 1))."""
    frac = torch.clamp(success_ema / LADDER_GOAL_EMA_SPAN, 0.0, 1.0)
    return ladder_subgoal(height_full, frac)


# ----------------------------------------------------------------------------------------------------------------------------------
# command
# ----------------------------------------------------------------------------------------------------------------------------------
@dataclass(kw_only=True)
class AcpStage3GoalCommandCfg(AcpGoalCommandCfg):
    """Goal command of the mixed Stage 3 env: reference lookahead goals on the reference envs, terrain goals on the goal envs."""

    goal_env_fraction: float = 0.5
    """ACP-unspecified: fraction of the envs that reach goals on the procedural terrains (spread evenly over the env ids)."""

    goal_min_distance: float = 0.5
    """Goal scaling radius r of the goal-reaching envs (Table S4: 0.5 m; ``min_distance`` = 0.3 m for the reference envs)."""

    goal_episode_s: float = 20.0
    """Maximum goal-reaching episode duration (Table S4: 15 s; 20 s here, user 2026-12-12: more time for the climbing terrains). It also
    normalises the time feature of the goal critic, so a Stage 3 checkpoint trained with 15 s sees a rescaled time input."""

    reset_yaw_range: float = 0.4
    """Reset yaw of the goal-reaching envs U(-0.4, 0.4) rad around the travel direction (Table S2)."""

    reset_height_range: tuple[float, float] = (0.0, 0.05)
    """Reset base height + U(0, 0.05) m (Table S2)."""

    reset_joint_range: float = 0.2
    """Reset joint positions U(-0.2, 0.2) rad around the default pose (Table S2)."""

    lying_height: float = 0.3
    """ACP-unspecified: pelvis height above the surface at which the get-up envs are dropped lying on their back / front."""

    def build(self, env: ManagerBasedRlEnv) -> AcpStage3GoalCommand:
        return AcpStage3GoalCommand(self, env)


class AcpStage3GoalCommand(AcpGoalCommand):
    """Goal command g = (d_xy / max(|d_xy|, r), wrap(psi_goal - psi)) with r = 0.3 m on the reference envs and 0.5 m on the goal envs.

    Goal envs: ``terrain_type`` (fixed) and ``level`` (curriculum) select the tile of the arena; the reset event samples the spawn pose
    and the goal (position, heading, target base height = surface + standing height) from the patches of the tile
    (:meth:`sample_reset`). ``target_pos_w[:, 2]`` is the target base height of the goal envs.
    """

    cfg: AcpStage3GoalCommandCfg

    def __init__(self, cfg: AcpStage3GoalCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.arena: GoalArena = env.cfg.scene.arena
        self.tables: GoalArenaTables = self.arena.tables(self.device)
        n = self.num_envs
        idx = torch.arange(n, device=self.device)
        # goal envs evenly spread over the ids (the world-model hold-out envs are the last ones and contain both types)
        self.is_goal = torch.floor((idx + 1) * cfg.goal_env_fraction) > torch.floor(idx * cfg.goal_env_fraction)
        rank = torch.cumsum(self.is_goal.long(), 0) - 1
        self.terrain_type = torch.where(self.is_goal, rank % self.arena.num_types, torch.zeros_like(rank))
        """Terrain type of every goal env (balanced over the types; constant unless the adaptive allocation of ``GoalTerrainCurriculum``
        moves envs between the types at their resets)."""
        self.level = torch.zeros(n, dtype=torch.long, device=self.device)
        """Curriculum level (0 .. 9) of every goal env."""
        self.success_ema = torch.zeros(n, device=self.device)
        """Exponentially smoothed per-env success estimate s of the curriculum."""
        self.max_level = torch.zeros(n, dtype=torch.long, device=self.device)
        """Highest curriculum level every goal env has reached. The levels below it (it was promoted out of them) are the learned tiles of
        its terrain type, the tiles of the retention replay."""
        self.retain = torch.zeros(n, dtype=torch.bool, device=self.device)
        """Whether the current episode of a goal env is a retention episode: it runs on the learned level ``retain_level`` instead of the
        curriculum level and leaves the curriculum unchanged (set by ``GoalTerrainCurriculum``; always False without it, e.g. eval_goal)."""
        self.retain_level = torch.zeros(n, dtype=torch.long, device=self.device)
        """Level of the retention episode (meaningful where ``retain``)."""
        nt = self.arena.num_types
        self.type_level = torch.zeros(n, nt, dtype=torch.long, device=self.device)
        """Adaptive terrain allocation: curriculum level of every goal env on every terrain type, kept while the env is on another type
        (the entry of the env's current type is stale, the live value is ``level``; :meth:`type_tables` merges them). Level 0 on a type
        the env has never run."""
        self.type_success_ema = torch.zeros(n, nt, device=self.device)
        """``success_ema`` of every goal env on every terrain type (as ``type_level``)."""
        self.type_max_level = torch.zeros(n, nt, dtype=torch.long, device=self.device)
        """``max_level`` of every goal env on every terrain type (as ``type_level``)."""
        self.type_success = torch.zeros(nt, device=self.device)
        """Adaptive terrain allocation: per-type running success rate of the curriculum episodes (``GoalTerrainCurriculum.adapt_stats``)."""
        self.min_xy_ok = torch.full((n,), float("inf"), device=self.device)
        """Smallest horizontal goal distance of the episode over the steps with |dz| <= 0.1 m (inf if none)."""
        self.metrics["goal_min_xy_ok"] = torch.zeros(n, device=self.device)
        self._ladder_goal_enabled = ladder_goal_enabled()
        self._ladder_type_idx = self.arena.types.index("ladder") if "ladder" in self.arena.types else -1
        """Index into ``arena.types`` of the ladder terrain, -1 if the arena has none (e.g. ``eval_goal --types`` without it): the per-env
        goal-height curriculum of :meth:`sample_reset` is then a no-op."""
        self._ladder_curriculum_active_cache: bool | None = None

    # -- env type / tile --
    @property
    def ref_mask(self) -> torch.Tensor:
        return (~self.is_goal).float()

    @property
    def tile_level(self) -> torch.Tensor:
        """Level of the tile of the current episode: the retention level in a retention episode, the curriculum level otherwise."""
        return torch.where(self.retain, self.retain_level, self.level)

    @property
    def tile_id(self) -> torch.Tensor:
        """Arena tile (terrain type * levels + tile level) of every env (meaningful for the goal envs)."""
        return self.tables.tile_id(self.terrain_type, self.tile_level)

    @property
    def radius(self) -> torch.Tensor:
        return torch.where(self.is_goal, self.cfg.goal_min_distance, self.cfg.min_distance)

    def type_tables(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(level, success_ema, max_level) of every env on every terrain type, (num_envs, num_types), with the live values of the current
        type written in."""
        rows = torch.arange(self.num_envs, device=self.device)
        lv, ema, mx = self.type_level.clone(), self.type_success_ema.clone(), self.type_max_level.clone()
        lv[rows, self.terrain_type], ema[rows, self.terrain_type], mx[rows, self.terrain_type] = self.level, self.success_ema, self.max_level
        return lv, ema, mx

    def switch_type(self, ids: torch.Tensor, new_type: torch.Tensor) -> None:
        """Move the goal envs ``ids`` (about to reset) to the terrain types ``new_type``: their curriculum state (level, EMA, max level) on
        the old type is stored, the one on the new type restored (level 0, EMA 0 on a type the env has never run). Not a retention episode."""
        old = self.terrain_type[ids]
        self.type_level[ids, old], self.type_success_ema[ids, old], self.type_max_level[ids, old] = self.level[ids], self.success_ema[ids], self.max_level[ids]
        self.terrain_type[ids] = new_type
        self.level[ids], self.success_ema[ids], self.max_level[ids] = self.type_level[ids, new_type], self.type_success_ema[ids, new_type], self.type_max_level[ids, new_type]
        self.retain[ids] = False

    def flag(self, name: str) -> torch.Tensor:
        """Per-env tile flag (``foot``, ``stumble``, ``slip``, ``getup``, ``lying``) of the goal envs, False for the reference envs."""
        return getattr(self.tables, name)[self.tile_id] & self.is_goal

    @property
    def _ladder_curriculum_active(self) -> bool:
        """Whether the terrain curriculum (``GoalTerrainCurriculum``, cfg key "goal_terrain") runs on this env: off in the evaluation / check
        paths that fix the level per episode (``eval_goal``, ``render_goal``, ``eval_planner_use``: they all
        ``cfg.curriculum.pop("goal_terrain", None)``). The ladder goal-height curriculum needs ``success_ema`` to mean something (it is
        updated only while the terrain curriculum runs), so it reuses this existing training-only / eval distinction instead of a separate
        switch: with it absent, ``sample_reset`` always uses the tile's full (platform) height, the pre-2026-12-05 goal and the one
        evaluation needs for a comparable success rate across checkpoints. Resolved once (the curriculum manager does not change terms after
        the env is built) and cached; ``None`` means not yet resolved."""
        if self._ladder_curriculum_active_cache is None:
            self._ladder_curriculum_active_cache = "goal_terrain" in self._env.curriculum_manager.active_terms
        return self._ladder_curriculum_active_cache

    # -- goal geometry in the world frame --
    def goal_geometry(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Horizontal distance d_g (N,), unit direction (N, 2), vertical offset dz = z_goal - z_base (N,) and heading error (N,) of the
        pelvis (base) to the goal."""
        d = self.target_pos_w[:, :2] - self.base_pos_w[:, :2]
        dist = d.norm(dim=-1)
        dz = self.target_pos_w[:, 2] - self.base_pos_w[:, 2]
        dpsi = wrap_to_pi(self.target_yaw - yaw_of_quat(self.base_quat_w))
        return dist, d / dist.clamp(min=1e-6).unsqueeze(-1), dz, dpsi

    def goal_command(self, estimated: bool) -> torch.Tensor:
        if estimated:
            base_pos, base_quat = self.odometry_sensor.estimated_pos_w, self.odometry_sensor.estimated_quat_w
        else:
            base_pos, base_quat = self.base_pos_w, self.base_quat_w
        yaw = yaw_of_quat(base_quat)
        d_w = self.target_pos_w[:, :2] - base_pos[:, :2]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        d = torch.stack((cos * d_w[:, 0] + sin * d_w[:, 1], -sin * d_w[:, 0] + cos * d_w[:, 1]), dim=-1)
        direction = d / torch.maximum(d.norm(dim=-1, keepdim=True), self.radius.unsqueeze(-1))
        heading = wrap_to_pi(self.target_yaw - yaw)
        return torch.cat((direction, heading.unsqueeze(-1)), dim=-1)

    # -- sampling --
    def sample_reset(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Spawn and goal of the goal envs ``env_ids`` on their current tile. Writes the goal (on a ladder tile, in training, not a
        retention episode: the ladder goal-height curriculum of :meth:`_ladder_subgoal` instead of the tile's platform goal); returns the
        spawn position (surface z, n x 3), the spawn heading (travel direction + U(+-reset_yaw_range), or +- the tile's ``yaw_range``), the lying mask and the face-up mask
        of the get-up envs."""
        tile = self.tile_id[env_ids]
        t = self.tables
        spawn = t.sample_spawn(tile)
        goal, goal_yaw = t.sample_goal(tile)
        if self._ladder_type_idx >= 0 and self._ladder_goal_enabled and self._ladder_curriculum_active:
            ladder = (self.terrain_type[env_ids] == self._ladder_type_idx) & ~self.retain[env_ids]
            if ladder.any():
                goal = goal.clone()
                goal[ladder] = self._ladder_subgoal(env_ids[ladder], tile[ladder], goal[ladder])
        self.target_pos_w[env_ids] = goal + torch.tensor([0.0, 0.0, BASE_STAND_HEIGHT], device=self.device)
        self.target_yaw[env_ids] = wrap_to_pi(goal_yaw)
        self.target_time[env_ids] = 0.0
        yaw_range = torch.nan_to_num(t.yaw_range[tile], nan=self.cfg.reset_yaw_range)  # (pit crossings: ``goal_terrains.LINE_YAW_RANGE``)
        face = t.face[tile] + (2 * torch.rand(len(env_ids), device=self.device) - 1) * yaw_range
        lying = t.lying[tile]
        face_up = torch.rand(len(env_ids), device=self.device) < 0.5
        return spawn, face, lying, face_up

    def _ladder_subgoal(self, env_ids: torch.Tensor, tile: torch.Tensor, goal_rows: torch.Tensor) -> torch.Tensor:
        """Training sub-goal (world xyz) of the ladder goal envs ``env_ids`` on tiles ``tile``, replacing the platform goal ``goal_rows``
        (what :meth:`sample_reset` just sampled): a point on the ladder's centerline (y = 0, tile frame) at height
        ``ladder_subgoal_height(height_full, success_ema)``, ``height_full`` the tile's own (unscaled) platform height, read back from
        ``goal_rows`` (= ``height_full`` in world z since every tile's origin z is 0, ``GoalArena.tile_center``) rather than stored again."""
        origin = self.tables.origin[tile]
        height_full = goal_rows[:, 2] - origin[:, 2]
        h = ladder_subgoal_height(height_full, self.success_ema[env_ids])
        x = ladder_x_of_height(height_full, h)
        out = goal_rows.clone()
        out[:, 0], out[:, 1], out[:, 2] = origin[:, 0] + x, origin[:, 1], origin[:, 2] + h
        return out

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        ref = env_ids[~self.is_goal[env_ids]]
        if len(ref) > 0:
            super()._resample_command(ref)
        self.min_xy_ok[env_ids] = float("inf")  # new episode (the goal of a goal env is written by the reset event)

    def _update_metrics(self) -> None:
        super()._update_metrics()
        dist, _, dz, _ = self.goal_geometry()
        ok = self.is_goal & (dz.abs() <= 0.1)  # horizontal curriculum distances are measured only below the vertical tolerance (Table S4)
        self.min_xy_ok = torch.where(ok, torch.minimum(self.min_xy_ok, dist), self.min_xy_ok)
        self.metrics["goal_min_xy_ok"][:] = torch.where(torch.isinf(self.min_xy_ok), torch.full_like(dist, 10.0), self.min_xy_ok)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            # reference envs only: the goal of a goal env is fixed for the episode
            time = self.motion_time
            stale = ((self.target_time - time < self.cfg.lookahead_range_s[0]) & ~self.is_goal).nonzero().flatten()
            if len(stale) > 0:
                self._sample_goal(stale, time[stale])


# ----------------------------------------------------------------------------------------------------------------------------------
# curriculum
# ----------------------------------------------------------------------------------------------------------------------------------
def retention_prob(default: float) -> float:
    """Retention-replay probability of the terrain curriculum: ``ACP_S3_RETENTION`` if set ("off" / "0" disables), else ``default``."""
    raw = os.environ.get("ACP_S3_RETENTION", "").strip().lower()
    if raw == "":
        return float(default)
    p = 0.0 if raw in ("off", "false", "no") else float(raw)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"ACP_S3_RETENTION must be in [0, 1], got {raw!r}")
    return p


@dataclass
class TerrainAdaptCfg:
    """Adaptive terrain-type allocation of the goal envs (ACP-unspecified; ``GoalTerrainCurriculum``)."""

    reassign_prob: float = 0.2
    """Probability that a resetting goal env draws its terrain type anew from the target distribution (the type distribution of the goal
    envs relaxes to the target at this rate per episode)."""
    floor: float = 0.5
    """Lower bound of every type's share, as a fraction of the uniform share 1 / num_types (0.5: at least half of the balanced allocation)."""
    cap: float = 3.0
    """Upper bound of every type's share, as a multiple of the uniform share (>= 1)."""
    stuck_bonus: float = 1.0
    """Extra weight of a type stuck at level 0 (no goal env has been promoted out of level 0 on it): weight x (1 + stuck_bonus)."""
    ema_rate: float = 0.01
    """Per-episode rate of the per-type running success rate."""


_ADAPT_KEYS = {"q": "reassign_prob", "floor": "floor", "cap": "cap", "bonus": "stuck_bonus", "rate": "ema_rate"}


def terrain_adapt_cfg(default: str = "on") -> TerrainAdaptCfg | None:
    """Adaptive terrain allocation from ``ACP_S3_TERRAIN_ADAPT`` (else ``default``): "off" (None), "on" (the defaults of
    ``TerrainAdaptCfg``) or comma-separated overrides, e.g. "q=0.2,floor=0.5,cap=3,bonus=1,rate=0.01"."""
    raw = os.environ.get("ACP_S3_TERRAIN_ADAPT", "").strip().lower() or str(default).strip().lower()
    if raw in ("", "off", "0", "false", "no"):
        return None
    cfg = TerrainAdaptCfg()
    if raw not in ("on", "1", "true", "yes"):
        for item in raw.split(","):
            k, sep, v = item.partition("=")
            if not sep or k.strip() not in _ADAPT_KEYS:
                raise ValueError(f"ACP_S3_TERRAIN_ADAPT: bad item {item!r} (keys: {', '.join(_ADAPT_KEYS)})")
            setattr(cfg, _ADAPT_KEYS[k.strip()], float(v))
    if not (0.0 <= cfg.reassign_prob <= 1.0 and 0.0 <= cfg.floor <= 1.0 and cfg.cap >= 1.0 and cfg.stuck_bonus >= 0.0 and 0.0 < cfg.ema_rate <= 1.0):
        raise ValueError(f"ACP_S3_TERRAIN_ADAPT out of range: {cfg}")
    return cfg


def adaptive_type_probs(success: torch.Tensor, stuck: torch.Tensor, cfg: TerrainAdaptCfg) -> torch.Tensor:
    """Target terrain-type distribution: weight (1 - success) x (1 + stuck_bonus x stuck), mixed with the floor (``floor`` x uniform) and
    capped at ``cap`` x uniform (the excess goes to the uncapped types in proportion)."""
    nt = success.numel()
    w = (1.0 - success).clamp(min=1e-3) * (1.0 + cfg.stuck_bonus * stuck.float())
    base = cfg.floor / nt + (1.0 - cfg.floor) * w / w.sum()
    hi = cfg.cap / nt
    capped = torch.zeros(nt, dtype=torch.bool, device=success.device)
    p = base
    for _ in range(nt):
        free = base.masked_fill(capped, 0.0)
        p = torch.where(capped, torch.full_like(base, hi), (1.0 - hi * capped.sum()) * free / free.sum().clamp(min=1e-12))
        over = (p > hi + 1e-9) & ~capped
        if not over.any():
            break
        capped |= over
    return p


class GoalTerrainCurriculum(ManagerTermBase):
    """Terrain curriculum of the goal-reaching envs (supplement "Terrains and Curriculum", Table S4).

    After an episode: ``s <- 0.8 s + 0.2 I_success`` (success = within 0.5 m horizontally of the goal at the required height (|dz| <= 0.1 m)
    and the episode ended without early termination); promoted one level if it succeeded and ``s > 0.5``, demoted one level if its
    minimum qualifying goal distance exceeded 1.0 m. Levels are clipped to [0, 9].

    Retention replay (ACP-unspecified, against forgetting the learned terrains): at every reset, a goal env that has been promoted at least
    once runs its next episode with probability ``retention_prob`` on a learned tile of its terrain type, a level drawn uniformly from
    [0, max_level - 1] (``max_level``: the highest level it has reached). A retention episode leaves the curriculum (level, EMA) unchanged;
    its success is logged as ``retention_success``. ``retention_prob`` = 0 is the plain curriculum. The env var ``ACP_S3_RETENTION``
    overrides it (a float in [0, 1]; "0" / "off" disables).

    Adaptive terrain allocation (ACP-unspecified, on by default, user 2026-12-12; ``ACP_S3_TERRAIN_ADAPT=off`` disables; ``TerrainAdaptCfg``): instead of the fixed
    balanced terrain types, a resetting goal env redraws its type with probability ``reassign_prob`` from a target distribution that
    favours the types with a low running success rate and those stuck at level 0, within [floor, cap] x the uniform share. An env keeps
    its curriculum state per type (``AcpStage3GoalCommand.switch_type``): it resumes a type at the level it left it."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        p = cfg.params
        self.ema_weight: float = p.get("ema_weight", 0.2)
        self.promote_ema: float = p.get("promote_ema", 0.5)
        self.promote_distance: float = p.get("promote_distance", 0.5)
        self.demote_distance: float = p.get("demote_distance", 1.0)
        self.retention_prob: float = retention_prob(p.get("retention_prob", 0.0))
        self.command: AcpStage3GoalCommand = env.command_manager.get_term(p.get("command_name", GOAL_COMMAND))
        self.adapt: TerrainAdaptCfg | None = terrain_adapt_cfg(p.get("terrain_adapt", "on"))
        if self.adapt is not None:
            print(f"[GoalTerrainCurriculum] adaptive terrain allocation: {self.adapt}", flush=True)

    def adapt_stats(self, ended: torch.Tensor, success: torch.Tensor) -> None:
        """Update the per-type running success rate with the curriculum episodes ``ended`` (indices) and their ``success``."""
        c, a = self.command, self.adapt
        nt = c.arena.num_types
        tt = c.terrain_type[ended]
        cnt = torch.bincount(tt, minlength=nt).float()
        hits = torch.bincount(tt, weights=success.float(), minlength=nt)
        rate = 1.0 - (1.0 - a.ema_rate) ** cnt
        c.type_success += rate * (hits / cnt.clamp(min=1.0) - c.type_success)

    def type_probs(self) -> torch.Tensor:
        """Target terrain-type distribution of the goal envs now (``adaptive_type_probs``); stuck = no goal env has left level 0 on the type."""
        c = self.command
        _, _, mx = c.type_tables()
        stuck = mx[c.is_goal].max(0).values == 0
        return adaptive_type_probs(c.type_success, stuck, self.adapt)

    def reassign(self, ids: torch.Tensor) -> torch.Tensor:
        """Redraw the terrain type of the resetting goal envs ``ids`` with probability ``reassign_prob``. Returns the target distribution."""
        c = self.command
        p = self.type_probs()
        move = ids[torch.rand(len(ids), device=c.device) < self.adapt.reassign_prob]
        if len(move) > 0:
            c.switch_type(move, torch.multinomial(p, len(move), replacement=True))
        return p

    def update(self, ended: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
        """Curriculum update of the goal envs ``ended`` (indices, curriculum episodes) given whether they ended in an early termination.
        Returns their success."""
        c = self.command
        min_xy = c.min_xy_ok[ended]
        success = (min_xy <= self.promote_distance) & ~terminated
        c.success_ema[ended] = (1 - self.ema_weight) * c.success_ema[ended] + self.ema_weight * success.float()
        promote = success & (c.success_ema[ended] > self.promote_ema)
        demote = min_xy > self.demote_distance
        c.level[ended] = (c.level[ended] + promote.long() - demote.long()).clamp(0, NUM_LEVELS - 1)
        c.max_level[ended] = torch.maximum(c.max_level[ended], c.level[ended])
        return success

    def draw_retention(self, ids: torch.Tensor) -> None:
        """Decide for the goal envs ``ids`` (about to reset) whether their next episode is a retention episode, and its level."""
        c = self.command
        learned = c.max_level[ids]
        retain = (learned > 0) & (torch.rand(len(ids), device=c.device) < self.retention_prob)
        c.retain[ids] = retain
        c.retain_level[ids] = torch.where(retain, (torch.rand(len(ids), device=c.device) * learned).long().clamp(max=NUM_LEVELS - 1), 0)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, **params) -> dict[str, float]:
        """Called before the reset of ``env_ids``."""
        del params
        c = self.command
        ended = env_ids[(env.episode_length_buf[env_ids] > 0) & c.is_goal[env_ids]]
        out = {}
        if len(ended) > 0:
            terminated = env.termination_manager.terminated[ended]
            kept = c.retain[ended]
            if kept.any():
                out["retention_success"] = ((c.min_xy_ok[ended[kept]] <= self.promote_distance) & ~terminated[kept]).float().mean().item()
            cur = ~kept
            if cur.any():
                success = self.update(ended[cur], terminated[cur])
                out["episode_success"] = success.float().mean().item()
                if self.adapt is not None:
                    self.adapt_stats(ended[cur], success)
        goal_ids = env_ids[c.is_goal[env_ids]]
        if len(goal_ids) > 0:
            if self.adapt is not None:
                p = self.reassign(goal_ids)
                out["adapt_p_max"] = p.max().item()
                out["adapt_p_min"] = p.min().item()
            self.draw_retention(goal_ids)
        goal = c.is_goal
        out["level_mean"] = c.level[goal].float().mean().item() if goal.any() else 0.0
        out["level_max"] = c.level[goal].max().item() if goal.any() else 0
        out["success_ema_mean"] = c.success_ema[goal].mean().item() if goal.any() else 0.0
        out["retention_frac"] = c.retain[goal].float().mean().item() if goal.any() else 0.0
        return out


# ----------------------------------------------------------------------------------------------------------------------------------
# events
# ----------------------------------------------------------------------------------------------------------------------------------
def reset_reference_envs(env: ManagerBasedRlEnv, env_ids: torch.Tensor, command_name: str = GOAL_COMMAND, **kwargs) -> None:
    """``reset_robot_state_by_reference`` on the reference envs among ``env_ids``."""
    term: AcpStage3GoalCommand = env.command_manager.get_term(command_name)
    ref = env_ids[~term.is_goal[env_ids]]
    if len(ref) > 0:
        reset_robot_state_by_reference(env, ref, **kwargs)


def reset_goal_envs(env: ManagerBasedRlEnv, env_ids: torch.Tensor, command_name: str = GOAL_COMMAND, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Reset the goal envs among ``env_ids``: tile from the curriculum level, spawn on a spawn patch of the tile, heading U(+-0.4) around the
    travel direction, base height + U(0, 0.05) m, joints around the default pose U(+-0.2), zero velocity; the get-up tiles drop the robot lying
    face up or face down; and sample the goal."""
    term: AcpStage3GoalCommand = env.command_manager.get_term(command_name)
    ids = env_ids[term.is_goal[env_ids]]
    if len(ids) == 0:
        return
    cfg = term.cfg
    robot = env.scene[asset_cfg.name]
    spawn, face, lying, face_up = term.sample_reset(ids)
    n, dev = len(ids), env.device
    zeros = torch.zeros(n, device=dev)
    pitch = torch.where(lying, torch.where(face_up, -zeros - math.pi / 2, zeros + math.pi / 2), zeros)  # chest up: -90 deg about y
    quat = quat_from_euler_xyz(zeros, pitch, face)
    height = torch.where(lying, torch.full_like(zeros, cfg.lying_height), torch.full_like(zeros, BASE_STAND_HEIGHT)) + torch.empty(n, device=dev).uniform_(*cfg.reset_height_range)
    pos = torch.cat((spawn[:, :2], (spawn[:, 2] + height).unsqueeze(-1)), -1)
    robot.write_root_link_pose_to_sim(torch.cat((pos, quat), -1), env_ids=ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
    limits = robot.data.soft_joint_pos_limits[ids]
    joint_pos = robot.data.default_joint_pos[ids] + cfg.reset_joint_range * (2 * torch.rand(n, robot.data.default_joint_pos.shape[-1], device=dev) - 1)
    joint_pos = torch.maximum(torch.minimum(joint_pos, limits[..., 1]), limits[..., 0])
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=ids)


# ----------------------------------------------------------------------------------------------------------------------------------
# rewards (paper Table 3, Stage 3): the goal terms apply to the goal envs, the reference terms to the reference envs
# ----------------------------------------------------------------------------------------------------------------------------------
def _goal_term(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND) -> AcpStage3GoalCommand:
    return env.command_manager.get_term(command_name)


def _ref_only(func):
    """Reward / termination of the reference envs: ``func`` masked to the reference envs."""

    def wrapped(env: ManagerBasedRlEnv, **params):
        return func(env, **params) * _goal_term(env).ref_mask

    wrapped.__name__, wrapped.__doc__ = f"{func.__name__}_ref_only", f"``{func.__name__}`` of the reference envs only."
    return wrapped


track_base_pos_ref = _ref_only(acp_rewards.track_base_pos)
track_base_vel_ref = _ref_only(acp_rewards.track_base_vel)
track_joint_pos_ref = _ref_only(acp_rewards.track_joint_pos)
track_joint_vel_ref = _ref_only(acp_rewards.track_joint_vel)
track_contact_label_ref = _ref_only(acp_rewards.track_contact_label)
track_contact_pos_base_ref = _ref_only(acp_rewards.track_contact_pos_base)
track_contact_pos_global_ref = _ref_only(acp_rewards.track_contact_pos_global)
track_planned_contact_ref = _ref_only(acp_rewards.track_planned_contact)
track_contact_target_ref = _ref_only(acp_rewards.track_contact_target)
track_body_pos_anchor_ref = _ref_only(acp_rewards.track_body_pos_anchor)
track_body_ori_ref = _ref_only(acp_rewards.track_body_ori)
track_body_lin_vel_ref = _ref_only(acp_rewards.track_body_lin_vel)
track_body_ang_vel_ref = _ref_only(acp_rewards.track_body_ang_vel)


def move2goal(
    env: ManagerBasedRlEnv,
    command_name: str = GOAL_COMMAND,
    radius: float = 0.5,
    min_speed: float = 0.1,
    z_speed: float = 0.1,
    z_tolerance: float = 0.2,
    stair_speed_cap: float = 0.8,
    speed_cap: float = 2.0,
) -> torch.Tensor:
    """(1 - g_xy) g_v + g_xy g_z with g_xy = 1[d_g < 0.5], g_v = 1[v_->g > 0.1] 1[|v_b,xy| <= v_max] (v_max: 0.8 m/s on the stair terrains,
    2.0 m/s elsewhere), g_z = 1[v_z sign(dz) > 0.1 or |dz| < 0.2] on the get-up terrains and 1 elsewhere: the paper gate (back 2026-12-11,
    user). 953fc25 had replaced g_v by the ramp clip(v_->g / min(1.0, v_max), 0, 1) against the slow short-step gait of v16; with the ramp the
    Stage 3 policy walked fast on flat ground (full pay from 1 m/s, nothing against 1-2 m/s). ``qd_excess`` (on by default) limits the joint speed."""
    term = _goal_term(env, command_name)
    dist, direction, dz, _ = term.goal_geometry()
    v = term.base_lin_vel_w
    v_xy = v[:, :2]
    cap = term.tables.v_max[term.tile_id]
    g_xy = dist < radius
    g_v = (((v_xy * direction).sum(-1) > min_speed) & (v_xy.norm(dim=-1) <= cap)).float()
    g_z = torch.where(term.flag("getup"), (v[:, 2] * torch.sign(dz) > z_speed) | (dz.abs() < z_tolerance), torch.ones_like(g_xy)).float()
    return torch.where(g_xy, g_z, g_v) * term.is_goal.float()


PROGRESS_WEIGHT = 3000.0
"""Default weight of ``goal_progress`` (``ACP_S3_PROGRESS`` overrides; 0 / off disables). The total of a full climb is
``weight x dt`` (~60 at 50 Hz), ~12 % of ``move2goal``'s episode total on a goal-reaching run (2026-12-05)."""
PROGRESS_GAMMA = 1.0
"""Default ``gamma`` of ``goal_progress`` (``ACP_S3_PROGRESS_GAMMA`` overrides, in (0, 1]). 1: the plain progress difference ``phi(s') - phi(s)``
(0 when the robot does not move). 0.99 is the first form (ef086b1): it costs ``(1 - gamma) x weight x phi`` = 30 phi per step at rest, more the
nearer the goal (mean -16.5 in the imagination of the progress_v24_s3 runs, next to move2goal +31.5), which is not a progress reward."""


def progress_weight() -> float:
    raw = os.environ.get("ACP_S3_PROGRESS", "").strip().lower()
    if raw == "":
        return PROGRESS_WEIGHT
    return 0.0 if raw in ("off", "false", "no") else float(raw)


def progress_gamma() -> float:
    raw = os.environ.get("ACP_S3_PROGRESS_GAMMA", "").strip()
    g = PROGRESS_GAMMA if raw == "" else float(raw)
    if not 0.0 < g <= 1.0:
        raise ValueError(f"ACP_S3_PROGRESS_GAMMA must be in (0, 1] (got {g}): the value bound of the goal critic assumes it")
    return g


QD_EXCESS_WEIGHT = 10.0
"""Default weight of ``qd_excess``, on by default since 2026-12-11 (user): of the SPD runs of 12-10/11, LX10 (weight 10, qd_soft 8) was the best
trade-off (steps over the URDF limit 1 % -> 0.03 %, knee p99 20 -> 11 rad/s, box_ascent / climb_over levels kept; weight 30 lost them).
``ACP_S3_QDX=0`` / ``off`` removes the term."""
QD_EXCESS_SOFT = 8.0
"""Default dead zone [rad/s] of ``qd_excess`` (``ACP_S3_QDX=<weight>,<qd_soft>``). G1 references (g1_main/v7, moving frames): knee p99 9.4,
hip pitch 7.1 rad/s; at 8 rad/s the references pay 0.67 / step at weight 30 and the S3-s30 m10000 goal rollouts 14.3 (2026-12-10). The RP1
value of yzq's PartyMimic (``--qd_soft``) is 5."""
QD_EXCESS_KNEE = 5.0
"""Excess [rad/s] beyond which ``qd_excess`` grows linearly (yzq's ``qd_excess(knee=5)``): a 40 rad/s spike keeps a gradient without swamping the return."""


def qd_excess_cfg() -> tuple[float, float]:
    """(weight, qd_soft) of ``qd_excess`` from ``ACP_S3_QDX=<weight>[,<qd_soft>]`` (unset: ``QD_EXCESS_WEIGHT``, ``QD_EXCESS_SOFT``;
    0 / off: weight 0, the term is not added)."""
    raw = os.environ.get("ACP_S3_QDX", "").strip().lower()
    if raw == "":
        return QD_EXCESS_WEIGHT, QD_EXCESS_SOFT
    if raw in ("0", "off", "false", "no"):
        return 0.0, QD_EXCESS_SOFT
    w, *soft = raw.split(",")
    w, soft = float(w), float(soft[0]) if soft else QD_EXCESS_SOFT
    if w < 0 or soft < 0:
        raise ValueError(f"ACP_S3_QDX: weight and qd_soft are magnitudes (got {raw!r}); the term enters with weight -<weight>")
    return w, soft


def huber_excess(x: torch.Tensor, knee: float) -> torch.Tensor:
    """x^2 up to ``knee``, 2 knee x - knee^2 beyond (C1)."""
    return torch.where(x <= knee, x.square(), 2.0 * knee * x - knee * knee)


def qd_excess(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND, qd_soft: float = QD_EXCESS_SOFT, knee: float = QD_EXCESS_KNEE,
              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Goal envs, every terrain (2026-12-10, yzq's PartyMimic ``--w_qdx``, ABLATIONS A.50-A.55): mean_j h(|qd_j| - qd_soft) over the action
    joints, h = :func:`huber_excess`. A goal env has no reference to pace it: the Stage 3 policy moved its joints 2-5x faster than the references
    (p99 of the moving frames) and 1 % of its steps were over the URDF limit, which ``dof_vel_limits`` (clamped at 1 per joint) does not resist."""
    qd = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return huber_excess((qd.abs() - qd_soft).clamp(min=0.0), knee).mean(-1) * _goal_term(env, command_name).is_goal.float()


def goal_progress(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND, gamma: float = PROGRESS_GAMMA) -> torch.Tensor:
    """Goal envs, every terrain: the progress ``gamma phi(s') - phi(s)`` of the 3D distance to the goal over the step,
    ``phi = clamp(1 - d3 / d_ref, 0, 1)`` (``d_ref``: the spawn -> goal distance of the env's tile, ``GoalArenaTables.progress_ref``).
    ``d3`` is the 3D pelvis-to-goal distance, so the vertical progress that ``move2goal`` cannot see (ladders, stairs) is paid and the
    horizontal one is paid again. ``gamma`` 1 (default, ``progress_gamma``): the plain difference, i.e. the speed towards the goal
    (weight x v dt / d_ref), 0 at rest, the same amount back when the robot retreats; its discounted episode total is at most 1 for any
    ``gamma`` <= 1 (``ACPStage3MDP.goal_progress_bound``). The weight is the term's (``ACP_S3_PROGRESS``). The previous potential is the
    pelvis of the reward's last call of the same env (the first step of an episode pays ``(gamma - 1) phi``)."""
    term = _goal_term(env, command_name)
    ref = term.tables.progress_ref[term.tile_id]
    d3 = (term.target_pos_w - term.base_pos_w).norm(dim=-1)
    phi = torch.clamp(1.0 - d3 / ref, 0.0, 1.0)
    prev = getattr(term, "_progress_prev", None)
    if prev is None or prev.shape != term.base_pos_w.shape:
        prev = term.base_pos_w.clone()
    fresh = env.episode_length_buf <= 1
    prev = torch.where(fresh.unsqueeze(-1), term.base_pos_w, prev)
    d3p = (term.target_pos_w - prev).norm(dim=-1)
    phip = torch.clamp(1.0 - d3p / ref, 0.0, 1.0)
    term._progress_prev_used = prev  # (parity checks evaluate the analytic term on this previous state)
    term._progress_prev = term.base_pos_w.clone()
    return (gamma * phi - phip) * term.is_goal.float()


def standatgoal(
    env: ManagerBasedRlEnv,
    command_name: str = GOAL_COMMAND,
    contacts_command_name: str = "acp_reference_contacts",
    force_threshold: float = 1.0,
    radius: float = 0.5,
    z_tolerance: float = 0.2,
    heading_tolerance: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """g_xy g_h g_psi exp(-(d_foot + d_tilt + d_q) / 3): d_foot = fraction of the feet without measured contact, d_tilt = 1 - (g_z^base)^2
    (vertical component of the projected gravity of the pelvis), d_q = mean |q_j - q_0,j| over the controlled joints (G1 23, RP1 24)."""
    term = _goal_term(env, command_name)
    robot = term.robot
    dist, _, dz, dpsi = term.goal_geometry()
    gate = (dist < radius) & (dz.abs() < z_tolerance) & (dpsi.abs() < heading_tolerance) & term.is_goal
    contact = acp_rewards.measured_contact_flags(env, contacts_command_name, force_threshold)[:, list(FEET)]
    d_foot = 1.0 - contact.float().mean(-1)
    g_z = quat_apply_inverse(term.base_quat_w, robot.data.gravity_vec_w)[:, 2]
    d_tilt = 1.0 - g_z.square()
    d_q = (robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]).abs().mean(-1)
    return gate.float() * torch.exp(-(d_foot + d_tilt + d_q) / 3.0)


def arm_posture(
    env: ManagerBasedRlEnv,
    command_name: str = GOAL_COMMAND,
    contacts_command_name: str = "acp_reference_contacts",
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """sum_arm (1 - b_arm) sum_j (q_j - q_0,j)^2 over the controlled shoulder / elbow / wrist joints of each arm; goal envs only (ACP-unspecified, added
    2026-12-03). The arm is free, b_arm = 0, when its elbow or hand (``ARMS``) is in measured contact with ``force_threshold`` — or, since 2026-12-05, when the
    planner gave the elbow or hand a contact target (``env.planner_target_mask`` (N, 9), written by the ACP runner's ``plan_contacts`` from the planner output of
    the observation the policy is acting on; the same rule as the imagination's ``ACPStage3MDP.goal_terms(planned_mask=...)``). Without the attribute (the
    parity check of ``check_stage3.py``) measured contact only, as before."""
    term = _goal_term(env, command_name)
    robot = term.robot
    if not hasattr(term, "_arm_ids"):
        term._arm_ids = arm_joint_ids(robot.joint_names, env.action_manager.get_term("joint_pos").target_ids.tolist())
    contact = acp_rewards.measured_contact_flags(env, contacts_command_name, force_threshold)
    planned = getattr(env, "planner_target_mask", None)  # (N, 9) bool: a valid planner target per contact body
    if planned is not None:
        planned = planned.to(device=env.device, dtype=torch.bool)
    dq2 = (robot.data.joint_pos - robot.data.default_joint_pos).square()
    out = torch.zeros(env.num_envs, device=env.device)
    for ids, links in zip(term._arm_ids, ARMS):
        busy = contact[:, list(links)].any(-1).float()
        if planned is not None:
            busy = torch.maximum(busy, planned[:, list(links)].any(-1).float())
        out = out + (1.0 - busy) * dq2[:, ids].sum(-1)
    return out * term.is_goal.float()


def _torso_id(env: ManagerBasedRlEnv, term: AcpStage3GoalCommand) -> int:
    """Body index of the torso of the env's robot profile (G1 ``torso_link``, RP1 ``waist_yaw_link``)."""
    return term.robot.find_bodies(env_profile(env).torso_link)[0][0]


def flat_orientation(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND) -> torch.Tensor:
    """T_ori |g_torso,xy|^2: horizontal components of the gravity in the torso frame (ACP-unspecified terrain mask: the foot terrains)."""
    term = _goal_term(env, command_name)
    g = quat_apply_inverse(term.robot.data.body_link_quat_w[:, _torso_id(env, term)], term.robot.data.gravity_vec_w)
    return g[:, :2].square().sum(-1) * term.flag("foot").float()


def ang_vel_xy(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND) -> torch.Tensor:
    """T_w |omega^W_torso,xy|^2: horizontal world angular velocity of the torso (ACP-unspecified terrain mask: the foot terrains)."""
    term = _goal_term(env, command_name)
    w = term.robot.data.body_link_ang_vel_w[:, _torso_id(env, term), :2]
    return w.square().sum(-1) * term.flag("foot").float()


def stumbling_links(env: ManagerBasedRlEnv, contacts_command_name: str = "acp_reference_contacts") -> torch.Tensor:
    """(N, 9) indicators 1[F_max_f,xy > 1.1 F_max_f,z + 1] of the 9 contact links, the maxima over the sensor-history window, without the
    terrain mask (the label of the learned stumbling prediction of the Stage 3 imagination)."""
    contacts: AcpReferenceContacts = env.command_manager.get_term(contacts_command_name)
    force = contacts.contact_sensor.data.force_history[:, contacts.contact_sensor_ids]  # (N, 9, H, 3)
    f_xy = force[..., :2].norm(dim=-1).amax(-1)
    f_z = force[..., 2].abs().amax(-1)
    return (f_xy > 1.1 * f_z + 1.0).float()


def stumbling(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND, contacts_command_name: str = "acp_reference_contacts") -> torch.Tensor:
    """T_st sum_f 1[F_max_f,xy > 1.1 F_max_f,z + 1] over the 9 contact links, the maxima over the sensor-history window (ACP-unspecified:
    the monitored links are the 9 contact links, the terrain mask the foot terrains)."""
    term = _goal_term(env, command_name)
    return stumbling_links(env, contacts_command_name).sum(-1) * term.flag("stumble").float()


class slippage(ManagerTermBase):
    """T_sl sum_f 1[t_contact_f > 0.026] 1[|v_f| > 0.5] over the 9 contact links: continuous contact for longer than 0.026 s (two control
    steps of the 50 Hz contact flag) and a world speed above 0.5 m/s (ACP-unspecified: the terrain mask is the foot terrains plus the box
    and uneven-climb terrains)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.command_name = cfg.params.get("command_name", GOAL_COMMAND)
        self.contacts_command_name = cfg.params.get("contacts_command_name", "acp_reference_contacts")
        self.contact_time = torch.zeros(env.num_envs, len(CONTACT_BODIES), device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.contact_time[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = GOAL_COMMAND,
        contacts_command_name: str = "acp_reference_contacts",
        force_threshold: float = 1.0,
        min_contact_time: float = 0.026,
        max_speed: float = 0.5,
    ) -> torch.Tensor:
        term = _goal_term(env, command_name)
        contact = acp_rewards.measured_contact_flags(env, contacts_command_name, force_threshold)
        self.contact_time = (self.contact_time + env.step_dt) * contact.float()
        contacts: AcpReferenceContacts = env.command_manager.get_term(contacts_command_name)
        speed = term.robot.data.body_link_lin_vel_w[:, contacts.contact_body_ids].norm(dim=-1)
        slip = (self.contact_time > min_contact_time) & (speed > max_speed)
        return slip.float().sum(-1) * term.flag("slip").float()


# ----------------------------------------------------------------------------------------------------------------------------------
# terminations
# ----------------------------------------------------------------------------------------------------------------------------------
def _ref_only_termination(func):
    def wrapped(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND, **params):
        return func(env, **params) & ~_goal_term(env, command_name).is_goal

    wrapped.__name__, wrapped.__doc__ = f"{func.__name__}_ref_only", f"``{func.__name__}`` of the reference envs only."
    return wrapped


dataset_exhausted_ref_only = _ref_only_termination(dataset_exhausted)


def pos_far_from_ref_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    return acp_terminations.pos_far_from_ref(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


def projected_gravity_far_from_ref_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    return acp_terminations.projected_gravity_far_from_ref(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


def pos_xy_far_from_ref_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    return acp_terminations.pos_xy_far_from_ref(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


def contact_violation_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    """``body_contact_violation`` of the reference envs only. A goal env has no reference of its own (its reference clip runs unused), so the
    test "the reference torso is clear of the terrain" means nothing there: the get-up tiles start lying on the floor and would end at step 1.
    The imagination of the goal rows has no such term either (``ACPStage3MDP.goal_termination``)."""
    return acp_terminations.body_contact_violation(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


class illegal_reset_contact_ref_only(illegal_reset_contact):
    """``illegal_reset_contact`` of the reference envs only: the guard catches reference starts inside the terrain (reset noise on a contact pose).
    The goal envs spawn on the spawn patches of their tile; on the get-up tiles they are dropped lying (``lying_height``), torso and pelvis on the floor."""

    def __call__(self, env: ManagerBasedRlEnv, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
        return super().__call__(env, **params) & ~_goal_term(env, goal_command_name).is_goal


def feet_far_from_ref_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    return acp_terminations.feet_far_from_ref(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


def pelvis_fall_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    """``pelvis_fall`` (``ACP_EVAL_TERMS``) of the reference envs only: a goal env has no reference of its own and ends on ``goal_fall``."""
    return acp_terminations.pelvis_fall(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


def clip_end_xy_far_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    """``clip_end_xy_far`` (``ACP_EVAL_TERMS``) of the reference envs only (the goal envs' reference clip runs unused)."""
    return acp_terminations.clip_end_xy_far(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


def clip_end_z_far_ref_only(env: ManagerBasedRlEnv, command_name: str, goal_command_name: str = GOAL_COMMAND, **params) -> torch.Tensor:
    """``clip_end_z_far`` (``ACP_EVAL_TERMS``) of the reference envs only (the goal envs' reference clip runs unused)."""
    return acp_terminations.clip_end_z_far(env, command_name, **params) & ~_goal_term(env, goal_command_name).is_goal


def goal_time_out(env: ManagerBasedRlEnv, command_name: str = GOAL_COMMAND) -> torch.Tensor:
    """Goal envs: the maximum goal-reaching episode duration (``goal_episode_s``, 20 s; Table S4: 15 s) is over."""
    term = _goal_term(env, command_name)
    return term.is_goal & (env.episode_length_buf * env.step_dt >= term.cfg.goal_episode_s)


def goal_fall(
    env: ManagerBasedRlEnv,
    command_name: str = GOAL_COMMAND,
    fall_margin: float = 0.25,
    tilt_threshold: float = 0.8,
    clearance_threshold: float = 0.3,
    scan_sensor: str = "critic_height_scanner",
) -> torch.Tensor:
    """ACP-unspecified fall of a goal env: the pelvis is below the lowest walkable surface of the tile (``fall_margin``), or, on the foot
    terrains, its projected gravity is further than ``tilt_threshold`` from upright (as ``base_pg_too_far``) or it is lower than
    ``clearance_threshold`` above the surface under it, or (tiles with ``GoalTile.fall_floor``, the ladder: 2026-12-13) it is lower than
    ``fall_floor`` above the floor of the tile."""
    from .observations import SCAN_NUM_X, SCAN_NUM_Y, _scan_height

    term = _goal_term(env, command_name)
    z = term.base_pos_w[:, 2]
    floor = term.tables.z_low[term.tile_id] + term.tables.origin[term.tile_id][:, 2]
    below = z < floor - fall_margin
    below = below | (z < floor + term.tables.fall_floor[term.tile_id])  # NaN (no fall_floor): False
    pg = quat_apply_inverse(term.base_quat_w, term.robot.data.gravity_vec_w)
    tilt = (pg - torch.tensor([0.0, 0.0, -1.0], device=pg.device)).norm(dim=-1) > tilt_threshold
    clearance = _scan_height(env, scan_sensor, 0.0)[:, SCAN_NUM_Y // 2, SCAN_NUM_X // 2]  # pelvis z - surface under the pelvis
    low = clearance < clearance_threshold
    return term.is_goal & (below | (term.flag("foot") & (tilt | low)))

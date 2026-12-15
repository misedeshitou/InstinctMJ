"""ACP Stage 2 / 3 planner training: episode recorder, success filters, hindsight labeling into a partitioned replay, the planner
trainer and the eta schedules (paper "Three-Stage Training Pipeline", "Hindsight Contact Labeling", Eq. 1-3, Tables S4 / S5).

Integration contract (runner hooks)
-----------------------------------
Construction (``ACPRunner.setup_training``)::

    self.recorder = EpisodeRecorder(N, device, max_steps=T)             # T: ``ACPRunner.planner_record_steps``; float16 proprio / points
    self.replay = PartitionedReplay(ref_capacity, tile_capacity, device)
    self.planner_trainer = PlannerTrainer(device, planner=self.planner)  # shares the module the frozen imagination planner uses

``collect`` (every real env step, right after ``env.step`` and BEFORE the done envs are reset)::

    self.recorder.step(
        proprio=obs_pre[:, :375],              # the 375 first entries of the policy observation the action was computed from
        goal=goal_pre,                         # (N, 3) the (noisy) goal command of that observation
        points=mdp.planner_points(scan_pre),   # (N, 187, 3) encoded planner points (x, y, pelvis_z - hit_z - 0.5) of that state
        contact_force_z=...,                   # (N, 9) vertical force of the CONTACT_LINKS after the step (state s1)
        body_pos_w=...,                        # (N, 9, 3) world position of the 9 contact bodies at s1 (contact point if in contact)
        pelvis_pos_w=..., pelvis_yaw=...,      # (N, 3), (N,) base pose at s1; the yaw is the heading of the base-yaw frame
        is_goal=...,                           # (N,) bool, goal-reaching env (Stage 3) vs reference-following env
        phase=phase1,                          # (N,) reference progress in [0, 1] (clip fraction) at s1, reference envs
        goal_xy=..., goal_dz=...,              # (N,) horizontal distance / |dz| of the base to the goal at s1, goal envs
        work_power=...,                        # (N,) optional, sum_j max(tau_j qd_j, 0) * dt of this control step, goal envs (summed until 0.2 m)
        terrain_type=..., tile=...,            # (N,) long, goal envs: terrain curriculum type and tile of the episode
    )
    if len(done_ids) > 0:                      # ``done`` of any kind: terminated, timeout, end of the clip
        eps = self.recorder.finish(done_ids)   # only SUCCESSFUL episodes (paper filter), goal segments already truncated at 0.2 m
        stats = add_episodes(self.replay, eps) # hindsight labels (1 N, 10 steps, 75 steps, footprint) -> replay partitions
        self.unwrapped.reset(env_ids=done_ids)

Reference progress must be the clip fraction at s1 (the end of a clip counts as 1.0). The recorder keeps the first ``max_steps``
steps of an episode (paper: at most 500); the success statistics keep running on the whole episode. The runner sizes it to the longest
episode that can succeed (``ACPRunner.planner_record_steps``: the episode cap or the longest clip, 20 s = 1000 steps for the RP1 Stage 2),
so a long clip that is tracked to its end is labelled to its end. An episode longer than the record is ``Episode.truncated``: its last
``LABEL_HORIZON + LABEL_MIN_SEGMENT`` stored steps are dropped, because their next contact onset may lie past the record.

``planner_update`` (once per iteration, after ``collect``, paper: ten optimizer updates per PPO iteration)::

    losses = self.planner_trainer.update(self.replay)    # None while len(replay) < 1000; else dict of mean loss parts

It should run in Stage 1 too once the recorder is on (planner initialization from the tracker's successful rollouts), not only for
``contact_source`` != "reference"; the recorded ``proprio`` / ``goal`` / ``points`` are the noisy values the tracker saw.

Planner inference (collection and imagination), occupancy threshold 0.5, k = 1::

    out = planner(proprio, goal, points)
    tgt, valid = AttentionContactPlanner.decode(out, points, k=1, occ_threshold=0.5)   # (B, 9, 3) in the base-yaw frame, invalid -> 0
    tgt, use_planner = mix_contacts(ref_tgt, tgt, eta_obs, generator)                  # whole command per env, no interpolation

The tracker's contact-target observation of the real env is replaced by ``tgt`` with the same mixing as in imagination. ``eta_obs`` /
``eta_rew`` follow ``eta(it, u_obs, N_ann)`` / ``eta(it, u_rew, N_ann)`` (Eq. 3, u_rew > u_obs; 1 / 1 in Stage 3, 0 / 0 in Stage 1).
The planner module is trained in place by the trainer, so a frozen imagination copy must be refreshed after ``update`` (or the
imagination must use ``planner_trainer.planner`` under ``torch.no_grad``).

``PlannerTrainer.state_dict()`` / ``load_state_dict()`` hold planner + Adam; the replay is not saved (it refills from collection).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .hindsight import LABEL_HORIZON, LABEL_MIN_SEGMENT, HindsightReplay, episode_success_goal, episode_success_reference, label_episode
from .planner import HANDS, NUM_BODIES, NUM_POINTS, PROPRIO_DIM, AttentionContactPlanner, GOAL_DIM, planner_loss
from .robot_profile import CONTACT_BODIES

# Table S5 / S4 constants
MAX_EPISODE_STEPS = 500  # the paper's record length (10 s), the default of ``EpisodeRecorder``; the runner passes its own
GOAL_TRUNCATE_DIST = 0.2
GOAL_QUALITY_MIN_DIST = 0.5
GOAL_Z_TOL = 0.1


# ----------------------------------------------------------------------------------------------------------------------
# Recorder
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Episode:
    """One finished episode: the stored segment (L, ...) and the running statistics of the whole episode."""

    proprio: torch.Tensor
    goal: torch.Tensor
    points: torch.Tensor
    contact_force_z: torch.Tensor
    body_pos_w: torch.Tensor
    pelvis_pos_w: torch.Tensor
    pelvis_yaw: torch.Tensor
    is_goal: bool
    start_phase: float
    end_phase: float
    min_xy_ok: float
    """Smallest horizontal goal distance over the steps with |dz| <= 0.1 m (inf if none)."""
    near_idx: int
    """First step index (episode time) within 0.2 m of the goal horizontally, -1 if none."""
    init_xy: float
    work: float
    """Goal episodes: positive mechanical work of the steps before ``near_idx`` (the supervised segment; the whole episode if ``near_idx`` is -1)."""
    terrain_type: int
    tile: int
    num_steps: int
    """Steps of the whole episode (the stored segment holds the first ``min(num_steps, max_steps)``)."""
    truncated: bool = False
    """The episode ran on past the stored segment (``num_steps > max_steps`` of the recorder): the last steps of the segment cannot be
    labelled, their next contact onset may lie beyond it (``label_episode_samples`` drops them)."""
    cmd_pos: torch.Tensor | None = None
    """(L, 9, 3) contact targets the env gave the tracker at every step (base-yaw frame of the estimated pose), recorder ``record_command``."""
    cmd_flag: torch.Tensor | None = None
    """(L, 9) validity of ``cmd_pos``."""
    ref_flag: torch.Tensor | None = None
    """(L, 9) instantaneous reference contact flags, recorder ``record_reference`` (strict success)."""
    ref_pos: torch.Tensor | None = None
    """(L, 9, 3) world reference contact points of ``ref_flag``."""

    @property
    def success(self) -> bool:
        if self.is_goal:
            return episode_success_goal(self.min_xy_ok)
        return episode_success_reference(self.start_phase, self.end_phase)

    @property
    def quality(self) -> float:
        """Goal episodes: positive mechanical work per unit initial horizontal goal distance (lower is better)."""
        return goal_quality(self.work, self.init_xy)

    def segment(self) -> "Episode":
        """The part used for planner supervision: goal episodes are cut before the first step within 0.2 m of the goal."""
        if not self.is_goal or self.near_idx < 0 or self.near_idx >= self.proprio.shape[0]:
            return self
        L = self.near_idx
        # a deliberate cut inside the record (paper: the steps after reaching the goal are not supervised), not a truncation
        return Episode(**{**self.__dict__, "truncated": False, **{k: getattr(self, k)[:L] for k in self.step_keys()}})

    def step_keys(self) -> tuple[str, ...]:
        """The per-step fields this episode holds (the optional ones only when recorded)."""
        return _STEP_KEYS + tuple(k for k in _OPT_STEP_KEYS if getattr(self, k) is not None)


_STEP_KEYS = ("proprio", "goal", "points", "contact_force_z", "body_pos_w", "pelvis_pos_w", "pelvis_yaw")
_OPT_STEP_KEYS = ("cmd_pos", "cmd_flag", "ref_flag", "ref_pos")


def goal_quality(work: float, init_xy: float) -> float:
    """Positive mechanical work normalized by the initial horizontal goal distance, denominator clamped below at 0.5 m."""
    return work / max(init_xy, GOAL_QUALITY_MIN_DIST)


class EpisodeRecorder:
    """GPU-resident per-env record of the current episode (first ``max_steps`` steps) plus running success statistics.

    Memory: ``num_envs * max_steps * bytes_per_step`` (``bytes_per_step``: the planner inputs (proprio, goal, points) in the float16
    ``store_dtype``, the label geometry (forces, positions, pelvis pose) float32; ~2 KB: 2048 envs x 1000 steps ~ 4 GiB)."""

    @staticmethod
    def bytes_per_step(proprio_dim: int = PROPRIO_DIM, store_dtype: torch.dtype = torch.float16) -> int:
        """Bytes of one recorded step of one env."""
        stored = proprio_dim + GOAL_DIM + NUM_POINTS * 3
        label = NUM_BODIES + NUM_BODIES * 3 + 3 + 1
        return stored * torch.empty((), dtype=store_dtype).element_size() + label * 4

    def __init__(self, num_envs: int, device: str = "cpu", max_steps: int = MAX_EPISODE_STEPS, store_dtype: torch.dtype = torch.float16, proprio_dim: int = PROPRIO_DIM,
                 record_command: bool = False, record_reference: bool = False):
        """``record_command``: also store the env's contact command of every step (``planner_label_source`` "command");
        ``record_reference``: also store the instantaneous reference contacts (``planner_strict_success``)."""
        self.N, self.T, self.device = num_envs, max_steps, device
        f32 = dict(dtype=torch.float32, device=device)
        sd = dict(dtype=store_dtype, device=device)
        self.proprio = torch.zeros(num_envs, max_steps, proprio_dim, **sd)
        self.goal = torch.zeros(num_envs, max_steps, GOAL_DIM, **sd)
        self.points = torch.zeros(num_envs, max_steps, NUM_POINTS, 3, **sd)
        self.force = torch.zeros(num_envs, max_steps, NUM_BODIES, **f32)
        self.body_pos = torch.zeros(num_envs, max_steps, NUM_BODIES, 3, **f32)
        self.pelvis = torch.zeros(num_envs, max_steps, 3, **f32)
        self.yaw = torch.zeros(num_envs, max_steps, **f32)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)  # steps of the current episode (not capped)
        self.is_goal = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.terrain_type = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.tile = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.start_phase = torch.zeros(num_envs, **f32)
        self.max_phase = torch.zeros(num_envs, **f32)
        self.min_xy_ok = torch.full((num_envs,), float("inf"), **f32)
        self.near_idx = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.init_xy = torch.zeros(num_envs, **f32)
        self.work = torch.zeros(num_envs, **f32)
        self.cmd_pos = torch.zeros(num_envs, max_steps, NUM_BODIES, 3, **f32) if record_command else None
        self.cmd_flag = torch.zeros(num_envs, max_steps, NUM_BODIES, dtype=torch.bool, device=device) if record_command else None
        self.ref_flag = torch.zeros(num_envs, max_steps, NUM_BODIES, dtype=torch.bool, device=device) if record_reference else None
        self.ref_pos = torch.zeros(num_envs, max_steps, NUM_BODIES, 3, **f32) if record_reference else None

    @torch.no_grad()
    def step(
        self,
        proprio: torch.Tensor,
        goal: torch.Tensor,
        points: torch.Tensor,
        contact_force_z: torch.Tensor,
        body_pos_w: torch.Tensor,
        pelvis_pos_w: torch.Tensor,
        pelvis_yaw: torch.Tensor,
        is_goal: torch.Tensor,
        phase: torch.Tensor,
        goal_xy: torch.Tensor,
        goal_dz: torch.Tensor,
        work_power: torch.Tensor | None = None,
        terrain_type: torch.Tensor | None = None,
        tile: torch.Tensor | None = None,
        cmd_pos: torch.Tensor | None = None,
        cmd_flag: torch.Tensor | None = None,
        ref_flag: torch.Tensor | None = None,
        ref_pos: torch.Tensor | None = None,
    ) -> None:
        """Append one control step for all envs. ``cmd_pos`` / ``cmd_flag`` (the env's contact command of the step) and ``ref_flag`` /
        ``ref_pos`` (the reference contacts of the step) are required when the recorder was built to store them. Planner inputs are those of the observation the action was computed from; forces,
        positions, progress (``phase`` for reference envs, ``goal_xy`` / ``goal_dz`` for goal envs) are measured after the step."""
        N, c = self.N, self.count
        first = c == 0
        is_goal = is_goal.to(self.device, torch.bool)
        phase, goal_xy, goal_dz = (x.to(self.device, torch.float32) for x in (phase, goal_xy, goal_dz))
        self.is_goal = is_goal
        # terrain type / tile of the episode: the values of its first step (the step that ends an episode is recorded after the env reset,
        # when the curriculum may already have moved the env to another level or, with the adaptive allocation, terrain type)
        if terrain_type is not None:
            self.terrain_type = torch.where(first, terrain_type.to(self.device, torch.long), self.terrain_type)
        if tile is not None:
            self.tile = torch.where(first, tile.to(self.device, torch.long), self.tile)
        # running statistics (whole episode)
        self.start_phase = torch.where(first, phase, self.start_phase)
        self.max_phase = torch.where(first, phase, torch.maximum(self.max_phase, phase))
        self.init_xy = torch.where(first, goal_xy, self.init_xy)
        ok = is_goal & (goal_dz.abs() <= GOAL_Z_TOL)
        self.min_xy_ok = torch.where(first, torch.full_like(goal_xy, float("inf")), self.min_xy_ok)
        self.min_xy_ok = torch.where(ok, torch.minimum(self.min_xy_ok, goal_xy), self.min_xy_ok)
        self.near_idx = torch.where(first, torch.full_like(c, -1), self.near_idx)
        self.near_idx = torch.where(is_goal & (self.near_idx < 0) & (goal_xy <= GOAL_TRUNCATE_DIST), c, self.near_idx)
        self.work = torch.where(first, torch.zeros_like(self.work), self.work)
        if work_power is not None:
            # only the steps of the supervised segment (``Episode.segment``: before the first step within GOAL_TRUNCATE_DIST): ``near_idx`` is
            # already updated, so the step that reaches 0.2 m and the standing after it until the time-out do not count
            before = is_goal & (self.near_idx < 0)
            self.work = self.work + torch.where(before, work_power.to(self.device, torch.float32), torch.zeros_like(self.work))
        # stored segment: the first T steps
        rows = (c < self.T).nonzero(as_tuple=False).squeeze(-1)
        if len(rows) > 0:
            t = c[rows]
            self.proprio[rows, t] = proprio[rows].to(self.proprio.dtype)
            self.goal[rows, t] = goal[rows].to(self.goal.dtype)
            self.points[rows, t] = points.reshape(N, NUM_POINTS, 3)[rows].to(self.points.dtype)
            self.force[rows, t] = contact_force_z[rows].to(torch.float32)
            self.body_pos[rows, t] = body_pos_w[rows].to(torch.float32)
            self.pelvis[rows, t] = pelvis_pos_w[rows].to(torch.float32)
            self.yaw[rows, t] = pelvis_yaw[rows].to(torch.float32)
            if self.cmd_pos is not None:
                self.cmd_pos[rows, t] = cmd_pos[rows].to(torch.float32)
                self.cmd_flag[rows, t] = cmd_flag[rows].bool()
            if self.ref_flag is not None:
                self.ref_flag[rows, t] = ref_flag[rows].bool()
                self.ref_pos[rows, t] = ref_pos[rows].to(torch.float32)
        self.count = c + 1

    @torch.no_grad()
    def finish(self, env_ids: torch.Tensor, only_successful: bool = True) -> list[Episode]:
        """Return the episodes of ``env_ids`` that just ended (successful ones only by default, goal segments truncated at the first step
        within 0.2 m of the goal) and reset those envs' records."""
        env_ids = env_ids.to(self.device, torch.long).reshape(-1)
        eps: list[Episode] = []
        if len(env_ids) == 0:
            return eps
        scal = torch.stack([self.is_goal[env_ids].float(), self.start_phase[env_ids], self.max_phase[env_ids], self.min_xy_ok[env_ids],
                            self.near_idx[env_ids].float(), self.init_xy[env_ids], self.work[env_ids], self.terrain_type[env_ids].float(),
                            self.tile[env_ids].float(), self.count[env_ids].float()], dim=1).cpu().tolist()  # fmt: skip
        for e, (g, sp, mp, mx, ni, ix, w, tt, ti, n) in zip(env_ids.tolist(), scal):
            L = min(int(n), self.T)
            if L == 0:
                continue
            ep = Episode(
                proprio=self.proprio[e, :L], goal=self.goal[e, :L], points=self.points[e, :L], contact_force_z=self.force[e, :L],
                body_pos_w=self.body_pos[e, :L], pelvis_pos_w=self.pelvis[e, :L], pelvis_yaw=self.yaw[e, :L], is_goal=bool(g),
                start_phase=sp, end_phase=mp, min_xy_ok=mx, near_idx=int(ni), init_xy=ix, work=w, terrain_type=int(tt), tile=int(ti),
                num_steps=int(n), truncated=int(n) > self.T,
                **{k: getattr(self, k)[e, :L] for k in _OPT_STEP_KEYS if getattr(self, k) is not None},
            )  # fmt: skip
            if only_successful and not ep.success:
                continue
            ep = ep.segment()
            eps.append(Episode(**{**ep.__dict__, **{k: getattr(ep, k).clone() for k in ep.step_keys()}}))  # the buffers are reused
        self.reset(env_ids)
        return eps

    def reset(self, env_ids: torch.Tensor) -> None:
        self.count[env_ids] = 0


# ----------------------------------------------------------------------------------------------------------------------
# Labeling into the replay
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def label_episode_samples(ep: Episode, label_source: str = "hindsight", **label_kwargs) -> dict[str, torch.Tensor] | None:
    """Hindsight labels of one (already segmented) episode as a replay batch, None if no step can be labelled.

    ``ep.truncated`` (the episode ran on past the record): the label of step t needs the onsets in (t, t + horizon], and an onset needs
    ``min_segment`` contact steps to count, so only the steps t <= L - 1 - horizon - min_segment of the L stored ones are labelled
    correctly; the rest would read "no contact ahead" where the record merely ends. They are dropped (labelled on the whole record first,
    so the kept labels are those of the full episode).

    ``label_source`` "command": a reference episode recorded with the env's command (``Episode.cmd_pos``) is labelled with it, every
    stored step (the command needs no look-ahead past the record); goal episodes stay hindsight-labelled."""
    if label_source not in ("hindsight", "command"):
        raise ValueError(f"label_source {label_source!r}: expected hindsight / command")
    if label_source == "command" and not ep.is_goal:
        if ep.cmd_pos is None:
            raise ValueError("label_source 'command': the episode was recorded without the env command (EpisodeRecorder record_command)")
        return dict(proprio=ep.proprio.float(), goal=ep.goal.float(), points=ep.points.float(), target_pos=ep.cmd_pos * ep.cmd_flag.unsqueeze(-1),
                    target_flag=ep.cmd_flag.clone())
    target_pos, target_flag = label_episode(ep.contact_force_z, ep.body_pos_w, ep.pelvis_pos_w, ep.pelvis_yaw, **label_kwargs)
    L = ep.proprio.shape[0]
    if ep.truncated:
        L -= label_kwargs.get("horizon", LABEL_HORIZON) + label_kwargs.get("min_segment", LABEL_MIN_SEGMENT)
        if L <= 0:
            return None
    return dict(proprio=ep.proprio[:L].float(), goal=ep.goal[:L].float(), points=ep.points[:L].float(), target_pos=target_pos[:L], target_flag=target_flag[:L])


STRICT_BODIES = tuple(i for i, n in enumerate(CONTACT_BODIES) if n.endswith(("_foot", "_hand")))
"""The bodies ``reference_contact_recall`` checks: the two feet and the two hands (user 2026-12-10)."""


def reference_contact_recall(ep: Episode, radius: float = 0.1, window: int = 25, force_threshold: float = 1.0,
                             bodies: tuple[int, ...] = STRICT_BODIES) -> list[float]:
    """Per body of ``bodies``: the share of the reference contact segments of the stored steps (runs of ``Episode.ref_flag``) that the robot
    met, NaN for a body without a reference segment. A segment [s, e] with reference onset point p = ``ref_pos[s]`` is met if, at some step
    of [s - ``window``, e + ``window``], the body is in contact (``contact_force_z`` > ``force_threshold``, the hindsight criterion) within
    ``radius`` (3D) of p (``body_pos_w``: the contact point)."""
    if ep.ref_flag is None:
        raise ValueError("reference_contact_recall: the episode was recorded without the reference contacts (EpisodeRecorder record_reference)")
    ref = ep.ref_flag.cpu().numpy()
    rpos = ep.ref_pos.cpu().numpy()
    touch = ep.contact_force_z.abs().cpu().numpy() > force_threshold
    bpos = ep.body_pos_w.cpu().numpy()
    L = ref.shape[0]
    out = []
    for b in bodies:
        f = ref[:, b]
        if not f.any():
            out.append(math.nan)
            continue
        edge = np.diff(np.concatenate([[0], f.astype(np.int8), [0]]))
        starts, ends = np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0] - 1
        near = touch[:, b]
        met = 0
        for s, e in zip(starts, ends):
            lo, hi = max(0, s - window), min(L, e + window + 1)
            d = np.linalg.norm(bpos[lo:hi, b] - rpos[s, b], axis=-1)
            met += bool((near[lo:hi] & (d <= radius)).any())
        out.append(met / len(starts))
    return out


def episode_strict_success(ep: Episode, min_recall: float = 0.8, **recall_kwargs) -> bool:
    """``planner_strict_success``: every checked body with a reference segment reaches ``min_recall`` (goal episodes: True)."""
    if ep.is_goal:
        return True
    return all(math.isnan(r) or r >= min_recall for r in reference_contact_recall(ep, **recall_kwargs))


UPPER_BODIES = tuple(i for i, n in enumerate(CONTACT_BODIES) if n.endswith(("_hand", "_elbow")))
"""The hands and elbows (``episode_hand_ok``)."""
FEET_BODIES = tuple(i for i, n in enumerate(CONTACT_BODIES) if n.endswith("_foot"))


def episode_hand_ok(ep: Episode, types: frozenset, min_steps: int, min_rise: float = 0.0, min_z: float = 0.0, force_threshold: float = 1.0) -> bool:
    """The hand admission gate (``planner_admit_hand_types``): False for a goal episode of one of ``types`` that climbed ``min_rise`` (the lower foot's
    highest point above its start) and has fewer than ``min_steps`` steps with a hand or elbow in contact (``contact_force_z`` > ``force_threshold``)
    at ``min_z`` or more above the start floor; True otherwise (reference episodes, other types, low climbs)."""
    if not ep.is_goal or ep.terrain_type not in types or ep.proprio.shape[0] == 0:
        return True
    feet_z = ep.body_pos_w[:, FEET_BODIES, 2].min(-1).values
    if float(feet_z.max() - feet_z[0]) < min_rise:
        return True
    up = list(UPPER_BODIES)
    touch = (ep.contact_force_z[:, up].abs() > force_threshold) & (ep.body_pos_w[:, up, 2] >= feet_z[0] + min_z)
    return int(touch.any(-1).sum()) >= min_steps


def add_episodes(replay: "PartitionedReplay", episodes: list[Episode], label_source: str = "hindsight", strict: dict | None = None,
                 hand_gate: dict | None = None, **label_kwargs) -> dict[str, float]:
    """Label the successful episodes and push them into the replay partition of their type. Returns counts for logging.

    ``strict``: the arguments of ``episode_strict_success`` (``min_recall``, ``radius``, ``window``); a reference episode that fails it is
    not added (counted in ``strict_rejected``). None: the paper filter only. ``label_source``: see ``label_episode_samples``."""
    stats = dict(ref_episodes=0, goal_episodes=0, goal_rejected=0, samples=0, strict_rejected=0, hand_rejected=0)
    for ep in episodes:
        if not ep.success or ep.proprio.shape[0] == 0:
            continue
        if strict is not None and not episode_strict_success(ep, **strict):
            stats["strict_rejected"] += 1
            continue
        if hand_gate is not None and not episode_hand_ok(ep, **hand_gate):  # (``hand_gate``: the arguments of ``episode_hand_ok``)
            stats["hand_rejected"] += 1
            continue
        batch = label_episode_samples(ep, label_source, **label_kwargs)
        if batch is None:  # truncated with no labelable step left
            continue
        if ep.is_goal:
            kept = replay.add_goal(batch, ep.terrain_type, ep.tile, ep.quality)
            stats["goal_episodes"] += int(kept)
            stats["goal_rejected"] += int(not kept)
            if kept:  # (the bursts of ``planner_burst_episodes`` count the kept episodes per goal tile; with FIFO eviction every one)
                stats.setdefault("goal_kept_keys", []).append((int(ep.terrain_type), int(ep.tile)))
        else:
            replay.add_reference(batch, ep.terrain_type, ep.tile)
            stats["ref_episodes"] += 1
        stats["samples"] += batch["proprio"].shape[0]
    return stats


class TileMixReplay:
    """A view of a :class:`PartitionedReplay` for one planner burst (``planner_burst_episodes``): ``new_frac`` of every sample from the goal
    tiles ``keys`` ((terrain type, tile) pairs; tile-uniform, then a stored sample uniformly), the rest from the whole replay."""

    def __init__(self, replay: "PartitionedReplay", keys: list[tuple[int, int]], new_frac: float):
        self.replay, self.new_frac = replay, new_frac
        self.tiles = [replay.tiles[tt][tile] for tt, tile in keys
                      if tt in replay.tiles and tile in replay.tiles[tt] and replay.tiles[tt][tile].total > 0]

    def __len__(self) -> int:
        return len(self.replay)

    def sample(self, n: int) -> dict[str, torch.Tensor]:
        n_new = int(round(n * self.new_frac)) if self.tiles else 0
        parts = [self.replay.sample(n - n_new)] if n - n_new > 0 else []
        if n_new > 0:
            dev = self.replay.device
            counts = torch.bincount(torch.randint(0, len(self.tiles), (n_new,)), minlength=len(self.tiles)).tolist()
            for t, c in zip(self.tiles, counts):
                if c > 0:
                    idx = torch.randint(0, t.total, (c,), device=dev)
                    parts.append({**{k: v[idx] for k, v in t.data.items()}, "ref_type": torch.full((c,), -1, dtype=torch.long, device=dev)})
        keys = parts[0].keys()
        perm = torch.randperm(n, device=self.replay.device)
        return {k: torch.cat([p[k] for p in parts])[perm] for k in keys}


# ----------------------------------------------------------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------------------------------------------------------
class _Tile:
    """Samples of one (terrain type, tile): the episodes concatenated in storage order with their quality."""

    def __init__(self):
        self.data: dict[str, torch.Tensor] | None = None
        self.quality: list[float] = []
        self.sizes: list[int] = []

    @property
    def total(self) -> int:
        return sum(self.sizes)

    def append(self, batch: dict[str, torch.Tensor], quality: float) -> None:
        self.data = batch if self.data is None else {k: torch.cat([self.data[k], batch[k]]) for k in self.data}
        self.quality.append(quality)
        self.sizes.append(batch["proprio"].shape[0])

    def evict_worst(self) -> int:
        """Drop the episode with the highest quality value (most work per distance; the oldest among equals); returns its index."""
        w = max(range(len(self.quality)), key=lambda i: (self.quality[i], -i))
        start = sum(self.sizes[:w])
        keep = torch.ones(self.total, dtype=torch.bool, device=self.data["proprio"].device)
        keep[start:start + self.sizes[w]] = False
        self.data = {k: v[keep] for k, v in self.data.items()}
        del self.quality[w], self.sizes[w]
        return w

    def evict_oldest(self) -> int:
        """Drop the first-stored episode (``PartitionedReplay.goal_fifo``); returns its index (0)."""
        n0 = self.sizes[0]
        self.data = {k: v[n0:] for k, v in self.data.items()}
        del self.quality[0], self.sizes[0]
        return 0


class PartitionedReplay:
    """Planner replay of Stage 2 / 3 (paper p22, "Planner optimization and hindsight replay"): a reference partition and a goal-reaching
    partition, each stratified by (terrain type, tile). Reference samples are kept per (terrain type, tile) in a ring of ``ref_tile_capacity``
    samples; goal-reaching samples per (terrain type, tile) with capacity ``tile_capacity`` and quality-based eviction (the episodes with the
    lowest normalized work stay). Reference samples added without a terrain type / tile go to the plain ring ``ref`` (a stratum of their own).

    ``sample``: the two partitions contribute proportionally to their stored sample counts; inside a partition the terrain type is uniform,
    then the tile of that type, then the stored timestep of the tile. ``add`` is the reference-partition alias that makes it a drop-in for
    :class:`HindsightReplay`.

    ``store_dtype``: storage dtype of the planner inputs (proprio, goal, points). Default float16: the :class:`EpisodeRecorder` records them in
    float16, so the replay keeps them losslessly at half the bytes; ``sample`` returns them in this dtype (the trainer casts to float32).
    :meth:`limit_reference_memory` bounds the (type, tile) rings when there are many tiles (one per clip)."""

    def __init__(self, ref_capacity: int, tile_capacity: int, device: str = "cpu", ref_tile_capacity: int | None = None, proprio_dim: int = PROPRIO_DIM,
                 store_dtype: torch.dtype = torch.float16):
        self.device, self.tile_capacity = device, tile_capacity
        self.ref_tile_capacity = ref_capacity if ref_tile_capacity is None else ref_tile_capacity
        self.ref_capacity = ref_capacity
        self.proprio_dim = proprio_dim
        self.store_dtype = store_dtype
        self.ref = HindsightReplay(0, device, proprio_dim, store_dtype)  # the plain ring is allocated when the first sample without identity arrives
        self.ref_tiles: dict[int, dict[int, HindsightReplay]] = {}
        self.tiles: dict[int, dict[int, _Tile]] = {}
        self.goal_fifo = False  # True: goal tiles evict their oldest episode instead of the worst-quality one (``planner_burst_episodes``)

    @property
    def goal_size(self) -> int:
        return sum(t.total for tt in self.tiles.values() for t in tt.values())

    @property
    def ref_size(self) -> int:
        return len(self.ref) + sum(len(r) for tt in self.ref_tiles.values() for r in tt.values())

    def __len__(self) -> int:
        return self.ref_size + self.goal_size

    @property
    def sample_bytes(self) -> int:
        """Bytes of one stored sample."""
        return HindsightReplay.sample_bytes(self.proprio_dim, self.store_dtype)

    def limit_reference_memory(self, budget_bytes: int, max_tiles: int) -> int:
        """Lower the capacity of the (type, tile) rings so that ``max_tiles`` full rings fit in ``budget_bytes`` (every ring allocates its full
        capacity on its first sample, on the replay's device). Without it, a dataset with one tile per clip (RP1: 1307 clips x 5000 samples)
        grows the reference partition to tens of GiB during Stage 2. Call it before the first sample. Returns the ring capacity."""
        if self.ref_tiles:
            raise RuntimeError("limit_reference_memory: rings are already allocated")
        self.ref_tile_capacity = max(1, min(self.ref_tile_capacity, budget_bytes // (max(max_tiles, 1) * self.sample_bytes)))
        return self.ref_tile_capacity

    @property
    def reference_allocated_bytes(self) -> int:
        """Bytes currently allocated by the reference partition (the plain ring and the (type, tile) rings)."""
        rings = [self.ref] + [r for tt in self.ref_tiles.values() for r in tt.values()]
        return sum(v.numel() * v.element_size() for r in rings for v in r.data.values())

    def add_reference(self, batch: dict[str, torch.Tensor], terrain_type: int | None = None, tile: int | None = None) -> None:
        if terrain_type is None:
            if self.ref.capacity == 0:
                self.ref = HindsightReplay(self.ref_capacity, self.device, self.proprio_dim, self.store_dtype)
            self.ref.add(batch)
            return
        rings = self.ref_tiles.setdefault(terrain_type, {})
        if tile not in rings:  # (not ``setdefault(tile, HindsightReplay(...))``: that would allocate a full ring on every call)
            rings[tile] = HindsightReplay(self.ref_tile_capacity, self.device, self.proprio_dim, self.store_dtype)
        rings[tile].add(batch)

    add = add_reference

    def add_goal(self, batch: dict[str, torch.Tensor], terrain_type: int, tile: int, quality: float) -> bool:
        """Store a goal-reaching episode in its tile and evict the worst-quality episodes of the tile down to the capacity. Returns
        whether the new episode is still stored."""
        n = batch["proprio"].shape[0]
        if n == 0:
            return False
        keys = HindsightReplay.shapes
        batch = {k: batch[k][-self.tile_capacity:].to(self.device, HindsightReplay.dtype_of(k, self.store_dtype)) for k in keys}
        t = self.tiles.setdefault(terrain_type, {}).setdefault(tile, _Tile())
        t.append(batch, quality)
        new = len(t.sizes) - 1
        while t.total > self.tile_capacity:
            w = t.evict_oldest() if self.goal_fifo else t.evict_worst()
            if w == new:
                return False
            new -= w < new
        return True

    def sample(self, n: int) -> dict[str, torch.Tensor]:
        n_ref, n_goal = self.ref_size, self.goal_size
        if n_ref + n_goal == 0:
            raise ValueError("cannot sample from an empty replay")
        n_g = int((torch.rand(n) < n_goal / (n_ref + n_goal)).sum())
        parts = []
        if n - n_g > 0:
            parts.append(self._sample_reference(n - n_g))
        if n_g > 0:
            parts.append(self._sample_goal(n_g))
        if len(parts) == 1:
            return parts[0]
        perm = torch.randperm(n, device=self.device)
        return {k: torch.cat([p[k] for p in parts])[perm] for k in parts[0]}

    def _sample_reference(self, n: int) -> dict[str, torch.Tensor]:
        """Terrain type uniform, then tile uniform among the tiles of the type, then a stored sample of the tile uniformly (the plain ring of
        the samples added without identity is one more stratum). Every sample carries ``ref_type``: its terrain type (-1: the plain ring)."""
        strata = [(tt, [r for r in d.values() if len(r) > 0]) for tt, d in self.ref_tiles.items()]
        strata = [(tt, rings) for tt, rings in strata if rings]
        if len(self.ref) > 0:
            strata.append((-1, [self.ref]))
        type_pick = torch.randint(0, len(strata), (n,))
        out: list[dict[str, torch.Tensor]] = []
        for i, (tt, rings) in enumerate(strata):
            m = int((type_pick == i).sum())
            if m == 0:
                continue
            counts = torch.bincount(torch.randint(0, len(rings), (m,)), minlength=len(rings)).tolist()
            for r, c in zip(rings, counts):
                if c > 0:
                    out.append({**r.sample(c), "ref_type": torch.full((c,), int(tt), dtype=torch.long, device=self.device)})
        return {k: torch.cat([o[k] for o in out]) for k in out[0]}

    def _sample_goal(self, n: int) -> dict[str, torch.Tensor]:
        types = [tt for tt, d in self.tiles.items() if any(t.total > 0 for t in d.values())]
        type_pick = torch.randint(0, len(types), (n,))
        out: list[dict[str, torch.Tensor]] = []
        for i, tt in enumerate(types):
            m = int((type_pick == i).sum())
            if m == 0:
                continue
            tiles = [t for t in self.tiles[tt].values() if t.total > 0]
            counts = torch.bincount(torch.randint(0, len(tiles), (m,)), minlength=len(tiles)).tolist()
            for t, c in zip(tiles, counts):
                if c > 0:
                    idx = torch.randint(0, t.total, (c,), device=self.device)
                    out.append({**{k: v[idx] for k, v in t.data.items()}, "ref_type": torch.full((c,), -1, dtype=torch.long, device=self.device)})  # (goal samples: no reference type)
        return {k: torch.cat([o[k] for o in out]) for k in out[0]}


# ----------------------------------------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------------------------------------
class PlannerTrainer:
    """Owns the planner and its Adam optimizer (Table S5: lr 1e-4, betas (0.9, 0.999), eps 1e-8, no weight decay)."""

    def __init__(
        self,
        device: str = "cpu",
        lr: float = 1e-4,
        planner: AttentionContactPlanner | None = None,
        updates_per_iter: int = 10,
        batch_size: int = 4096,
        sub_batches: int = 8,
        min_entries: int = 1000,
        hand_pos_weight: torch.Tensor | None = None,
        pretrain_replay: "PartitionedReplay | None" = None,
        pretrain_frac: float = 0.0,
    ):
        if batch_size % sub_batches != 0:
            raise ValueError("batch_size must be a multiple of sub_batches")
        self.device = device
        self.planner = (planner if planner is not None else AttentionContactPlanner()).to(device)
        self.opt = torch.optim.Adam(self.planner.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        self.updates_per_iter, self.batch_size, self.sub_batches, self.min_entries = updates_per_iter, batch_size, sub_batches, min_entries
        self.hand_pos_weight = None if hand_pos_weight is None else hand_pos_weight.to(device, torch.float32)
        """(reference terrain types,) BCE weight of the hands' positive occupancy labels per reference terrain type (``ref_type`` of the
        replay samples; samples without a type, -1, and the other bodies: 1). None: plain BCE."""
        self.pretrain_replay, self.pretrain_frac = pretrain_replay, (pretrain_frac if pretrain_replay is not None else 0.0)
        """A fixed replay (the pretraining data) that every batch draws ``pretrain_frac`` of its samples from (``planner_pretrain_replay``)."""
        self.num_updates = 0
        self.aux = None
        """Optional extra loss of every optimizer step (``planner_anchor.PlannerAnchor.loss``): ``aux(planner)`` -> (loss, parts) or None."""

    def set_lr(self, lr: float) -> None:
        """Learning rate of the planner optimizer (after ``load_state_dict``, which restores the saved one)."""
        for g in self.opt.param_groups:
            g["lr"] = lr

    def sample(self, replay: "HindsightReplay | PartitionedReplay") -> dict[str, torch.Tensor]:
        """One batch: ``pretrain_frac`` of it from the pretraining replay, the rest from ``replay``, shuffled."""
        n_pre = int(round(self.pretrain_frac * self.batch_size))
        if n_pre == 0:
            return replay.sample(self.batch_size)
        a, b = replay.sample(self.batch_size - n_pre), self.pretrain_replay.sample(n_pre)
        keys = [k for k in a if k in b]
        perm = torch.randperm(self.batch_size, device=self.device)
        return {k: torch.cat([a[k].to(self.device), b[k].to(self.device, a[k].dtype)])[perm] for k in keys}

    def pos_weight(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """(B, 9) occupancy pos_weight of a replay batch (``hand_pos_weight`` of the sample's reference terrain type on the hands, else 1)."""
        if self.hand_pos_weight is None or "ref_type" not in batch:
            return None
        rt = batch["ref_type"].to(self.device)
        w = torch.where(rt >= 0, self.hand_pos_weight[rt.clamp_min(0)], torch.ones_like(rt, dtype=torch.float32))
        pw = torch.ones(rt.shape[0], NUM_BODIES, device=self.device)
        pw[:, list(HANDS)] = w[:, None]
        return pw

    def update(self, replay: HindsightReplay | PartitionedReplay) -> dict[str, float] | None:
        """One planner iteration: ``updates_per_iter`` optimizer steps, each on ``batch_size`` samples accumulated over ``sub_batches``.
        Returns the mean loss parts (affordance, occupancy, occ_acc, top1_err), or None while the replay holds < ``min_entries``."""
        if len(replay) < self.min_entries:
            return None
        self.planner.train()
        acc: dict[str, torch.Tensor] = {}
        for _ in range(self.updates_per_iter):
            batch = self.sample(replay)
            self.opt.zero_grad(set_to_none=True)
            valid_batch = batch["target_flag"].to(self.device).sum()  # Eq. 2 normalizes by the valid targets of the whole batch
            pw = self.pos_weight(batch)
            for sub in range(self.sub_batches):
                sl = slice(sub * self.batch_size // self.sub_batches, (sub + 1) * self.batch_size // self.sub_batches)
                proprio, goal, points = (batch[k][sl].to(self.device, torch.float32) for k in ("proprio", "goal", "points"))
                tpos, tflag = batch["target_pos"][sl].to(self.device, torch.float32), batch["target_flag"][sl].to(self.device)
                loss, parts = planner_loss(
                    self.planner(proprio, goal, points), points, tpos, tflag, affordance_norm=valid_batch, occupancy_weight=1.0 / self.sub_batches,
                    pos_weight=None if pw is None else pw[sl],
                )  # the sub-batch losses sum to the loss of the whole batch
                loss.backward()
                for k, v in parts.items():
                    acc[k] = acc.get(k, 0.0) + (v if k == "affordance" else v / self.sub_batches)  # affordance: already a share of the batch
            if self.aux is not None:
                extra = self.aux(self.planner)
                if extra is not None:
                    extra[0].backward()
                    for k, v in extra[1].items():
                        acc[k] = acc.get(k, 0.0) + v
            self.opt.step()
            self.num_updates += 1
        return {k: float(v) / self.updates_per_iter for k, v in acc.items()}

    def state_dict(self) -> dict:
        return dict(planner=self.planner.state_dict(), opt=self.opt.state_dict(), num_updates=self.num_updates)

    def load_state_dict(self, state: dict) -> None:
        self.planner.load_state_dict(state["planner"])
        self.opt.load_state_dict(state["opt"])
        self.num_updates = state["num_updates"]


def load_saved_replay(path: str, device: str, group_names: list[str] | None = None, clip_names: list[str] | None = None,
                      check_switches: bool = False) -> tuple["PartitionedReplay", dict]:
    """The reference replay saved by ``scripts/acp/pretrain_planner.py collect`` (rings per (group, clip)) as a ``PartitionedReplay`` on
    ``device``, and the saved dict. ``group_names`` / ``clip_names``: the runner's groups and clips; the saved replay must have the same
    (same dataset version: its terrain types and tiles index them). ``check_switches``: its labels must be of this process's plan-B switches
    (``planb.check_labels``; recorded in the replay since 2026-12-11, else in the ``collect.json`` next to it)."""
    import json
    import os

    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not saved["rings"]:
        raise SystemExit(f"{path}: no samples (the collection recorded no successful episode; a Stage 1 checkpoint that does not yet finish clips?)")
    if group_names is not None and list(saved["group_names"]) != list(group_names):
        raise ValueError(f"{path}: saved groups {saved['group_names']} != the runner's {group_names} (another dataset?)")
    if clip_names is not None and list(saved.get("clip_names", [])) != list(clip_names):
        diff = sorted(set(saved.get("clip_names", [])) ^ set(clip_names))
        raise ValueError(f"{path}: saved clips differ from the runner's dataset (another dataset version?): {diff[:10]}")
    if check_switches:
        from instinct_mj.tasks.acp import planb

        rec = saved.get("planb")
        side = os.path.join(os.path.dirname(path), "collect.json")
        if rec is None and os.path.exists(side):
            with open(side) as f:
                rec = json.load(f).get("planb")
        planb.check_labels(rec, path)
        print(f"[planner] {path}: labels {saved.get('labels', '?')}, plan-B switches match", flush=True)
    cap = max(r["data"]["proprio"].shape[0] for r in saved["rings"])
    proprio_dim = saved["rings"][0]["data"]["proprio"].shape[1]
    replay = PartitionedReplay(cap, cap, device, cap, proprio_dim)
    for r in saved["rings"]:
        replay.add_reference({k: v.to(device) for k, v in r["data"].items()}, r["type"], r["tile"])
    return replay, saved


# ----------------------------------------------------------------------------------------------------------------------
# Schedules / mixing
# ----------------------------------------------------------------------------------------------------------------------
def eta(u: float, u_start: float, n_ann: float) -> float:
    """Eq. (3): 0 for u <= u_start, linear ramp (u - u_start) / n_ann up to u_start + n_ann, 1 afterwards."""
    if u <= u_start:
        return 0.0
    if u >= u_start + n_ann:
        return 1.0
    return (u - u_start) / n_ann


def mix_contacts(
    ref_targets: torch.Tensor | tuple[torch.Tensor, ...],
    planner_targets: torch.Tensor | tuple[torch.Tensor, ...],
    eta_obs: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor | tuple[torch.Tensor, ...], torch.Tensor]:
    """Per env, the complete planner command with probability ``eta_obs`` and the complete reference command otherwise (no
    interpolation). Targets are (N, ...) tensors or tuples of them (e.g. targets and validity), which share the per-env choice.
    Returns the mixed targets and the (N,) bool mask of the envs that got the planner command."""
    ref = ref_targets if isinstance(ref_targets, tuple) else (ref_targets,)
    plan = planner_targets if isinstance(planner_targets, tuple) else (planner_targets,)
    use = torch.rand(ref[0].shape[0], device=ref[0].device, generator=generator) < eta_obs
    mixed = tuple(torch.where(use.view(-1, *[1] * (r.dim() - 1)), p, r) for r, p in zip(ref, plan))
    return (mixed if isinstance(ref_targets, tuple) else mixed[0]), use

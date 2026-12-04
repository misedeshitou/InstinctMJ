"""The policy grasp (``ACP_GRASP=policy``, ``tasks/acp/grasp.py`` ``PolicyGrasp``) in imagination: the hold state of every imagined env, advanced by the same rule as
the simulation, the world-model context of the hold and the ``grip_state`` observation.

The hold is no world-model output: it is a deterministic function of the grip action, the grip points of the (imagined) state and the bars of the env's
terrain, so the imagination applies ``grasp.policy_grip_rule`` (engage / release, once per env step, before the world-model step) and ``grasp.grip_slip``
(after it: the simulation tests the slip every substep, the imagination on the end state) to its own states. The world model sees the hold through its
context (``ctx``: the hold m = held x grip strength g and the spring vector m R_pelvis^T (anchor - grip point), 8 entries; it learns the pull of the spring
from the real transitions, whose context is the hold the simulation used, ``PolicyGrasp.step_held`` / ``step_anchor`` and the step's grip action). With the
grip strength (``PolicyGraspCfg.soft``) g = sigmoid(a / tau) is differentiable in the policy's grip action: the imagination's gradient reaches it through
the world-model context and the rewards ``track_grasp`` / ``grip_effort`` (:meth:`GripModel.hold`). Hold state = (held (B, 2) bool = attached, anchor
(B, 2, 3) world, bar (B, 2) long, cooldown (B, 2) long env steps).

Without a live policy grasp in the env (no grippable bar in the dataset) the model is inactive: nothing is held, the observation and the context are zero.
"""

from __future__ import annotations

import torch

from instinct_mj.rl.supermimic.rotations import mv
from instinct_mj.tasks.acp.grasp import PolicyGrasp, grip_obs_noise, grip_observation, grip_slip, grip_strength, nearest_bar, policy_grip_rule

from .motion import PELVIS
from .robot_profile import CONTACT_BODIES

HANDS = (CONTACT_BODIES.index("left_hand"), CONTACT_BODIES.index("right_hand"))
WM_CTX_DIM = 8
"""World-model context of the hold: m = held x g (2), m R_pelvis^T (anchor - grip point) (2 x 3)."""


class GripModel:
    def __init__(self, env, motion, device: str):
        env = env.unwrapped if hasattr(env, "unwrapped") else env
        grasp = getattr(env, "grasp", None)
        self.active = isinstance(grasp, PolicyGrasp)
        self.device, self.motion = device, motion
        self.hands = torch.tensor(HANDS, device=device)
        M, T = motion.table_flag.shape[:2]
        self.label_table = torch.zeros(M, T, 2, dtype=torch.bool, device=device)
        if not self.active:
            self.cfg = getattr(env.cfg, "grasp", None)
            self.clip_cand = torch.full((M, 1), -1, dtype=torch.long, device=device)
            self.goal_cand = None
            return
        self.cfg = grasp.cfg
        self.center, self.rot, self.half, self.kind = (x.to(device) for x in (grasp.bar_center, grasp.bar_rot, grasp.bar_half, grasp.bar_kind))
        self.r_hand = grasp.r_hand_d.to(device)
        self.offset = grasp.grip_offset.to(device)  # (2, 3) hand frame
        self.delay = grasp.delay_steps
        row = grasp.clip_row.to(device)  # motion (clip) id -> row of the grasp tables (-1: no grippable clip)
        assert len(row) == M, "the grasp tables and the motion library list the same clips"
        cand = grasp.clip_bars.to(device)[row.clamp(min=0)]
        cand = torch.where((row >= 0).unsqueeze(-1), cand, torch.full_like(cand, -1))
        goal = grasp.goal_tile_bars.to(device) if grasp.goal_tile_bars is not None else None
        K = max(cand.shape[1], goal.shape[1] if goal is not None else 1)
        pad = lambda x: torch.cat((x, torch.full((x.shape[0], K - x.shape[1]), -1, dtype=x.dtype, device=device)), 1)  # noqa: E731
        self.clip_cand = pad(cand)
        self.goal_cand = pad(goal) if goal is not None else None
        tab = grasp.table.to(device)[row.clamp(min=0)] >= 0  # (M, Tg, 2) the reference hand holds a bar at the sidecar frame
        tab = tab & (row >= 0)[:, None, None]
        n = min(T, tab.shape[1])
        self.label_table[:, :n] = tab[:, :n]

    # ---------------- state ----------------
    def zero_state(self, B: int) -> tuple[torch.Tensor, ...]:
        dev = self.device
        return (torch.zeros(B, 2, dtype=torch.bool, device=dev), torch.zeros(B, 2, 3, device=dev), torch.full((B, 2), -1, dtype=torch.long, device=dev),
                torch.zeros(B, 2, dtype=torch.long, device=dev))  # fmt: skip

    def candidates_ref(self, f: torch.Tensor, clip_id: torch.Tensor) -> torch.Tensor:
        """(B, K) the bars of the clip of the global frames ``f`` (``clip_id``: the motion library's frame -> clip table)."""
        return self.clip_cand[clip_id[f]]

    def candidates_goal(self, tile: torch.Tensor) -> torch.Tensor:
        """(B, K) the bars of the arena tiles ``tile`` (world frame; none without goal bars)."""
        if self.goal_cand is None:
            return torch.full((tile.shape[0], self.clip_cand.shape[1]), -1, dtype=torch.long, device=tile.device)
        return self.goal_cand[tile]

    def grip_points(self, fk) -> tuple[torch.Tensor, torch.Tensor]:
        """Grip points (B, 2, 3) and their velocities of ``kin.forward(_all)`` output (the hands are contact links 7 / 8)."""
        p, R, v, w = (x[:, self.hands] for x in fk[:4])
        off = mv(R, self.offset.expand(p.shape[0], -1, -1))
        return p + off, v + torch.cross(w, off, dim=-1)

    def _nearest(self, p, cand, origin):
        return nearest_bar(p, cand, origin, self.center, self.rot, self.half, self.kind)

    @torch.no_grad()
    def engage(self, state, command: torch.Tensor, fk, cand: torch.Tensor, origin: torch.Tensor):
        """The hold of the step from the hold before it, the grip actions ``command`` (B, 2) and the state's ``fk`` (``grasp.policy_grip_rule``)."""
        if not self.active:
            return state
        held, anchor, bar, cooldown = state
        p, v = self.grip_points(fk)
        near, q, n, d = self._nearest(p, cand, origin)
        held, anchor, bar, cooldown, _ = policy_grip_rule(self.cfg, self.r_hand, command.detach(), held, anchor, bar, cooldown, v, near, q, n, d)
        return held, anchor, bar, cooldown

    @torch.no_grad()
    def slip(self, state, fk1):
        """The slip test on the end state of the step (``grasp.grip_slip``); a released hand forgets its bar."""
        if not self.active:
            return state
        held, anchor, bar, cooldown = state
        p, _ = self.grip_points(fk1)
        held, cooldown, _ = grip_slip(self.cfg, held, anchor, p, cooldown, self.delay)
        return held, anchor, torch.where(held, bar, torch.full_like(bar, -1)), cooldown

    def strength(self, command: torch.Tensor) -> torch.Tensor:
        """Grip strength g (B, 2) of the grip actions (``grasp.grip_strength``; differentiable with the grip strength, 0 / 1 otherwise)."""
        return grip_strength(self.cfg, command)

    def hold(self, held: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        """The hold m = held x g (B, 2) of the hands (float): the scale of their spring force, the input of ``track_grasp`` / ``grip_effort``."""
        return held.to(command.dtype) * self.strength(command)

    def wm_context(self, held: torch.Tensor, anchor: torch.Tensor, fk, command: torch.Tensor) -> torch.Tensor:
        """(B, 8) context of the hold used during a step from the state of ``fk`` with the grip actions ``command``: m = held x g, then m R_pelvis^T (anchor -
        grip point) (differentiable in the state and, with the grip strength, in the command; zeros for the free hands)."""
        if not self.active:
            return torch.zeros(fk[0].shape[0], WM_CTX_DIM, device=fk[0].device, dtype=fk[0].dtype)
        p, _ = self.grip_points(fk)
        R = fk[1][:, PELVIS]
        m = self.hold(held, command.to(p.dtype))
        e = mv(R.transpose(-1, -2).unsqueeze(1), anchor.detach() - p) * m.unsqueeze(-1)
        return torch.cat((m, e.flatten(1)), -1)

    def observation(self, held: torch.Tensor, fk, cand: torch.Tensor, origin: torch.Tensor, est_yaw: torch.Tensor, noisy: bool = True) -> torch.Tensor:
        """``grip_state`` of an imagined state (``fk``; the estimated pelvis heading ``est_yaw``), as the env's term (``noisy``: its vector noise)."""
        B = fk[0].shape[0]
        if not self.active:
            return torch.zeros(B, 8, device=fk[0].device, dtype=fk[0].dtype)
        p, _ = self.grip_points(fk)
        with torch.no_grad():
            _, q, _, d = self._nearest(p.detach(), cand, origin)
        obs = grip_observation(self.cfg, held, p, q, d, est_yaw)
        return grip_obs_noise(self.cfg, obs) if noisy and self.cfg.obs_noise > 0 else obs

    def label(self, f: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """(B, 2) the reference hand holds a bar at the reference time of (``f``, ``phase``) (``track_grasp``)."""
        return self.label_table[self.motion.table_index(f, phase)]

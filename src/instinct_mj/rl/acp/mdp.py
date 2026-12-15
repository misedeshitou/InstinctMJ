"""Analytic MDP of the ACP tracking task (``Instinct-ACP-Track-G1-v1``) shared by the simulator labels and the world model.

State tuple ``S = (p, R, v, w, q, qd)`` as in ``instinct_mj.rl.supermimic.mdp`` (root = ``pelvis``, the 23 joints of the robot in simulator
order). The *base* of the task is the PELVIS (IMU, scans, goal and contact frames, base rewards / terminations): pelvis quantities
come from the forward kinematics of the 9 contact links (``CONTACT_LINKS``, the pelvis is one of them). Everything mirrors
``instinct_mj.tasks.acp``: the ``policy`` observation group (``acp_env_cfg.make_observations``), the Table 3 rewards
(``tasks/acp/mdp/rewards.py``) and the terminations (``tasks/acp/mdp/failure.py``, the failure tests the env terminations and the evaluation use); the weights, kernel scales, thresholds
and noise ranges are read from the live env.

The domain-randomization context ``xi`` of an env (what the world model conditions on) is laid out in ``AcpDims.xi_*``: the encoder bias
and the action delay change every episode, the rest is constant after startup.

The sizes that depend on the number of joints of the robot are ``AcpDims`` (``ACPMDP.dims``, from the env's robot); the module constants below
are those of the G1 (23 joints), kept for the scripts and the Stage 3 runner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from instinct_mj.rl.supermimic.mdp import invariant_features
from instinct_mj.rl.supermimic.rotations import mat_to_6d, mat_to_quat, mm, mv, rot_angle_sq, yaw_mat
from instinct_mj.rl.supermimic.terrain import HeightScanner

from .kinematics import ACPKinematics
from .motion import NUM_CONTACT, PELVIS, ACPMotion
from .robot_profile import CONTACT_BODIES, FEET, env_profile
from .sdf_contact import VIOLATION_D, VIOLATION_REF_CLEARANCE, VIOLATION_TAU, get_violation_sdf
from instinct_mj.tasks.acp.mdp.observations import PI_SCANNER, PI_WIDE_SHAPE, WIDE_SCAN_NUM_X, WIDE_SCAN_NUM_Y, pi_scan_dim, pi_wide_offsets, wide_scan_offsets
from instinct_mj.tasks.acp.mdp import scan_view
from instinct_mj.tasks.acp.mdp import failure
from instinct_mj.tasks.acp.mdp.rewards import contact_label_value, contact_target_distance, label_asym_vectors

SCAN_NY, SCAN_NX = 11, 17  # planner scan, y-major (y outer, x inner), as the env
TRACKER_Y, TRACKER_X = slice(2, 9), slice(4, 13)  # tracker scan = central 7 (y) x 9 (x) block
SCAN_OFFSET = 0.5  # scan value = pelvis_z - ground_z - 0.5
ODO_HIST = 6  # pelvis pose history length of the odometry model (``PelvisRayCastSensorCfg.history_length``)
OBS_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_action")
NUM_MASS = 13  # bodies of the mass context: the torso and the 12 leg links (hip pitch / roll / yaw, knee, ankle pitch / roll)


def acp_dims(env) -> "AcpDims":
    """The sizes of a live env: its robot joints and the tracker scan of the policy group."""
    env = env.unwrapped if hasattr(env, "unwrapped") else env
    terms = env.cfg.observations["policy"].terms
    scan = pi_scan_dim(terms["tracker_height_scan"].params.get("grid", "scan"))
    return AcpDims(len(env.scene["robot"].joint_names), scan_dims=scan)


@dataclass(frozen=True)
class AcpDims:
    """Sizes of the task for a robot of ``num_j`` joints (G1: 23, the wrists of the playground G1 are welded; RP1: 24); all joints are action joints."""

    num_j: int
    scan_dims: int = 63
    """Tracker scan of the policy observation: 63 (9 x 7, the paper) or 187 (17 x 11, ``ACP_PI_SCAN=wide``)."""

    @property
    def act_dim(self) -> int:
        return self.num_j

    @property
    def proprio_dim(self) -> int:
        """One step: base ang vel, projected gravity, joint pos, joint vel, last action."""
        return 3 + 3 + 2 * self.num_j + self.act_dim

    @property
    def proprio_blocks(self) -> tuple[tuple[int, int], ...]:
        """(start, end) of the five terms of a one-step proprioception (``OBS_TERMS``)."""
        n = self.num_j
        return ((0, 3), (3, 6), (6, 6 + n), (6 + n, 6 + 2 * n), (6 + 2 * n, 6 + 2 * n + self.act_dim))

    @property
    def planner_proprio(self) -> int:
        """The five-step proprioception histories: the first entries of the policy observation and the planner's proprio input."""
        return 5 * self.proprio_dim

    @property
    def policy_obs_dim(self) -> int:
        return self.planner_proprio + self.scan_dims + 3 * NUM_CONTACT + 3

    @property
    def state_dim(self) -> int:
        return 3 + 4 + 3 + 3 + 2 * self.num_j

    @property
    def inv_dim(self) -> int:
        return 6 + 3 + 3 + 2 * self.num_j

    # xi: encoder bias (num_j), then startup context [torso com offset (3), kp scale, kd scale (num_j each), masses / nominal (NUM_MASS),
    # armature scale (num_j), friction (1)], then the action delay in physics steps (1: one lag per env, shared by all actuator groups)
    @property
    def xi_bias(self) -> slice:
        return slice(0, self.num_j)

    @property
    def xi_com(self) -> slice:
        return slice(self.num_j, self.num_j + 3)

    @property
    def xi_kp(self) -> slice:
        return slice(self.num_j + 3, 2 * self.num_j + 3)

    @property
    def xi_kd(self) -> slice:
        return slice(2 * self.num_j + 3, 3 * self.num_j + 3)

    @property
    def xi_mass(self) -> slice:
        return slice(3 * self.num_j + 3, 3 * self.num_j + 3 + NUM_MASS)

    @property
    def xi_arm(self) -> slice:
        return slice(3 * self.num_j + 3 + NUM_MASS, 4 * self.num_j + 3 + NUM_MASS)

    @property
    def xi_fric(self) -> slice:
        return slice(4 * self.num_j + 3 + NUM_MASS, 4 * self.num_j + 4 + NUM_MASS)

    @property
    def xi_static(self) -> slice:
        return slice(self.num_j, 4 * self.num_j + 4 + NUM_MASS)

    @property
    def xi_static_dim(self) -> int:
        return 3 * self.num_j + 4 + NUM_MASS

    @property
    def xi_lag(self) -> slice:
        return slice(4 * self.num_j + 4 + NUM_MASS, 4 * self.num_j + 5 + NUM_MASS)

    @property
    def xi_dim(self) -> int:
        return 4 * self.num_j + 5 + NUM_MASS

    @property
    def xi_dyn_dim(self) -> int:
        """Encoder bias + lag."""
        return self.num_j + 1

    def make_xi(self, static: torch.Tensor, dyn: torch.Tensor) -> torch.Tensor:
        """Full context (..., xi_dim) from the startup part (..., xi_static_dim) and the per-episode part (..., xi_dyn_dim) = [bias, lag]."""
        return torch.cat((dyn[..., : self.num_j], static, dyn[..., self.num_j :]), -1)

    def split_xi_dyn(self, xi: torch.Tensor) -> torch.Tensor:
        return torch.cat((xi[..., self.xi_bias], xi[..., self.xi_lag]), -1)


G1_DIMS = AcpDims(23)
ACT_DIM = G1_DIMS.act_dim
PROPRIO_DIM = G1_DIMS.proprio_dim
POLICY_OBS_DIM = G1_DIMS.policy_obs_dim
NUM_J = G1_DIMS.num_j
STATE_DIM = G1_DIMS.state_dim
INV_DIM = G1_DIMS.inv_dim
XI_BIAS, XI_COM, XI_KP, XI_KD, XI_MASS = G1_DIMS.xi_bias, G1_DIMS.xi_com, G1_DIMS.xi_kp, G1_DIMS.xi_kd, G1_DIMS.xi_mass
XI_ARM, XI_FRIC, XI_STATIC, XI_LAG = G1_DIMS.xi_arm, G1_DIMS.xi_fric, G1_DIMS.xi_static, G1_DIMS.xi_lag
XI_STATIC_DIM, XI_DIM, XI_DYN_DIM = G1_DIMS.xi_static_dim, G1_DIMS.xi_dim, G1_DIMS.xi_dyn_dim
make_xi, split_xi_dyn = G1_DIMS.make_xi, G1_DIMS.split_xi_dyn


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def targets_to_world(est_pos: torch.Tensor, est_yaw: torch.Tensor, targets_b: torch.Tensor) -> torch.Tensor:
    """World positions (B, 9, 3) of contact targets given in the base-yaw frame of the ESTIMATED pelvis pose (the frame the planner works
    in: delayed and drifted pose of the observation it was computed from). Detached: the targets are commands, not part of the dynamics."""
    c, s = torch.cos(est_yaw), torch.sin(est_yaw)
    x, y = targets_b[..., 0], targets_b[..., 1]
    world = torch.stack((c.unsqueeze(-1) * x - s.unsqueeze(-1) * y, s.unsqueeze(-1) * x + c.unsqueeze(-1) * y, targets_b[..., 2]), -1)
    return (est_pos.unsqueeze(1) + world).detach()


def planned_contact_error(body_pos_w: torch.Tensor, pelvis_R: torch.Tensor, targets_w: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """sum_b m_b |p_exec,B_b - p^_b|^2 of ``track_planned_contact`` with the planner targets as world points: the executed body positions
    (differentiable world positions) and the targets are expressed in the base-yaw frame of the TRUE pelvis, i.e. the error is
    ``R_yaw^T (p_exec,W - p^_W)``, which keeps the gradient w.r.t. the root translation (a base-frame target would cancel it)."""
    diff = mv(yaw_mat(pelvis_R).transpose(-1, -2).unsqueeze(1), body_pos_w - targets_w)
    return (mask * (diff**2).sum(-1)).sum(-1)


def planned_contact_reward(body_pos_w, body_R, pelvis_R, targets_w, mask, sigma: float, form: str = "legacy", surface=None, frozen=None, kappa=None) -> torch.Tensor:
    """Value (B,) of ``track_planned_contact`` for world targets (B, 9, 3) and mask (B, 9) of the nine contact links at world poses ``body_pos_w`` (B, 9, 3) /
    ``body_R`` (B, 9, 3, 3). The env (``rewards.track_planned_contact``), the runner's reward sync and the imagination all use this function.

    "legacy": ``exp(-sum_b m_b |p_b - c_b|^2 / (sigma^2 max(1, sum_b m_b)))`` in the true pelvis yaw frame (``planned_contact_error``).

    "surface" (``ACP_PLANNED_CONTACT=surface``, ``scripts/acp/ladder/PLANNED_CONTACT_SURFACE.md``): a body out of contact is pulled to its target
    ``c_b`` (its next contact), a body in contact to its FROZEN target ``cbar_b`` (the target of its last step out of contact: where it should
    have landed; ``frozen`` = (cbar (B, 9, 3), mbar (B, 9)), updated by ``freeze_targets``), each with its own kernel on the distance ``d`` of the
    target to the collision surface of the link (``surface``: ``link_surface.LinkSurface``):
    ``1 - sum_b [(1 - k_b) m_b (1 - exp(-d_b^2 / s^2)) + k_b mbar_b (1 - exp(-dbar_b^2 / s^2))] / max(1, sum_b [(1 - k_b) m_b + k_b mbar_b])``,
    ``kappa`` (B, 9) = contact of the body (measured flags in the env, the world model's contact probability in imagination; a switch only: the
    caller detaches it). Without ``frozen`` a body in contact has no target; without ``kappa`` every body counts as out of contact. 1 without targets."""
    if form == "surface":
        k = torch.zeros_like(mask, dtype=torch.float) if kappa is None else kappa.float()
        R_T = body_R.transpose(-1, -2)
        w = (1.0 - k) * mask.float()
        pen = w * (1.0 - torch.exp(-surface.distance_local(mv(R_T, targets_w - body_pos_w)) ** 2 / sigma**2))
        if frozen is not None:
            wf = k * frozen[1].float()
            pen = pen + wf * (1.0 - torch.exp(-surface.distance_local(mv(R_T, frozen[0] - body_pos_w)) ** 2 / sigma**2))
            w = w + wf
        return 1.0 - pen.sum(-1) / w.sum(-1).clamp(min=1.0)
    err = planned_contact_error(body_pos_w, pelvis_R, targets_w, mask.float())
    return torch.exp(-err / (sigma**2 * mask.float().sum(-1).clamp(min=1.0)))


def freeze_targets(frozen, targets_w, mask, kappa) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of the frozen landing targets of ``track_planned_contact`` "surface": a body out of contact (``kappa`` < 0.5) takes its current
    target, a body in contact keeps the one it had (so it stays at the target of its last step out of contact). ``frozen`` (cbar, mbar) or None
    (no frozen target yet). Returns the new (cbar (B, 9, 3), mbar (B, 9) bool)."""
    free = kappa < 0.5
    if frozen is None:
        frozen = (torch.zeros_like(targets_w), torch.zeros_like(mask, dtype=torch.bool))
    return torch.where(free.unsqueeze(-1), targets_w, frozen[0]), torch.where(free, mask.bool(), frozen[1])


NO_TARGET_AGE = 10**6
"""``last_age`` of a body that never had a valid target."""


def frozen_init(n: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Empty frozen-target state of ``advance_frozen``: (cbar (n, 9, 3), mbar (n, 9) bool, last_w (n, 9, 3), last_age (n, 9) long)."""
    return (torch.zeros(n, NUM_CONTACT, 3, device=device), torch.zeros(n, NUM_CONTACT, dtype=torch.bool, device=device),
            torch.zeros(n, NUM_CONTACT, 3, device=device), torch.full((n, NUM_CONTACT), NO_TARGET_AGE, dtype=torch.long, device=device))


def frozen_clear(state: tuple, ended: torch.Tensor) -> tuple:
    """``state`` with the envs ``ended`` (B,) bool (a new episode, a teleport) reset to no frozen target and no memory."""
    e = ended.view(-1, 1)
    return (torch.where(e.unsqueeze(-1), torch.zeros_like(state[0]), state[0]), state[1] & ~e,
            torch.where(e.unsqueeze(-1), torch.zeros_like(state[2]), state[2]), torch.where(e, torch.full_like(state[3], NO_TARGET_AGE), state[3]))


def advance_frozen(state, targets_w, mask, kappa, memory: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One step of the frozen landing targets with the last-valid-target memory (plan B, ``ACP_FROZEN_MEMORY``): ``freeze_targets``, except that a free body
    whose target is invalid THIS step freezes its last valid target if that is at most ``memory`` steps old (a one- to few-step flicker of the planner
    at the landing must not turn a planned landing into an unplanned one). ``state`` = (cbar, mbar, last_w, last_age) (``frozen_init``) or None;
    ``targets_w`` (B, 9, 3) / ``mask`` (B, 9) the targets of the step, ``kappa`` (B, 9) the contact (< 0.5 free; a switch only)."""
    if state is None:
        state = frozen_init(mask.shape[0], mask.device)
    cbar, mbar, last_w, last_age = state
    m = mask.bool()
    last_w = torch.where(m.unsqueeze(-1), targets_w, last_w)
    last_age = torch.where(m, torch.zeros_like(last_age), last_age + 1)
    recall = ~m & (last_age <= memory)
    cand_w = torch.where(m.unsqueeze(-1), targets_w, last_w)
    cand_m = m | recall
    free = kappa < 0.5
    return torch.where(free.unsqueeze(-1), cand_w, cbar), torch.where(free, cand_m, mbar), last_w, last_age


ARM_BODIES = tuple(CONTACT_BODIES.index(n) for n in ("left_elbow", "right_elbow", "left_hand", "right_hand"))
"""Contact-body indices of the elbows and hands (the Stage 3 arm options of the commanded-contact terms)."""


def commanded_opts(p: dict, device) -> dict:
    """Options of the commanded-contact terms from the params of ``commanded_contact_label`` (2026-12-12, Stage 3 only, set by
    ``acp_stage3_env_cfg`` from ``ACP_S3_ARM_CMD`` / ``ACP_S3_LABEL_NONEG`` / ``ACP_S3_MISS``; absent = the plain terms, scalar sigma / clip, no body weights):
    ``body_w`` (9,) per-body weight (arms ``arm_w``), ``sigma`` / ``clip`` (9,) per body (arms ``arm_sigma`` / ``arm_clip``), ``label_noneg`` (the label
    term without the -1 of an off-target contact), ``miss_move`` [m] (a pending target that jumps further than this in one step has ended; default inf: only a
    target that vanishes ends, since the planner decode hops between scan points and a jump test counted ~100x spurious misses in the 12-12 smoke) and
    ``miss_mask`` (9,) bool (the bodies whose missed commanded contacts are counted: the arms)."""
    arm = list(ARM_BODIES)
    plain = p.get("arm_w") is None and p.get("arm_sigma") is None and p.get("arm_clip") is None
    noneg = None
    if p.get("label_noneg", False):  # (2026-12-12 evening, user: the arms only, the feet / knees / pelvis keep the -1 of an off-target contact)
        noneg = torch.zeros(NUM_CONTACT, dtype=torch.bool, device=device)
        noneg[arm] = True
    out = dict(plain=plain, sigma=float(p["sigma"]), clip=float(p["clip"]), body_w=None, label_noneg=noneg,
               miss_move=float("inf") if p.get("miss_move") is None else float(p["miss_move"]), miss_mask=torch.zeros(NUM_CONTACT, dtype=torch.bool, device=device))
    out["miss_mask"][arm] = True
    if not plain:
        bw = torch.ones(NUM_CONTACT, device=device)
        sig = torch.full((NUM_CONTACT,), float(p["sigma"]), device=device)
        clip = torch.full((NUM_CONTACT,), float(p["clip"]), device=device)
        if p.get("arm_w") is not None:
            bw[arm] = float(p["arm_w"])
        if p.get("arm_sigma") is not None:
            sig[arm] = float(p["arm_sigma"])
        if p.get("arm_clip") is not None:
            clip[arm] = float(p["arm_clip"])
        out.update(body_w=bw, sigma=sig, clip=clip)
    return out


def advance_miss(served, prev_cbar, prev_mbar, cbar, mbar, kappa, move: float, bodies) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of the missed-commanded-contact bookkeeping (2026-12-12, ``ACP_S3_MISS``) on the frozen landing targets of ``advance_frozen``:
    ``prev_cbar`` / ``prev_mbar`` before and ``cbar`` / ``mbar`` after the step's advance, ``kappa`` (B, 9) the contact of the step (< 0.5 free).
    A pending target (a valid frozen target of a free body, incl. the last-valid-target memory) ENDS when the body is still free and the target is gone
    or jumped further than ``move``; it is MISSED when the body did not touch anything since the target appeared (or since its last contact).
    ``served`` (B, 9) bool: a contact since then. Returns (served, miss (B, 9) bool restricted to ``bodies`` (9,) bool)."""
    free = kappa < 0.5
    jumped = (cbar - prev_cbar).norm(dim=-1) > move
    ended = prev_mbar & free & (~mbar | jumped)
    miss = ended & ~served & bodies
    served = torch.where(ended, torch.zeros_like(served), served | (~free & (prev_mbar | mbar)))
    return served, miss


def _cap(d: torch.Tensor, clip) -> torch.Tensor:
    return torch.minimum(d, clip) if torch.is_tensor(clip) else d.clamp(max=clip)


FOOT_MISS_TAU = 0.01
"""Width [m] of the soft threshold of a missed foothold: sigmoid((d - radius) / tau), 0.95 at radius + 3 cm (a gradient towards the target near the radius)."""


def commanded_contact_terms(body_pos_w, body_R, targets_w, mask, frozen, kappa_switch, kappa_label, surface, sigma, radius: float, clip, body_w=None, miss=None,
                            label_noneg=None, land=None):
    """Values (B,) of the three commanded-contact terms (plan B, ``ACP_CONTACT_TERMS=commanded``; ``docs/plans/stage2_fix_12_9_plan.md`` 4.4) of the
    nine contact links at world poses ``body_pos_w`` (B, 9, 3) / ``body_R`` (B, 9, 3, 3) for the commanded targets ``targets_w`` (B, 9, 3) / ``mask`` (B, 9)
    (the reference contact targets in Stage 1, the planner's in Stages 2 / 3) and their frozen landing targets ``frozen`` = (cbar, mbar, ...)
    (``advance_frozen`` up to and including this state). d(x) = distance of the point x to the collision surface of the link (``LinkSurface``).

    - ``commanded_contact_label``: mean over the bodies of kappa_label_b * s_b, s_b = +1 at the frozen target (d(cbar) <= radius) while the command still
      points there (|c - cbar| <= radius), 0 at the frozen target after the command moved on, -1 otherwise (no frozen target or away from it).
    - ``track_commanded_contact``: 1 - sum_b w_b (1 - exp(-d_b^2 / sigma^2)) / max(1, sum_b w_b), a free body (weight (1 - k_b) m_b) to its target, a body in
      contact (k_b mbar_b) to its frozen target (= ``planned_contact_reward`` "surface").
    - ``commanded_contact_dist``: sum_b w_b min(d_b, clip) / max(1, sum_b w_b), same weights and targets (a penalty: negative weight).

    ``kappa_switch`` (B, 9): the contact as a switch (detached by the caller); ``kappa_label`` (B, 9): the contact as the factor of the label term (the
    measured flags in the env, the world model's contact probability in the imagination, with its gradient as ``track_contact_label``).

    Stage 3 options (2026-12-12, ``commanded_opts``): ``sigma`` / ``clip`` may be (9,) per body; ``body_w`` (9,) multiplies the body weights of the
    track / dist terms and is the weight of every body in the label mean; ``label_noneg``: s_b = -1 becomes 0 (no penalty for an off-target contact); ``miss`` (B, 9) bool
    (``advance_miss``): a fourth value ``commanded_contact_miss`` = the number of missed commanded contacts of the step (a penalty: negative weight).
    ``label_noneg`` may be a (9,) bool mask of the bodies it applies to (``commanded_opts``: the arms). ``land`` (B, 9) (``ACP_S3_FOOT_MISS``): the foot
    landings of the step (contact onset, gated by the tile, 0 for the other bodies, detached); each one with a frozen target farther than ``radius``
    (soft: sigmoid((d - radius) / FOOT_MISS_TAU)) adds a missed contact."""
    cbar, mbar = frozen[0], frozen[1].float()
    R_T = body_R.transpose(-1, -2)
    d_cur = surface.distance_local(mv(R_T, targets_w - body_pos_w))
    d_frz = surface.distance_local(mv(R_T, cbar - body_pos_w))
    k = kappa_switch.float()
    m = mask.float()
    w_cur, w_frz = (1.0 - k) * m, k * mbar
    if body_w is not None:
        w_cur, w_frz = w_cur * body_w, w_frz * body_w
    den = (w_cur + w_frz).sum(-1).clamp(min=1.0)
    track = 1.0 - (w_cur * (1.0 - torch.exp(-d_cur**2 / sigma**2)) + w_frz * (1.0 - torch.exp(-d_frz**2 / sigma**2))).sum(-1) / den
    dist = (w_cur * _cap(d_cur, clip) + w_frz * _cap(d_frz, clip)).sum(-1) / den
    at_frozen = (mbar > 0) & (d_frz <= radius)
    still = mask.bool() & ((targets_w - cbar).norm(dim=-1) <= radius)
    if torch.is_tensor(label_noneg):
        off = torch.where(label_noneg, torch.zeros_like(d_frz), -torch.ones_like(d_frz))
    else:
        off = torch.zeros_like(d_frz) if label_noneg else -torch.ones_like(d_frz)
    s = torch.where(at_frozen, still.float(), off)
    # (with body_w: the weighted mean, so that the value stays in [-1, 1] like the plain mean: the value bound of the critics assumes it)
    label = (kappa_label * s.detach()).mean(-1) if body_w is None else (kappa_label * s.detach() * body_w).sum(-1) / body_w.sum()
    if miss is not None:
        n_miss = miss.float().sum(-1)
        if land is not None:
            n_miss = n_miss + (land * mbar * torch.sigmoid((d_frz - radius) / FOOT_MISS_TAU)).sum(-1)
        return label, track, dist, n_miss
    return label, track, dist


COMMANDED_TERMS = ("commanded_contact_label", "track_commanded_contact", "commanded_contact_dist", "commanded_contact_miss")
"""(the fourth only with ``ACP_S3_MISS``: the zips over this tuple stop at the values a call returns)"""


def heading(R: torch.Tensor) -> torch.Tensor:
    """Yaw of a rotation matrix from its projected x axis (``yaw_of_quat``)."""
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


class ACPMDP:
    def __init__(self, kin: ACPKinematics, motion: ACPMotion, scanner: HeightScanner, env, dt: float, device: str):
        """All task constants are read from the live env (reward / termination params, observation noise, actuators, action term)."""
        self.kin, self.motion, self.scanner, self.dt, self.device = kin, motion, scanner, dt, device
        robot = env.scene["robot"]
        rm = env.reward_manager
        self.w = {n: rm.get_term_cfg(n).weight for n in rm.active_terms["rewards"]}
        self.p = {n: rm.get_term_cfg(n).params for n in rm.active_terms["rewards"]}
        tm = env.termination_manager
        self.wide_scan = False  # the runner sets it from ``wm_scan``
        self.wide_offsets = wide_scan_offsets(device)
        self.geo = None  # GeometricContact (set by the runner with ``geo_contact``)
        self.violation_sdf = get_violation_sdf(env)  # exact torso-terrain distance of the contact_violation termination
        profile = env_profile(env)
        self.planned_form = self.p["track_planned_contact"].get("form", "legacy")  # (tasks built before 2026-12-01: legacy)
        # plan B: the commanded-contact terms (registered in the env by ``ACP_CONTACT_TERMS=commanded``) and the frozen-target memory (``ACP_FROZEN_MEMORY``)
        from instinct_mj.tasks.acp import planb

        self.commanded = "commanded_contact_label" in self.p
        lp = self.p["track_contact_label"]  # asymmetric label term (``ACP_LABEL_NEG`` / ``ACP_LABEL_BODY_W``, recorded in params/env.yaml); None: the paper's
        self.label_asym = label_asym_vectors(lp.get("label_neg"), lp.get("body_w"), device)
        self.term_max = {"track_contact_label": float(self.label_asym[1].mean())} if self.label_asym is not None else {}
        """Largest value of a term when it is not 1 (``max_step_reward``): the asymmetric label term reaches mean(body_w)."""
        self.label_keep = planb.label_keep()  # ``ACP_LABEL_KEEP``: track_contact_label does not fade with eta_rew (``weights``)
        # (the env's value when it registers the commanded-contact terms: recorded in params/env.yaml)
        self.commanded_planner_only = False  # Stage 3 (eta_rew = 1): the reference side of the commanded-contact terms has weight 0 and is skipped
        self.frozen_memory = int(self.p["commanded_contact_label"].get("memory", planb.frozen_memory())) if self.commanded else planb.frozen_memory()
        # Stage 3 options of the commanded-contact terms (2026-12-12; the params recorded in params/env.yaml) and the missed-contact term
        self.cmd_opts = commanded_opts(self.p["commanded_contact_label"], device) if self.commanded else None
        self.cmd_miss = "commanded_contact_miss" in self.p
        if self.commanded and self.planned_form != "surface":
            raise ValueError("the commanded-contact terms need the surface form of track_planned_contact (ACP_PLANNED_CONTACT=surface)")
        if self.p.get("track_contact_target", {}).get("target") == "surface" or self.planned_form == "surface":  # the collision surface of the contact links (``link_surface.py``)
            from .link_surface import link_surface

            self.link_surface = link_surface(profile, device, bool(getattr(env.cfg, "simplified_collision", True)))
        self.violation_ids = [profile.tracked_links.index(n) for n in profile.violation_links]  # ``kin.forward_all`` rows of the contact_violation bodies
        self.contact_acc_vel = self.p["contact_acc"].get("mode", "pos2") == "vel1"  # contact_acc from the link velocities: ``lp_hist`` carries the velocities of the states -1 and 0
        self.stopgrad: tuple[str, ...] = ()  # reward terms whose gradient is cut in ``reward`` (the runner sets it from ``bptt_stopgrad_terms``)
        self.soft_softness = 0.05  # softness of the imagined termination sigmoid (the runner sets it from soft_term_softness; official supermimic 0.05)
        # the failure terminations of the env, tested by ``tasks/acp/mdp/failure.py`` (the one definition of the env terms, this imagination and eval_tracker):
        # the tracking set (``ACP_EVAL_TERMS=0``) or the evaluation set (pelvis_fall, pelvis xy / height, clip end); the terms switched off by an unreachable
        # threshold are left out. contact_violation has its own smooth hazard (``violation_on``; off under ``ACP_EVAL_TERMS``)
        self.fail_params = failure.term_params_of(tm)
        cv = tm.get_term_cfg("contact_violation").params if "contact_violation" in tm.active_terms else None
        self.violation_on = cv is not None and cv["threshold"] < failure.UNREACHABLE
        self.num_track = motion.track_p.shape[1]  # the SuperMimic tracked bodies (the contact links first); the kinematics evaluate all of them
        # nominal joint data (xi carries the per-env encoder bias)
        self.default_q = robot.data.default_joint_pos[0].to(device)
        limits = robot.data.soft_joint_pos_limits[0]
        self.soft_lo, self.soft_hi = limits[:, 0].to(device), limits[:, 1].to(device)
        action_term = env.action_manager.get_term("joint_pos")
        self.act_ids = action_term.target_ids.to(device)
        self.dims = d = acp_dims(env)
        assert len(self.act_ids) == d.num_j, "every joint of the robot is an action joint"
        self.sel = torch.zeros(d.num_j, d.act_dim, device=device)  # action index -> joint index
        self.sel[self.act_ids, torch.arange(d.num_j, device=device)] = 1.0
        self.act_mask = self.sel.sum(1)
        self.act_scale_j = torch.zeros(d.num_j, device=device)
        self.act_scale_j[self.act_ids] = action_term.scale[0].to(device)
        # PD (nominal kp / kd, per-env scales are in xi); effort limits
        model = env.sim.mj_model
        self.kp_nom = torch.zeros(d.num_j, device=device)
        self.kd_nom = torch.zeros(d.num_j, device=device)
        self.effort_limit = torch.zeros(d.num_j, device=device)
        for act in robot.actuators:
            n = len(act.target_ids)
            ctrl = [int(c) for c in act.global_ctrl_ids]
            for k, j in enumerate(act.target_ids.tolist()):
                self.kp_nom[j] = float(model.actuator_gainprm[ctrl[k], 0])
                self.kd_nom[j] = float(model.actuator_gainprm[ctrl[n + k], 0])
                self.effort_limit[j] = float(abs(model.jnt_actfrcrange[int(robot.indexing.joint_ids[j])]).max())
        self.vel_limit = rm.get_term_cfg("dof_vel_limits").func.velocity_limits.to(device)
        # observation noise (uniform half-widths) of the policy group
        terms = env.cfg.observations["policy"].terms
        half = lambda name: float(terms[name].noise.n_max) if terms[name].noise is not None else 0.0  # noqa: E731
        self.proprio_noise = torch.cat([torch.full((b - a,), half(name)) for (a, b), name in zip(d.proprio_blocks, OBS_TERMS)]).to(device)
        self.scan_noise = half("tracker_height_scan")
        self.pi_scan_grid = terms["tracker_height_scan"].params.get("grid", "scan")  # "scan" (9 x 7 block of the planner scan) or "wide" (17 x 11 ahead)
        self.pi_offsets = pi_wide_offsets(device)
        self.target_noise = float(terms["contact_targets"].params["noise"])
        self.planner_z_noise = float(env.cfg.observations["planner"].terms["planner_height_scan"].params["z_noise_std"])
        # plan B (ACP_PLANNER_SCAN=wide): the planner reads the wide tracker scan (PI_SCANNER, x in [-0.4, 1.2]) instead of the centred planner scan
        self.planner_wide = env.cfg.observations["planner"].terms["planner_height_scan"].params["sensor_name"] == PI_SCANNER
        # scan model (``tasks/acp/scan_cfg.py``): the pooling lives in the exact scanner; the actor view (occlusion holes, structured noise) of the actor
        # sensors is mirrored by ``actor_scans``
        acfg = env.scene["height_scanner"].cfg
        if PI_SCANNER in env.scene.sensors:
            pcfg = env.scene[PI_SCANNER].cfg
            if (pcfg.struct_noise, pcfg.occlusion_origin, pcfg.occlusion_range) != (acfg.struct_noise, acfg.occlusion_origin, acfg.occlusion_range):
                raise ValueError("the actor view of pi_scanner differs from height_scanner's")
        self.view_noise = acfg.struct_noise
        self.view_occ = None if acfg.occlusion_origin is None else torch.tensor(acfg.occlusion_origin, device=device)
        self.view_range = acfg.occlusion_range
        self.actor_view = self.view_noise is not None or self.view_occ is not None
        if (self.actor_view or acfg.sub_rays > 1) and not hasattr(scanner, "exact_cells"):
            raise ValueError("ACP_SCAN_POOL / ACP_SCAN_NOISE / ACP_SCAN_OCCLUSION need the exact ray-cast scanner (exact_scan): the height map cannot mirror them")
        self.pelvis_idx_scan = scan_view.pelvis_cell(scanner.offsets, (SCAN_NY, SCAN_NX))
        self.pelvis_idx_pi = scan_view.pelvis_cell(self.pi_offsets, PI_WIDE_SHAPE)
        # plan B (ACP_CMD_PERTURB): the dropouts / fake targets of the observed reference targets, as the env's command term (``TargetPerturbation``,
        # the parameters of its cfg)
        from instinct_mj.tasks.acp.mdp.commands import TargetPerturbation

        p = getattr(env.command_manager.get_term("acp_reference_contacts").cfg, "cmd_perturb", None)
        self.perturb = None if p is None else TargetPerturbation(p["p_drop"], p["p_fake"], p["min_steps"], p["max_steps"], p["fake_max_age"])
        if self.planner_wide and self.pi_scan_grid != "wide":
            raise ValueError("the wide planner scan needs the wide tracker scan (ACP_PI_SCAN=wide)")
        self.goal_noise = half("goal_command")
        goal_cfg = env.command_manager.get_term("acp_goal").cfg
        self.goal_min_distance = goal_cfg.min_distance
        self.goal_lookahead = goal_cfg.lookahead_range_s
        self.footprint = (motion.footprint_x, motion.footprint_y)
        geom_ids = robot.indexing.geom_ids.cpu().numpy()
        self.collision_geom_ids = torch.as_tensor(geom_ids[model.geom_contype[geom_ids] != 0], device=device).long()
        # hard joint range of the MJCF (MuJoCo enforces it as a constraint; the soft limits above are the reward's)
        jnt = robot.indexing.joint_ids.cpu().numpy()
        assert model.jnt_limited[jnt].all()
        self.hard_lo = torch.as_tensor(model.jnt_range[jnt, 0], dtype=torch.float32, device=device)
        self.hard_hi = torch.as_tensor(model.jnt_range[jnt, 1], dtype=torch.float32, device=device)
        # odometry model of the actor-side pelvis pose (``PelvisRayCastSensor``)
        sensor_cfg = env.scene["height_scanner"].cfg
        assert sensor_cfg.use_estimated_pose and sensor_cfg.history_length == ODO_HIST
        self.odo_dt = sensor_cfg.history_dt
        self.decimation, self.physics_dt = env.cfg.decimation, env.physics_dt
        self.xi_dim = d.xi_dim
        self.xi_mean = torch.zeros(d.xi_dim, device=device)  # the DR-range encoding of the context (``sim.dr_range_xi_stats``; set by the runner)
        self.xi_scale = torch.ones(d.xi_dim, device=device)

    # ---------------- sim context ----------------
    def normalize_xi(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.xi_mean) / self.xi_scale

    def pad(self, a: torch.Tensor) -> torch.Tensor:
        """Action (..., act_dim) -> joint order (..., num_j)."""
        return mv(self.sel, a)

    # ---------------- observations (policy group of the task) ----------------
    @staticmethod
    def base_of(fk) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pelvis (position, rotation, linear velocity, angular velocity) from the contact-link FK."""
        return fk[0][:, PELVIS], fk[1][:, PELVIS], fk[2][:, PELVIS], fk[3][:, PELVIS]

    def scan(self, base_p: torch.Tensor, base_R: torch.Tensor) -> torch.Tensor:
        """Scan (B, 187, y-major): pelvis_z - ground - 0.5 on the yaw-aligned grid of the given pelvis pose. The env's ``critic_height_scanner`` reads the
        true pose; the actor / planner scans of the env read the odometry-estimated pose (delay + drift, ``estimated_pose``), which the runner passes
        for the actor-side observations. The imagination's critic input uses the true imagined pose."""
        return self.scanner.height_scan(base_p, base_R) - SCAN_OFFSET

    def critic_scan(self, base_p: torch.Tensor, base_R: torch.Tensor) -> torch.Tensor:
        """Scan of the world model and the critic (true pelvis pose): ``wm_scan="wide"`` = the 31 x 15 forward grid (0 .. 1.5 m, +-0.35 m, 0.05 m, y-major; (B, 465)),
        "planner" = ``scan`` (17 x 11). Same encoding (pelvis_z - ground - 0.5), the exact ray cast of the scanner."""
        if not self.wide_scan:
            return self.scan(base_p, base_R)
        sc = self.scanner
        if hasattr(sc, "exact_height"):
            height = sc.height_scan(base_p, base_R, self.wide_offsets, (WIDE_SCAN_NUM_Y, WIDE_SCAN_NUM_X))
        else:  # the 0.05 m height map
            xy = base_p[:, None, :2] + mm(self.wide_offsets, yaw_mat(base_R)[..., :2, :2].transpose(-1, -2))
            height = torch.clamp(base_p[:, 2:3] - sc.ground_height(xy), max=sc.max_distance)
        return height - SCAN_OFFSET

    @property
    def critic_scan_dim(self) -> int:
        return WIDE_SCAN_NUM_X * WIDE_SCAN_NUM_Y if self.wide_scan else SCAN_NY * SCAN_NX

    @staticmethod
    def tracker_scan(scan: torch.Tensor) -> torch.Tensor:
        """Central 9 x 7 block of the planner scan (B, 63, y-major)."""
        return scan.view(-1, SCAN_NY, SCAN_NX)[:, TRACKER_Y, TRACKER_X].flatten(1)

    def planner_scan(self, scan: torch.Tensor, pscan: torch.Tensor) -> torch.Tensor:
        """The planner's heights of an observation: the centred planner scan ``scan`` or (``planner_wide``) the wide tracker scan ``pscan`` (``pi_scan``)."""
        return pscan if self.planner_wide else scan

    def pi_scan(self, base_p: torch.Tensor, base_R: torch.Tensor, scan: torch.Tensor) -> torch.Tensor:
        """The tracker scan of the policy observation (no noise) at the (estimated) pelvis pose whose planner scan is ``scan``: the 9 x 7 block of
        ``scan`` ("scan") or the 17 x 11 wide grid 1.2 m ahead ("wide", (B, 187), y-major; the env's ``PI_SCANNER``), same encoding."""
        if self.pi_scan_grid != "wide":
            return self.tracker_scan(scan)
        sc = self.scanner
        if hasattr(sc, "exact_height"):
            height = sc.height_scan(base_p, base_R, self.pi_offsets, PI_WIDE_SHAPE)
        else:  # the 0.05 m height map
            xy = base_p[:, None, :2] + mm(self.pi_offsets, yaw_mat(base_R)[..., :2, :2].transpose(-1, -2))
            height = torch.clamp(base_p[:, 2:3] - sc.ground_height(xy), max=sc.max_distance)
        return height - SCAN_OFFSET

    def actor_scans(self, base_p: torch.Tensor, base_R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The actor-side scans of an (estimated) pelvis pose: the planner-grid scan and the tracker scan (``scan`` and ``pi_scan``), with the actor view
        of the env's actor sensors (occlusion holes and structured noise, ``PelvisRayCastSensor.actor_height``) when it is on. The structured noise is
        drawn per call: the frame offset from its stationary distribution (the env's AR(1) process has no state in the imagination)."""
        if not self.actor_view:
            scan = self.scan(base_p, base_R)
            return scan, self.pi_scan(base_p, base_R, scan)
        scan = self._actor_grid(base_p, base_R, None, (SCAN_NY, SCAN_NX), self.pelvis_idx_scan)
        if self.pi_scan_grid != "wide":
            return scan, self.tracker_scan(scan)
        return scan, self._actor_grid(base_p, base_R, self.pi_offsets, PI_WIDE_SHAPE, self.pelvis_idx_pi)

    def _actor_grid(self, base_p, base_R, offsets, shape, pelvis_idx) -> torch.Tensor:
        """One actor-view grid (B, K): the values of ``scan_view.actor_view`` on the exact cells, the pose gradient of ``height_scan``."""
        sc = self.scanner
        raw, hit, top = sc.exact_cells(base_p, base_R, offsets, shape)
        visible = None if self.view_occ is None else sc.visibility(base_p, base_R, top, hit, self.view_occ, self.view_range).view(-1, *shape)
        offset = None if self.view_noise is None else self.view_noise[0] * torch.randn_like(raw[:, 0])
        h = scan_view.actor_view(raw.view(-1, *shape), visible, self.view_noise, offset, pelvis_idx).flatten(1)
        if torch.is_grad_enabled() and (base_p.requires_grad or base_R.requires_grad) and (sc.soft_width > 0 or sc.slope_gradient):
            base = sc.height_scan(base_p, base_R, offsets, shape)
            h = base + (h - base).detach()
        else:
            h = h + (base_p[:, 2:3] - base_p[:, 2:3].detach())  # d/dp_z = 1, as height_scan
        return torch.clamp(h, max=sc.max_distance) - SCAN_OFFSET

    def proprio(self, base_R, base_w, q, qd, a_prev, xi) -> torch.Tensor:
        """Noise-free one-step proprioception (..., proprio_dim; 75 for the G1): pelvis ang vel (pelvis frame), projected gravity, biased joint pos
        relative to the default, joint vel, last action; the action joints."""
        g = -base_R[..., 2, :]  # R^T (0, 0, -1)
        w_b = mv(base_R.transpose(-1, -2), base_w)
        q_rel = q[..., self.act_ids] + xi[..., self.dims.xi_bias][..., self.act_ids] - self.default_q[self.act_ids]
        return torch.cat((w_b, g, q_rel, qd[..., self.act_ids], a_prev), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.proprio_noise

    def select_targets(self, base_p, base_R, f, phase, origin) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference contact targets of frame ``f`` at the pelvis pose (base_p, base_R) (``AcpReferenceContacts.select_targets``): the next onset in the
        window if inside the footprint, else the onset point of the current reference contact segment (persistent-contact fallback; the motion's hold
        tables are all False without it) if inside the footprint. World (B, 9, 3) and pelvis-yaw-frame (B, 9, 3) positions, zero where invalid, and
        the valid mask (B, 9)."""
        m = self.motion
        Rt = yaw_mat(base_R).transpose(-1, -2).unsqueeze(1)
        (x0, x1), (y0, y1) = self.footprint
        inside = lambda pb: (pb[..., 0] >= x0) & (pb[..., 0] <= x1) & (pb[..., 1] >= y0) & (pb[..., 1] <= y1)  # noqa: E731
        next_w = m.next_pos(f, phase) + origin.unsqueeze(1)
        next_b = mv(Rt, next_w - base_p.unsqueeze(1))
        use_next = m.next_valid(f, phase) & inside(next_b)
        hold_w = m.hold_pos(f, phase) + origin.unsqueeze(1)
        hold_b = mv(Rt, hold_w - base_p.unsqueeze(1))
        use_hold = ~use_next & m.hold_valid(f, phase) & inside(hold_b)
        valid = use_next | use_hold
        pos_w = torch.where(use_next.unsqueeze(-1), next_w, hold_w) * valid.unsqueeze(-1)
        pos_b = torch.where(use_next.unsqueeze(-1), next_b, hold_b) * valid.unsqueeze(-1)
        return pos_w, pos_b, valid

    def targets(self, base_p, base_R, f, phase, origin) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference contact targets of frame ``f`` in the pelvis yaw frame (B, 9, 3), zero where invalid, and the valid
        mask (B, 9) (``AcpReferenceContacts.targets`` of the true pose; ``select_targets``)."""
        _, pos_b, valid = self.select_targets(base_p, base_R, f, phase, origin)
        return pos_b, valid

    def noisy_targets(self, pos_b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Uniform noise on the valid entries only (the env's ``contact_targets`` term), flattened (B, 27)."""
        return (pos_b + self.target_noise * (2 * torch.rand_like(pos_b) - 1) * valid.unsqueeze(-1)).flatten(1)

    def goal(self, base_p, base_R, goal_pos, goal_yaw) -> torch.Tensor:
        """Noise-free goal command (B, 3) (``AcpGoalCommand.command``): d_xy / max(|d_xy|, r) in the pelvis yaw frame, wrapped heading error."""
        yaw = heading(base_R)
        d_w = goal_pos[:, :2] - base_p[:, :2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        d = torch.stack((c * d_w[:, 0] + s * d_w[:, 1], -s * d_w[:, 0] + c * d_w[:, 1]), -1)
        direction = d / torch.clamp(d.norm(dim=-1, keepdim=True), min=self.goal_min_distance)
        return torch.cat((direction, wrap_to_pi(goal_yaw - yaw).unsqueeze(-1)), -1)

    def goal_update(self, f, phase, origin, goal_pos, goal_yaw, goal_t):
        """The env's ``AcpGoalCommand._update_command``: an env whose remaining lookahead (goal time - reference time) dropped below the lower
        bound of the lookahead range draws a new goal U(lookahead range) seconds ahead (capped at the clip end). ``goal_t`` is the goal time in clip-local frames (seconds * fps)."""
        m = self.motion
        clip = m.clip_id[f]
        local = (f - m.clip_start[clip]).float() + phase
        passed = goal_t - local < self.goal_lookahead[0] * m.framerate
        look = torch.empty_like(local).uniform_(*self.goal_lookahead) * m.framerate
        t_new = torch.minimum(local + look, (m.clip_len[clip] - 1).float())
        pos_new, yaw_new = m.goal_target(f, torch.round(t_new).long(), origin)
        return (torch.where(passed.unsqueeze(-1), pos_new, goal_pos), torch.where(passed, yaw_new, goal_yaw),
                torch.where(passed, t_new, goal_t))  # fmt: skip

    def noisy_goal(self, g: torch.Tensor) -> torch.Tensor:
        return g + self.goal_noise * (2 * torch.rand_like(g) - 1)

    def noisy_tracker_scan(self, scan63: torch.Tensor) -> torch.Tensor:
        return scan63 + self.scan_noise * (2 * torch.rand_like(scan63) - 1)

    def policy_obs(self, o_hist: torch.Tensor, scan63: torch.Tensor, targets27: torch.Tensor, goal3: torch.Tensor) -> torch.Tensor:
        """Flat ``policy`` observation group (policy_obs_dim; 468 for the G1) in the env's term order and flattening: the 5-step histories (oldest
        first, time major) of base_ang_vel, projected_gravity, joint_pos, joint_vel, last_action (from ``o_hist`` (B, 5, proprio_dim)), then the
        tracker height scan, the contact targets and the goal command."""
        hist = [o_hist[..., a:b].flatten(1) for a, b in self.dims.proprio_blocks]
        return torch.cat((*hist, scan63, targets27, goal3), -1)

    # ---------------- odometry (actor-side pelvis pose) ----------------
    def pose_history(self, pelvis_p: torch.Tensor, pelvis_R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pelvis pose history (position (B, ODO_HIST, 3), quaternion (B, ODO_HIST, 4)) from pelvis poses ordered OLDEST first
        ((B, ODO_HIST, 3), (B, ODO_HIST, 3, 3)); the result is newest first, as ``PelvisRayCastSensor.history_*``."""
        return pelvis_p.flip(1), mat_to_quat(pelvis_R).flip(1)

    def push_pose(self, hist, pelvis_p: torch.Tensor, pelvis_R: torch.Tensor):
        hp, hq = hist
        return torch.cat((pelvis_p.unsqueeze(1), hp[:, :-1]), 1), torch.cat((mat_to_quat(pelvis_R).unsqueeze(1), hq[:, :-1]), 1)

    def estimated_pose(self, hist, delay: torch.Tensor, drift: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimated pelvis position (B, 3) and yaw (B,) exactly as ``PelvisRayCastSensor._update_estimated_pose``: the true pose ``delay``
        seconds ago (linear interpolation between the two control-step poses of the history, normalized quaternion lerp) plus the
        per-episode world drift. Only the heading of the estimated rotation is used by the actor-side transforms."""
        hp, hq = hist
        lag = (delay / self.odo_dt).clamp(0.0, ODO_HIST - 1.0)
        lower = lag.floor().long()
        upper = (lower + 1).clamp(max=ODO_HIST - 1)
        frac = (lag - lower).unsqueeze(-1)
        env = torch.arange(len(lag), device=lag.device)
        pos = (1 - frac) * hp[env, lower] + frac * hp[env, upper] + drift
        q0, q1 = hq[env, lower], hq[env, upper]
        q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
        q = (1 - frac) * q0 + frac * q1
        w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
        return pos, torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @staticmethod
    def yaw_rotation(yaw: torch.Tensor) -> torch.Tensor:
        """Rotation about z (B, 3, 3): the heading-only pose of the transforms that take a rotation matrix."""
        c, s = torch.cos(yaw), torch.sin(yaw)
        o, one = torch.zeros_like(c), torch.ones_like(c)
        return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(yaw.shape + (3, 3))

    # ---------------- joint range ----------------
    def joint_violation(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fraction of (sample, controlled joint) pairs beyond the soft limits of the reward and beyond the hard range."""
        qa = q[..., self.act_ids]
        soft = ((qa < self.soft_lo[self.act_ids]) | (qa > self.soft_hi[self.act_ids])).float().mean()
        hard = ((qa < self.hard_lo[self.act_ids]) | (qa > self.hard_hi[self.act_ids])).float().mean()
        return soft, hard

    # ---------------- Stage 2: planner interface ----------------
    def planner_points(self, scan: torch.Tensor, noisy: bool = True) -> torch.Tensor:
        """Planner input points (B, 187, 3) exactly as the env's ``planner`` group gives them: (x, y, pelvis_z - ground_z - 0.5), y-major in
        the base-yaw frame (``AttentionContactPlanner`` converts to physical base-relative z itself). ``noisy``: Gaussian z noise with the
        ``z_noise_std`` of the env's ``planner_height_scan`` term (0.03)."""
        h = scan + self.planner_z_noise * torch.randn_like(scan) if noisy else scan
        xy = (self.pi_offsets if self.planner_wide else self.scanner.offsets).unsqueeze(0).expand(scan.shape[0], -1, -1)
        return torch.cat((xy, h.unsqueeze(-1)), -1)

    # ---------------- reward / termination ----------------
    def torque_terms(self, q1, qd1, qd0, a, a_prev, xi) -> tuple[torch.Tensor, torch.Tensor]:
        """``joint_torque`` and ``torque_limits`` of the env's PD actuators with the action delay of the episode.

        The effective control of the last physics substep of a control step is the command ``lag`` substeps earlier (``DelayBuffer``; lag of
        the env in physics steps, ``xi``): the action of the previous control step if ``lag`` >= decimation, else the current
        one (in the first step of an episode the delay history holds the default pose target, i.e. the zero previous action). Position
        target = default + scale * action - encoder bias (the wrist joints hold their default).

        Both terms are evaluated from the end state of the control step, ``q1`` / ``qd1``: ``torque_limits`` is the clipping excess of the PD torque
        at the end state; ``joint_torque`` is the clipped torque applied during the LAST physics substep (the env reads ``qfrc_actuator``, which is
        computed before the substep integrates, i.e. at the start of the substep), reconstructed from the end state (semi-implicit Euler:
        q_pre = q1 - dt qd1; velocity: the mean acceleration of the control step from ``qd0``, the velocity at its start)."""
        d = self.dims
        use_prev = xi[..., d.xi_lag] >= self.decimation  # (..., 1): the lag is shared by all joints
        a_eff = torch.where(use_prev, self.pad(a_prev), self.pad(a))
        target = self.default_q + self.act_scale_j * a_eff - xi[..., d.xi_bias] * self.act_mask
        kp, kd = self.kp_nom * xi[..., d.xi_kp], self.kd_nom * xi[..., d.xi_kd]
        clip = lambda tau: torch.maximum(torch.minimum(tau, self.effort_limit), -self.effort_limit)  # noqa: E731
        computed = kp * (target - q1) - kd * qd1
        limit_excess = (computed - clip(computed)).abs()[..., self.act_ids].sum(-1)
        applied = clip(kp * (target - (q1 - self.physics_dt * qd1)) - kd * (qd1 - (qd1 - qd0) / self.decimation))
        return (applied[..., self.act_ids] ** 2).sum(-1), limit_excess

    def planned_targets(self, P: list, contact: torch.Tensor, frozen0=None) -> tuple:
        """The ``planned`` argument of ``reward`` for an imagined rollout: ``P`` the planner targets (world (B, 9, 3), mask (B, 9)) of the states 1 .. H, ``contact``
        (H, B, 9) the contact probabilities of the same states (the world model's head; detached here). "legacy": (targets, mask) flattened (H*B, ...).
        "surface": also the frozen landing targets of every step (``freeze_targets`` from ``frozen0`` = (cbar, mbar) of the start state, the runner's
        bookkeeping of the real rollout stored in the replay; None: no frozen target at the start)."""
        tw, tv = torch.stack([p[0] for p in P]), torch.stack([p[1] for p in P])
        if self.planned_form != "surface":
            return tw.flatten(0, 1), tv.flatten(0, 1)
        contact = contact.detach()
        served = None  # ``ACP_S3_MISS``: ``frozen0`` = (cbar, mbar, last_w, last_age, served) of the start state
        if frozen0 is not None and len(frozen0) > 4:
            frozen0, served = tuple(frozen0[:4]), frozen0[4]
        frozen, F, M, MISS = frozen0, [], [], []
        for t in range(tw.shape[0]):
            prev = frozen
            if self.frozen_memory > 0 or self.commanded:  # plan B: with the last-valid-target memory, ``frozen0`` = (cbar, mbar, last_w, last_age)
                frozen = advance_frozen(frozen, tw[t], tv[t], contact[t], self.frozen_memory)
            else:
                frozen = freeze_targets(frozen, tw[t], tv[t], contact[t])
            F.append(frozen[0]), M.append(frozen[1])
            if getattr(self, "cmd_miss", False):
                if served is None:
                    served = torch.zeros_like(frozen[1])
                pc, pm = (prev[0], prev[1]) if prev is not None else (torch.zeros_like(frozen[0]), torch.zeros_like(frozen[1]))
                served, mi = advance_miss(served, pc, pm, frozen[0], frozen[1], contact[t], self.cmd_opts["miss_move"], self.cmd_opts["miss_mask"])
                MISS.append(mi)
        out = (tw.flatten(0, 1), tv.flatten(0, 1), torch.stack(F).flatten(0, 1), torch.stack(M).flatten(0, 1))
        return out + ((torch.stack(MISS).flatten(0, 1),) if MISS else ())

    def commanded_reference(self, pel_p, pel_R, f, phase, origin, contact, H: int, frozen0=None) -> tuple:
        """The reference side of the commanded-contact terms for (H * B) step-major rows: the reference contact targets of every row (``select_targets``,
        true pelvis pose) and their frozen landing targets advanced over the H steps from ``frozen0`` (the runner's state of the start, None: none) with the
        contact ``contact`` (H * B, 9) as the switch. Returns (targets_w, mask, cbar, mbar), each (H * B, ...)."""
        tw, _, tv = self.select_targets(pel_p, pel_R, f, phase, origin)
        B = tw.shape[0] // H
        tw_, tv_, k_ = tw.view(H, B, NUM_CONTACT, 3), tv.view(H, B, NUM_CONTACT), contact.detach().view(H, B, NUM_CONTACT)
        frozen, F, M = frozen0, [], []
        for t in range(H):
            frozen = advance_frozen(frozen, tw_[t], tv_[t], k_[t], self.frozen_memory)
            F.append(frozen[0]), M.append(frozen[1])
        return tw, tv, torch.stack(F).flatten(0, 1), torch.stack(M).flatten(0, 1)

    def weights(self, eta_rew: torch.Tensor) -> dict[str, torch.Tensor | float]:
        """Reward weights of the env; with the Stage 2 reward schedule the three reference-contact terms of Table 3 are multiplied by
        ``1 - eta_rew`` and the planned-contact term is ``1.5 * eta_rew``. ``track_body_pos_anchor`` (a body POSITION term, like the
        reference-contact positions, which the planner replaces) fades with ``1 - eta_rew`` as well; ``track_body_ori`` / ``track_body_lin_vel`` /
        ``track_body_ang_vel`` keep their weights (the paper keeps all other terms)."""
        w = dict(self.w)
        for n in ("track_contact_label", "track_contact_pos_base", "track_contact_pos_global", "track_body_pos_anchor", "track_contact_target", "contact_target_dist"):
            if n in w and not (n == "track_contact_label" and self.label_keep):  # (track_contact_target: tasks built before 2026-12-01 do not have it)
                w[n] = w[n] * (1 - eta_rew)
        # plan B (``ACP_CONTACT_TERMS=commanded``): the commanded-contact terms keep their weights (their TARGETS move from the reference to the planner,
        # ``reward``); the planned-contact term is replaced by them
        w["track_planned_contact"] = 0.0 * eta_rew if self.commanded else 1.5 * eta_rew
        return w

    def reward(self, S, qd0, f, phase, origin, a, a_prev, a_prev2, xi, contact, lp_hist, ep0, H: int, planned=None, eta_rew=None, terms: bool = False, use_geo_contact: bool = False, fk=None,
               cmd_ref0=None, cmd_land=None):
        """Per-step reward (weights and ``dt`` applied) of the task for the transitions ending in ``S``. The batch is (H * B) laid out
        step-major (``stack(xs).flatten(0, 1)``). ``contact``: c_meas (B*H, 9) (probabilities in imagination), ``lp_hist`` (2, B, 9, 3): world
        positions (velocities with ``contact_acc`` mode vel1) of the contact links at the two states before the start (for ``contact_acc``), ``ep0`` (B,): episode step of the start
        state (``contact_acc`` needs three positions of the episode), ``qd0``: joint velocities at the start of every transition (same layout as ``S``), ``planned``: (world targets (H*B, 9, 3), mask) of the planner (``targets_to_world``; None: the
        reference targets, as the env evaluates the term). ``eta_rew`` None = the env's weights. ``fk``: ``kin.forward_all(*S)`` when the caller has it already."""
        m, P = self.motion, self.p
        w = self.w if eta_rew is None else self.weights(eta_rew)
        p, R, v, wv, q, qd = S
        full = self.kin.forward_all(*S) if fk is None else fk  # the SuperMimic tracked bodies: the contact links are the first NUM_CONTACT
        bp, bR, bv, bw = tuple(x[:, :NUM_CONTACT] for x in full)
        pel_p, pel_R, pel_v, pel_w = self.base_of((bp, bR, bv, bw))
        if use_geo_contact:  # imagination: the contact probability of the nine links computed from the geometry (instead of the world model's learned head)
            contact = self.geo.contact(bp, bR)
        rp, rR, rv, rw = (m.link_p[f][:, PELVIS] + origin, m.link_R[f][:, PELVIS], m.link_v[f][:, PELVIS], m.link_w[f][:, PELVIS])
        ref_links = m.link_p[f] + origin.unsqueeze(1)
        ids = self.act_ids
        sq = lambda std: std * std  # noqa: E731
        c = P["track_base_pos"]
        moving = (rv.norm(dim=-1) > c["moving_speed_threshold"]).float()
        t = {"track_base_pos": torch.exp(-moving * ((pel_p - rp) ** 2).sum(-1) / sq(c["sigma_pos"]) - rot_angle_sq(rR, pel_R) / sq(c["sigma_rot"]))}
        c = P["track_base_vel"]
        t["track_base_vel"] = torch.exp(-((pel_v - rv) ** 2).sum(-1) / sq(c["sigma_lin_vel"]) - ((pel_w - rw) ** 2).sum(-1) / sq(c["sigma_ang_vel"]))
        err_q = wrap_to_pi(q[..., ids] - m.q[f][..., ids])
        if P["track_joint_pos"].get("per_joint", False):  # a kernel per joint (``ACP_JOINT_REWARD=per_joint``), as the env term
            t["track_joint_pos"] = torch.exp(-(err_q**2) / sq(P["track_joint_pos"]["sigma"])).mean(-1)
        else:
            t["track_joint_pos"] = torch.exp(-(err_q**2).sum(-1) / sq(P["track_joint_pos"]["sigma"]))
        t["track_joint_vel"] = torch.exp(-((qd[..., ids] - m.qd[f][..., ids]) ** 2).sum(-1) / sq(P["track_joint_vel"]["sigma"]))
        t["track_contact_label"] = contact_label_value(contact, m.flag(f, phase), self.label_asym)
        exec_b = mv(yaw_mat(pel_R).transpose(-1, -2).unsqueeze(1), bp - pel_p.unsqueeze(1))
        ref_b = mv(yaw_mat(rR).transpose(-1, -2).unsqueeze(1), ref_links - rp.unsqueeze(1))
        t["track_contact_pos_base"] = torch.exp(-((exec_b - ref_b) ** 2).sum((-1, -2)) / sq(P["track_contact_pos_base"]["sigma"]))
        c = P["track_contact_pos_global"]
        moving = (rv.norm(dim=-1) > c["moving_speed_threshold"]).float()
        t["track_contact_pos_global"] = torch.exp(-moving * ((bp - ref_links) ** 2).sum((-1, -2)) / sq(c["sigma"]))
        # the SuperMimic body terms (supermimic_vibed mdp.py:108-131) over the tracked bodies; anchor = (robot root xy, reference root z), dR = yaw(R rR^T)
        tp, tR, tv, tw = full
        trk_p, trk_R, trk_v, trk_w = m.track_p[f], m.track_R[f], m.track_v[f], m.track_w[f]
        d_R, ref_bp = self.anchored_reference(pel_p, pel_R, rp, rR, f, origin)
        t["track_body_pos_anchor"] = torch.exp(-((ref_bp - tp) ** 2).sum(-1).mean(-1) / sq(P["track_body_pos_anchor"]["sigma"]))
        t["track_body_ori"] = torch.exp(-rot_angle_sq(mm(d_R.unsqueeze(1), trk_R), tR).mean(-1) / sq(P["track_body_ori"]["sigma"]))
        t["track_body_lin_vel"] = torch.exp(-((trk_v - tv) ** 2).sum(-1).mean(-1) / sq(P["track_body_lin_vel"]["sigma"]))
        t["track_body_ang_vel"] = torch.exp(-((trk_w - tw) ** 2).sum(-1).mean(-1) / sq(P["track_body_ang_vel"]["sigma"]))
        frozen = None
        if planned is None:  # the reference targets (next onsets, true pelvis frame for the footprint test), as the env evaluates the term (no frozen targets here)
            tgt_w, _, mask = self.select_targets(pel_p, pel_R, f, phase, origin)
        else:  # planner targets: world points of the estimated frame they were generated in (+ the frozen landing targets of "surface": ``planned_targets``)
            tgt_w, mask = planned[:2]
            frozen = tuple(planned[2:4]) if len(planned) > 2 else None
        t["track_planned_contact"] = planned_contact_reward(bp, bR, pel_R, tgt_w, mask, P["track_planned_contact"]["sigma"], self.planned_form,
                                                            getattr(self, "link_surface", None), frozen, contact.detach() if self.planned_form == "surface" else None)
        if self.commanded:  # plan B: (1 - eta_rew) x the terms of the reference targets + eta_rew x those of the planner targets (the reference only: eta_rew None / no planner)
            c, o = P["commanded_contact_label"], self.cmd_opts
            cmd = lambda tw_, tv_, F_, M_, miss_=None, land_=None: commanded_contact_terms(bp, bR, tw_, tv_, (F_, M_), contact.detach(), contact, self.link_surface,  # noqa: E731
                                                                                           o["sigma"], c["radius"], o["clip"], o["body_w"], miss_, o["label_noneg"], land_)
            mix = planned is not None and len(planned) > 2 and eta_rew is not None
            vals = None
            # (eta_rew = 1: no reference side. Stage 3 passes eta_rew as a tensor and sets ``commanded_planner_only`` instead of a host sync here)
            if not (mix and (self.commanded_planner_only or (not torch.is_tensor(eta_rew) and float(eta_rew) >= 1.0))):
                vals = cmd(*self.commanded_reference(pel_p, pel_R, f, phase, origin, contact, H, cmd_ref0))
                if self.cmd_miss:  # (the reference side has no missed-contact bookkeeping: 0; Stage 3 evaluates the planner side only)
                    vals = vals + (torch.zeros_like(vals[0]),)
            if mix:
                pv = cmd(*planned[:4], planned[4] if len(planned) > 4 else (torch.zeros_like(planned[3]) if self.cmd_miss else None), cmd_land)
                vals = pv if vals is None else tuple((1 - eta_rew) * r_ + eta_rew * p_ for r_, p_ in zip(vals, pv))
            for n, v_ in zip(COMMANDED_TERMS, vals):
                t[n] = v_
        if "track_contact_target" in P:  # per-body pull to the current / imminent contact (``rewards.track_contact_target``; target mode link / point / surface)
            mode = P["track_contact_target"].get("target", "link")
            tgt, tv = m.link_target(f, phase, mode)
            tgt = tgt + origin.unsqueeze(1)
            if mode == "surface":
                e2 = self.link_surface.distance_local(mv(bR.transpose(-1, -2), tgt - bp)) ** 2
            else:
                e2 = ((bp - tgt) ** 2).sum(-1)
            tv = tv.float()
            t["track_contact_target"] = 1 - ((1 - torch.exp(-e2 / sq(P["track_contact_target"]["sigma"]))) * tv).sum(-1) / tv.sum(-1).clamp(min=1.0)
        if "contact_target_dist" in P:  # per-axis L1 distance penalty to the reference contact targets (``rewards.contact_target_dist``, ACP_CONTACT_DIST)
            c = P["contact_target_dist"]
            dtgt, dv = m.dist_target(f, phase)
            t["contact_target_dist"] = contact_target_distance(bp - (dtgt + origin.unsqueeze(1)), dv, c["axis_weights"], c["clip"])
        t["action_rate"] = ((a - a_prev) ** 2).sum(-1)
        t["action_rate_2nd"] = ((a - 2 * a_prev + a_prev2) ** 2).sum(-1)
        t["joint_torque"], t["torque_limits"] = self.torque_terms(q, qd, qd0, a, a_prev, xi)  # the controlled joints
        excess = torch.relu(self.soft_lo - q) + torch.relu(q - self.soft_hi)
        t["dof_pos_limits"] = excess[..., ids].sum(-1).clamp(max=P["dof_pos_limits"]["max_value"])
        c = P["dof_vel_limits"]
        t["dof_vel_limits"] = torch.relu(qd.abs() - c["limit_ratio"] * self.vel_limit)[..., ids].clamp(max=c["max_value"]).sum(-1)
        # contact_acc: second finite difference of the world positions of the contact links over env steps (``mode="vel1"``: the difference of their world velocities)
        B = lp_hist.shape[1]
        if self.contact_acc_vel:
            vel = bv.view(H, B, NUM_CONTACT, 3)
            acc = (vel - torch.cat((lp_hist[1:], vel), 0)[:H]) / self.dt
        else:
            pos = bp.view(H, B, NUM_CONTACT, 3)
            prev = torch.cat((lp_hist[1:], pos), 0)[:H]
            prev2 = torch.cat((lp_hist, pos), 0)[:H]
            acc = (pos - 2 * prev + prev2) / self.dt**2
        valid = ((ep0.unsqueeze(0) + torch.arange(H, device=ep0.device).unsqueeze(1)) >= (1 if self.contact_acc_vel else 2)).float()
        t["contact_acc"] = (acc.norm(dim=-1).sum(-1) * valid).clamp(max=P["contact_acc"]["max_value"]).flatten()
        t = {k: v_ * w[k] for k, v_ in t.items()}
        r = sum((v_.detach() if k in self.stopgrad else v_) for k, v_ in t.items()) * self.dt  # the value of every term, the gradient of the others only
        return (r, t) if terms else r

    def anchored_reference(self, pel_p, pel_R, rp, rR, f, origin) -> tuple[torch.Tensor, torch.Tensor]:
        """SuperMimic's anchored reference: ``dR = yaw(R R*^T)`` (B, 3, 3) and the reference positions of the tracked bodies (B, K, 3) re-anchored to
        (robot root xy, reference root z) and rotated by ``dR`` (``rp`` / ``rR``: the reference pelvis in the world)."""
        d_R = yaw_mat(mm(pel_R, rR.transpose(-1, -2)))
        anchor = torch.cat((pel_p[..., :2], rp[..., 2:3]), -1).unsqueeze(1)
        return d_R, anchor + mv(d_R.unsqueeze(1), self.motion.track_p[f] + origin.unsqueeze(1) - rp.unsqueeze(1))

    def failure_inputs(self, fk, f, origin) -> failure.FailureInputs:
        """``failure.FailureInputs`` of the states (``fk``: ``kin.forward`` / ``forward_all`` of them, contact links first) against the reference frames ``f``."""
        bp, bR = fk[0], fk[1]
        m, feet = self.motion, list(FEET)
        return failure.FailureInputs(p=bp[:, PELVIS], R=bR[:, PELVIS], p_ref=m.link_p[f][:, PELVIS] + origin, R_ref=m.link_R[f][:, PELVIS], z0=origin[..., 2],
                                     at_end=self.at_clip_end(f), feet=bp[:, feet], feet_ref=m.link_p[f][:, feet] + origin.unsqueeze(1))

    def failure_ratios(self, S, f, origin, fk=None) -> dict[str, torch.Tensor]:
        """Error / threshold of every failure termination of the env (``failure.term_ratio``; > 1: fired). ``fk``: ``kin.forward(_all)(*S)`` if the caller has it."""
        return failure.failure_ratios(self.fail_params, self.failure_inputs(self.kin.forward(*S) if fk is None else fk, f, origin))

    def termination(self, S, f, origin, phase) -> dict[str, torch.Tensor]:
        """Hard versions of the failure terminations: ratio - 1 of every failure term (> 0: fired, as the env's ``failure.failed``) and the margin of the
        contact violation."""
        out = {n: r - 1.0 for n, r in self.failure_ratios(S, f, origin).items()}
        if self.violation_on:
            d_v = self.violation_distance(S)
            out["contact_violation"] = torch.where(self.violation_active(f, origin), VIOLATION_D - d_v, torch.full_like(d_v, -1.0))
        return out

    def at_clip_end(self, f) -> torch.Tensor:
        """The reference frame ``f`` is the last frame of its clip (the imagined reference stays there, ``advance_reference_frame``) (B,)."""
        return f >= self.motion.clip_end[self.motion.clip_id[f]]

    def violation_distance(self, S, fk=None) -> torch.Tensor:
        """Smallest terrain distance (B,) of the ``contact_violation`` bodies (the torso) from the exact SDF of their collision primitives (``fk``: ``kin.forward_all``)."""
        full = self.kin.forward_all(*S) if fk is None else fk
        return self.violation_sdf.distance(full[0][:, self.violation_ids], full[1][:, self.violation_ids]).min(-1).values

    def violation_active(self, f, origin) -> torch.Tensor:
        """``contact_violation`` applies where the reference violation bodies are further than ``VIOLATION_REF_CLEARANCE`` from the terrain (B,) (as the env term)."""
        m = self.motion
        d = self.violation_sdf.distance(m.track_p[f][:, self.violation_ids] + origin.unsqueeze(1), m.track_R[f][:, self.violation_ids]).min(-1).values
        return d > VIOLATION_REF_CLEARANCE

    def link_deviation(self, S, f, origin, fk=None) -> torch.Tensor:
        """Largest height deviation (B,) of the nine contact links from the reference (the quantity of the ``link_pos_too_far`` termination).
        ``fk``: ``kin.forward_all(*S)`` (or ``kin.forward``) when the caller has it already."""
        bp = (self.kin.forward(*S) if fk is None else fk)[0][:, :NUM_CONTACT]
        return (bp[..., 2] - (self.motion.link_p[f][..., 2] + origin[..., 2:3])).abs().max(-1).values

    def reference_state(self, f, origin):
        """The reference as a simulator state (p, R, v, w, q, qd) at the global frame ``f`` (world positions: motion-local + ``origin``)."""
        m = self.motion
        return (m.link_p[f][:, PELVIS] + origin, m.link_R[f][:, PELVIS], m.link_v[f][:, PELVIS], m.link_w[f][:, PELVIS], m.q[f], m.qd[f])

    def hard_termination(self, S, f, origin, phase) -> torch.Tensor:
        return torch.stack([v > 0 for v in self.termination(S, f, origin, phase).values()], -1).any(-1)

    def soft_termination(self, S, f, origin, phase, softness: float | None = None, fk=None) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts (official supermimic ``WorldModelEnv._compute_term_prob``): ONE sigmoid of the largest
        ratio of the failure terminations (``failure_ratios``), ``sigmoid((max_i e_i / theta_i - 1) / softness)`` (0.5 exactly at a threshold), combined with the
        smooth hazard of the contact-violation termination. ``fk``: ``kin.forward_all(*S)`` (or ``kin.forward``) when the caller has it already."""
        softness = self.soft_softness if softness is None else softness
        fk = self.kin.forward_all(*S) if fk is None else fk
        ratios = list(self.failure_ratios(S, f, origin, fk).values())
        worst = torch.stack(ratios, -1).max(-1).values if ratios else torch.zeros_like(fk[0][:, PELVIS, 0])
        alive = 1 - torch.sigmoid((worst - 1.0) / softness)
        if self.violation_on:
            alive = alive * (1 - torch.sigmoid((VIOLATION_D - self.violation_distance(S, fk)) / VIOLATION_TAU) * self.violation_active(f, origin).float())
        return 1 - alive

    def max_step_reward(self, eta_rew: float, names=None) -> float:
        """Largest per-step reward of the imagined objective at ``eta_rew``: the sum of the positive reward weights x dt (``names``: the terms the objective
        contains, default all of the env's). The discounted value of the objective is bounded by this / (1 - gamma) (official ``ActorCriticPolicyLearner._v_max``)."""
        w = self.weights(eta_rew)
        return sum(max(float(w[n]), 0.0) * self.term_max.get(n, 1.0) for n in (w if names is None else names)) * self.dt

    # ---------------- critic ----------------
    def critic_features(self, S, f, phase, origin, xi_n, goal_pos, goal_yaw, fk=None) -> torch.Tensor:
        """Privileged critic input: invariant state, pelvis velocities, robot-vs-reference errors (joints, 9 contact links, the anchored position
        error of the 14 tracked bodies in the robot yaw frame (SuperMimic's critic input, upstream mdp.py:174), pelvis), the
        reference kinematics / contact flags / next-onset targets (noise-free), goal, 17 x 11 scan (true pose) and the
        sim context. ``fk``: ``kin.forward_all(*S)`` when the caller has it already."""
        m = self.motion
        p, R, v, w, q, qd = S
        full = self.kin.forward_all(*S) if fk is None else fk
        bp, bR, bv, bw = tuple(x[:, :NUM_CONTACT] for x in full)
        pel_p, pel_R, pel_v, pel_w = self.base_of((bp, bR, bv, bw))
        Ht = yaw_mat(pel_R).transpose(-1, -2)
        rp, rR, rv, rw = (m.link_p[f][:, PELVIS] + origin, m.link_R[f][:, PELVIS], m.link_v[f][:, PELVIS], m.link_w[f][:, PELVIS])
        ref_links = m.link_p[f] + origin.unsqueeze(1)
        ref_b = mv(Ht.unsqueeze(1), ref_links - pel_p.unsqueeze(1))
        act_b = mv(Ht.unsqueeze(1), bp - pel_p.unsqueeze(1))
        e_root = mv(Ht, rp - pel_p)
        e_track = mv(Ht.unsqueeze(1), self.anchored_reference(pel_p, pel_R, rp, rR, f, origin)[1] - full[0])  # SuperMimic critic input: anchored reference - body position, robot yaw frame
        rel = mat_to_6d(mm(pel_R.transpose(-1, -2), rR))
        ref_kin = torch.cat((mv(rR.transpose(-1, -2), rv), mv(rR.transpose(-1, -2), rw), m.q[f][..., self.act_ids], m.qd[f][..., self.act_ids]), -1)
        tgt, valid = self.targets(pel_p, pel_R, f, phase, origin)
        vel_b = torch.cat((mv(pel_R.transpose(-1, -2), pel_v), mv(pel_R.transpose(-1, -2), pel_w)), -1)
        return torch.cat((invariant_features(S), vel_b, m.q[f] - q, (ref_b - act_b).flatten(1), ref_b.flatten(1), e_track.flatten(1), e_root, rel, ref_kin,
                          m.flag(f, phase).float(), tgt.flatten(1), valid.float(), self.goal(pel_p, pel_R, goal_pos, goal_yaw),
                          self.critic_scan(pel_p, pel_R), xi_n), -1)  # fmt: skip

    def critic_dim(self) -> int:
        d = self.dims
        ref_kin = 6 + 2 * d.num_j
        return d.inv_dim + 6 + d.num_j + 27 + 27 + 3 * self.num_track + 3 + 6 + ref_kin + NUM_CONTACT + 27 + NUM_CONTACT + 3 + self.critic_scan_dim + self.xi_dim

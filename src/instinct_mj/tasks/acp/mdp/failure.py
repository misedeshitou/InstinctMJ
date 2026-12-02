"""The ONE failure definition of the ACP tracking task: the error of every failure termination and the test that it fired, shared by

* the env terminations (``terminations.py``: ``base_pos_too_far``, ``base_xy_too_far``, ``base_pg_too_far``, ``foot_pos_too_far``, ``pelvis_fall``,
  ``clip_end_xy_far``, ``clip_end_z_far``; Stage 3 wraps them to its reference envs in ``goal.py``),
* the imagination of the world-model runner (``rl/acp/mdp.py``: ``ACPMDP.termination`` / ``soft_termination``) and
* the evaluation scripts (``scripts/acp/eval_tracker.py``, ``record_rollouts.py``: success = the clip end reached without a failure termination).

Every term is a RATIO of its error to its threshold and fires when the ratio is above 1 (``failed``); the imagination's soft termination is the sigmoid of
the largest ratio. The thresholds are only in the termination cfg of the env (``DoneTermCfg.params``; ``acp_env_cfg.apply_eval_terminations`` writes the
evaluation set from :class:`FailureSpec`), every user reads them from there (the runner and the scripts from the live termination manager). Pure tensor
code on the pelvis pose (rotation matrices; the env passes its quaternions as matrices), no env, no robot model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

UNREACHABLE = 1e9
"""Threshold of a failure term that is registered but off (``apply_eval_terminations``: the tracking terms; the runner still logs them)."""

FAILURE_TERMS = ("base_pos_too_far", "base_xy_too_far", "base_pg_too_far", "foot_pos_too_far", "pelvis_fall", "clip_end_xy_far", "clip_end_z_far")
"""The termination names this module defines (the term name selects the test; Stage 3 replaces only the functions)."""


@dataclass(frozen=True)
class FailureSpec:
    """Thresholds of the evaluation failure terminations (``ACP_EVAL_TERMS``, ``apply_eval_terminations``): success = no fall, the pelvis within ``xy_max``
    horizontally and ``z_max`` vertically at all times and within ``xy_end`` / ``z_end`` at the clip end."""

    xy_max: float = 1.0
    """``base_xy_too_far``: horizontal pelvis error, any time [m]."""
    xy_end: float = 0.5
    """``clip_end_xy_far``: horizontal pelvis error at the last reference frame [m]."""
    z_max: float | None = 1.0
    """``base_pos_too_far`` (height only): vertical pelvis error, any time [m]; None: unreachable (``ACP_EVAL_Z=0``)."""
    z_end: float | None = 0.25
    """``clip_end_z_far``: vertical pelvis error at the last reference frame [m] (0.25 m since 2026-12-02; 0.5 m let a robot that stays at the foot of a
    50 cm box pass); None: not registered (``ACP_EVAL_Z=0``)."""
    fall_z: float = 0.4
    """``pelvis_fall``: pelvis height above the clip ground below which the robot fell [m] (lowered where the reference is lower, ``fall_limits``)."""
    fall_tilt_deg: float = 70.0
    """``pelvis_fall``: pelvis tilt from upright above which the robot fell [deg] (raised where the reference is more tilted)."""
    ref_z_margin: float = 0.15
    ref_tilt_margin_deg: float = 20.0

    def fall_params(self) -> dict:
        return dict(fall_z=self.fall_z, fall_tilt_deg=self.fall_tilt_deg, ref_z_margin=self.ref_z_margin, ref_tilt_margin_deg=self.ref_tilt_margin_deg)


@dataclass
class FailureInputs:
    """What the failure terms read (the env builds a lazy equivalent, ``terminations.EnvFailureInputs``): the world pelvis positions (B, 3) and rotations
    (B, 3, 3) of the robot and of the reference, the ground height of the clip (B,) (motion origin), whether the reference is at the last frame of its clip
    (B,), and the world foot positions (B, F, 3) of both (``foot_pos_too_far`` only)."""

    p: torch.Tensor
    R: torch.Tensor
    p_ref: torch.Tensor
    R_ref: torch.Tensor
    z0: torch.Tensor | None = None
    at_end: torch.Tensor | None = None
    feet: torch.Tensor | None = None
    feet_ref: torch.Tensor | None = None


def yaw_matrix(R: torch.Tensor) -> torch.Tensor:
    """Heading (yaw-only) rotation of R from its projected x axis (as ``rl/supermimic/rotations.yaw_mat``)."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def height_error(p: torch.Tensor, p_ref: torch.Tensor, height_only: bool = True) -> torch.Tensor:
    """|pelvis height - reference pelvis height| (``height_only``), else the 3-D pelvis distance."""
    d = p - p_ref
    return d[..., 2].abs() if height_only else d.norm(dim=-1)


def xy_error(p: torch.Tensor, p_ref: torch.Tensor) -> torch.Tensor:
    """Horizontal pelvis distance to the reference pelvis."""
    return (p[..., :2] - p_ref[..., :2]).norm(dim=-1)


def gravity_error(R: torch.Tensor, R_ref: torch.Tensor, z_only: bool = False) -> torch.Tensor:
    """Distance of the pelvis projected gravity R^T (0, 0, -1) = -R[2, :] from the reference's (``z_only``: its z component)."""
    d = R_ref[..., 2, :] - R[..., 2, :]
    return d[..., 2].abs() if z_only else d.norm(dim=-1)


def foot_error(s: FailureInputs, frame: str = "world") -> torch.Tensor:
    """Largest 3-D foot distance to the reference foot: ``"world"`` the world positions (the pelvis drift counts), ``"pelvis"`` each foot relative to its own
    pelvis in the pelvis yaw frame, ``|Rz(-psi)(x - p) - Rz(-psi*)(x* - p*)|`` (the leg posture only)."""
    if frame == "world":
        return (s.feet - s.feet_ref).norm(dim=-1).max(-1).values
    if frame != "pelvis":
        raise ValueError(f"foot_pos_too_far: frame must be 'world' or 'pelvis', not {frame!r}")
    local = torch.einsum("bji,bfj->bfi", yaw_matrix(s.R), s.feet - s.p.unsqueeze(1))
    local_ref = torch.einsum("bji,bfj->bfi", yaw_matrix(s.R_ref), s.feet_ref - s.p_ref.unsqueeze(1))
    return (local - local_ref).norm(dim=-1).max(-1).values


def fall_limits(z_ref: torch.Tensor, cos_ref: torch.Tensor, fall_z: float, fall_tilt_deg: float, ref_z_margin: float, ref_tilt_margin_deg: float):
    """Limits of ``pelvis_fall`` from the reference pelvis height above the clip ground and its upright cosine R_zz: (pelvis height limit, R_zz limit).
    Where the reference itself is low / tilted the limit follows it: ``min(fall_z, z_ref - ref_z_margin)``, ``max(fall_tilt_deg, tilt_ref + ref_tilt_margin_deg)``
    (LAFAN crouches down to 0.29 m, the lean-40 ladder clips tilt 76 deg)."""
    z_lim = torch.clamp(z_ref - ref_z_margin, max=fall_z)
    tilt_ref = torch.rad2deg(torch.acos(cos_ref.clamp(-1.0, 1.0)))
    cos_lim = torch.cos(torch.deg2rad(torch.clamp(tilt_ref + ref_tilt_margin_deg, min=fall_tilt_deg, max=180.0)))
    return z_lim, cos_lim


def fall_ratio(s: FailureInputs, fall_z: float, fall_tilt_deg: float, ref_z_margin: float, ref_tilt_margin_deg: float) -> torch.Tensor:
    """``pelvis_fall`` as a ratio: 1 + the larger normalized excess of the pelvis height below its limit (/ ``fall_z``) and of the upright cosine below its
    limit (/ (1 - cos ``fall_tilt_deg``)); above 1 = fallen (pelvis lower than the limit OR more tilted), 1 at a limit."""
    z_lim, cos_lim = fall_limits(s.p_ref[..., 2] - s.z0, s.R_ref[..., 2, 2], fall_z, fall_tilt_deg, ref_z_margin, ref_tilt_margin_deg)
    dz = (z_lim - (s.p[..., 2] - s.z0)) / fall_z
    dc = (cos_lim - s.R[..., 2, 2]) / (1.0 - math.cos(math.radians(fall_tilt_deg)))
    return 1.0 + torch.maximum(dz, dc)


def term_ratio(name: str, params: dict, s: FailureInputs) -> torch.Tensor:
    """Error / threshold (B,) of the failure term ``name`` with its cfg ``params``; the clip-end terms are 0 away from the last reference frame."""
    if name == "base_pos_too_far":
        return height_error(s.p, s.p_ref, params.get("height_only", True)) / params["distance_threshold"]
    if name == "base_xy_too_far":
        return xy_error(s.p, s.p_ref) / params["distance_threshold"]
    if name == "base_pg_too_far":
        return gravity_error(s.R, s.R_ref, params.get("z_only", False)) / params["projected_gravity_threshold"]
    if name == "foot_pos_too_far":
        return foot_error(s, params.get("frame", "world")) / params["distance_threshold"]
    if name == "pelvis_fall":
        return fall_ratio(s, params["fall_z"], params["fall_tilt_deg"], params["ref_z_margin"], params["ref_tilt_margin_deg"])
    if name == "clip_end_xy_far":
        return torch.where(s.at_end, xy_error(s.p, s.p_ref) / params["distance_threshold"], torch.zeros_like(s.p[..., 0]))
    if name == "clip_end_z_far":
        return torch.where(s.at_end, height_error(s.p, s.p_ref) / params["distance_threshold"], torch.zeros_like(s.p[..., 0]))
    raise KeyError(f"{name!r} is not a failure term of failure.py ({FAILURE_TERMS})")


def failed(ratio: torch.Tensor) -> torch.Tensor:
    """A failure term fired: its ratio is above 1 (strictly, for every term)."""
    return ratio > 1.0


def failure_ratios(term_params: dict[str, dict], s: FailureInputs) -> dict[str, torch.Tensor]:
    """The ratios of the failure terms ``term_params`` (name -> cfg params, ``term_params_of``)."""
    return {name: term_ratio(name, params, s) for name, params in term_params.items()}


def term_params_of(termination_manager) -> dict[str, dict]:
    """The active failure terms of a termination manager with their params; the terms switched off by an ``UNREACHABLE`` threshold are left out (they never fire)."""
    out = {}
    for name in FAILURE_TERMS:
        if name in termination_manager.active_terms:
            params = dict(termination_manager.get_term_cfg(name).params)
            if all(v < UNREACHABLE for k, v in params.items() if k.endswith("threshold")):
                out[name] = params
    return out


def episode_outcome(env, ids: torch.Tensor, bad: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(failed, success) of the envs ``ids`` whose episode ended at this step (the ``auto_reset=False`` evaluation scripts): failed = a termination that is no
    time-out fired (the failure terms above) or the simulator state is non-finite (``bad``); success = the clip end (``dataset_exhausted``) or the episode cap
    (``time_out``) reached without a failure. With ``ACP_EVAL_TERMS`` this is the failure test of training."""
    tm = env.termination_manager
    fail = env.reset_terminated[ids]
    if bad is not None:
        fail = fail | bad[ids]
    reached = tm.get_term("dataset_exhausted")[ids] | tm.get_term("time_out")[ids]
    return fail, reached & ~fail

"""Termination terms of the ACP tracking task on the pelvis (the base of the authors' deploy stack). The failure tests themselves (errors, thresholds,
"fired") are ``failure.py``, shared with the imagination of the world-model runner and the evaluation scripts; the functions here only read the env."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from instinct_mj.rl.acp.robot_profile import FEET, env_profile
from instinct_mj.rl.acp.sdf_contact import VIOLATION_REF_CLEARANCE, get_violation_sdf

from . import failure
from .commands import AcpReferenceContacts, reference_origin
from .failure import fall_limits  # noqa: F401  (re-exported: the earlier import path of the fall limits)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class EnvFailureInputs:
    """``failure.FailureInputs`` of a live env, each quantity computed when a failure term first reads it (one object per term call)."""

    def __init__(self, env: ManagerBasedRlEnv, command_name: str):
        self.env, self.command_name = env, command_name
        self.term: AcpReferenceContacts = env.command_manager.get_term(command_name)

    @property
    def p(self) -> torch.Tensor:
        return self.term.base_pos_w

    @property
    def p_ref(self) -> torch.Tensor:
        return self.term.ref_base_pos_w

    @cached_property
    def R(self) -> torch.Tensor:
        return matrix_from_quat(self.term.base_quat_w)

    @cached_property
    def R_ref(self) -> torch.Tensor:
        return matrix_from_quat(self.term.ref_base_quat_w)

    @cached_property
    def z0(self) -> torch.Tensor:
        return reference_origin(self.term.motion_reference)[:, 2]

    @cached_property
    def at_end(self) -> torch.Tensor:
        return reference_at_last_frame(self.env, self.command_name)

    @cached_property
    def feet(self) -> torch.Tensor:
        return self.term.robot.data.body_link_pos_w[:, [self.term.contact_body_ids[i] for i in FEET]]

    @cached_property
    def feet_ref(self) -> torch.Tensor:
        return self.term.ref_link_pos_w[:, list(FEET)]


def failure_fired(env: ManagerBasedRlEnv, command_name: str, name: str, **params) -> torch.Tensor:
    """The failure term ``name`` of ``failure.py`` with the cfg ``params`` fired in the envs (N,)."""
    return failure.failed(failure.term_ratio(name, params, EnvFailureInputs(env, command_name)))


def pos_far_from_ref(
    env: ManagerBasedRlEnv,
    command_name: str,
    distance_threshold: float = 0.25,
    height_only: bool = True,
) -> torch.Tensor:
    """``base_pos_too_far``: the pelvis is further than ``distance_threshold`` from the reference pelvis (height only if ``height_only``)."""
    return failure_fired(env, command_name, "base_pos_too_far", distance_threshold=distance_threshold, height_only=height_only)


def pos_xy_far_from_ref(env: ManagerBasedRlEnv, command_name: str, distance_threshold: float = 0.5) -> torch.Tensor:
    """``base_xy_too_far``: the pelvis is horizontally further than ``distance_threshold`` from the reference pelvis (the robot lost the reference)."""
    return failure_fired(env, command_name, "base_xy_too_far", distance_threshold=distance_threshold)


def feet_far_from_ref(env: ManagerBasedRlEnv, command_name: str, distance_threshold: float = 0.5, frame: str = "world") -> torch.Tensor:
    """``foot_pos_too_far``: a foot (ankle roll link) is further than ``distance_threshold`` (3-D) from the reference foot (``failure.foot_error``:
    ``frame="world"`` the world positions, ``"pelvis"`` each foot relative to its pelvis in the pelvis yaw frame; ``base_xy_too_far`` still catches the drift)."""
    return failure_fired(env, command_name, "foot_pos_too_far", distance_threshold=distance_threshold, frame=frame)


def body_contact_violation(env: ManagerBasedRlEnv, command_name: str, sensor_name: str, asset_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """A body that must not touch the terrain (``asset_cfg``: the torso, which carries the head) has a terrain contact force above ``threshold`` within the last
    policy step (the max over the physics substeps of the sensor history) while the reference body is further than ``VIOLATION_REF_CLEARANCE`` from the terrain
    (exact SDF of its collision primitives at the reference pose): the contacts of get-up / crawl references are no violation."""
    force = env.scene.sensors[sensor_name].data.force_history.norm(dim=-1).max(-1).values[:, asset_cfg.body_ids]
    ref = env.command_manager.get_term(command_name).motion_reference.reference_frame
    profile = env_profile(env)
    ids = [profile.tracked_links.index(n) for n in profile.violation_links]
    d_ref = get_violation_sdf(env).distance(ref.link_pos_w[:, 0, ids], matrix_from_quat(ref.link_quat_w[:, 0, ids])).min(-1).values
    return (force > threshold).any(-1) & (d_ref > VIOLATION_REF_CLEARANCE)


def projected_gravity_far_from_ref(
    env: ManagerBasedRlEnv,
    command_name: str,
    projected_gravity_threshold: float = 0.8,
    z_only: bool = False,
) -> torch.Tensor:
    """``base_pg_too_far``: the projected gravity of the pelvis is further than the threshold from that of the reference pelvis."""
    return failure_fired(env, command_name, "base_pg_too_far", projected_gravity_threshold=projected_gravity_threshold, z_only=z_only)


def pelvis_fall(
    env: ManagerBasedRlEnv,
    command_name: str,
    fall_z: float = 0.4,
    fall_tilt_deg: float = 70.0,
    ref_z_margin: float = 0.15,
    ref_tilt_margin_deg: float = 20.0,
) -> torch.Tensor:
    """The robot fell, however well it tracks (``ACP_EVAL_TERMS``, ``acp_env_cfg.apply_eval_terminations``): the pelvis is lower than ``fall_z`` above the motion origin
    (the ground of the clip terrain) or tilted more than ``fall_tilt_deg`` from upright, as ``replay_episodes --free``. Where the reference itself is
    that low / tilted the limits follow it (``failure.fall_limits``)."""
    return failure_fired(env, command_name, "pelvis_fall", fall_z=fall_z, fall_tilt_deg=fall_tilt_deg, ref_z_margin=ref_z_margin, ref_tilt_margin_deg=ref_tilt_margin_deg)


def reference_at_last_frame(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """The reference of the env is at the last valid frame of its clip (N,) (``MotionLib.current_frame`` rounding, the runner's ``at_clip_end``; past the clip
    the buffer keeps returning that frame, so ``ref_base_pos_w`` is the final reference pose)."""
    manager = env.command_manager.get_term(command_name).motion_reference
    buffers = list(manager.motion_buffers.values())
    assert len(buffers) == 1, "reference_at_last_frame: one TerrainMotion buffer (as MotionLib)"
    buf = buffers[0]
    motion_id = buf._assigned_env_motion_selection
    seq = buf._all_motion_sequences
    x = (buf._motion_buffer_start_time_s + manager._timestamp.to(buf._motion_buffer_start_time_s.device)) * seq.framerate[motion_id]
    return (torch.round(x).long() >= seq.buffer_length[motion_id].long() - 1).to(env.device)


def clip_end_xy_far(env: ManagerBasedRlEnv, command_name: str, distance_threshold: float = 0.5) -> torch.Tensor:
    """At the last frame of the clip the pelvis is horizontally more than ``distance_threshold`` from the final reference pelvis: the episode reached the clip
    end but missed the goal, a FAILURE."""
    return failure_fired(env, command_name, "clip_end_xy_far", distance_threshold=distance_threshold)


def clip_end_z_far(env: ManagerBasedRlEnv, command_name: str, distance_threshold: float = 0.25) -> torch.Tensor:
    """At the last frame of the clip the pelvis is vertically more than ``distance_threshold`` from the final reference pelvis: the episode reached the clip
    end at the wrong height, a FAILURE (``ACP_EVAL_TERMS``, 2026-12-02: a robot that stays at the foot of a ladder / box keeps the horizontal error small)."""
    return failure_fired(env, command_name, "clip_end_z_far", distance_threshold=distance_threshold)

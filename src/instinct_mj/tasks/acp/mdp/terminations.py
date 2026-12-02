"""Termination terms of the ACP tracking task on the pelvis (the base of the authors' deploy stack)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from mjlab.utils.lab_api.math import matrix_from_quat

from instinct_mj.rl.acp.robot_profile import FEET, env_profile
from instinct_mj.rl.acp.sdf_contact import VIOLATION_REF_CLEARANCE, get_violation_sdf

from .commands import AcpReferenceContacts, reference_origin

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def pos_far_from_ref(
    env: ManagerBasedRlEnv,
    command_name: str,
    distance_threshold: float = 0.25,
    height_only: bool = True,
) -> torch.Tensor:
    """The pelvis is further than ``distance_threshold`` from the reference pelvis (height only if ``height_only``)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    diff = term.base_pos_w - term.ref_base_pos_w
    distance = diff[:, 2].abs() if height_only else diff.norm(dim=-1)
    return distance > distance_threshold


def pos_xy_far_from_ref(env: ManagerBasedRlEnv, command_name: str, distance_threshold: float = 0.5) -> torch.Tensor:
    """The pelvis is horizontally further than ``distance_threshold`` from the reference pelvis (the robot lost the reference)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    return (term.base_pos_w[:, :2] - term.ref_base_pos_w[:, :2]).norm(dim=-1) > distance_threshold


def feet_far_from_ref(env: ManagerBasedRlEnv, command_name: str, distance_threshold: float = 0.5, frame: str = "world") -> torch.Tensor:
    """A foot (ankle roll link) is further than ``distance_threshold`` (3-D) from the reference foot (the robot lost the reference).
    ``frame``: ``"world"`` compares the world positions (the global drift of the pelvis counts); ``"pelvis"`` compares each foot relative to its own
    pelvis in the pelvis yaw frame, ``|Rz(-psi)(x - p) - Rz(-psi*)(x* - p*)|`` (the leg posture only; ``base_xy_too_far`` still catches the drift)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    feet = list(FEET)
    pos = term.robot.data.body_link_pos_w[:, [term.contact_body_ids[i] for i in feet]]
    ref = term.ref_link_pos_w[:, feet]
    if frame == "pelvis":
        n = len(feet)
        q, q_ref = yaw_quat(term.base_quat_w).unsqueeze(1).expand(-1, n, -1), yaw_quat(term.ref_base_quat_w).unsqueeze(1).expand(-1, n, -1)
        pos = quat_apply_inverse(q, pos - term.base_pos_w.unsqueeze(1))
        ref = quat_apply_inverse(q_ref, ref - term.ref_base_pos_w.unsqueeze(1))
    elif frame != "world":
        raise ValueError(f"feet_far_from_ref: frame must be 'world' or 'pelvis', not {frame!r}")
    return (pos - ref).norm(dim=-1).max(-1).values > distance_threshold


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
    """The projected gravity of the pelvis is further than the threshold from that of the reference pelvis."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    gravity = term.robot.data.gravity_vec_w
    pg = quat_apply_inverse(term.base_quat_w, gravity)
    ref_pg = quat_apply_inverse(term.ref_base_quat_w, gravity)
    diff = (pg[:, 2] - ref_pg[:, 2]).abs() if z_only else torch.norm(pg - ref_pg, dim=-1)
    return diff > projected_gravity_threshold


def upright_cos(quat_w: torch.Tensor) -> torch.Tensor:
    """Cosine of the tilt from upright (R_zz) of the orientations ``quat_w`` (w, x, y, z)."""
    return 1.0 - 2.0 * (quat_w[..., 1] ** 2 + quat_w[..., 2] ** 2)


def fall_limits(z_ref: torch.Tensor, cos_ref: torch.Tensor, fall_z: float, fall_tilt_deg: float, ref_z_margin: float, ref_tilt_margin_deg: float):
    """Limits of ``pelvis_fall`` from the reference pelvis height above the motion origin and its upright cosine: (pelvis height limit, R_zz limit).
    Where the reference itself is low / tilted the limit follows it: ``min(fall_z, z_ref - ref_z_margin)``, ``max(fall_tilt_deg, tilt_ref + ref_tilt_margin_deg)``."""
    z_lim = torch.clamp(z_ref - ref_z_margin, max=fall_z)
    tilt_ref = torch.rad2deg(torch.acos(cos_ref.clamp(-1.0, 1.0)))
    cos_lim = torch.cos(torch.deg2rad(torch.clamp(tilt_ref + ref_tilt_margin_deg, min=fall_tilt_deg, max=180.0)))
    return z_lim, cos_lim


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
    that low / tilted (LAFAN crouches down to 0.29 m, the lean-40 ladder clips tilt 76 deg) the limits follow it (``fall_limits``)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    z0 = reference_origin(term.motion_reference)[:, 2]
    z_lim, cos_lim = fall_limits(term.ref_base_pos_w[:, 2] - z0, upright_cos(term.ref_base_quat_w), fall_z, fall_tilt_deg, ref_z_margin, ref_tilt_margin_deg)
    return (term.base_pos_w[:, 2] - z0 < z_lim) | (upright_cos(term.base_quat_w) < cos_lim)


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
    """At the last frame of the clip the pelvis is horizontally ``distance_threshold`` or more from the final reference pelvis: the episode reached the clip
    end but missed the goal, a FAILURE (``eval_tracker``: success = reached the end with the horizontal error below ``--xy-end`` 0.5 m)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    xy = (term.base_pos_w[:, :2] - term.ref_base_pos_w[:, :2]).norm(dim=-1)
    return reference_at_last_frame(env, command_name) & (xy >= distance_threshold)


def clip_end_z_far(env: ManagerBasedRlEnv, command_name: str, distance_threshold: float = 0.25) -> torch.Tensor:
    """At the last frame of the clip the pelvis is vertically ``distance_threshold`` or more from the final reference pelvis: the episode reached the clip
    end at the wrong height, a FAILURE (``ACP_EVAL_TERMS``, 2026-12-02: a robot that stays at the foot of a ladder keeps the horizontal error small)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    z = (term.base_pos_w[:, 2] - term.ref_base_pos_w[:, 2]).abs()
    return reference_at_last_frame(env, command_name) & (z >= distance_threshold)

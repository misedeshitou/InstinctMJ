"""Observation terms of the ACP tracking task (height scans, contact targets, reference quantities)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .commands import AcpReferenceContacts, to_base_yaw_frame

if TYPE_CHECKING:
    from mjlab.entity import Entity

    from .sensors import PelvisRayCastSensor
    from mjlab.envs import ManagerBasedRlEnv

# Planner scan: 17 (x) x 11 (y) points, 0.1 m spacing, x in [-0.8, 0.8], y in [-0.5, 0.5], y-major (y outer, x inner).
SCAN_NUM_X = 17
SCAN_NUM_Y = 11
# World-model / critic scan (privileged, never the actor's; ``wm_scan="wide"``): 31 (x, 0 .. 1.5 m forward) x 15 (y, +-0.35 m) points at 0.05 m, y-major, in the yaw frame of the true
# pelvis (the open-source reproduction's CRITIC_SCAN, ((0, 1.5, 31), (-0.35, 0.35, 15))).
WIDE_SCAN_X = (0.0, 1.5, 31)
WIDE_SCAN_Y = (-0.35, 0.35, 15)
WIDE_SCAN_NUM_X, WIDE_SCAN_NUM_Y = WIDE_SCAN_X[2], WIDE_SCAN_Y[2]


def wide_scan_offsets(device="cpu") -> torch.Tensor:
    """(15 * 31, 2) offsets (x, y) of the wide scan in the pelvis yaw frame, y-major (y outer, x inner)."""
    gx, gy = torch.meshgrid(torch.linspace(*WIDE_SCAN_X, device=device), torch.linspace(*WIDE_SCAN_Y, device=device), indexing="xy")
    return torch.stack((gx.flatten(), gy.flatten()), -1)


# Tracker scan: the central 9 (x, x in [-0.4, 0.4]) x 7 (y, y in [-0.3, 0.3]) block of the planner scan.
TRACKER_X_SLICE = slice(4, 13)
TRACKER_Y_SLICE = slice(2, 9)
TRACKER_SCAN_DIM = 63
# Wide tracker scan (``ACP_PI_SCAN=wide``, yzq's PartyMimic ``--pi_scan wide``): 17 (x in [-0.4, 1.2]) x 11 (y in [-0.5, 0.5]) points at 0.1 m,
# y-major, from the estimated pelvis pose like the planner scan: 1.2 m ahead, where the next steps / the box top / the hands' ledge are. Its own
# sensor (``PI_SCANNER``, the planner grid shifted 0.4 m forward), with the odometry error of ``height_scanner`` (``randomize_odometry`` mirrors it).
PI_WIDE_X = (-0.4, 1.2, 17)
PI_WIDE_Y = (-0.5, 0.5, 11)
PI_WIDE_SHAPE = (PI_WIDE_Y[2], PI_WIDE_X[2])  # (y, x)
PI_WIDE_DIM = PI_WIDE_X[2] * PI_WIDE_Y[2]
PI_SCANNER = "pi_scanner"
PI_SCAN_MODES = ("scan", "wide")


def pi_scan_mode() -> str:
    """The tracker's terrain perception: ``ACP_PI_SCAN`` = "wide" (default since 2026-12-08, 17 x 11, 1.2 m ahead, +-0.5 m) or "scan" (the paper's
    9 x 7 central block of the planner scan, 0.4 m ahead, +-0.3 m; the checkpoints before 2026-12-08)."""
    mode = os.environ.get("ACP_PI_SCAN", "wide").strip().lower()
    if mode not in PI_SCAN_MODES:
        raise ValueError(f"ACP_PI_SCAN={mode!r}: one of {PI_SCAN_MODES}")
    return mode


def pi_scan_dim(grid: str) -> int:
    return PI_WIDE_DIM if grid == "wide" else TRACKER_SCAN_DIM


def pi_wide_offsets(device="cpu") -> torch.Tensor:
    """(11 * 17, 2) offsets (x, y) of the wide tracker scan in the pelvis yaw frame, y-major (as the ``PI_SCANNER`` rays)."""
    gx, gy = torch.meshgrid(torch.linspace(*PI_WIDE_X, device=device), torch.linspace(*PI_WIDE_Y, device=device), indexing="xy")
    return torch.stack((gx.flatten(), gy.flatten()), -1)
MISS_FILL_VALID_FRACTION = 0.75


def _scan_height(env: ManagerBasedRlEnv, sensor_name: str, offset: float, shape: tuple[int, int] = (SCAN_NUM_Y, SCAN_NUM_X), actor: bool = False) -> torch.Tensor:
    """pelvis_z - hit_z - offset of every ray, (N, SCAN_NUM_Y, SCAN_NUM_X).

    The rays start ``ray_offset`` above the pelvis (deploy: 5 m) and the frame z of the sensor data is the pelvis z: the
    true one for the critic scanner, the estimated (delayed, drifted) one for the actor / planner scanner. With ``ACP_SCAN_POOL`` every value is the
    highest hit of the k x k sub-rays of the cell (inside the sensor). ``actor``: the actor / planner view of the sensor (occlusion holes and
    structured noise, ``ACP_SCAN_OCCLUSION`` / ``ACP_SCAN_NOISE``; ``PelvisRayCastSensor.actor_height``) when it has one."""
    sensor: PelvisRayCastSensor = env.scene[sensor_name]
    if actor and sensor.has_actor_view:
        return sensor.actor_height().view(-1, *shape) - offset
    data = sensor.data
    height = data.frame_pos_w[:, 0, 2].unsqueeze(-1) - data.hit_pos_w[..., 2] - offset
    miss_height = sensor.cfg.max_distance - sensor.cfg.ray_offset - offset
    miss = (data.distances < 0).view(-1, *shape)
    return fill_scan_misses(height.view(-1, *shape), miss, miss_height)


def fill_scan_misses(height: torch.Tensor, miss: torch.Tensor, miss_height: float) -> torch.Tensor:
    """Scan values (N, SCAN_NUM_Y, SCAN_NUM_X) of the rays that hit; ``miss`` marks the rays that did not.

    The mesh ray cast misses rays inside narrow bands along some mesh edges (the sensor casts them a second time shifted; what still
    misses is filled here). A missed ray whose 3 x 3 neighbourhood is at least ``MISS_FILL_VALID_FRACTION`` valid is a cast artifact,
    not empty space: it takes the largest hit height of its valid neighbours (smallest encoded value, conservative). Real
    misses (nothing below the pelvis within range, the border of the terrain) have mostly missed neighbours and stay at the miss height."""
    valid = (~miss).float().unsqueeze(1)
    neighbours = F.avg_pool2d(F.pad(torch.ones_like(valid), (1, 1, 1, 1)), 3, 1) * 9 - 1  # in-bounds neighbours of every cell
    valid_neighbours = F.avg_pool2d(F.pad(valid, (1, 1, 1, 1)), 3, 1) * 9 - valid
    near = -F.max_pool2d(F.pad(torch.where(miss.unsqueeze(1), torch.full_like(valid, -1e6), -height.unsqueeze(1)), (1, 1, 1, 1), value=-1e6), 3, 1)
    fill = miss & (valid_neighbours.squeeze(1) >= MISS_FILL_VALID_FRACTION * neighbours.squeeze(1))
    height = torch.where(fill, near.squeeze(1), height)
    return torch.where(miss & ~fill, torch.full_like(height, miss_height), height)


def base_lin_vel(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Pelvis linear velocity in the pelvis frame (the base is the pelvis, as in the authors' deploy stack)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    return quat_apply_inverse(term.base_quat_w, term.base_lin_vel_w)


def base_ang_vel(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Pelvis angular velocity in the pelvis frame (the IMU of the authors' deploy stack is in the pelvis)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    return quat_apply_inverse(term.base_quat_w, term.base_ang_vel_w)


def projected_gravity(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Gravity direction in the pelvis frame."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    return quat_apply_inverse(term.base_quat_w, term.robot.data.gravity_vec_w)


def critic_height_scan(
    env: ManagerBasedRlEnv, sensor_name: str = "critic_height_scanner", offset: float = 0.5
) -> torch.Tensor:
    """Full 17 x 11 scan heights of the true pelvis pose (no noise, drift or delay), (N, 187), y-major."""
    return _scan_height(env, sensor_name, offset).flatten(1)


def tracker_height_scan(env: ManagerBasedRlEnv, sensor_name: str = "height_scanner", offset: float = 0.5, grid: str = "scan") -> torch.Tensor:
    """Tracker scan, y-major (y outer, x inner): ``grid="scan"`` the 9 x 7 central block of the planner scan (N, 63); "wide" the full 17 x 11 grid
    of the ``PI_SCANNER`` sensor (N, 187; ``sensor_name`` must be it)."""
    if grid == "wide":
        return _scan_height(env, sensor_name, offset, PI_WIDE_SHAPE, actor=True).flatten(1)
    return _scan_height(env, sensor_name, offset, actor=True)[:, TRACKER_Y_SLICE, TRACKER_X_SLICE].flatten(1)


def planner_height_scan(
    env: ManagerBasedRlEnv,
    sensor_name: str = "height_scanner",
    offset: float = 0.5,
    z_noise_std: float = 0.03,
) -> torch.Tensor:
    """Planner input: 17 x 11 points (x, y, base_z - hit_z - offset), (N, 561), y-major; Gaussian noise on z only."""
    sensor: PelvisRayCastSensor = env.scene[sensor_name]
    shape = sensor.grid_shape  # (the centred planner grid or the wide tracker grid, both 11 x 17)
    height = _scan_height(env, sensor_name, offset, shape, actor=True).flatten(1)
    height = height + z_noise_std * torch.randn_like(height)
    xy = sensor.cell_offsets[:, :2]  # (cells, 2) in the yaw-aligned base frame (the cell centres, also with ``ACP_SCAN_POOL``)
    return torch.cat((xy.unsqueeze(0).expand(height.shape[0], -1, -1), height.unsqueeze(-1)), dim=-1).flatten(1)


def contact_targets(env: ManagerBasedRlEnv, command_name: str, noise: float = 0.1) -> torch.Tensor:
    """Contact targets in the pelvis yaw frame (estimated pose) (N, 27), uniform +-noise on the valid entries only. With ``ACP_CMD_PERTURB`` (plan B)
    the targets of the step's perturbation (``AcpReferenceContacts.observed_targets``: dropouts / short fake targets)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    pos_b, valid = term.observed_targets()
    pos_b = pos_b + noise * (2.0 * torch.rand_like(pos_b) - 1.0) * valid.unsqueeze(-1)
    return pos_b.flatten(1)


def reference_kinematics(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reference base lin / ang velocity in the reference base frame (3 + 3), reference joint pos / vel of the joints."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    ref = term.motion_reference.reference_frame
    quat = term.ref_base_quat_w
    lin_vel_b = quat_apply_inverse(quat, term.ref_base_lin_vel_w)
    ang_vel_b = quat_apply_inverse(quat, term.ref_base_ang_vel_w)
    return torch.cat(
        (lin_vel_b, ang_vel_b, ref.joint_pos[:, 0, asset_cfg.joint_ids], ref.joint_vel[:, 0, asset_cfg.joint_ids]), dim=-1
    )


def reference_contact_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Reference contact-link positions of the current reference frame in the robot's base-yaw frame, (N, 27)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    return to_base_yaw_frame(term.ref_link_pos_w, term.base_pos_w, term.base_quat_w).flatten(1)


def reference_contact_flags(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Instantaneous reference contact flags, (N, 9)."""
    term: AcpReferenceContacts = env.command_manager.get_term(command_name)
    return term.ref_contact_flag.float()

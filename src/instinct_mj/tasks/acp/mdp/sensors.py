"""Ray-cast sensor of the ACP tracking task: scan from the pelvis, optionally with the delayed / drifted odometry pose."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.sensor import GridPatternCfg, RayCastSensor, RayCastSensorCfg
from mujoco_warp import rays
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_matrix

from . import scan_view


@dataclass
class OffsetGridPatternCfg(GridPatternCfg):
    """``GridPatternCfg`` whose grid is centred at ``center`` (x, y) of the frame instead of its origin (same point order: y-major)."""

    center: tuple[float, float] = (0.0, 0.0)

    def generate_rays(self, mj_model, device):
        offsets, directions = super().generate_rays(mj_model, device)
        offsets[:, 0] += self.center[0]
        offsets[:, 1] += self.center[1]
        return offsets, directions


class _SubRayPattern:
    """The pattern of a sensor with ``sub_rays`` > 1: the k x k sub-rays of every cell of ``base``, cell-major (cell, sub-ray)."""

    def __init__(self, base, sub: torch.Tensor):
        self.base, self.sub = base, sub

    def generate_rays(self, mj_model, device):
        offsets, directions = self.base.generate_rays(mj_model, device)
        k2 = self.sub.shape[0]
        offsets = offsets.unsqueeze(1).repeat(1, k2, 1)
        offsets[..., :2] += self.sub.to(device)
        return offsets.reshape(-1, 3), directions.repeat_interleave(k2, 0)


@dataclass
class PelvisRayCastSensorCfg(RayCastSensorCfg):
    ray_offset: float = 5.0
    """The rays start at world z = frame z + ray_offset and point straight down (deploy ``ray_offset``), so surfaces
    above the pelvis (boxes, stairs) are seen."""

    use_estimated_pose: bool = False
    """Cast the rays from the estimated pelvis pose (odometry delay and drift) instead of the true pose."""

    retry_shift: tuple[float, float] = (0.03, 0.02)
    """World xy shift [m] of the second cast. The mesh ray cast (mujoco_warp) misses rays inside narrow bands (~1 cm) along some
    mesh edges although the ray hits the mesh (the CPU ray cast does hit); every ray that missed is cast again from the shifted origin
    and takes that hit. Only the hit height enters the scan encoding, so the shift does not change it."""

    history_dt: float = 0.02
    """Time between two sense() calls (the control step); the pose history is sampled with it."""

    history_length: int = 6
    """Number of past poses kept for the odometry delay (max delay <= (history_length - 1) * history_dt)."""

    # scan model of ``tasks/acp/scan_cfg.py`` (2026-12-12; these field defaults = off, the single centre ray; the ACP scene sets them from scan_cfg, default on)
    sub_rays: int = 1
    """k: every cell casts k x k sub-rays over the central ``sub_span`` square and keeps the highest hit (``ACP_SCAN_POOL``). ``data`` stays per cell."""

    sub_span: float = 0.0

    struct_noise: tuple[float, float, float, float] | None = None
    """(z_sigma, tau, edge_p, drop_p) of the structured noise of the actor view (``ACP_SCAN_NOISE``); None = off."""

    occlusion_origin: tuple[float, float, float] | None = None
    """Virtual sensor (x, y, z) in the (estimated) pelvis yaw frame of the occlusion holes of the actor view (``ACP_SCAN_OCCLUSION``); None = off."""

    occlusion_range: float = 5.0

    def build(self) -> PelvisRayCastSensor:
        return PelvisRayCastSensor(self)


class PelvisRayCastSensor(RayCastSensor):
    """Ray-cast sensor on the pelvis with ``ray_offset`` and an optional odometry model (ACP Table S2).

    With ``use_estimated_pose`` the pose of the rays is the estimated pelvis pose: the true pose ``odometry_delay_s``
    ago (linear interpolation of the pose history) plus the per-episode world-frame ``odometry_drift_w`` on the
    position. ``estimated_pos_w`` / ``estimated_quat_w`` expose it for the other actor observations (contact targets,
    goal). ``data.frame_pos_w`` is the estimated position, so ``frame z - hit z`` is the scan encoding of the estimate.
    Both ``odometry_*`` buffers are written by the ``randomize_odometry`` event (zero = true pose).
    """

    cfg: PelvisRayCastSensorCfg

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        # the cells of the scan (the pattern's rays) and, with ``sub_rays`` > 1, the sub-rays the sensor casts (a private copy of the cfg: the
        # scene cfg keeps its pattern)
        self.cell_offsets = self.cfg.pattern.generate_rays(mj_model, device)[0]
        xs, ys = self.cell_offsets[:, 0], self.cell_offsets[:, 1]
        self.grid_shape = (int(torch.unique(torch.round(ys * 1e4)).numel()), int(torch.unique(torch.round(xs * 1e4)).numel()))  # (ny, nx)
        assert self.grid_shape[0] * self.grid_shape[1] == self.cell_offsets.shape[0]
        self.pelvis_idx = scan_view.pelvis_cell(self.cell_offsets[:, :2], self.grid_shape)
        self._k2 = self.cfg.sub_rays**2
        if self._k2 > 1:
            cfg = copy.copy(self.cfg)
            cfg.pattern = _SubRayPattern(self.cfg.pattern, scan_view.sub_offsets(self.cfg.sub_rays, self.cfg.sub_span, device))
            self._sub_rank = scan_view.sub_rank(self.cfg.sub_rays, device)
            self.cfg = cfg
        super().initialize(mj_model, model, data, device)
        num_envs, length = data.nworld, self.cfg.history_length
        self.odometry_drift_w = torch.zeros(num_envs, 3, device=device)
        self.odometry_delay_s = torch.zeros(num_envs, device=device)
        self.history_pos_w = torch.zeros(num_envs, length, 3, device=device)
        self.history_quat_w = torch.zeros(num_envs, length, 4, device=device)
        self.history_quat_w[..., 0] = 1.0
        self.estimated_pos_w = torch.zeros(num_envs, 3, device=device)
        self.estimated_quat_w = torch.zeros(num_envs, 4, device=device)
        self.estimated_quat_w[:, 0] = 1.0
        self.reset_pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.last_clock = torch.full((num_envs,), -1.0, device=device)
        # second cast of the missed rays (``retry_shift``)
        self._ray_pnt2 = wp.zeros((num_envs, self._num_rays), dtype=wp.vec3, device=device)
        self._ray_dist2 = wp.zeros((num_envs, self._num_rays), dtype=float, device=device)
        self._ray_geomid2 = wp.zeros((num_envs, self._num_rays), dtype=int, device=device)
        self._ray_normal2 = wp.zeros((num_envs, self._num_rays), dtype=wp.vec3, device=device)
        num_cells = self.cell_offsets.shape[0]
        if self._k2 > 1:  # the outputs are per cell (the buffers before the first sense too)
            self._distances = torch.zeros(num_envs, num_cells, device=device)
            self._normals_w = torch.zeros(num_envs, num_cells, 3, device=device)
            self._hit_pos_w = torch.zeros(num_envs, num_cells, 3, device=device)
        self._advanced = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._sense_count, self._actor_count, self._actor_height = 0, -1, None
        self.visible = torch.ones(num_envs, num_cells, dtype=torch.bool, device=device)
        self.frame_offset = torch.zeros(num_envs, device=device)
        if self.cfg.occlusion_origin is not None:  # one ray per cell from the virtual sensor to the top point of the cell
            self._occ_origin = torch.tensor(self.cfg.occlusion_origin, device=device)
            self._occ_pnt = wp.zeros((num_envs, num_cells), dtype=wp.vec3, device=device)
            self._occ_vec = wp.zeros((num_envs, num_cells), dtype=wp.vec3, device=device)
            self._occ_dist = wp.zeros((num_envs, num_cells), dtype=float, device=device)
            self._occ_geomid = wp.zeros((num_envs, num_cells), dtype=int, device=device)
            self._occ_normal = wp.zeros((num_envs, num_cells), dtype=wp.vec3, device=device)
            self._occ_bodyexclude = wp.array([-1] * num_cells, dtype=int, device=device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self.reset_pending[slice(None) if env_ids is None else env_ids] = True

    def _clock(self) -> torch.Tensor:
        """Simulation time of every env (it advances with every physics step, not with forward / sense calls)."""
        return self._data.time.clone()

    def _update_estimated_pose(self, pos: torch.Tensor, quat: torch.Tensor) -> None:
        # newest pose at index 0; the envs that were reset start with a history of the post-reset pose. ``sense()`` also runs inside
        # ``reset(env_ids)`` for ALL envs (an explicit partial reset after a step): the history advances once per control step, counted by the
        # simulation clock (an env whose clock did not move has not been stepped and pushes no duplicate pose, also when the robot is at rest).
        clock = self._clock()
        advance = ((clock != self.last_clock) | self.reset_pending).view(-1, 1, 1)
        self._advanced, self._fresh = advance.view(-1).clone(), self.reset_pending.clone()  # (the frame offset of ``struct_noise`` advances with it)
        self.last_clock = clock
        rolled_pos, rolled_quat = torch.roll(self.history_pos_w, 1, dims=1), torch.roll(self.history_quat_w, 1, dims=1)
        rolled_pos[:, 0] = pos
        rolled_quat[:, 0] = quat
        self.history_pos_w = torch.where(advance, rolled_pos, self.history_pos_w)
        self.history_quat_w = torch.where(advance, rolled_quat, self.history_quat_w)
        self.history_pos_w[self.reset_pending] = pos[self.reset_pending].unsqueeze(1)
        self.history_quat_w[self.reset_pending] = quat[self.reset_pending].unsqueeze(1)
        self.reset_pending[:] = False
        lag = (self.odometry_delay_s / self.cfg.history_dt).clamp(0.0, self.cfg.history_length - 1.0)
        lower = lag.floor().long()
        upper = (lower + 1).clamp(max=self.cfg.history_length - 1)
        frac = (lag - lower).unsqueeze(-1)
        env = torch.arange(len(lag), device=lag.device)
        est_pos = (1 - frac) * self.history_pos_w[env, lower] + frac * self.history_pos_w[env, upper]
        q0, q1 = self.history_quat_w[env, lower], self.history_quat_w[env, upper]
        q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
        est_quat = (1 - frac) * q0 + frac * q1
        self.estimated_pos_w = est_pos + self.odometry_drift_w
        self.estimated_quat_w = est_quat / est_quat.norm(dim=-1, keepdim=True)

    def prepare_rays(self) -> None:
        super().prepare_rays()
        true_pos = self._cached_frame_pos[:, 0]
        true_quat = quat_from_matrix(self._cached_frame_mat[:, 0])
        self._update_estimated_pose(true_pos, true_quat)
        B, N = true_pos.shape[0], self._num_rays_per_frame
        if self.cfg.use_estimated_pose:
            frame_pos, frame_mat = self.estimated_pos_w.unsqueeze(1), matrix_from_quat(self.estimated_quat_w).unsqueeze(1)
            rot = self._compute_alignment_rotation(frame_mat.reshape(B, 3, 3))
            origins = frame_pos + torch.einsum("bij,nj->bni", rot, self._local_offsets)
            rays = torch.einsum("bij,nj->bni", rot, self._local_directions)
            self._cached_frame_pos, self._cached_frame_mat, self._cached_world_rays = frame_pos, frame_mat, rays
        else:
            origins = self._cached_world_origins
        origins = origins.clone()
        origins[..., 2] += self.cfg.ray_offset
        self._cached_world_origins = origins
        wp.to_torch(self._ray_pnt).view(B, self._num_rays, 3).copy_(origins)
        wp.to_torch(self._ray_vec).view(B, self._num_rays, 3).copy_(self._cached_world_rays)

        pnt2 = wp.to_torch(self._ray_pnt2).view(B, self._num_rays, 3)
        pnt2.copy_(origins)
        pnt2[..., 0] += self.cfg.retry_shift[0]
        pnt2[..., 1] += self.cfg.retry_shift[1]

    def raycast_kernel(self, rc: mjwarp.RenderContext) -> None:
        super().raycast_kernel(rc)
        rays(
            m=self._model.struct,  # type: ignore[attr-defined]
            d=self._data.struct,  # type: ignore[attr-defined]
            pnt=self._ray_pnt2,
            vec=self._ray_vec,
            geomgroup=self._geomgroup,
            flg_static=True,
            bodyexclude=self._ray_bodyexclude,
            dist=self._ray_dist2,
            geomid=self._ray_geomid2,
            normal=self._ray_normal2,
            rc=rc,
        )

    def postprocess_rays(self) -> None:
        dist, dist2 = wp.to_torch(self._ray_dist), wp.to_torch(self._ray_dist2)
        retry = (dist < 0) & (dist2 >= 0)
        dist[retry] = dist2[retry]
        B = dist.shape[0]
        normal, normal2 = wp.to_torch(self._ray_normal).view(B, -1, 3), wp.to_torch(self._ray_normal2).view(B, -1, 3)
        normal[retry] = normal2[retry]
        super().postprocess_rays()
        if self._k2 > 1:
            self._pool_cells()
        if self.cfg.occlusion_origin is not None:
            self.visible = self._visibility()
        if self.cfg.struct_noise is not None:
            self._advance_frame_offset()
        self._sense_count += 1
        self._invalidate_cache()

    def _pool_cells(self) -> None:
        """Per cell the highest hit of its sub-rays (ties within 1 mm: the one nearest the centre, ``scan_view.pool_argmin``): ``distances``, ``hit_pos_w`` and ``normals_w`` become per cell (B, cells)."""
        B, k2 = self._distances.shape[0], self._k2
        d = self._distances.view(B, -1, k2)
        idx = scan_view.pool_argmin(d, self._sub_rank).unsqueeze(-1)  # (B, C, 1)
        C = d.shape[1]
        self._distances = d.gather(-1, idx).squeeze(-1)
        self._hit_pos_w = self._hit_pos_w.view(B, C, k2, 3).gather(2, idx.unsqueeze(-1).expand(B, C, 1, 3)).squeeze(2)
        self._normals_w = self._normals_w.view(B, C, k2, 3).gather(2, idx.unsqueeze(-1).expand(B, C, 1, 3)).squeeze(2)

    def _visibility(self) -> torch.Tensor:
        """Visible cells (B, C) from the virtual sensor at ``occlusion_origin`` in the yaw frame of the frame pose (the estimated pose with
        ``use_estimated_pose``): one ray per cell towards its top point (``scan_view.visibility``)."""
        B = self._distances.shape[0]
        rot = self._compute_alignment_rotation(self._cached_frame_mat[:, 0])
        origin = self._cached_frame_pos[:, 0] + rot @ self._occ_origin  # (B, 3)
        vec = self._hit_pos_w - origin.unsqueeze(1)
        length = vec.norm(dim=-1)
        C = vec.shape[1]
        wp.to_torch(self._occ_pnt).view(B, C, 3).copy_(origin.unsqueeze(1).expand(B, C, 3))
        wp.to_torch(self._occ_vec).view(B, C, 3).copy_(vec / length.clamp(min=1e-6).unsqueeze(-1))
        with wp.ScopedDevice(self._wp_device):
            rays(
                m=self._model.struct,  # type: ignore[attr-defined]
                d=self._data.struct,  # type: ignore[attr-defined]
                pnt=self._occ_pnt,
                vec=self._occ_vec,
                geomgroup=self._geomgroup,
                flg_static=True,
                bodyexclude=self._occ_bodyexclude,
                dist=self._occ_dist,
                geomid=self._occ_geomid,
                normal=self._occ_normal,
                rc=self._ctx.render_context,
            )
        return scan_view.visibility(wp.to_torch(self._occ_dist).clone(), length, self._distances >= 0, self.cfg.max_distance, self.cfg.occlusion_range)

    def _advance_frame_offset(self) -> None:
        """Frame z offset of ``struct_noise``: an AR(1) process (sigma ``z_sigma``, time constant ``tau``) advanced once per control step; a reset env
        draws it from its stationary distribution."""
        sigma, tau = self.cfg.struct_noise[0], self.cfg.struct_noise[1]
        a = math.exp(-self.cfg.history_dt / tau)
        eps = torch.randn_like(self.frame_offset)
        stepped = a * self.frame_offset + math.sqrt(1.0 - a * a) * sigma * eps
        self.frame_offset = torch.where(self._fresh, sigma * eps, torch.where(self._advanced, stepped, self.frame_offset))

    @property
    def has_actor_view(self) -> bool:
        return self.cfg.struct_noise is not None or self.cfg.occlusion_origin is not None

    def actor_height(self) -> torch.Tensor:
        """The actor / planner view (B, ny, nx) of this sense: raw ``frame_z - hit_z`` with the miss fill, the occlusion holes and the structured noise
        (``scan_view.actor_view``). Drawn once per sense: the tracker and the planner terms that read this sensor see the same map."""
        if self._actor_count != self._sense_count:
            from .observations import fill_scan_misses

            data, shape = self.data, self.grid_shape
            raw = (data.frame_pos_w[:, 0, 2].unsqueeze(-1) - data.hit_pos_w[..., 2]).view(-1, *shape)
            raw = fill_scan_misses(raw, (data.distances < 0).view(-1, *shape), self.cfg.max_distance - self.cfg.ray_offset)
            visible = self.visible.view(-1, *shape) if self.cfg.occlusion_origin is not None else None
            offset = self.frame_offset if self.cfg.struct_noise is not None else None
            self._actor_height = scan_view.actor_view(raw, visible, self.cfg.struct_noise, offset, self.pelvis_idx)
            self._actor_count = self._sense_count
        return self._actor_height

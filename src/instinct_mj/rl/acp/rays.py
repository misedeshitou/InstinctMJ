"""Exact height scan of the imagined states: mujoco_warp ray casts against the terrain geoms (primitives and meshes), with the ray origins and
directions of the env's :class:`~instinct_mj.tasks.acp.mdp.sensors.PelvisRayCastSensor` (pelvis xy + yaw-aligned grid, origin ``ray_offset`` above
the pelvis, straight down, terrain geom group only, ``max_distance``).

The analytic height map of :class:`~instinct_mj.rl.supermimic.terrain.HeightScanner` (``0.05 m`` bilinear) misses thin structures such as ladder rungs;
the rays do not. The scan is the exact one; its gradient w.r.t. the pose is the exact derivative almost everywhere (1 for the root height, 0 for its
horizontal position and heading), because a ray hit is piecewise constant.
"""

from __future__ import annotations

import copy

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

from instinct_mj.rl.supermimic.networks import RunningNorm
from instinct_mj.rl.supermimic.render import _VEC6, Worlds
from instinct_mj.tasks.acp.mdp.observations import SCAN_NUM_X as SCAN_NX
from instinct_mj.tasks.acp.mdp.observations import SCAN_NUM_Y as SCAN_NY
from instinct_mj.tasks.acp.mdp.observations import fill_scan_misses
from instinct_mj.tasks.acp.mdp import scan_view
from instinct_mj.rl.supermimic.rotations import mm, yaw_mat
from instinct_mj.rl.supermimic.terrain import HeightScanner

TERRAIN_GROUP = 0

_SCANNERS: list = []  # the ray casters the custom op ``instinct_mj::ray_cast`` dispatches to (by index: a custom op takes tensors and plain values only)


@torch.library.custom_op("instinct_mj::ray_cast", mutates_args=())
def _ray_cast(origins: torch.Tensor, scanner: int) -> torch.Tensor:
    """Hit distance (B, K) of straight-down rays from ``origins`` (B, K, 3), -1 = no hit (see ``ExactHeightScanner._cast``). No gradient (a ray hit is piecewise constant)."""
    return _SCANNERS[scanner]._cast_impl(origins)


@_ray_cast.register_fake
def _(origins: torch.Tensor, scanner: int) -> torch.Tensor:
    return origins.new_empty(origins.shape[:2])


@torch.library.custom_op("instinct_mj::ray_cast_normal", mutates_args=())
def _ray_cast_normal(origins: torch.Tensor, scanner: int) -> tuple[torch.Tensor, torch.Tensor]:
    """As ``ray_cast`` plus the surface normal (B, K, 3) of the hit (``ExactHeightScanner.exact_height_and_slope``)."""
    return _SCANNERS[scanner]._cast_normal_impl(origins)


@_ray_cast_normal.register_fake
def _(origins: torch.Tensor, scanner: int) -> tuple[torch.Tensor, torch.Tensor]:
    return origins.new_empty(origins.shape[:2]), origins.new_empty(origins.shape)


@torch.library.custom_op("instinct_mj::ray_cast_dir", mutates_args=())
def _ray_cast_dir(origins: torch.Tensor, dirs: torch.Tensor, scanner: int) -> torch.Tensor:
    """Hit distance (B, K) of the rays ``origins + t dirs`` (B, K, 3), unit ``dirs``, -1 = no hit within ``max_distance`` (the occlusion rays of
    ``ExactHeightScanner.visibility``). No gradient."""
    return _SCANNERS[scanner]._cast_dir_impl(origins, dirs)


@_ray_cast_dir.register_fake
def _(origins: torch.Tensor, dirs: torch.Tensor, scanner: int) -> torch.Tensor:
    return origins.new_empty(origins.shape[:2])


@torch.library.custom_op("instinct_mj::ray_cast_pooled", mutates_args=())
def _ray_cast_pooled(cells: torch.Tensor, sub: torch.Tensor, scanner: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``ACP_SCAN_POOL``: per cell the highest hit of its k x k straight-down sub-rays (``ExactHeightScanner._cast_pooled_impl``): hit distance (B, K)
    (-1 = no hit), normal (B, K, 3) and ray origin (B, K, 3) of the chosen sub-ray; ``cells`` (B, K, 3) the cell-centre ray origins, ``sub`` (B, k2, 2)
    the yaw-rotated sub-ray offsets. The k2 x larger sub-ray tensors live only inside the op (a compiled caller keeps no k2 x tensor). No gradient."""
    return _SCANNERS[scanner]._cast_pooled_impl(cells, sub)


@_ray_cast_pooled.register_fake
def _(cells: torch.Tensor, sub: torch.Tensor, scanner: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return cells.new_empty(cells.shape[:2]), cells.new_empty(cells.shape), cells.new_empty(cells.shape)


class ExactHeightScanner(HeightScanner):
    """``HeightScanner`` whose ground heights are exact ray casts (see the module docstring); same interface (``offsets``, ``height_scan``)."""

    def __init__(self, env, heightmap_scanner: HeightScanner, sensor_name: str = "critic_height_scanner", heightmap_loader=None):
        # the grid of the heightmap scanner and the ray settings of the env's sensor
        self.__dict__.update(heightmap_scanner.__dict__)
        self._heightmap_loader = heightmap_loader
        cfg = env.scene[sensor_name].cfg
        assert cfg.include_geom_groups == (TERRAIN_GROUP,) and cfg.ray_alignment == "yaw"
        self.ray_offset, self.cast_max_distance, self.retry_shift = cfg.ray_offset, cfg.max_distance, cfg.retry_shift
        device = str(heightmap_scanner.offsets.device)
        # ``ACP_SCAN_POOL``: the k x k sub-rays of every cell, the highest hit (as ``PelvisRayCastSensor``; all scans of the env share the setting)
        for name in ("height_scanner", "pi_scanner"):
            if name in env.scene.sensors and (env.scene[name].cfg.sub_rays, env.scene[name].cfg.sub_span) != (cfg.sub_rays, cfg.sub_span):
                raise ValueError(f"the scan pooling of {name} differs from {sensor_name}'s: the exact scans use one setting")
        self.sub = scan_view.sub_offsets(cfg.sub_rays, cfg.sub_span, device) if cfg.sub_rays > 1 else None
        self.sub_rank = scan_view.sub_rank(cfg.sub_rays, device) if cfg.sub_rays > 1 else None
        mjm = copy.deepcopy(env.sim.mj_model)
        terrain = mjm.geom_bodyid == mjm.body("terrain").id
        mjm.geom_group[~terrain] = TERRAIN_GROUP + 5  # the robot is not part of the scene (the sensor excludes it)
        self.has_meshes = bool((mjm.geom_type[terrain] == mujoco.mjtGeom.mjGEOM_MESH).any())
        # the env's PelvisRayCastSensor casts every missed ray a second time, shifted by ``retry_shift``, on any terrain; so do the exact scans here.
        # Until 2026-12-08 only mesh terrains were retried: on the box / cylinder terrains of the G1 data ~0.5 % of the rays (on the shared edges of
        # boxes) hit in the env but missed here, ahead of the robot in the planner / critic / world-model scans (``check_imagination_obs``, wide scan)
        self.retry_misses = True
        mjd = mujoco.MjData(mjm)
        mujoco.mj_kinematics(mjm, mjd)
        with wp.ScopedDevice(device):
            m = mjwarp.put_model(mjm)
        geomgroup = _VEC6(*[-1.0 if g == TERRAIN_GROUP else 0.0 for g in range(mujoco.mjNGROUP)])
        self.worlds = Worlds(m, mjm, mjd, mjm, 1, geomgroup, [TERRAIN_GROUP], device)  # one static world: the rays of all samples are packed into it
        self.worlds.update()
        self.slope_gradient = False  # the runner sets it from scan_slope_gradient
        self.soft_width, self.soft_max_slope = 0.0, 0.0  # the runner sets them from scan_soft_gradient / scan_soft_max_slope
        self.retry_shift3 = torch.tensor([*self.retry_shift, 0.0], device=device)  # made once: a host-to-device copy is not allowed inside a captured CUDA graph
        self.scanner_id = len(_SCANNERS)
        _SCANNERS.append(self)
        self.down = torch.tensor([0.0, 0.0, -1.0], device=device)
        self.device = device

    def ground_height(self, xy: torch.Tensor) -> torch.Tensor:
        if self._heightmap_loader is not None:
            heights, x0, y0 = self._heightmap_loader()
            self.heights = torch.tensor(heights, device=self.device)[None, None]
            self.x0, self.y0 = x0, y0
            self._heightmap_loader = None
        return super().ground_height(xy)

    @torch.no_grad()
    def _cast_dir_impl(self, origins: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        B, K = origins.shape[:2]
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False), wp.ScopedDevice(self.device):
            dist, _, _ = self.worlds.cast(origins.reshape(1, -1, 3).contiguous(), dirs.reshape(1, -1, 3).contiguous())
        dist = dist.view(B, K)
        return torch.where(dist > self.cast_max_distance, -1.0, dist)

    POOL_CHUNK_RAYS = 1 << 22
    """Sub-rays per cast of ``_cast_pooled_impl`` (the batch is cast in chunks of at most this many rays: bounded temporary memory)."""

    @torch.no_grad()
    def _cast_pooled_impl(self, cells: torch.Tensor, sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, k2 = cells.shape[0], cells.shape[1], sub.shape[1]
        step = max(1, self.POOL_CHUNK_RAYS // (K * k2))
        out_d, out_n, out_o = [], [], []
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False), wp.ScopedDevice(self.device):
            for s in range(0, B, step):
                c, w = cells[s : s + step], sub[s : s + step]
                b = c.shape[0]
                # (b, K, k2, 3) origins, cell-major as ``_rays``: the same sums (cell xy + sub-ray offset), the cell's z
                origins = torch.cat((c[..., :2].unsqueeze(2) + w.unsqueeze(1), c[..., 2:3].unsqueeze(2).expand(b, K, k2, 1)), -1).reshape(1, -1, 3)
                down = self.down.expand(1, origins.shape[1], 3).contiguous()
                dist, normal, _ = self.worlds.cast(origins.contiguous(), down)
                dist = torch.where(dist > self.cast_max_distance, -1.0, dist)
                if self.retry_misses:
                    dist2, normal2, _ = self.worlds.cast((origins + self.retry_shift3).contiguous(), down)
                    dist2 = torch.where(dist2 > self.cast_max_distance, -1.0, dist2)
                    miss = dist < 0
                    dist, normal = torch.where(miss, dist2, dist), torch.where(miss.unsqueeze(-1), normal2, normal)
                d = dist.view(b, K, k2)
                idx = scan_view.pool_argmin(d, self.sub_rank).unsqueeze(-1)  # (b, K, 1)
                i3 = idx.unsqueeze(-1).expand(b, K, 1, 3)
                out_d.append(d.gather(-1, idx).squeeze(-1))
                out_n.append(normal.view(b, K, k2, 3).gather(2, i3).squeeze(2))
                out_o.append(origins.view(b, K, k2, 3).gather(2, i3).squeeze(2))
        return torch.cat(out_d), torch.cat(out_n), torch.cat(out_o)

    def _cast_pooled(self, p: torch.Tensor, R: torch.Tensor, offsets: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``ACP_SCAN_POOL``: the cell positions (B, K, 2, with the gradient of ``p`` and ``R``) and, per cell, the hit distance, normal and ray origin
        of the highest sub-ray (``_ray_cast_pooled``; the shifted retry of the missed sub-rays included)."""
        H = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        xy = p[:, None, :2] + mm(self.offsets if offsets is None else offsets, H)  # (B, K, 2), as HeightScanner.height_scan
        sub = mm(self.sub, H.detach()).expand(xy.shape[0], -1, -1)  # (B, k2, 2)
        cells = torch.cat((xy.detach(), (p.detach()[:, None, 2:3] + self.ray_offset).expand(-1, xy.shape[1], 1)), -1)
        dist, normal, origin = _ray_cast_pooled(cells.contiguous(), sub.contiguous(), self.scanner_id)
        return xy, dist, normal, origin

    def _rays(self, p: torch.Tensor, R: torch.Tensor, offsets: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Horizontal cell positions (B, K, 2, with the gradient of ``p`` and ``R``) and the ray origins (B, K * k2, 3), ``ray_offset`` above the pelvis,
        cell-major: the centre ray of every cell, or its k x k sub-rays (``ACP_SCAN_POOL``)."""
        H = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
        xy = p[:, None, :2] + mm(self.offsets if offsets is None else offsets, H)  # (B, K, 2), as HeightScanner.height_scan
        rxy = xy if self.sub is None else (xy.unsqueeze(2) + mm(self.sub, H).unsqueeze(1)).flatten(1, 2)
        origins = torch.cat((rxy, (p[:, None, 2:3] + self.ray_offset).expand(-1, rxy.shape[1], 1)), -1)
        return xy, origins

    def exact_cells(self, p: torch.Tensor, R: torch.Tensor, offsets: torch.Tensor | None = None, shape: tuple[int, int] = (SCAN_NY, SCAN_NX)
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Raw scan ``p_z - hit_z`` (B, K) with the env's miss fill, the hit mask (B, K) and the top point (B, K, 3) of every cell (the hit of its
        highest sub-ray; the ray origin where it missed), as ``PelvisRayCastSensor``. No gradient."""
        if self.sub is not None:
            _, dist, _, origins = self._cast_pooled(p, R, offsets)
        else:
            _, origins = self._rays(p, R, offsets)
            origins = origins.detach()
            dist = self._cast(origins)
            if self.retry_misses:
                dist = torch.where(dist < 0, self._cast(origins + self.retry_shift3), dist)
        top = origins - torch.stack((torch.zeros_like(dist), torch.zeros_like(dist), dist.clamp(min=0.0)), -1)
        saturated = self.cast_max_distance - self.ray_offset
        height = (dist - self.ray_offset).view(-1, *shape)  # p_z - hit_z = ray length - ray_offset
        return fill_scan_misses(height, (dist < 0).view(-1, *shape), saturated).flatten(1), dist >= 0, top

    def visibility(self, p: torch.Tensor, R: torch.Tensor, top: torch.Tensor, hit: torch.Tensor, origin: torch.Tensor, max_range: float) -> torch.Tensor:
        """Visible cells (B, K) from a virtual sensor at ``origin`` in the yaw frame of the pelvis pose ``(p, R)`` (``scan_view.visibility``, the env
        sensor's ``_visibility``): one ray per cell towards its top point ``top`` (``exact_cells``); ``origin`` (3,) on the device (made once: no host-to-device
        copy in a captured graph). No gradient."""
        o = p.detach() + mm(origin, yaw_mat(R.detach()).transpose(-1, -2)).view(-1, 3)
        vec = top - o.unsqueeze(1)
        length = vec.norm(dim=-1)
        dirs = vec / length.clamp(min=1e-6).unsqueeze(-1)
        occ = _ray_cast_dir(o.unsqueeze(1).expand_as(top).contiguous(), dirs.contiguous(), self.scanner_id)
        return scan_view.visibility(occ, length, hit, self.cast_max_distance, max_range)

    def _cast(self, origins: torch.Tensor) -> torch.Tensor:
        """Hit distance (B, K) of straight-down rays from ``origins`` (B, K, 3), -1 = no hit within the sensor's ``max_distance``: a custom op, so that the compiled
        graphs around it are not split (``origins`` is detached: the result never carried a gradient)."""
        return _ray_cast(origins.detach(), self.scanner_id)

    @torch.no_grad()
    def _cast_impl(self, origins: torch.Tensor) -> torch.Tensor:
        B, K = origins.shape[:2]
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False), wp.ScopedDevice(self.device):
            dist, _, _ = self.worlds.cast(origins.reshape(1, -1, 3).contiguous(), self.down.expand(1, B * K, 3).contiguous())
        dist = dist.view(B, K)
        return torch.where(dist > self.cast_max_distance, -1.0, dist)

    @torch.no_grad()
    def _cast_normal_impl(self, origins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, K = origins.shape[:2]
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False), wp.ScopedDevice(self.device):
            dist, normal, _ = self.worlds.cast(origins.reshape(1, -1, 3).contiguous(), self.down.expand(1, B * K, 3).contiguous())
        dist = dist.view(B, K)
        return torch.where(dist > self.cast_max_distance, -1.0, dist), normal.view(B, K, 3)

    def ground_below(self, points: torch.Tensor) -> torch.Tensor:
        """Height (B, K) of the terrain directly below the world points (B, K, 3) (straight-down exact ray casts from ``ray_offset`` above each point, the shifted second
        cast for the rays that miss on mesh terrains); -1000 where there is none. No gradient."""
        origins = points + torch.tensor([0.0, 0.0, self.ray_offset], device=points.device)
        dist = self._cast(origins)
        if self.retry_misses:
            dist = torch.where(dist < 0, self._cast(origins + self.retry_shift3), dist)  # (the precomputed shift: no host-to-device copy in a captured graph)
        return torch.where(dist < 0, torch.full_like(dist, -1000.0), origins[..., 2] - dist)

    def exact_height(self, p: torch.Tensor, R: torch.Tensor, offsets: torch.Tensor | None = None, shape: tuple[int, int] = (SCAN_NY, SCAN_NX)) -> torch.Tensor:
        """``p_z - ground`` (B, K) of the straight-down rays of the pelvis pose ``(p, R)``, saturated at ``p_z`` minus the sensor's range
        (a ray without a hit); the rays that still miss after the shifted second cast are filled as in the env's observation. No gradient.
        ``offsets`` / ``shape`` (ny, nx): another yaw-frame grid than the planner scan (the wide world-model / critic scan). With ``ACP_SCAN_POOL`` the
        highest hit of the k x k sub-rays of every cell."""
        if self.sub is not None:
            return self.exact_cells(p, R, offsets, shape)[0]
        xy = p[:, None, :2] + mm(self.offsets if offsets is None else offsets, yaw_mat(R)[..., :2, :2].transpose(-1, -2))  # (B, K, 2), as HeightScanner.height_scan
        origins = torch.cat((xy, (p[:, None, 2:3] + self.ray_offset).expand(-1, xy.shape[1], 1)), -1)
        dist = self._cast(origins)
        if self.retry_misses:  # the mesh ray cast misses rays inside narrow bands along mesh edges: cast the missed ones again, shifted
            dist = torch.where(dist < 0, self._cast(origins + self.retry_shift3), dist)  # (the precomputed shift: no host-to-device copy in a captured graph)
        saturated = self.cast_max_distance - self.ray_offset
        height = (dist - self.ray_offset).view(-1, *shape)  # p_z - hit_z = ray length - ray_offset
        return fill_scan_misses(height, (dist < 0).view(-1, *shape), saturated).flatten(1)

    def exact_height_and_slope(self, p: torch.Tensor, R: torch.Tensor, offsets: torch.Tensor | None = None, shape: tuple[int, int] = (SCAN_NY, SCAN_NX)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``exact_height`` (B, K), the horizontal positions of the rays (B, K, 2) with the gradient of ``p`` and ``R``, and the slope (B, K, 2) of the ground at the hits: dz/dx = -n_x / n_z, dz/dy = -n_y / n_z of the hit
        normal; zero where the ray misses and on near-vertical faces (|n_z| < 0.2: the ground height is not a function of the position there)."""
        if self.sub is not None:  # (ACP_SCAN_POOL: the normal of the highest sub-ray)
            xy, dist, normal, _ = self._cast_pooled(p, R, offsets)
        else:
            xy, origins = self._rays(p, R, offsets)
            dist, normal = _ray_cast_normal(origins.detach(), self.scanner_id)
            if self.retry_misses:
                dist2, normal2 = _ray_cast_normal((origins + self.retry_shift3).detach(), self.scanner_id)
                miss = dist < 0
                dist, normal = torch.where(miss, dist2, dist), torch.where(miss.unsqueeze(-1), normal2, normal)
        saturated = self.cast_max_distance - self.ray_offset
        height = (dist - self.ray_offset).view(-1, *shape)
        height = fill_scan_misses(height, (dist < 0).view(-1, *shape), saturated).flatten(1)
        nz = normal[..., 2]
        usable = (dist >= 0) & (nz.abs() > 0.2)
        slope = torch.where(usable.unsqueeze(-1), -normal[..., :2] / torch.where(usable, nz, torch.ones_like(nz)).unsqueeze(-1), torch.zeros_like(normal[..., :2]))
        return height, xy, slope

    def soft_slope(self, xy: torch.Tensor, z0: torch.Tensor, width: float, max_slope: float = 0.0) -> torch.Tensor:
        """Slope (B, K, 2) of the terrain box-filtered over ``width`` at the horizontal ray positions ``xy`` (B, K, 2): the central differences
        (g(x + width/2) - g(x - width/2)) / width along world x and y of exact straight-down ray casts started at height ``z0`` (B, 1), the start height of the scan
        rays (so that both see the same surfaces). Zero in a direction where one of its two rays misses; |slope| capped at ``max_slope`` if > 0. No gradient
        (the caller multiplies it with the displacement of ``xy``, see ``height_scan``)."""
        B, K = xy.shape[:2]
        e = torch.eye(2, device=xy.device, dtype=xy.dtype) * (0.5 * width)
        step = torch.stack((e[0], -e[0], e[1], -e[1]))  # +x, -x, +y, -y; device ops only (capture-safe, no host-to-device copy)
        pts = (xy.detach().unsqueeze(1) + step[None, :, None]).reshape(B, 4 * K, 2)  # the four neighbours of every ray, one cast
        origins = torch.cat((pts, z0.detach().reshape(B, 1, 1).expand(B, 4 * K, 1)), -1)
        dist = self._cast(origins)
        if self.retry_misses:
            dist = torch.where(dist < 0, self._cast(origins + self.retry_shift3), dist)
        g = (origins[..., 2] - dist).view(B, 4, K)
        hit = (dist >= 0).view(B, 4, K)
        sx = torch.where(hit[:, 0] & hit[:, 1], (g[:, 0] - g[:, 1]) / width, torch.zeros_like(g[:, 0]))
        sy = torch.where(hit[:, 2] & hit[:, 3], (g[:, 2] - g[:, 3]) / width, torch.zeros_like(g[:, 0]))
        slope = torch.stack((sx, sy), -1)
        return slope.clamp(-max_slope, max_slope) if max_slope > 0 else slope

    def height_scan(self, p: torch.Tensor, R: torch.Tensor, offsets: torch.Tensor | None = None, shape: tuple[int, int] = (SCAN_NY, SCAN_NX)) -> torch.Tensor:
        """Height of the root above the ground at every ray (B, K), clamped at ``max_distance``: the exact value, whose derivative is 1 w.r.t. the root height and, by default, 0 w.r.t. its horizontal position
        and heading (the ground under a ray is piecewise constant; the slope of the 0.05 m height map at an edge is an artefact that, multiplied with the sharp response of the networks to the exact scan,
        made the BPTT gradient explode). That is the derivative on horizontal faces only: with ``slope_gradient`` the ground height has the slope of the hit face (``exact_height_and_slope``) in the gradient;
        with ``soft_width`` > 0 the slope of the terrain box-filtered over ``soft_width`` (``soft_slope``: soft edges, also at vertical faces), capped at ``soft_max_slope``.
        The value is the exact scan in every case."""
        if self.soft_width > 0 and torch.is_grad_enabled() and (p.requires_grad or R.requires_grad):
            xy = p[:, None, :2] + mm(self.offsets if offsets is None else offsets, yaw_mat(R)[..., :2, :2].transpose(-1, -2))  # with the gradient of p and R
            slope = self.soft_slope(xy, p[:, 2:3] + self.ray_offset, self.soft_width, self.soft_max_slope)
            ground = (p[:, 2:3] - self.exact_height(p, R, offsets, shape)).detach() + (slope * (xy - xy.detach())).sum(-1)
        elif self.slope_gradient:
            height, xy, slope = self.exact_height_and_slope(p, R, offsets, shape)
            ground = (p[:, 2:3] - height).detach() + (slope * (xy - xy.detach())).sum(-1)
        else:
            ground = (p[:, 2:3] - self.exact_height(p, R, offsets, shape)).detach()
        return torch.clamp(p[:, 2:3] - ground, max=self.max_distance)


class ScanFloorRunningNorm(RunningNorm):
    """``RunningNorm`` for inputs that contain exact height scans: the flat-terrain cells of the data have a tiny variance, so a rung, a step or a gap
    in an exact scan would be a 50-sigma input. The standard deviation of the ``scan_slice`` entries is floored at ``scan_floor`` metres. No value is
    clipped, as zita-ch/supermimic_vibed's ``RunningNorm``: every normalized input keeps its value and its gradient (the former +-8 sigma clip of every
    entry saturated ~26 % of the 32-step author vault rollouts and zeroed their gradients, /tmp/codex_smdiff/REPORT.md 5.2). ``floor`` is a buffer of
    the state dict; ``std()`` is the standard deviation ``forward`` divides by."""

    def __init__(self, dim: int, scan_slice: slice, scan_floor: float = 0.05, **kwargs):
        super().__init__(dim, **kwargs)
        floor = torch.zeros(dim)
        floor[scan_slice] = scan_floor
        self.register_buffer("floor", floor)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key in ("clip_mask", "clip"):  # buffers of the former clipped normalizer in older checkpoints
            state_dict.pop(prefix + key, None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def std(self):
        return torch.sqrt(torch.maximum(self.var, self.floor**2) + self.eps**2)

    def set_passthrough(self, channels: slice) -> None:
        """Channels that are already normalized (e.g. the DR context by its DR ranges, official supermimic ``SimContext``) pass unchanged: mean 0, std 1."""
        keep = torch.zeros_like(self.floor, dtype=torch.bool)
        keep[channels] = True
        self.register_buffer("passthrough", keep, persistent=False)

    def forward(self, x):
        y = (x - self.mean) / self.std()
        keep = getattr(self, "passthrough", None)
        return y if keep is None else torch.where(keep, x, y)

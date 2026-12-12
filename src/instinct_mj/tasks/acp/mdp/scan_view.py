"""Pure-torch pieces of the scan model of ``tasks/acp/scan_cfg.py``, shared by the env sensor (``PelvisRayCastSensor``) and the imagination
(``ExactHeightScanner`` / ``ACPMDP.actor_scans``) so that both give the same values point by point.

Heights here are "raw" scan values ``pelvis_z - hit_z`` (the observation subtracts its offset afterwards): larger = lower ground."""

from __future__ import annotations

import torch
import torch.nn.functional as F

HOLE_FILL_VALID_FRACTION = 0.5
"""A hole takes the highest visible neighbour when at least this fraction of its in-bounds 3 x 3 neighbours is visible ("most"), else the unknown value."""
EDGE_DZ = 0.1
"""Edge jitter: a cell is on an edge if its 3 x 3 neighbourhood spans more than this [m]."""
OCCLUSION_TOL = 0.03
"""A cell is occluded if the ray from the virtual sensor to its top point hits the terrain more than this [m] before the point."""


def sub_offsets(k: int, span: float, device="cpu") -> torch.Tensor:
    """(k * k, 2) offsets (x, y) of the sub-rays of a cell, y-major, over the central ``span`` x ``span`` square."""
    s = torch.linspace(-span / 2, span / 2, k, device=device)
    gx, gy = torch.meshgrid(s, s, indexing="xy")
    return torch.stack((gx.flatten(), gy.flatten()), -1)


POOL_TIE_TOL = 1e-3
"""Sub-rays whose hits are within this [m] of the highest are ties; the tie nearest to the cell centre wins (``sub_rank``). On flat ground all sub-rays
tie up to rounding: without a fixed rule the env and the imagination pick different sub-rays, i.e. other top points for the occlusion rays."""


def sub_rank(k: int, device="cpu") -> torch.Tensor:
    """(k * k,) priority of the sub-rays of ``sub_offsets`` among ties: by distance from the cell centre, then by index (0 = first)."""
    c = (k - 1) / 2
    iy, ix = torch.meshgrid(torch.arange(k, dtype=torch.float64), torch.arange(k, dtype=torch.float64), indexing="ij")
    r2 = ((ix - c) ** 2 + (iy - c) ** 2).flatten()
    order = sorted(range(k * k), key=lambda i: (float(r2[i]), i))
    rank = torch.empty(k * k, dtype=torch.long)
    rank[torch.tensor(order)] = torch.arange(k * k)
    return rank.to(device)


def pool_argmin(dist: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    """Index (..., C) of the highest hit (smallest distance, straight-down rays from one height) of the sub-rays ``dist`` (..., C, k2), -1 = miss: among
    the hits within ``POOL_TIE_TOL`` of the highest, the one of lowest ``rank`` (k2,). All sub-rays missed: index 0 (a miss)."""
    d = torch.where(dist < 0, torch.full_like(dist, float("inf")), dist)
    tie = d <= d.amin(-1, keepdim=True) + POOL_TIE_TOL
    return torch.where(tie, rank.expand_as(d), torch.full_like(rank.expand_as(d), rank.numel())).argmin(-1)


def pelvis_cell(offsets_xy: torch.Tensor, shape: tuple[int, int]) -> tuple[int, int]:
    """(iy, ix) of the cell nearest to the pelvis (offset (0, 0)) of a y-major grid of ``shape`` (ny, nx)."""
    i = int(offsets_xy.detach().cpu().norm(dim=-1).argmin())
    return i // shape[1], i % shape[1]


def visibility(occ_dist: torch.Tensor, length: torch.Tensor, hit: torch.Tensor, max_distance: float, max_range: float) -> torch.Tensor:
    """Visible cells (B, C): the ray from the virtual sensor towards the top point of a cell (``length`` away) hits nothing more than
    ``OCCLUSION_TOL`` before it (``occ_dist``: hit distance, -1 or > ``max_distance`` = none) and the point is within ``max_range``. A cell without a
    hit (``hit`` False) counts as visible: the miss fill of the scan handles it."""
    blocked = (occ_dist >= 0) & (occ_dist <= max_distance) & (occ_dist < length - OCCLUSION_TOL)
    return ~hit | (~blocked & (length <= max_range))


def fill_holes(height: torch.Tensor, hole: torch.Tensor, unknown: torch.Tensor, valid_fraction: float = HOLE_FILL_VALID_FRACTION) -> torch.Tensor:
    """``height`` (N, ny, nx) with the ``hole`` cells replaced: the largest height (smallest raw value) of the non-hole 3 x 3 neighbours when at least
    ``valid_fraction`` of the in-bounds neighbours are non-holes, else ``unknown`` (N, 1, 1)."""
    valid = (~hole).float().unsqueeze(1)
    neighbours = F.avg_pool2d(F.pad(torch.ones_like(valid), (1, 1, 1, 1)), 3, 1) * 9 - 1
    valid_neighbours = F.avg_pool2d(F.pad(valid, (1, 1, 1, 1)), 3, 1) * 9 - valid
    near = -F.max_pool2d(F.pad(torch.where(hole.unsqueeze(1), torch.full_like(valid, -1e6), -height.unsqueeze(1)), (1, 1, 1, 1), value=-1e6), 3, 1)
    fill = hole & (valid_neighbours.squeeze(1) >= valid_fraction * neighbours.squeeze(1)) & (valid_neighbours.squeeze(1) > 0.5)
    height = torch.where(fill, near.squeeze(1), height)
    return torch.where(hole & ~fill, unknown.expand_as(height), height)


def edge_jitter(height: torch.Tensor, p: float, dz: float = EDGE_DZ) -> torch.Tensor:
    """Cells (N, ny, nx) whose 3 x 3 neighbourhood spans more than ``dz`` take the value of a random one of their 8 neighbours w.p. ``p`` (border
    cells: replicate padding)."""
    if p <= 0:
        return height
    N, ny, nx = height.shape
    pad = torch.cat((height[:, :1], height, height[:, -1:]), 1)  # replicate padding (N, ny + 2, nx + 2); F.pad "replicate" breaks torch.compile here
    pad = torch.cat((pad[:, :, :1], pad, pad[:, :, -1:]), 2)
    nb = torch.stack([pad[:, dy : dy + ny, dx : dx + nx] for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1)], 1)  # (N, 8, ny, nx), row-major
    edge = (torch.maximum(nb.amax(1), height) - torch.minimum(nb.amin(1), height)) > dz
    neighbour = nb.gather(1, torch.randint(0, 8, (N, 1, ny, nx), device=height.device)).squeeze(1)
    return torch.where(edge & (torch.rand_like(height) < p), neighbour, height)


def actor_view(height: torch.Tensor, visible: torch.Tensor | None, noise: tuple | None, frame_offset: torch.Tensor | None,
               pelvis_idx: tuple[int, int]) -> torch.Tensor:
    """The actor / planner view (N, ny, nx) of a pooled, miss-filled raw scan ``height``: occlusion holes (``visible`` False) and random holes
    (``noise`` drop_p) filled by ``fill_holes`` (unknown: the value of the pelvis cell), then edge jitter and the frame offset (N,) of ``noise``.
    ``visible`` None: no occlusion; ``noise`` None: no structured noise."""
    hole = None if visible is None else ~visible
    if noise is not None and noise[3] > 0:
        drop = torch.rand_like(height) < noise[3]
        hole = drop if hole is None else hole | drop
    if hole is not None:
        unknown = height[:, pelvis_idx[0], pelvis_idx[1]].view(-1, 1, 1)
        height = fill_holes(height, hole, unknown)
    if noise is not None:
        height = edge_jitter(height, noise[2])
        if frame_offset is not None:
            height = height + frame_offset.view(-1, 1, 1)
    return height

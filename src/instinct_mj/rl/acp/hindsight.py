"""Hindsight contact labeling (ACP paper, Table S5): label each step with the body's next new contact in the episode."""

from __future__ import annotations

import math

import torch

from .robot_profile import CONTACT_BODIES


LABEL_MIN_SEGMENT = 10
"""Contact segments shorter than this many steps are dropped (Table S5); the feet use ``planb.hs_foot_min()`` (``ACP_HS_FOOT_MIN``, default the same 10)."""
FOOT_BODIES = tuple(i for i, n in enumerate(CONTACT_BODIES) if n.endswith("_foot"))
LABEL_HORIZON = 75
"""Lookahead [steps] of the next contact onset (Table S5: 1.5 s)."""


def label_episode(
    contact_force_z: torch.Tensor,
    body_pos_w: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_yaw: torch.Tensor,
    force_threshold: float = 1.0,
    min_segment: int = LABEL_MIN_SEGMENT,
    horizon: int = LABEL_HORIZON,
    footprint: tuple[tuple[float, float], tuple[float, float]] | None = None,
    hold_fallback: bool | None = None,
    foot_min_segment: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """contact_force_z (T, 9), body_pos_w (T, 9, 3), base_pos_w (T, 3), base_yaw (T,), all at 50 Hz. ``contact_force_z`` is the vertical contact force [N] (paper: Fz > 1 N);
    with ``contact_detect = "sdf"`` the runner passes 2 x the contact indicator ``d_b < d_on_b`` of the same signed-distance function the env rewards use, which exceeds the
    1 N threshold exactly where the body is in contact (and ``body_pos_w`` is the terrain point closest to the body, see ``ACPRunner.contact_measurement``).

    Returns target_pos (T, 9, 3) in the gravity-aligned, yaw-rotated, base-centered frame of each step and
    target_flag (T, 9). The target of step t is the position at the first contact onset in (t, t + horizon] if inside the footprint; else, with
    ``hold_fallback`` (plan B, ``ACP_CONTACT_HOLD``), the position at the onset of the kept contact segment the body is in at t, if inside the
    footprint. A contact segment counts if it lasts ``min_segment`` steps, ``foot_min_segment`` for the feet (``ACP_HS_FOOT_MIN``).
    ``footprint`` / ``hold_fallback`` / ``foot_min_segment`` None: the switches of this process (``tasks/acp/planb.py``)."""
    from instinct_mj.tasks.acp import planb

    if footprint is None:
        footprint = planb.footprint()
    if hold_fallback is None:
        hold_fallback = planb.contact_hold()
    if foot_min_segment is None:
        foot_min_segment = planb.hs_foot_min()
    T, nb = contact_force_z.shape
    dev = contact_force_z.device
    contact = contact_force_z.abs() > force_threshold
    # drop contact segments shorter than ``min_segment`` steps (``foot_min_segment`` for the feet)
    min_len = torch.full((nb,), min_segment, dtype=torch.long, device=dev)
    if nb == len(CONTACT_BODIES):
        min_len[list(FOOT_BODIES)] = foot_min_segment
    prev = torch.cat([torch.zeros_like(contact[:1]), contact[:-1]])
    run_id = torch.cumsum((contact & ~prev).long(), dim=0) * contact  # 0 = no contact
    counts = torch.zeros(T + 1, nb, dtype=torch.long, device=dev).scatter_add_(0, run_id, torch.ones_like(run_id))
    keep = contact & (counts.gather(0, run_id) >= min_len)
    onset = keep & ~torch.cat([torch.zeros_like(keep[:1]), keep[:-1]])
    # next onset strictly after t: reverse cumulative min over the onset indices
    idx = torch.arange(T, device=dev)[:, None].expand(T, nb)
    rc = torch.where(onset, idx, torch.full_like(idx, T)).flip(0).cummin(0).values.flip(0)
    nxt = torch.cat([rc[1:], torch.full_like(rc[:1], T)])  # (T, 9)
    exists = nxt <= idx + horizon
    exists &= nxt < T
    bodies = torch.arange(nb, device=dev)[None]
    c, s = torch.cos(base_yaw)[:, None], torch.sin(base_yaw)[:, None]
    (x0, x1), (y0, y1) = footprint

    def to_base(p_w):
        d = p_w - base_pos_w[:, None]
        return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], dim=-1)

    inside = lambda p_b: (p_b[..., 0] >= x0) & (p_b[..., 0] <= x1) & (p_b[..., 1] >= y0) & (p_b[..., 1] <= y1)  # noqa: E731
    p_b = to_base(body_pos_w[nxt.clamp(max=T - 1), bodies])  # (T, 9, 3)
    flag = exists & inside(p_b)
    if hold_fallback:  # the onset of the kept segment the body is in (a kept segment in contact at t = 0 starts there)
        first = keep & ~torch.cat([torch.zeros_like(keep[:1]), keep[:-1]])
        start = torch.where(first, idx, torch.full_like(idx, -1)).cummax(0).values
        h_b = to_base(body_pos_w[start.clamp(min=0), bodies])
        hold = ~flag & keep & (start >= 0) & inside(h_b)
        p_b = torch.where(hold[..., None], h_b, p_b)
        flag = flag | hold
    return p_b * flag[..., None], flag


def episode_success_reference(start_phase: float, end_phase: float) -> bool:
    """Reference-tracking episode is kept if it starts at the beginning and reaches the end of the motion."""
    return start_phase <= 0.1 and end_phase >= 0.9


def episode_success_goal(min_xy_dist_while_z_ok: float) -> bool:
    """Goal-reaching episode is kept if the base got within 0.5 m horizontally while within 0.1 m vertically."""
    return min_xy_dist_while_z_ok <= 0.5


class HindsightReplay:
    """GPU ring buffer of labeled planner samples."""

    # TODO: terrain-tile partitioning and quality-based eviction.
    shapes = dict(proprio=(375,), goal=(3,), points=(187, 3), target_pos=(9, 3), target_flag=(9,))
    """Sample shapes of the G1; an instance has those of its ``proprio_dim``."""
    input_keys = ("proprio", "goal", "points")
    """The planner inputs, stored in ``store_dtype``: the episode recorder keeps them in float16 already, so a float16 replay holds them losslessly."""

    @staticmethod
    def dtype_of(key: str, store_dtype: torch.dtype = torch.float32) -> torch.dtype:
        return torch.bool if key == "target_flag" else store_dtype if key in HindsightReplay.input_keys else torch.float32

    @staticmethod
    def sample_bytes(proprio_dim: int = 375, store_dtype: torch.dtype = torch.float32) -> int:
        """Bytes of one stored sample."""
        shapes = {**HindsightReplay.shapes, "proprio": (proprio_dim,)}
        return sum(math.prod(s) * HindsightReplay.dtype_of(k, store_dtype).itemsize for k, s in shapes.items())

    def __init__(self, capacity: int, device: str = "cpu", proprio_dim: int = 375, store_dtype: torch.dtype = torch.float32):
        self.capacity, self.device = capacity, device
        self.shapes = {**HindsightReplay.shapes, "proprio": (proprio_dim,)}
        self.data = {k: torch.zeros(capacity, *s, dtype=self.dtype_of(k, store_dtype), device=device) for k, s in self.shapes.items()}
        self.ptr, self.size = 0, 0

    def __len__(self) -> int:
        return self.size

    def add(self, batch: dict[str, torch.Tensor]) -> None:
        n = batch["proprio"].shape[0]
        if n > self.capacity:  # keep the newest ``capacity`` samples
            batch = {k: v[-self.capacity:] for k, v in batch.items()}
            n = self.capacity
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        for k, buf in self.data.items():
            buf[idx] = batch[k].to(self.device, buf.dtype)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (n,), device=self.device)
        return {k: v[idx] for k, v in self.data.items()}

"""Hand grasp of the ladder clips: a capped spring-damper between the grip point of a hand and its hold on a ladder bar.

The RP1 hand is one collision capsule (``*_wrist_link``): MuJoCo contacts can only push on a rung, so the climb phases that need the hands to pull
(the second foot leaving the floor, ``videos/ladder_mount_diag``) cannot be held. This module adds the pull of a closed hand as an external force
(``xfrc_applied``) of every physics substep, computed in torch between the CUDA-graph launches of the simulation step (no model change: no actuator,
equality constraint or solver row is added, the G1 / non-ladder clips are untouched; see ``videos/grasp_constraint/DESIGN.md`` for the alternatives).

"Grasping" (what the data has to satisfy, per hand h and env):
  eligible   the reference contact label of hand h (``<clip>.contacts.npz`` ``contact_flag[:, 7 / 8]``) is on at the sidecar frame of the current
             reference time AND its labelled contact point (``contact_pos_w``) lies within ``label_bar_tol`` of the surface of a bar of the clip's terrain
             (``.geoms.yaml``): a rung (cylinder / capsule of radius <= ``bar_max_radius``) or a stile (a box with its two short half sizes <=
             ``bar_max_radius`` and the long one >= ``bar_min_half_length``). Only clips whose motion file stem or group contains ``clip_pattern``.
             ``bar_select="label"``: the bar of the hold is the one the label points at (looked up per frame). ``bar_select="near"`` (default): the label only
             says WHEN the hand may hold; the bar is the one of the clip's terrain nearest to the robot's grip point, so a robot behind / beside the
             reference can still hold the rung its hand is at. A holding hand keeps its bar until the label turns off or the reference hand moves
             to another bar (the label's bar changes, usually without an off frame in between); then it lets go and may not take the bar it
             released again until the label's next change (otherwise the hand stays locked on a low rung while the reference climbs on).
             Goal-reaching envs of Stage 3 (no reference of their own, ``goal_bar_types``): on the tiles of those terrain types every hand is eligible
             for the bar of its tile nearest to its grip point (the rungs and rails of the ladder tiles, the same bar test), looked up once per env
             step; a holding hand keeps its bar, i.e. it lets go only by a slip (no label to release it).
  engage     eligible, not holding, not within ``regrasp_delay_s`` of a slip, the grip point (wrist frame ``grip_offset``) within r_hand + ``engage_dist`` of
             the bar surface (r_hand = radius of the wrist collision capsule, i.e. the capsule within ~``engage_dist`` of the bar) and slower than
             ``engage_speed``. The anchor is the bar surface point closest to the grip point, moved out along the surface normal by r_hand - ``press``
             (the hand closed around the bar; the spring pulls the hand onto it, at most ``engage_dist`` + ``press``).
  hold       F = k (anchor - p) - c v at the grip point p (velocity v), |F| <= ``max_force``; applied as the body wrench (F, (p - com) x F).
  release    the label turns off or moves to another bar (clean: no force from that substep on; a new hold needs the engage test again), the grip point is
             pulled more than ``break_dist`` from the anchor (the load exceeded the grip: |F| saturates at ``max_force`` and the hand slides off; no
             re-grasp for ``regrasp_delay_s``), or the env is reset.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import yaml
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

CYLINDER, BOX = 0, 1


@dataclass(kw_only=True)
class GraspCfg:
    """Parameters of :class:`HandGrasp` (env cfg field ``grasp``; None = no grasp)."""

    hand_links: tuple[str, str] = ("left_wrist_link", "right_wrist_link")
    """The two hand bodies (CONTACT_BODIES left_hand / right_hand)."""
    hand_contact_index: tuple[int, int] = (7, 8)
    """Columns of the hands in the contact sidecars (``CONTACT_BODIES`` order)."""
    grip_offset: tuple[float, float, float] = (0.10, 0.0, 0.0)
    """Grip point in the hand frame: on the wrist capsule axis (x 0.016 .. 0.161 m), the grip point of the ladder pipeline (rp1_ladder_pin / ladder_qa)."""
    clip_pattern: str = "ladder"
    """Only clips whose motion file stem or metadata group contains this string can grasp."""
    bar_max_radius: float = 0.04
    """A cylinder / capsule of at most this radius is a rung; a box whose two short half sizes are at most this (and the long one >= bar_min_half_length) a stile."""
    bar_min_half_length: float = 0.15
    label_bar_tol: float = 0.03
    """A labelled hand contact point within this of a bar surface is a hold on that bar [m] (label_contacts projects the point onto the terrain surface)."""
    engage_dist: float = 0.06
    """The grip point engages within r_hand + engage_dist of the bar surface [m] (0.04 until 2026-12-02: the ladder data pins the grip point 6 cm
    off the rung surface and depen pushes the wrist capsule out of the rung by 2-4 cm, so 10-40 % of the reference rung holds never engaged)."""
    engage_speed: float = 0.5
    """... and slower than this [m/s] (the label's v_max: a hand sweeping past is no hold)."""
    press: float = 0.0
    """The anchor is r_hand - press out of the bar surface along its normal [m]."""
    stiffness: float = 10000.0
    """Spring constant [N/m] (2.5 cm at max_force; explicit per 5 ms substep: omega dt = 0.5 for a ~1 kg effective hand mass)."""
    damping: float = 100.0
    """Damper [N s/m] on the grip point velocity (the bar is static)."""
    max_force: float = 250.0
    """Grip strength per hand [N]: the spring force is capped at this (RP1 39.1 kg: 0.65 mg per hand, 1.3 mg with both hands; see DESIGN.md)."""
    break_dist: float = 0.08
    """The hold is lost when the grip point is pulled more than this from the anchor [m] (> max_force / stiffness: only a load above max_force gets there;
    > engage_dist: a hand that engages at the edge of the engage range is not lost at once)."""
    regrasp_delay_s: float = 0.2
    """No new hold of a hand for this long after a slip [s]."""
    bar_select: str = "near"
    """Reference envs: which bar an eligible hand may hold. "near" (default since 2026-12-03): while the label holds any bar, the bar of the clip's
    terrain nearest to the robot's grip point; a holding hand keeps its bar until the label turns off or changes bar, then may not re-take the
    released bar before the label's next change. "label" (``ACP_GRASP_BAR=label``, the behaviour before 2026-12-03): the bar the reference hand
    label points at (released when the label moves to another bar); a robot 10-20 cm off the reference then holds almost nothing."""
    contacts_command: str = "acp_reference_contacts"
    goal_command: str = "acp_goal"
    goal_bar_types: tuple[str, ...] = ("ladder",)
    """Stage 3 goal envs: the terrain types whose tiles have grippable bars (``goal_terrains``); the hands of a goal env on such a tile can hold
    the bar of the tile nearest to their grip point (engage / hold / slip as above, no label release). () = no grasp in the goal envs."""


# ------------------------------------------------------------------------------------------------
# geometry


def quat_to_mat_np(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def bars_from_geoms(geoms: list[dict], max_radius: float = 0.04, min_half_length: float = 0.15) -> dict[str, np.ndarray]:
    """The grippable bars of a terrain (``.geoms.yaml`` entries: type, pos, quat (w, x, y, z), size), in its frame: ``center`` (B, 3), ``rot`` (B, 3, 3)
    (columns = bar axes in the terrain frame; the bar runs along its local z), ``half`` (B, 3) (cylinder: radius, radius, half length; box: half sizes with the
    long one on z) and ``kind`` (B,) (CYLINDER / BOX). Floors, platforms, boxes, stair treads, beams and stones are no bars."""
    center, rot, half, kind = [], [], [], []
    for g in geoms or []:
        t, size = g["type"], [float(s) for s in g["size"]]
        R = quat_to_mat_np(g.get("quat", (1, 0, 0, 0)))
        if t in ("cylinder", "capsule"):
            if size[0] > max_radius:
                continue
            center.append(g["pos"]), rot.append(R), half.append([size[0], size[0], size[1]]), kind.append(CYLINDER)
        elif t == "box":
            order = np.argsort(size)
            if size[order[1]] > max_radius or size[order[2]] < min_half_length:
                continue
            perm = R[:, order]  # the long axis last (local z)
            if np.linalg.det(perm) < 0:
                perm[:, 0] = -perm[:, 0]
            center.append(g["pos"]), rot.append(perm), half.append([size[i] for i in order]), kind.append(BOX)
    as_array = lambda x, shape, dt=np.float32: np.asarray(x, dtype=dt).reshape(shape)  # noqa: E731
    return dict(center=as_array(center, (-1, 3)), rot=as_array(rot, (-1, 3, 3)), half=as_array(half, (-1, 3)), kind=as_array(kind, (-1,), np.int64))


def bar_closest(p: torch.Tensor, center: torch.Tensor, rot: torch.Tensor, half: torch.Tensor, kind: torch.Tensor):
    """Closest surface point ``q`` (..., 3), outward unit normal ``n`` (..., 3) and signed distance ``d`` (...,; negative inside) of the points ``p`` (..., 3)
    to the bars (``bars_from_geoms`` fields, broadcast against p)."""
    pl = torch.einsum("...ji,...j->...i", rot, p - center)  # R^T (p - c)
    r, h = half[..., 0], half[..., 2]
    rad, z = pl[..., :2], pl[..., 2]
    rn = rad.norm(dim=-1)
    rn_safe = rn.clamp(min=1e-9)
    radial = rad / rn_safe.unsqueeze(-1)
    x_axis = torch.cat((torch.ones_like(rn).unsqueeze(-1), torch.zeros_like(rn).unsqueeze(-1)), -1)  # (no host-to-device copy: capture-safe in a CUDA graph)
    radial = torch.where((rn > 1e-9).unsqueeze(-1), radial, x_axis)
    # cylinder (axis z)
    in_cyl = (rn <= r) & (z.abs() <= h)
    q_out = torch.cat((rad * torch.clamp(r / rn_safe, max=1.0).unsqueeze(-1), z.clamp(-h, h).unsqueeze(-1)), -1)
    side = (r - rn) <= (h - z.abs())
    q_in = torch.where(side.unsqueeze(-1), torch.cat((radial * r.unsqueeze(-1), z.unsqueeze(-1)), -1),
                       torch.cat((rad, (torch.sign(z) * h).unsqueeze(-1)), -1))
    q_cyl = torch.where(in_cyl.unsqueeze(-1), q_in, q_out)
    n_fb_cyl = torch.where((side | ~in_cyl).unsqueeze(-1), torch.cat((radial, torch.zeros_like(z).unsqueeze(-1)), -1),
                           torch.cat((torch.zeros_like(rad), torch.sign(z).unsqueeze(-1)), -1))
    # box
    gap = half - pl.abs()
    in_box = (gap >= 0).all(-1)
    face = torch.nn.functional.one_hot(gap.argmin(-1), 3).bool()
    sgn = torch.where(pl >= 0, 1.0, -1.0)
    q_box = torch.where(in_box.unsqueeze(-1), torch.where(face, sgn * half, pl), torch.maximum(torch.minimum(pl, half), -half))
    n_fb_box = face.to(p.dtype) * sgn
    is_box = (kind == BOX).unsqueeze(-1)
    q = torch.where(is_box, q_box, q_cyl)
    inside = torch.where(kind == BOX, in_box, in_cyl)
    diff = pl - q
    dist = diff.norm(dim=-1)
    n = torch.where(inside.unsqueeze(-1), -diff, diff) / dist.clamp(min=1e-9).unsqueeze(-1)
    n = torch.where((dist > 1e-7).unsqueeze(-1), n, torch.where(is_box, n_fb_box, n_fb_cyl))
    q_w = center + torch.einsum("...ij,...j->...i", rot, q)
    n_w = torch.einsum("...ij,...j->...i", rot, n)
    return q_w, n_w, torch.where(inside, -dist, dist)


# ------------------------------------------------------------------------------------------------
# grasp state machine (pure tensors: the env binding below and the physics test share it)


class GraspCore:
    """Hold state of (N, H) hands. ``update`` takes the grip points / velocities and the eligible bar per hand (id, closest surface point, normal and
    signed distance of the grip point to it) and returns the grip force (N, H, 3)."""

    def __init__(self, cfg: GraspCfg, num_envs: int, num_hands: int, r_hand: torch.Tensor, dt: float, device):
        self.cfg, self.dt = cfg, dt
        self.r_hand = r_hand.to(device).float()  # (H,)
        self.delay_steps = max(0, int(round(cfg.regrasp_delay_s / dt)))
        shape = (num_envs, num_hands)
        self.held = torch.zeros(shape, dtype=torch.bool, device=device)
        self.bar = torch.full(shape, -1, dtype=torch.long, device=device)
        self.anchor = torch.zeros(*shape, 3, device=device)
        self.cooldown = torch.zeros(shape, dtype=torch.long, device=device)
        self.force = torch.zeros(*shape, 3, device=device)
        self.stretch = torch.zeros(shape, device=device)
        self.broke = torch.zeros(shape, dtype=torch.bool, device=device)
        self.engaged = torch.zeros(shape, dtype=torch.bool, device=device)

    def update(self, p: torch.Tensor, v: torch.Tensor, bar_id: torch.Tensor, q: torch.Tensor, n: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        eligible = bar_id >= 0
        self.held &= eligible & (bar_id == self.bar)  # label off / on another bar: clean release
        can = eligible & ~self.held & (self.cooldown <= 0) & (d <= self.r_hand + cfg.engage_dist) & (v.norm(dim=-1) <= cfg.engage_speed)
        self.anchor = torch.where(can.unsqueeze(-1), q + n * (self.r_hand - cfg.press).unsqueeze(-1), self.anchor)
        self.bar = torch.where(can, bar_id, self.bar)
        self.held |= can
        self.engaged = can
        e = self.anchor - p
        self.stretch = e.norm(dim=-1)
        self.broke = self.held & (self.stretch > cfg.break_dist)
        self.held &= ~self.broke
        self.cooldown = torch.where(self.broke, torch.full_like(self.cooldown, self.delay_steps), (self.cooldown - 1).clamp(min=0))
        f = cfg.stiffness * e - cfg.damping * v
        f = f * torch.clamp(cfg.max_force / f.norm(dim=-1, keepdim=True).clamp(min=1e-9), max=1.0)
        self.force = f * self.held.unsqueeze(-1)
        self.bar = torch.where(self.held, self.bar, torch.full_like(self.bar, -1))
        return self.force

    def reset(self, env_ids) -> None:
        for x in (self.held, self.broke, self.engaged):
            x[env_ids] = False
        self.bar[env_ids] = -1
        self.cooldown[env_ids] = 0
        self.force[env_ids] = 0.0
        self.stretch[env_ids] = 0.0


# ------------------------------------------------------------------------------------------------
# env binding


def _contacts_sidecar(motion_file: str) -> str:
    return os.path.splitext(motion_file)[0] + ".contacts.npz"


def clip_hold_bars(motion_file: str, bars: dict[str, np.ndarray], hand_cols: tuple[int, int], tol: float) -> np.ndarray:
    """(T, 2) index into ``bars`` of the bar every labelled hand contact of the clip holds (-1: no label, or the labelled point is on no bar)."""
    sc = np.load(_contacts_sidecar(motion_file))
    flag = sc["contact_flag"][:, list(hand_cols)]
    pos = torch.as_tensor(sc["contact_pos_w"][:, list(hand_cols)], dtype=torch.float32)  # (T, 2, 3), the clip / terrain frame
    out = np.full(flag.shape, -1, dtype=np.int64)
    if len(bars["kind"]) == 0 or not flag.any():
        return out
    B = {k: torch.as_tensor(v) for k, v in bars.items()}
    _, _, d = bar_closest(pos.unsqueeze(-2), B["center"], B["rot"], B["half"], B["kind"])  # (T, 2, nb)
    best = d.abs().argmin(-1)
    ok = (d.abs().gather(-1, best.unsqueeze(-1)).squeeze(-1) <= tol).numpy() & flag
    out[ok] = best.numpy()[ok]
    return out


class HandGrasp:
    """The grasp of a live ACP env (``AcpRlEnv`` builds it when ``cfg.grasp`` is set): the per-frame hold tables of the clips, the hold state and the
    wrench of the two hands written to ``xfrc_applied`` before every physics substep."""

    def __init__(self, cfg: GraspCfg, env):
        self.cfg, self.env = cfg, env
        self.device = env.device
        self.robot = env.scene["robot"]
        self.body_ids = self.robot.find_bodies(list(cfg.hand_links), preserve_order=True)[0]
        self.global_body_ids = self.robot.indexing.body_ids[self.body_ids].long().to(self.device)
        mj = env.sim.mj_model
        r_hand = []
        for b in self.global_body_ids.tolist():
            caps = [g for g in range(mj.ngeom) if mj.geom_bodyid[g] == b and mj.geom_contype[g] and mj.geom_type[g] in (3, 5)]  # capsule / cylinder
            r_hand.append(float(max(mj.geom_size[g][0] for g in caps)) if caps else 0.04)
        self.r_hand = torch.tensor(r_hand)
        self.grip_offset = torch.tensor(cfg.grip_offset, device=self.device).expand(len(self.body_ids), 3)
        self.cmd = env.command_manager.get_term(cfg.contacts_command)
        self.goal = env.command_manager.get_term(cfg.goal_command) if cfg.goal_command in env.command_manager.active_terms else None
        self._build_tables()
        self._build_goal_bars()
        N = env.num_envs
        self.core = GraspCore(cfg, N, 2, self.r_hand, env.physics_dt, self.device)
        self.bar_id = torch.full((N, 2), -1, dtype=torch.long, device=self.device)
        self.label_prev = torch.full((N, 2), -1, dtype=torch.long, device=self.device)  # bar_select "near": the label's bar of the last env step
        self.excluded = torch.full((N, 2), -1, dtype=torch.long, device=self.device)  # ... and the bar a hand released at the label's last change
        self.origin = torch.zeros(N, 3, device=self.device)
        self.grip_pos = torch.zeros(N, 2, 3, device=self.device)
        # per-episode sums (substeps) for the episode log: eligible, held, force, slips, holds started (reference envs); goal envs: substeps on a
        # tile with bars, held, slips
        self.ep = {k: torch.zeros(N, 2, device=self.device) for k in ("eligible", "held", "force", "breaks", "engages", "goal_tile", "goal_held", "goal_breaks")}
        self.step_acc = {k: torch.zeros((), device=self.device) for k in ("eligible", "held", "force", "cap", "breaks", "n", "goal_tile", "goal_held", "goal_breaks")}

    def _build_tables(self) -> None:
        mb_cfg = self.cmd.motion_buffer.cfg
        root = os.path.expanduser(mb_cfg.path)
        meta = yaml.safe_load(open(os.path.expanduser(mb_cfg.metadata_yaml)))
        terrains = {t["terrain_id"]: t for t in meta["terrains"]}
        entries = meta["motion_files"]
        bars_of_terrain: dict[int, tuple[int, dict]] = {}
        all_bars, rows, tables, clip_bars = [], [], [], []
        num_bars = 0
        clip_row = np.full(len(entries), -1, dtype=np.int64)
        for i, e in enumerate(entries):
            stem = os.path.splitext(os.path.basename(e["motion_file"]))[0]
            if self.cfg.clip_pattern not in stem and self.cfg.clip_pattern not in str(e.get("group", "")):
                continue
            tid = e["terrain_id"]
            if tid not in bars_of_terrain:
                geoms_file = terrains[tid].get("terrain_geoms")
                geoms = yaml.safe_load(open(os.path.join(root, geoms_file))) if geoms_file else []
                bars = bars_from_geoms(geoms, self.cfg.bar_max_radius, self.cfg.bar_min_half_length)
                bars_of_terrain[tid] = (num_bars, bars)
                all_bars.append(bars)
                num_bars += len(bars["kind"])
            first, bars = bars_of_terrain[tid]
            hold = clip_hold_bars(os.path.join(root, e["motion_file"]), bars, self.cfg.hand_contact_index, self.cfg.label_bar_tol)
            hold = np.where(hold >= 0, hold + first, -1)
            clip_row[i] = len(tables)
            tables.append(hold)
            clip_bars.append(list(range(first, first + len(bars["kind"]))))
            rows.append(stem)
        self.num_bars, self.num_clips = num_bars, len(tables)
        self.clip_row = torch.as_tensor(clip_row, device=self.device)
        T = max((len(t) for t in tables), default=1)
        table = np.full((max(len(tables), 1), T, 2), -1, dtype=np.int64)
        for k, t in enumerate(tables):
            table[k, : len(t)] = t
        self.table = torch.as_tensor(table, device=self.device)
        cb = np.full((max(len(clip_bars), 1), max((len(x) for x in clip_bars), default=1) or 1), -1, dtype=np.int64)
        for k, ids in enumerate(clip_bars):
            cb[k, : len(ids)] = ids
        self.clip_bars = torch.as_tensor(cb, device=self.device)  # (clips, K) the bars of every clip's terrain (bar_select "near")
        cat = lambda k, shape: torch.as_tensor(np.concatenate([b[k] for b in all_bars]) if all_bars else np.zeros(shape), device=self.device)  # noqa: E731
        self.bar_center, self.bar_rot = cat("center", (0, 3)).float(), cat("rot", (0, 3, 3)).float()
        self.bar_half, self.bar_kind = cat("half", (0, 3)).float(), cat("kind", (0,)).long()
        labelled = int((self.table >= 0).sum())
        frames = int(sum(len(t) for t in tables))
        print(f"[grasp] {self.num_clips} clips match '{self.cfg.clip_pattern}', {num_bars} bars; hand labels on a bar: {labelled} of {2 * frames} hand-frames; "
              f"max force {self.cfg.max_force:.0f} N, k {self.cfg.stiffness:.0f} N/m, break {self.cfg.break_dist * 100:.1f} cm, engage {self.cfg.engage_dist * 100:.1f} cm, "
              f"bar {self.cfg.bar_select}", flush=True)

    def _build_goal_bars(self) -> None:
        """The bars of the goal arena tiles of ``cfg.goal_bar_types`` (world frame) appended to the bar tables; ``goal_tile_bars`` (tiles, K) the bar
        ids of every tile (tile id = type * levels + level, ``GoalArenaTables.tile_id``; -1 padding), None without goal envs / such tiles."""
        self.goal_tile_bars = None
        goal, types = self.goal, tuple(self.cfg.goal_bar_types)
        if goal is None or not types or not hasattr(goal, "arena") or not hasattr(goal, "is_goal"):
            return
        from instinct_mj.tasks.acp.goal_terrains import NUM_LEVELS

        arena = goal.arena
        per_tile, new, first = [], [], self.num_bars
        for i, name in enumerate(arena.types):
            for level in range(NUM_LEVELS):
                ids = []
                if name in types:
                    c = arena.tile_center(i, level)
                    geoms = [dict(type="box", pos=(np.asarray(b.pos) + c).tolist(), quat=np.asarray(b.quat).tolist(), size=np.asarray(b.half).tolist())
                             for b in arena.tiles[i][level].boxes]  # fmt: skip
                    bars = bars_from_geoms(geoms, self.cfg.bar_max_radius, self.cfg.bar_min_half_length)
                    ids = list(range(first, first + len(bars["kind"])))
                    first += len(ids)
                    new.append(bars)
                per_tile.append(ids)
        if first == self.num_bars:
            return
        table = torch.full((len(per_tile), max(len(x) for x in per_tile)), -1, dtype=torch.long)
        for t, ids in enumerate(per_tile):
            table[t, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        cat = lambda k: torch.as_tensor(np.concatenate([b[k] for b in new]), device=self.device)  # noqa: E731
        self.bar_center = torch.cat((self.bar_center, cat("center").float()))
        self.bar_rot = torch.cat((self.bar_rot, cat("rot").float()))
        self.bar_half = torch.cat((self.bar_half, cat("half").float()))
        self.bar_kind = torch.cat((self.bar_kind, cat("kind").long()))
        print(f"[grasp] goal envs: {first - self.num_bars} bars on {sum(1 for x in per_tile if x)} tiles of {types}", flush=True)
        self.num_bars = first
        self.goal_tile_bars = table.to(self.device)

    def _grip_points(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Grip points (N, 2, 3) of the hands, their velocities and the offsets from the hand frames (world)."""
        from mjlab.utils.lab_api.math import quat_apply

        data = self.robot.data
        pos, quat = data.body_link_pos_w[:, self.body_ids], data.body_link_quat_w[:, self.body_ids]
        lin, ang = data.body_link_lin_vel_w[:, self.body_ids], data.body_link_ang_vel_w[:, self.body_ids]
        off = quat_apply(quat, self.grip_offset.expand_as(pos))
        return pos + off, lin + torch.cross(ang, off, dim=-1), off

    # -- hooks of the env step ------------------------------------------------------------------
    @torch.no_grad()
    def prepare(self) -> None:
        """Once per env step (``process_action``): the bar each hand may hold at the current reference frame and the terrain origin of every env."""
        cmd = self.cmd
        row = self.clip_row[cmd.motion_ids]
        frame = cmd.frame_index.clamp(max=self.table.shape[1] - 1)
        bar = self.table[row.clamp(min=0), frame]
        bar = torch.where((row >= 0).unsqueeze(-1), bar, torch.full_like(bar, -1))
        buffer = cmd.motion_buffer
        origin = buffer._get_motion_based_origin(cmd.motion_reference.env_origins, cmd.motion_reference.ALL_INDICES)
        if self.cfg.bar_select == "near" and self.num_clips > 0:  # the label gives the time, the robot's grip point the bar (a held bar is kept)
            label = bar
            changed = label != self.label_prev  # the reference hand took another bar / let go / took one (a reset also counts)
            release = changed & self.core.held
            self.excluded = torch.where(changed, torch.where(release, self.core.bar, torch.full_like(self.excluded, -1)), self.excluded)
            self.core.held &= ~release  # (a clean release: no slip cooldown)
            self.label_prev = label.clone()
            cand = self.clip_bars[row.clamp(min=0)]  # (N, K)
            idx = cand.clamp(min=0)
            p = self._grip_points()[0].unsqueeze(2)  # (N, 2, 1, 3)
            pick = lambda x: x[idx].unsqueeze(1)  # noqa: E731  (N, 1, K, ...)
            _, _, d = bar_closest(p, pick(self.bar_center) + origin[:, None, None], pick(self.bar_rot), pick(self.bar_half), pick(self.bar_kind))  # (N, 2, K)
            ok = (cand >= 0).unsqueeze(1) & (cand.unsqueeze(1) != self.excluded.unsqueeze(-1))  # (N, 2, K): not the bar released at the last change
            d = torch.where(ok, d, torch.full_like(d, float("inf")))
            near = torch.gather(cand.unsqueeze(1).expand(-1, 2, -1), 2, d.argmin(-1, keepdim=True)).squeeze(-1)
            near = torch.where(ok.any(-1), near, torch.full_like(near, -1))
            bar = torch.where(label >= 0, torch.where(self.core.held, self.core.bar, near), label)
        if self.goal is not None and hasattr(self.goal, "is_goal"):
            is_goal = self.goal.is_goal
            goal_bar = torch.full_like(bar, -1)
            if self.goal_tile_bars is not None:  # the bar of the tile nearest to each grip point; a holding hand keeps its bar
                cand = self.goal_tile_bars[self.goal.tile_id]  # (N, K)
                idx = cand.clamp(min=0)
                p = self._grip_points()[0].unsqueeze(2)  # (N, 2, 1, 3)
                pick = lambda x: x[idx].unsqueeze(1)  # noqa: E731  (N, 1, K, ...)
                _, _, d = bar_closest(p, pick(self.bar_center), pick(self.bar_rot), pick(self.bar_half), pick(self.bar_kind))  # (N, 2, K)
                d = torch.where((cand >= 0).unsqueeze(1), d, torch.full_like(d, float("inf")))
                near = torch.gather(cand.unsqueeze(1).expand(-1, 2, -1), 2, d.argmin(-1, keepdim=True)).squeeze(-1)  # -1 on a tile without bars
                goal_bar = torch.where(self.core.held, self.core.bar, near)
            bar = torch.where(is_goal.unsqueeze(-1), goal_bar, bar)
            origin = torch.where(is_goal.unsqueeze(-1), torch.zeros_like(origin), origin)  # the goal bars are in the world frame
        self.bar_id = bar
        self.origin = origin

    @torch.no_grad()
    def apply(self) -> None:
        """Before every physics substep (``apply_action``): grip points, hold update, wrench -> ``xfrc_applied`` of the hand bodies."""
        data = self.robot.data
        p, v, _ = self._grip_points()
        dt = self.core.dt
        p = p + v * dt  # the kinematics are those of the state before the last substep: one substep ahead
        com = data.body_com_pos_w[:, self.body_ids] + data.body_com_lin_vel_w[:, self.body_ids] * dt
        idx = self.bar_id.clamp(min=0)
        q, n, d = bar_closest(p, self.bar_center[idx] + self.origin.unsqueeze(1), self.bar_rot[idx], self.bar_half[idx], self.bar_kind[idx])
        f = self.core.update(p, v, self.bar_id, q, n, d)
        xfrc = self.env.sim.data.xfrc_applied
        xfrc[:, self.global_body_ids, 0:3] = f
        xfrc[:, self.global_body_ids, 3:6] = torch.cross(p - com, f, dim=-1)
        self.grip_pos = p
        # statistics (no host sync)
        core, ep, acc = self.core, self.ep, self.step_acc
        is_goal = self.goal.is_goal.unsqueeze(-1) if self.goal is not None and hasattr(self.goal, "is_goal") else torch.zeros_like(core.held)
        ref, gl = (~is_goal).float(), is_goal.float()
        tile = (self.bar_id >= 0).float()
        elig = tile * ref  # the reference statistics as before (goal envs excluded)
        held = core.held.float() * ref
        fn = core.force.norm(dim=-1) * ref
        broke = core.broke.float()
        ep["eligible"] += elig
        ep["held"] += held
        ep["force"] += fn
        ep["breaks"] += broke * ref
        ep["engages"] += core.engaged.float() * ref
        ep["goal_tile"] += tile * gl
        ep["goal_held"] += core.held.float() * gl
        ep["goal_breaks"] += broke * gl
        acc["eligible"] += elig.sum()
        acc["held"] += held.sum()
        acc["force"] += fn.sum()
        acc["cap"] += (fn >= 0.99 * self.cfg.max_force).float().sum()
        acc["breaks"] += (broke * ref).sum()
        acc["n"] += ref.expand_as(elig).sum()
        acc["goal_tile"] += (tile * gl).sum()
        acc["goal_held"] += (core.held.float() * gl).sum()
        acc["goal_breaks"] += (broke * gl).sum()

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Release the hands of the reset envs; returns the episode log of their grasp (means over the envs with an eligible hand)."""
        ep = self.ep
        has = ep["eligible"][env_ids].sum(-1) > 0
        log = {}
        if len(env_ids) > 0:
            e_sum, h_sum = ep["eligible"][env_ids].sum(), ep["held"][env_ids].sum()
            log = {
                "Grasp/held_of_eligible": h_sum / e_sum.clamp(min=1.0),
                "Grasp/mean_force_held": ep["force"][env_ids].sum() / h_sum.clamp(min=1.0),
                "Grasp/slips_per_episode": ep["breaks"][env_ids].sum(-1)[has].mean() if bool(has.any()) else torch.zeros((), device=self.device),
                "Grasp/holds_per_episode": ep["engages"][env_ids].sum(-1)[has].mean() if bool(has.any()) else torch.zeros((), device=self.device),
                "Grasp/goal_held_frac": ep["goal_held"][env_ids].sum() / ep["goal_tile"][env_ids].sum().clamp(min=1.0),
            }
        for v in ep.values():
            v[env_ids] = 0.0
        self.core.reset(env_ids)
        self.label_prev[env_ids] = -1
        self.excluded[env_ids] = -1
        self.env.sim.data.xfrc_applied[env_ids.unsqueeze(-1), self.global_body_ids] = 0.0
        return log

    def release(self, env_ids: torch.Tensor) -> None:
        """Drop the holds of ``env_ids`` without touching the episode statistics (a teleport of the env, e.g. the runner's reference injection)."""
        self.core.reset(env_ids)
        self.env.sim.data.xfrc_applied[env_ids.unsqueeze(-1), self.global_body_ids] = 0.0

    def pop_step_stats(self) -> dict[str, torch.Tensor]:
        """Means since the last call (runner log): share of the hand-substeps that are eligible, share of the eligible ones holding, mean force of a
        holding hand, share of the holding hands at the force cap, slips per holding hand-substep (reference envs); goal envs: share of the
        hand-substeps on a tile with bars that hold, slips per holding hand-substep."""
        a = self.step_acc
        out = {
            "grasp_eligible_frac": a["eligible"] / a["n"].clamp(min=1.0),
            "grasp_held_of_eligible": a["held"] / a["eligible"].clamp(min=1.0),
            "grasp_force_mean_N": a["force"] / a["held"].clamp(min=1.0),
            "grasp_at_cap_frac": a["cap"] / a["held"].clamp(min=1.0),
            "grasp_slips_per_held": a["breaks"] / a["held"].clamp(min=1.0),
            "grasp_goal_held_frac": a["goal_held"] / a["goal_tile"].clamp(min=1.0),
            "grasp_goal_slips_per_held": a["goal_breaks"] / a["goal_held"].clamp(min=1.0),
        }
        for v in a.values():
            v.zero_()
        return out


# ------------------------------------------------------------------------------------------------
# policy grasp: the policy closes / opens every hand itself (two action entries), the hold follows the geometry only (no reference label)


@dataclass(kw_only=True)
class PolicyGraspCfg(GraspCfg):
    """The policy's own grasp (``ACP_GRASP=policy``, default since 2026-12-04): the force grasp of :class:`GraspCfg` (spring, ``max_force``, ``break_dist``,
    slip cooldown), but WHEN a hand holds is the policy's choice, not the reference label's, and the bar is any bar of the clip's terrain (Stage 3 goal
    envs: of the tile). Two more action entries (``GraspCommandAction``, after the joints: left, right; > 0 = close), the observation ``grip_state``
    (per hand: held, the vector grip point -> nearest bar surface point in the estimated pelvis yaw frame within ``obs_range``), the reward
    ``track_grasp`` (held = reference hand on a bar) and the world-model context of the hold (``rl/acp/grip.py``, the same rule in imagination).

    Once per env step (``PolicyGrasp.prepare``, :func:`policy_grip_rule`): a hand whose command is "open" lets go (clean, no cooldown); a hand whose
    command is "close" and that holds nothing engages the nearest bar when the grip point is within r_hand + ``engage_dist`` of its surface and
    slower than ``engage_speed`` (not within ``regrasp_delay_s`` of a slip). Every physics substep (``PolicyGrasp.apply``): the spring force of the
    holding hands, a hand pulled more than ``break_dist`` off its anchor slips (cooldown ``regrasp_delay_s``, counted in env steps). The label fields
    of :class:`GraspCfg` (``bar_select``, ``label_bar_tol``) only feed the statistics and the reward (which hand-frames the reference holds a bar)."""

    obs_range: float = 0.20
    """The observed vector to the nearest bar is zero when the grip point is further than this from the bar surface [m]."""
    obs_noise: float = 0.02
    """Uniform noise half-width of the observed bar vector (only where it is given) [m]."""
    goal_bar_types: tuple[str, ...] = ("ladder",)
    soft: bool = True
    """Grip strength (default since 2026-12-04; ``ACP_GRASP_SOFT=0``: the 0 / 1 close / open of 4078904). The grip action sets the strength
    g = sigmoid(a / ``grip_tau``) in (0, 1) of a hand; the whole spring-damper, its cap included, is scaled by g (stiffness g k, damping g c, cap g
    ``max_force``), so the force, the world-model context and the rewards are smooth in the action and the imagination's gradient reaches it. A hand
    attaches (anchor) whenever it comes within the engage range of a bar slower than ``engage_speed`` (not in the slip cooldown), whatever g;
    while g < ``loose_grip`` its anchor follows the hand (re-placed on the nearest bar every env step, released cleanly out of range); a hand at
    g >= ``loose_grip`` keeps its anchor until it slips (``break_dist``: with g < 1 the hand holds at most g ``max_force``)."""
    grip_tau: float = 0.5
    """Temperature of the grip strength (a = +-1.5 tau ~ g = 0.05 / 0.95; ``ACP_GRIP_TAU``)."""
    loose_grip: float = 0.1
    """Below this grip strength the anchor follows the hand (see ``soft``)."""
    effort_weight: float = -0.5
    """Weight of the reward ``grip_effort`` = mean over the hands of (attached g)^2 (the grip force spent; ``ACP_GRIP_EFFORT``; soft only)."""


def grip_strength(cfg, command: torch.Tensor) -> torch.Tensor:
    """Grip strength g (N, H) of the grip actions: sigmoid(a / ``grip_tau``) (``PolicyGraspCfg.soft``), else 1[a > 0] (the 0 / 1 grasp)."""
    if getattr(cfg, "soft", False):
        return torch.sigmoid(command / cfg.grip_tau)
    return (command > 0).to(command.dtype)


def nearest_bar(p: torch.Tensor, cand: torch.Tensor, origin: torch.Tensor, center, rot, half, kind):
    """The nearest of the candidate bars ``cand`` (N, K) (-1 padding; the bar tables ``center`` / ``rot`` / ``half`` / ``kind`` in the frame of ``origin``
    (N, 3)) to the grip points ``p`` (N, H, 3): bar id (N, H) (-1 without a candidate), its closest surface point, outward normal (N, H, 3) and the signed
    distance (N, H) (inf without a candidate)."""
    idx = cand.clamp(min=0)
    pick = lambda x: x[idx].unsqueeze(1)  # noqa: E731  (N, 1, K, ...)
    q, n, d = bar_closest(p.unsqueeze(2), pick(center) + origin[:, None, None], pick(rot), pick(half), pick(kind))  # (N, H, K, ...)
    d = torch.where((cand >= 0).unsqueeze(1), d, torch.full_like(d, float("inf")))
    k = d.argmin(-1, keepdim=True)  # (N, H, 1)
    bar = torch.gather(cand.unsqueeze(1).expand(-1, p.shape[1], -1), 2, k).squeeze(-1)
    q = torch.gather(q, 2, k.unsqueeze(-1).expand(-1, -1, 1, 3)).squeeze(2)
    n = torch.gather(n, 2, k.unsqueeze(-1).expand(-1, -1, 1, 3)).squeeze(2)
    d = torch.gather(d, 2, k).squeeze(-1)
    return torch.where(torch.isfinite(d), bar, torch.full_like(bar, -1)), q, n, d


def policy_grip_rule(cfg: PolicyGraspCfg, r_hand: torch.Tensor, command: torch.Tensor, held, anchor, bar, cooldown, v, near, q, n, d):
    """One env step of the policy grasp (the simulation, ``PolicyGrasp.prepare``, and the imagination, ``rl/acp/grip.py``, both call it).
    ``command`` (N, H) the grip action (> 0: close), ``held`` (N, H) bool / ``anchor`` (N, H, 3) / ``bar`` (N, H) / ``cooldown`` (N, H) env steps: the hold
    before the step, ``v`` (N, H, 3) the grip point velocity, ``near`` / ``q`` / ``n`` / ``d``: :func:`nearest_bar` of the grip points. Returns the hold
    of the step (held, anchor, bar, cooldown) and the hands that engaged. ``cfg.soft``: ``held`` = attached (the force is scaled by the grip strength,
    :func:`grip_strength`), every hand in reach attaches, a loose hand (g < ``loose_grip``) re-anchors in reach and is released out of it."""
    reach = (near >= 0) & (d <= r_hand + cfg.engage_dist) & (v.norm(dim=-1) <= cfg.engage_speed)
    new_anchor = q + n * (r_hand - cfg.press).unsqueeze(-1)
    if getattr(cfg, "soft", False):
        loose = grip_strength(cfg, command) < cfg.loose_grip
        held = held & ~(loose & ~reach)  # a loose hand out of reach: a clean release
        moved = held & loose  # (in reach) its anchor follows the hand
        can = ~held & reach & (cooldown <= 0)
        put = can | moved
        anchor = torch.where(put.unsqueeze(-1), new_anchor, anchor)
        bar = torch.where(put, near, torch.where(held, bar, torch.full_like(bar, -1)))
        return held | can, anchor, bar, (cooldown - 1).clamp(min=0), can
    close = command > 0
    held = held & close  # "open": a clean release
    can = close & ~held & (cooldown <= 0) & reach
    anchor = torch.where(can.unsqueeze(-1), new_anchor, anchor)
    bar = torch.where(can, near, torch.where(held, bar, torch.full_like(bar, -1)))
    return held | can, anchor, bar, (cooldown - 1).clamp(min=0), can


def grip_slip(cfg: GraspCfg, held: torch.Tensor, anchor: torch.Tensor, p: torch.Tensor, cooldown: torch.Tensor, delay: int):
    """A holding hand pulled more than ``break_dist`` from its anchor slips: (held, cooldown (= ``delay`` after a slip), slipped)."""
    broke = held & ((anchor - p).norm(dim=-1) > cfg.break_dist)
    return held & ~broke, torch.where(broke, torch.full_like(cooldown, delay), cooldown), broke


def grip_observation(cfg: PolicyGraspCfg, held: torch.Tensor, p: torch.Tensor, q: torch.Tensor, d: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """``grip_state`` (N, 2 + 2 * 3), noise-free: per hand held (0 / 1), then per hand the vector grip point -> closest surface point of the nearest bar
    rotated into the yaw frame ``yaw`` (N,) (the estimated pelvis heading), zero beyond ``obs_range`` of the surface."""
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    e = q - p
    vec = torch.stack((c * e[..., 0] + s * e[..., 1], -s * e[..., 0] + c * e[..., 1], e[..., 2]), -1)
    vec = vec * (d <= cfg.obs_range).unsqueeze(-1).to(vec.dtype)
    return torch.cat((held.to(p.dtype), vec.flatten(1)), -1)


def grip_obs_noise(cfg: PolicyGraspCfg, obs: torch.Tensor) -> torch.Tensor:
    """Uniform ``obs_noise`` on the given bar vectors of a ``grip_state`` (the held flags and the zero vectors stay exact)."""
    vec = obs[:, 2:].view(-1, 2, 3)
    given = (vec != 0).any(-1, keepdim=True).to(obs.dtype)
    return torch.cat((obs[:, :2], (vec + cfg.obs_noise * (2 * torch.rand_like(vec) - 1) * given).flatten(1)), -1)


class PolicyGrasp(HandGrasp):
    """The policy grasp of a live ACP env (``cfg.grasp`` a :class:`PolicyGraspCfg`). ``core.held`` / ``anchor`` / ``bar`` / ``force`` as the force grasp, the
    hold rule of :func:`policy_grip_rule` once per env step (``prepare``), the spring and the slip every substep (``apply``); ``core.cooldown`` counts env
    steps. ``bar_id`` (statistics, replay records): the bar the reference label holds (-1: none), as before; ``step_held`` / ``step_anchor``: the hold of
    the current step after ``prepare`` (the world model's context of the transition), ``pre_held`` / ``pre_anchor`` / ``pre_cooldown``: before it."""

    def __init__(self, cfg: PolicyGraspCfg, env):
        super().__init__(cfg, env)
        N = env.num_envs
        self.delay_steps = max(0, int(round(cfg.regrasp_delay_s / env.step_dt)))
        self.r_hand_d = self.r_hand.to(self.device).float()
        self.cand_origin = torch.zeros(N, 3, device=self.device)
        self.step_held = torch.zeros(N, 2, dtype=torch.bool, device=self.device)
        self.step_anchor = torch.zeros(N, 2, 3, device=self.device)
        self.pre_held, self.pre_anchor = self.step_held.clone(), self.step_anchor.clone()
        self.pre_cooldown = torch.zeros(N, 2, dtype=torch.long, device=self.device)
        self.command = torch.zeros(N, 2, device=self.device)
        self.g = torch.zeros(N, 2, device=self.device)  # grip strength of the step's command (``grip_strength``)
        self.step_acc.update({k: torch.zeros((), device=self.device) for k in ("held_any", "held_free", "closed_cmd", "attached", "g_attached")})
        self.ep.update({k: torch.zeros(N, 2, device=self.device) for k in ("held_any", "held_free", "attached")})
        mode = f"grip strength g = sigmoid(a / {cfg.grip_tau}), loose < {cfg.loose_grip}, effort weight {cfg.effort_weight}" if cfg.soft else "close / open (a > 0)"
        print(f"[grasp] policy grasp: the policy grips with the hands (grip actions: {mode}), engage {cfg.engage_dist * 100:.1f} cm at < {cfg.engage_speed} m/s, "
              f"slip cooldown {self.delay_steps} steps, observed bar range {cfg.obs_range} m", flush=True)

    def candidates(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The bars every env can hold (N, K) (-1 padding) and the frame origin of their tables (N, 3): the terrain bars of the env's clip (reference envs) or
        of its arena tile (Stage 3 goal envs, world frame)."""
        cmd = self.cmd
        row = self.clip_row[cmd.motion_ids]
        cand = self.clip_bars[row.clamp(min=0)]
        cand = torch.where((row >= 0).unsqueeze(-1), cand, torch.full_like(cand, -1))
        origin = cmd.motion_buffer._get_motion_based_origin(cmd.motion_reference.env_origins, cmd.motion_reference.ALL_INDICES)
        if self.goal is not None and hasattr(self.goal, "is_goal"):
            is_goal = self.goal.is_goal
            if self.goal_tile_bars is not None:
                tile = self.goal_tile_bars[self.goal.tile_id]
                K = max(cand.shape[1], tile.shape[1])
                pad = lambda x: torch.cat((x, torch.full((x.shape[0], K - x.shape[1]), -1, dtype=x.dtype, device=x.device)), 1)  # noqa: E731
                cand = torch.where(is_goal.unsqueeze(-1), pad(tile), pad(cand))
            else:
                cand = torch.where(is_goal.unsqueeze(-1), torch.full_like(cand, -1), cand)
            origin = torch.where(is_goal.unsqueeze(-1), torch.zeros_like(origin), origin)
        return cand, origin

    def label(self) -> torch.Tensor:
        """(N, 2) the reference hand holds a bar at the current reference frame (``track_grasp``; False on the goal envs and the clips without bars)."""
        cmd = self.cmd
        row = self.clip_row[cmd.motion_ids]
        frame = cmd.frame_index.clamp(max=self.table.shape[1] - 1)
        on = (self.table[row.clamp(min=0), frame] >= 0) & (row >= 0).unsqueeze(-1)
        if self.goal is not None and hasattr(self.goal, "is_goal"):
            on = on & ~self.goal.is_goal.unsqueeze(-1)
        return on

    @torch.no_grad()
    def prepare(self) -> None:
        cfg, core = self.cfg, self.core
        cmd = self.cmd
        row = self.clip_row[cmd.motion_ids]
        frame = cmd.frame_index.clamp(max=self.table.shape[1] - 1)
        label_bar = torch.where((row >= 0).unsqueeze(-1), self.table[row.clamp(min=0), frame], torch.full_like(self.bar_id, -1))
        cand, origin = self.candidates()
        p, v, _ = self._grip_points()
        near, q, n, d = nearest_bar(p, cand, origin, self.bar_center, self.bar_rot, self.bar_half, self.bar_kind)
        if self.goal is not None and hasattr(self.goal, "is_goal"):  # statistics: a goal env on a tile with bars counts as eligible
            label_bar = torch.where(self.goal.is_goal.unsqueeze(-1), torch.where(near >= 0, near, torch.full_like(near, -1)), label_bar)
        self.pre_held, self.pre_anchor, self.pre_cooldown = core.held.clone(), core.anchor.clone(), core.cooldown.clone()
        self.command = self.env.action_manager.get_term("grip").raw_action.clone()
        self.g = grip_strength(cfg, self.command)
        held, anchor, bar, cooldown, engaged = policy_grip_rule(cfg, self.r_hand_d, self.command, core.held, core.anchor, core.bar, core.cooldown, v, near, q, n, d)
        core.held, core.anchor, core.bar, core.cooldown, core.engaged = held, anchor, bar, cooldown, engaged
        self.step_held, self.step_anchor = held.clone(), anchor.clone()
        self.bar_id = label_bar  # (the reference label: statistics and replay records)
        self.origin = origin
        self.cand_origin = origin

    @torch.no_grad()
    def apply(self) -> None:
        cfg, core = self.cfg, self.core
        data = self.robot.data
        p, v, _ = self._grip_points()
        dt = core.dt
        p = p + v * dt  # one substep ahead, as the force grasp
        com = data.body_com_pos_w[:, self.body_ids] + data.body_com_lin_vel_w[:, self.body_ids] * dt
        core.held, core.cooldown, core.broke = grip_slip(cfg, core.held, core.anchor, p, core.cooldown, self.delay_steps)
        e = core.anchor - p
        core.stretch = e.norm(dim=-1)
        f = cfg.stiffness * e - cfg.damping * v
        f = f * torch.clamp(cfg.max_force / f.norm(dim=-1, keepdim=True).clamp(min=1e-9), max=1.0)
        core.force = f * (core.held.float() * self.g).unsqueeze(-1)  # (the 0 / 1 grasp: g = 1 on every holding hand)
        core.bar = torch.where(core.held, core.bar, torch.full_like(core.bar, -1))
        xfrc = self.env.sim.data.xfrc_applied
        xfrc[:, self.global_body_ids, 0:3] = core.force
        xfrc[:, self.global_body_ids, 3:6] = torch.cross(p - com, core.force, dim=-1)
        self.grip_pos = p
        ep, acc = self.ep, self.step_acc
        is_goal = self.goal.is_goal.unsqueeze(-1) if self.goal is not None and hasattr(self.goal, "is_goal") else torch.zeros_like(core.held)
        ref, gl = (~is_goal).float(), is_goal.float()
        tile = (self.bar_id >= 0).float()
        elig = tile * ref
        attached = core.held.float()
        heldf = attached * self.g  # the hold of a hand: attached x grip strength (the 0 / 1 grasp: held)
        held = heldf * elig  # a hold while the reference holds a bar
        free = heldf * (1.0 - tile) * ref  # a hold while the reference does not
        fn = core.force.norm(dim=-1) * ref
        broke = core.broke.float()
        ep["eligible"] += elig
        ep["held"] += held
        ep["held_any"] += heldf * ref
        ep["held_free"] += free
        ep["force"] += fn
        ep["attached"] += attached * ref
        ep["breaks"] += broke * ref
        ep["engages"] += core.engaged.float() * ref
        ep["goal_tile"] += tile * gl
        ep["goal_held"] += heldf * gl
        ep["goal_breaks"] += broke * gl
        core.engaged = torch.zeros_like(core.engaged)  # (counted once per step)
        acc["eligible"] += elig.sum()
        acc["held"] += held.sum()
        acc["held_any"] += (heldf * ref).sum()
        acc["held_free"] += free.sum()
        acc["closed_cmd"] += ((self.command > 0).float() * ref).sum()
        acc["attached"] += (attached * ref).sum()
        acc["g_attached"] += (heldf * ref).sum()
        acc["force"] += fn.sum()
        at_cap = core.held & (fn >= 0.99 * cfg.max_force * self.g)
        acc["cap"] += (at_cap.float() * ref).sum()
        acc["breaks"] += (broke * ref).sum()
        acc["n"] += ref.expand_as(elig).sum()
        acc["goal_tile"] += (tile * gl).sum()
        acc["goal_held"] += (heldf * gl).sum()
        acc["goal_breaks"] += (broke * gl).sum()

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        ep = self.ep
        log = {}
        if len(env_ids) > 0:
            n = ep["held_any"][env_ids].sum().clamp(min=1.0)
            log["Grasp/held_when_ref_free"] = ep["held_free"][env_ids].sum() / n
            attached = ep["attached"][env_ids].sum().clamp(min=1.0)
            log["Grasp/mean_force_held"] = ep["force"][env_ids].sum() / attached
        log = {**super().reset(env_ids), **log}
        self.core.anchor[env_ids] = 0.0
        return log

    def pop_step_stats(self) -> dict[str, torch.Tensor]:
        """``HandGrasp.pop_step_stats`` (eligible = the reference holds a bar) plus: the share of the holds while the reference holds nothing
        (``grasp_held_when_ref_free``), the share of the hand-steps the policy commands "close" (g > 0.5, ``grasp_close_cmd_frac``), the share of the hand-steps
        attached to a bar (``grasp_attached_frac``) and the mean grip strength of the attached hands (``grasp_g_attached``). The hold statistics weight every
        hand-substep by attached x g. Force, saturation and slips use the number of attached reference hand-substeps,
        with saturation measured against each hand's scaled cap."""
        a = self.step_acc
        extra = {"grasp_held_when_ref_free": a["held_free"] / a["held_any"].clamp(min=1.0), "grasp_close_cmd_frac": a["closed_cmd"] / a["n"].clamp(min=1.0),
                 "grasp_attached_frac": a["attached"] / a["n"].clamp(min=1.0), "grasp_g_attached": a["g_attached"] / a["attached"].clamp(min=1.0)}
        attached = a["attached"].clamp(min=1.0)
        extra.update(
            grasp_force_mean_N=a["force"] / attached,
            grasp_at_cap_frac=a["cap"] / attached,
            grasp_slips_per_held=a["breaks"] / attached,
        )
        out = super().pop_step_stats()
        out.update({k: v.clone() for k, v in extra.items()})
        return out

    @torch.no_grad()
    def observation(self) -> torch.Tensor:
        """``grip_state`` of the current state (noise-free, (N, 8)): the held flags and the bar vectors in the estimated pelvis yaw frame."""
        from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat

        cand, origin = self.candidates()
        p, _, _ = self._grip_points()
        _, q, _, d = nearest_bar(p, cand, origin, self.bar_center, self.bar_rot, self.bar_half, self.bar_kind)
        yaw = yaw_of_quat(self.env.scene["height_scanner"].estimated_quat_w)
        return grip_observation(self.cfg, self.core.held, p, q, d, yaw)


@dataclass(kw_only=True)
class GraspCommandActionCfg(ActionTermCfg):
    """The two grip actions of the policy grasp (left, right hand; > 0 = close), after the joint actions. They drive no actuator: ``PolicyGrasp.prepare``
    reads them (``raw_action``)."""

    entity_name: str = "robot"

    def build(self, env):
        return GraspCommandAction(self, env)


class GraspCommandAction(ActionTerm):
    """Action term of :class:`GraspCommandActionCfg`: stores the two raw grip actions."""

    def __init__(self, cfg: GraspCommandActionCfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(env.num_envs, 2, device=env.device)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions

    def apply_actions(self) -> None:
        pass

    def reset(self, env_ids=None) -> dict:
        self._raw[slice(None) if env_ids is None else env_ids] = 0.0
        return {}


def apply_policy_grasp(cfg, stage3: bool = False) -> None:
    """Add the policy grasp to an RP1 ACP env cfg whose ``grasp`` is a :class:`PolicyGraspCfg`: the action term ``grip`` (after ``joint_pos``), the policy
    observation ``grip_state`` (after the goal command), the reward ``track_grasp`` (weight of ``track_contact_target``; Stage 3: masked to the
    reference envs with weight 0, as the other reference-contact terms) and, with the grip strength (``soft``), the reward ``grip_effort``
    (``effort_weight``, all envs). Idempotent (tyro rebuilds the cfg)."""
    from mjlab.managers import ObservationTermCfg
    from mjlab.managers import RewardTermCfg

    import instinct_mj.tasks.acp.mdp as acp_mdp

    cfg.actions["grip"] = GraspCommandActionCfg()
    cfg.observations["policy"].terms["grip_state"] = ObservationTermCfg(func=acp_mdp.grip_state, params={"noise": cfg.grasp.obs_noise})
    rewards = cfg.rewards["rewards"] if "rewards" in cfg.rewards and isinstance(cfg.rewards["rewards"], dict) else cfg.rewards
    ref = rewards["track_contact_target"]
    if stage3:
        from instinct_mj.tasks.acp.mdp import goal as goal_mdp

        rewards["track_grasp"] = RewardTermCfg(func=goal_mdp.track_grasp_ref, weight=0.0, params={})
    else:
        rewards["track_grasp"] = RewardTermCfg(func=acp_mdp.track_grasp, weight=ref.weight, params={})
    if cfg.grasp.soft:  # the grip force spent (all envs: a regularizer, as action_rate)
        rewards["grip_effort"] = RewardTermCfg(func=acp_mdp.grip_effort, weight=cfg.grasp.effort_weight, params={})
    else:
        rewards.pop("grip_effort", None)


# ------------------------------------------------------------------------------------------------
# finger grasp: the DH116S hands (RP1 + DH116S, scripts/acp/build_rp1_dh116s.py) welded to the wrist links, one open / close command per hand

HAND_MOUNT = {  # pose of the DH116S base in the 24-DoF ``*_wrist_link`` frame (URDF chain wrist yaw = pitch = 0 -> hand_attach), pos + quat (w, x, y, z)
    "left": ((0.18114, 0.0016, -0.00537), (0.0, 0.707107, 0.0, 0.707107)),
    "right": ((0.18114, -0.0016, -0.00537), (0.0, 0.707107, 0.0, 0.707107)),
}
GRIP_CENTER_BASE = {"left": (0.0, 0.02133, 0.0725), "right": (0.0, -0.02132, 0.0725)}
"""Grip centre in the hand-base frame for a 2 cm bar (grip_spec_dh116s.yaml; = [0.2536, -+0.0197, -0.0054] in the wrist_link frame)."""


@dataclass(kw_only=True)
class FingerGraspCfg(GraspCfg):
    """The finger grasp (``FingerGrasp``): the DH116S hands as entities ``left_hand`` / ``right_hand`` welded to the wrist links at ``HAND_MOUNT``; every hand
    closes (u: 0 -> 1, the five flexion joints to 1.40 u rad) when it touches the bar its reference label holds near the grip centre and opens when the
    reference releases. The fields of ``GraspCfg`` used: the hand label columns, clip pattern, bar / label tolerances, command names, ``hand_links`` (the
    wrist links the hands are welded to)."""

    goal_bar_types: tuple[str, ...] = ()
    """No finger grasp in the goal envs (the close / open follow the reference label)."""
    hand_entities: tuple[str, str] = ("left_hand", "right_hand")
    flexion_joints: tuple[str, ...] = (r".*_finger(12|21|31|41|51)$",)
    closed_angle: float = 1.40
    trigger_dist: float = 0.15
    """Close only when the grip centre is within this of the bar axis [m] (the label's "on" distance of the grip spec) ...

    0.15, not the grip spec's ~0.01: the ladder reference motion's hand IK was pinned to the 24-DoF wrist capsule, not the DH116S grip centre, which
    sits ~18 cm further out (``HAND_MOUNT``). ``scripts/acp/hand_reach_check.py``-style measurement on the 43 ladder_v2 clips: of the frames the
    reference labels a hand as gripping, the grip centre's distance to the nearest rung axis is <= 1 cm on 0 % of them, <= 8 cm on ~22 %, <= 15 cm on
    ~55 % (then flat out to 50 cm -- the remaining ~45 % are frames the label doesn't correspond to a nearby rung at all, e.g. the walk-up before the
    first grab). 0.15 catches the plateau without papering over that second group. Interim: unblocks training against the existing reference; the
    real fix is to re-pin the ladder IK to the grip centre so the label and the trigger agree (tracked, not done)."""
    trigger_force: float = 5.0
    """... and the hand (palm / fingers) presses the terrain with more than this [N] ..."""
    trigger_substeps: int = 2
    """... for this many consecutive physics substeps."""
    close_time: float = 0.5
    """Time of a full close (u 0 -> 1) [s]."""
    open_time: float = 0.3
    open_lead_s: float = 0.0
    """Open this long before the reference label turns off [s] (>= 0)."""
    hold_when_loaded: bool = False
    """Optional (default off): postpone the opening while the hand carries more than ``hold_force`` [N], at most ``hold_max_s``."""
    hold_force: float = 100.0
    hold_max_s: float = 0.3
    finger_kp: float = 50.0
    finger_kd: float = 0.1
    finger_torque: float = 5.0
    """Torque limit of every flexion actuator [N m]. High-gain / near-rigid on purpose (not the DH116S hardware limit of ~0.6 N m, README of the
    grip spec): once closed the grip is meant to hold regardless of load (binary grasp), not to reproduce the real hand's grip-force ceiling."""
    weld_solref: tuple[float, float] = (0.01, 1.0)
    obs_release_horizon: float = 1.5
    """The observed time to the reference release is capped at this [s]."""


def grasp_state_table(cfg, cmd, hold_table: torch.Tensor, clip_row: torch.Tensor) -> torch.Tensor:
    """(motions, frames, 2, 2) per sidecar frame and hand: [reference holds a bar (0 / 1), time until it releases [s] (0 when not holding, capped)]."""
    M, T = cmd.table_flag.shape[:2]
    out = torch.zeros(M, T, 2, 2)
    hold_all = (hold_table >= 0).cpu()
    for m in range(M):
        r = int(clip_row[m])
        if r < 0:
            continue
        n = int(cmd.table_num_frames[m])
        hold = hold_all[r, :n].float()  # (n, 2)
        fps = float(cmd.table_fps[m])
        left = torch.zeros(n, 2)
        run = torch.zeros(2)
        for t in range(n - 1, -1, -1):  # frames until the hold ends
            run = (run + 1) * hold[t]
            left[t] = run
        out[m, :n, :, 0] = hold
        out[m, :n, :, 1] = torch.clamp(left / fps, max=cfg.obs_release_horizon)
    return out.to(cmd.device)


class FingerGrasp(HandGrasp):
    """The finger grasp of a live ACP env (``cfg.grasp`` a ``FingerGraspCfg``). Per physics substep (before the actuators are written): the grip centre of
    every hand, the close trigger / release, the command u ramp and the flexion joint targets 1.40 u of the hand entities. ``core.held`` = closed (logs /
    replay), ``core.force`` = the hand's terrain contact force, ``core.anchor`` = the point of the held bar's axis next to the grip centre."""

    def __init__(self, cfg: FingerGraspCfg, env):
        super().__init__(cfg, env)  # the hold tables, bars, statistics, ``core`` (its state is overwritten here)
        self.hands = [env.scene[n] for n in cfg.hand_entities]
        # torch.Tensor, not the plain list find_joints() returns: Entity.set_joint_position_target's _outer_index only broadcasts
        # [env_ids, joint_ids] into an outer product (env_ids[:, None]) when both args are tensors; passed a list, env_ids (a per-reset
        # subset) and joint_ids pair up elementwise instead and mismatch in shape (reset()/snap_hands(), the only caller that passes both).
        self.finger_ids = [torch.as_tensor(h.find_joints(list(cfg.flexion_joints))[0], device=self.device) for h in self.hands]
        dev = self.device
        N = env.num_envs
        self.mount_pos = torch.tensor([HAND_MOUNT[s][0] for s in ("left", "right")], device=dev)
        self.mount_quat = torch.tensor([HAND_MOUNT[s][1] for s in ("left", "right")], device=dev)
        self.grip_center = torch.tensor([GRIP_CENTER_BASE[s] for s in ("left", "right")], device=dev)
        self.sensors = [env.scene[f"acp_{s}_hand_contact"] for s in ("left", "right")]
        self.u = torch.zeros(N, 2, device=dev)
        self.closed = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.count = torch.zeros(N, 2, dtype=torch.long, device=dev)
        self.hold_t = torch.zeros(N, 2, device=dev)
        self.release_s = torch.zeros(N, 2, device=dev)
        self.hand_force = torch.zeros(N, 2, 3, device=dev)
        self.axis_dist = torch.full((N, 2), 9.0, device=dev)
        self.finger_q = torch.zeros(N, 2, device=dev)
        self.cmd.table_grasp = grasp_state_table(cfg, self.cmd, self.table, self.clip_row)  # the policy observation (env term and imagination)
        self.step_acc.update({k: torch.zeros((), device=dev) for k in ("closed", "triggers", "u")})
        self.ep.update({k: torch.zeros(N, 2, device=dev) for k in ("closed", "triggers")})

    def prepare(self) -> None:
        super().prepare()
        cmd = self.cmd
        self.release_s = cmd.table_grasp[cmd.motion_ids, cmd.frame_index][..., 1]

    @torch.no_grad()
    def apply(self) -> None:
        from mjlab.utils.lab_api.math import quat_apply

        cfg, dt = self.cfg, self.env.physics_dt
        pos = torch.stack([h.data.root_link_pos_w for h in self.hands], 1)  # (N, 2, 3)
        quat = torch.stack([h.data.root_link_quat_w for h in self.hands], 1)
        p = pos + quat_apply(quat, self.grip_center.expand_as(pos))
        idx = self.bar_id.clamp(min=0)
        c, R, half = self.bar_center[idx] + self.origin.unsqueeze(1), self.bar_rot[idx], self.bar_half[idx]
        pl = torch.einsum("...ji,...j->...i", R, p - c)
        dist = torch.where(pl[..., 2].abs() <= half[..., 2], pl[..., :2].norm(dim=-1), torch.full_like(pl[..., 0], 9.0))
        force = torch.stack([s.data.force[:, 0] for s in self.sensors], 1)  # (N, 2, 3) net terrain force on the hand
        fn = force.norm(dim=-1)
        elig = self.bar_id >= 0
        near = elig & (dist <= cfg.trigger_dist) & (fn > cfg.trigger_force)
        self.count = torch.where(near, self.count + 1, torch.zeros_like(self.count))
        trig = ~self.closed & (self.count >= cfg.trigger_substeps)
        release = self.closed & (~elig | (self.release_s <= max(cfg.open_lead_s, 0.0)) | (self.bar_id != self.core.bar))
        if cfg.hold_when_loaded:
            keep = release & elig & (fn > cfg.hold_force) & (self.hold_t < cfg.hold_max_s)
            self.hold_t = torch.where(keep, self.hold_t + dt, torch.zeros_like(self.hold_t))
            release = release & ~keep
        self.closed = (self.closed | trig) & ~release
        self.core.bar = torch.where(trig, self.bar_id, torch.where(self.closed, self.core.bar, torch.full_like(self.core.bar, -1)))
        self.u = self.u + torch.clamp(self.closed.float() - self.u, -dt / cfg.open_time, dt / cfg.close_time)
        for k, h in enumerate(self.hands):
            h.set_joint_position_target((cfg.closed_angle * self.u[:, k]).unsqueeze(-1).expand(-1, len(self.finger_ids[k])), joint_ids=self.finger_ids[k])
            self.finger_q[:, k] = h.data.joint_pos[:, self.finger_ids[k]].mean(-1) / cfg.closed_angle
        # logs / replay
        self.core.held, self.core.force, self.core.engaged = self.closed, force, trig
        self.core.anchor = c + torch.einsum("...ij,...j->...i", R, torch.cat((torch.zeros_like(pl[..., :2]), pl[..., 2:3].clamp(-half[..., 2:3], half[..., 2:3])), -1))
        self.grip_pos, self.hand_force, self.axis_dist = p, force, dist
        ep, acc = self.ep, self.step_acc
        ef, cl = elig.float(), self.closed.float()
        ep["eligible"] += ef
        ep["held"] += cl * ef
        ep["closed"] += cl
        ep["force"] += fn * cl
        ep["triggers"] += trig.float()
        ep["engages"] += trig.float()
        acc["eligible"] += ef.sum()
        acc["held"] += (cl * ef).sum()
        acc["closed"] += cl.sum()
        acc["force"] += (fn * cl).sum()
        acc["triggers"] += trig.float().sum()
        acc["u"] += self.u.sum()
        acc["n"] += ef.numel()

    @torch.no_grad()
    def snap_hands(self, env_ids: torch.Tensor) -> None:
        """Put the hands of ``env_ids`` on their wrists (the weld pose), open, at the wrist velocity (needs fresh kinematics of the robot)."""
        from mjlab.utils.lab_api.math import quat_apply, quat_mul

        data = self.robot.data
        for k, h in enumerate(self.hands):
            b = self.body_ids[k]
            wp, wq = data.body_link_pos_w[env_ids, b], data.body_link_quat_w[env_ids, b]
            wv, ww = data.body_link_lin_vel_w[env_ids, b], data.body_link_ang_vel_w[env_ids, b]
            off = quat_apply(wq, self.mount_pos[k].expand_as(wp))
            hq = quat_mul(wq, self.mount_quat[k].expand_as(wq))
            h.write_root_link_pose_to_sim(torch.cat((wp + off, hq), -1), env_ids=env_ids)
            h.write_root_link_velocity_to_sim(torch.cat((wv + torch.cross(ww, off, dim=-1), ww), -1), env_ids=env_ids)
            q0 = h.data.default_joint_pos[env_ids]
            h.write_joint_state_to_sim(q0, torch.zeros_like(q0), env_ids=env_ids)
            h.set_joint_position_target(torch.zeros(len(env_ids), len(self.finger_ids[k]), device=self.device), joint_ids=self.finger_ids[k], env_ids=env_ids)

    def _clear(self, env_ids: torch.Tensor) -> None:
        self.u[env_ids] = 0.0
        self.closed[env_ids] = False
        self.count[env_ids] = 0
        self.hold_t[env_ids] = 0.0
        self.core.reset(env_ids)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        ep = self.ep
        log = {}
        if len(env_ids) > 0:
            log = {"Grasp/closed_of_eligible": ep["held"][env_ids].sum() / ep["eligible"][env_ids].sum().clamp(min=1.0),
                   "Grasp/mean_force_closed": ep["force"][env_ids].sum() / ep["closed"][env_ids].sum().clamp(min=1.0),
                   "Grasp/closes_per_episode": ep["triggers"][env_ids].sum(-1).mean()}
        for v in ep.values():
            v[env_ids] = 0.0
        self._clear(env_ids)
        self.env.sim.forward()
        self.snap_hands(env_ids)
        self.env.sim.forward()
        return log

    def release(self, env_ids: torch.Tensor) -> None:
        self._clear(env_ids)
        self.snap_hands(env_ids)
        self.env.sim.forward()

    def pop_step_stats(self) -> dict[str, torch.Tensor]:
        a = self.step_acc
        out = {"grasp_eligible_frac": a["eligible"] / a["n"].clamp(min=1.0), "grasp_held_of_eligible": a["held"] / a["eligible"].clamp(min=1.0),
               "grasp_closed_frac": a["closed"] / a["n"].clamp(min=1.0), "grasp_force_mean_N": a["force"] / a["closed"].clamp(min=1.0),
               "grasp_closes_per_1k_substeps": 1000 * a["triggers"] / a["n"].clamp(min=1.0), "grasp_u_mean": a["u"] / a["n"].clamp(min=1.0),
               "grasp_at_cap_frac": torch.zeros((), device=self.device), "grasp_slips_per_held": torch.zeros((), device=self.device)}
        for v in a.values():
            v.zero_()
        return out

    def contact_flags(self, threshold: float) -> torch.Tensor:
        """(N, 2) the hand entities touch the terrain with |F_z| > threshold over the sensor history (the hand columns of the measured contact)."""
        return torch.stack([s.data.force_history[:, 0, :, 2].abs().amax(-1) > threshold for s in self.sensors], -1)


def apply_finger_grasp(cfg) -> None:
    """Add the DH116S hands to an RP1 ACP env cfg whose ``grasp`` is a ``FingerGraspCfg``: the hand entities (``assets.acp_rp1.get_dh116s_hand_spec``), their
    flexion actuators, the welds to the wrist links (scene spec edit), a terrain contact sensor per hand and the policy observation ``grasp_state``."""
    from functools import partial

    import mujoco
    from mjlab.actuator import BuiltinPdActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.managers import ObservationTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    import instinct_mj.tasks.acp.mdp as acp_mdp
    from instinct_mj.assets.acp_rp1 import get_dh116s_hand_spec

    g: FingerGraspCfg = cfg.grasp
    scene = cfg.scene
    # idempotent: tyro (instinct-train) rebuilds the cfg dataclass from the default, running __post_init__ again on a scene that already has the
    # hands; a second pass would add the hand contact sensors twice ("repeated name ... in sensor") and chain a second weld spec edit
    if any(getattr(s, "name", None) == "acp_left_hand_contact" for s in scene.sensors):
        return
    for side, ent, P in (("left", g.hand_entities[0], "L"), ("right", g.hand_entities[1], "R")):
        scene.entities[ent] = EntityCfg(
            init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
            spec_fn=partial(get_dh116s_hand_spec, side),
            articulation=EntityArticulationInfoCfg(
                actuators=(BuiltinPdActuatorCfg(target_names_expr=tuple(g.flexion_joints), stiffness=g.finger_kp, damping=g.finger_kd, effort_limit=g.finger_torque),),
                soft_joint_pos_limit_factor=1.0,
            ),
        )
        scene.sensors = tuple(scene.sensors) + (ContactSensorCfg(
            name=f"acp_{side}_hand_contact",
            primary=ContactMatch(mode="subtree", pattern=f"{P}_base_link", entity=ent),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",), reduce="netforce", history_length=4,
        ),)  # fmt: skip
    edit = scene.spec_fn

    def spec_fn(spec: mujoco.MjSpec) -> None:
        if edit is not None:
            edit(spec)
        for side, ent, P, wrist in (("left", g.hand_entities[0], "L", g.hand_links[0]), ("right", g.hand_entities[1], "R", g.hand_links[1])):
            e = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1=f"robot/{wrist}", name2=f"{ent}/{P}_base_link", objtype=mujoco.mjtObj.mjOBJ_BODY)
            e.name = f"{side}_hand_weld"
            e.data[:11] = [0.0, 0.0, 0.0, *HAND_MOUNT[side][0], *HAND_MOUNT[side][1], 1.0]
            e.solref = list(g.weld_solref)

    scene.spec_fn = spec_fn
    cfg.observations["policy"].terms["grasp_state"] = ObservationTermCfg(func=acp_mdp.grasp_state, params={"command_name": g.contacts_command})

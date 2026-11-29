"""Hand grasp of the ladder clips: a capped spring-damper between the grip point of a hand and its hold on a ladder bar.

The RP1 hand is one collision capsule (``*_wrist_link``): MuJoCo contacts can only push on a rung, so the climb phases that need the hands to pull
(the second foot leaving the floor, ``videos/ladder_mount_diag``) cannot be held. This module adds the pull of a closed hand as an external force
(``xfrc_applied``) of every physics substep, computed in torch between the CUDA-graph launches of the simulation step (no model change: no actuator,
equality constraint or solver row is added, the G1 / non-ladder clips are untouched; see ``videos/grasp_constraint/DESIGN.md`` for the alternatives).

"Grasping" (what the data has to satisfy, per hand h and env):
  eligible   the reference contact label of hand h (``<clip>.contacts.npz`` ``contact_flag[:, 7 / 8]``) is on at the sidecar frame of the current
             reference time AND its labelled contact point (``contact_pos_w``) lies within ``label_bar_tol`` of the surface of a bar of the clip's terrain
             (``.geoms.yaml``): a rung (cylinder / capsule of radius <= ``bar_max_radius``) or a stile (a box with its two short half sizes <=
             ``bar_max_radius`` and the long one >= ``bar_min_half_length``). Only clips whose motion file stem or group contains ``clip_pattern``; never
             the goal-reaching envs of Stage 3. The bar of the hold is the one the label points at (looked up per frame, no search at run time).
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
    engage_dist: float = 0.04
    """The grip point engages within r_hand + engage_dist of the bar surface [m]."""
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
    break_dist: float = 0.06
    """The hold is lost when the grip point is pulled more than this from the anchor [m] (> max_force / stiffness: only a load above max_force gets there)."""
    regrasp_delay_s: float = 0.2
    """No new hold of a hand for this long after a slip [s]."""
    contacts_command: str = "acp_reference_contacts"
    goal_command: str = "acp_goal"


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
    radial = torch.where((rn > 1e-9).unsqueeze(-1), radial, torch.tensor([1.0, 0.0], device=p.device, dtype=p.dtype).expand_as(radial))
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
        N = env.num_envs
        self.core = GraspCore(cfg, N, 2, self.r_hand, env.physics_dt, self.device)
        self.bar_id = torch.full((N, 2), -1, dtype=torch.long, device=self.device)
        self.origin = torch.zeros(N, 3, device=self.device)
        self.grip_pos = torch.zeros(N, 2, 3, device=self.device)
        # per-episode sums (substeps) for the episode log: eligible, held, force, slips, holds started
        self.ep = {k: torch.zeros(N, 2, device=self.device) for k in ("eligible", "held", "force", "breaks", "engages")}
        self.step_acc = {k: torch.zeros((), device=self.device) for k in ("eligible", "held", "force", "cap", "breaks", "n")}

    def _build_tables(self) -> None:
        mb_cfg = self.cmd.motion_buffer.cfg
        root = os.path.expanduser(mb_cfg.path)
        meta = yaml.safe_load(open(os.path.expanduser(mb_cfg.metadata_yaml)))
        terrains = {t["terrain_id"]: t for t in meta["terrains"]}
        entries = meta["motion_files"]
        bars_of_terrain: dict[int, tuple[int, dict]] = {}
        all_bars, rows, tables = [], [], []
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
            rows.append(stem)
        self.num_bars, self.num_clips = num_bars, len(tables)
        self.clip_row = torch.as_tensor(clip_row, device=self.device)
        T = max((len(t) for t in tables), default=1)
        table = np.full((max(len(tables), 1), T, 2), -1, dtype=np.int64)
        for k, t in enumerate(tables):
            table[k, : len(t)] = t
        self.table = torch.as_tensor(table, device=self.device)
        cat = lambda k, shape: torch.as_tensor(np.concatenate([b[k] for b in all_bars]) if all_bars else np.zeros(shape), device=self.device)  # noqa: E731
        self.bar_center, self.bar_rot = cat("center", (0, 3)).float(), cat("rot", (0, 3, 3)).float()
        self.bar_half, self.bar_kind = cat("half", (0, 3)).float(), cat("kind", (0,)).long()
        labelled = int((self.table >= 0).sum())
        frames = int(sum(len(t) for t in tables))
        print(f"[grasp] {self.num_clips} clips match '{self.cfg.clip_pattern}', {num_bars} bars; hand labels on a bar: {labelled} of {2 * frames} hand-frames; "
              f"max force {self.cfg.max_force:.0f} N, k {self.cfg.stiffness:.0f} N/m, break {self.cfg.break_dist * 100:.1f} cm", flush=True)

    # -- hooks of the env step ------------------------------------------------------------------
    @torch.no_grad()
    def prepare(self) -> None:
        """Once per env step (``process_action``): the bar each hand may hold at the current reference frame and the terrain origin of every env."""
        cmd = self.cmd
        row = self.clip_row[cmd.motion_ids]
        frame = cmd.frame_index.clamp(max=self.table.shape[1] - 1)
        bar = self.table[row.clamp(min=0), frame]
        bar = torch.where((row >= 0).unsqueeze(-1), bar, torch.full_like(bar, -1))
        if self.goal is not None and hasattr(self.goal, "is_goal"):
            bar = torch.where(self.goal.is_goal.unsqueeze(-1), torch.full_like(bar, -1), bar)
        self.bar_id = bar
        buffer = cmd.motion_buffer
        self.origin = buffer._get_motion_based_origin(cmd.motion_reference.env_origins, cmd.motion_reference.ALL_INDICES)

    @torch.no_grad()
    def apply(self) -> None:
        """Before every physics substep (``apply_action``): grip points, hold update, wrench -> ``xfrc_applied`` of the hand bodies."""
        from mjlab.utils.lab_api.math import quat_apply

        data = self.robot.data
        pos = data.body_link_pos_w[:, self.body_ids]
        quat = data.body_link_quat_w[:, self.body_ids]
        lin, ang = data.body_link_lin_vel_w[:, self.body_ids], data.body_link_ang_vel_w[:, self.body_ids]
        off = quat_apply(quat, self.grip_offset.expand_as(pos))
        v = lin + torch.cross(ang, off, dim=-1)
        dt = self.core.dt
        p = pos + off + v * dt  # the kinematics are those of the state before the last substep: one substep ahead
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
        elig = (self.bar_id >= 0).float()
        held = core.held.float()
        fn = core.force.norm(dim=-1)
        ep["eligible"] += elig
        ep["held"] += held
        ep["force"] += fn
        ep["breaks"] += core.broke.float()
        ep["engages"] += core.engaged.float()
        acc["eligible"] += elig.sum()
        acc["held"] += held.sum()
        acc["force"] += fn.sum()
        acc["cap"] += (fn >= 0.99 * self.cfg.max_force).float().sum()
        acc["breaks"] += core.broke.float().sum()
        acc["n"] += elig.numel()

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
            }
        for v in ep.values():
            v[env_ids] = 0.0
        self.core.reset(env_ids)
        self.env.sim.data.xfrc_applied[env_ids.unsqueeze(-1), self.global_body_ids] = 0.0
        return log

    def release(self, env_ids: torch.Tensor) -> None:
        """Drop the holds of ``env_ids`` without touching the episode statistics (a teleport of the env, e.g. the runner's reference injection)."""
        self.core.reset(env_ids)
        self.env.sim.data.xfrc_applied[env_ids.unsqueeze(-1), self.global_body_ids] = 0.0

    def pop_step_stats(self) -> dict[str, torch.Tensor]:
        """Means since the last call (runner log): share of the hand-substeps that are eligible, share of the eligible ones holding, mean force of a
        holding hand, share of the holding hands at the force cap, slips per holding hand-substep."""
        a = self.step_acc
        out = {
            "grasp_eligible_frac": a["eligible"] / a["n"].clamp(min=1.0),
            "grasp_held_of_eligible": a["held"] / a["eligible"].clamp(min=1.0),
            "grasp_force_mean_N": a["force"] / a["held"].clamp(min=1.0),
            "grasp_at_cap_frac": a["cap"] / a["held"].clamp(min=1.0),
            "grasp_slips_per_held": a["breaks"] / a["held"].clamp(min=1.0),
        }
        for v in a.values():
            v.zero_()
        return out

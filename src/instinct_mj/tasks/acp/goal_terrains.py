"""Procedural goal-reaching terrains of ACP Stage 3 (paper Supplementary "Goal-reaching terrains", "Terrains and Curriculum").

The arena is a grid of tiles, one tile per (terrain type, difficulty level): 10 levels per type (paper: "ten difficulty levels set by step
height, gap width, or stone spacing"). A tile is a list of collision boxes in the tile frame (x forward, z up, ground top at z = 0) plus the
spawn and goal patches the reset samples from. The tiles are mjlab ``SubTerrainCfg``-style builders of ``difficulty -> geometry`` (difficulty
d = level / 9 in [0, 1]); the geometry is added to the ``terrain`` body of the scene by :meth:`GoalArena.add_to_spec`, so the ray-cast sensors,
the terrain friction and the analytic heightmap see it as any other terrain.

Paper values used verbatim: ladders 50 - 65 deg, rung distance 0.20 - 0.30 m, rung length 1 - 2 m; vaults 1.2 - 2 m wide, 0.16 - 0.22 m thick,
0.47 - 0.53 m high at the top level with at most 5 deg roll, 3 deg pitch, 10 deg yaw; speed cap 0.8 m/s on the stair terrains, 2.0 m/s
elsewhere. Everything else (step heights, gap widths, platform sizes, which terrains a style term applies to, ...) is not given by the paper
and is marked ``# ACP-unspecified``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch

NUM_LEVELS = 10
"""Difficulty levels per terrain type (paper Table S4)."""

TILE_SIZE = (14.0, 6.0)
"""ACP-unspecified: tile extent (x, y) [m]; the tile frame is centered, x is the nominal travel direction."""
HX, HY = TILE_SIZE[0] / 2, TILE_SIZE[1] / 2

BASE_STAND_HEIGHT = 0.78
"""ACP-unspecified: pelvis height above the surface of the standing G1 in its default pose (target base height of a goal)."""
PIT_DEPTH = 1.5
"""ACP-unspecified: depth of the pits under gaps, beams, pallets and stones (the robot falls and the episode terminates)."""
FALL_MARGIN = 0.25
"""ACP-unspecified: the episode terminates when the pelvis is lower than ``z_low - FALL_MARGIN`` (below the lowest walkable surface)."""
FORWARD_HEADING_RANGE = 0.5
"""ACP-unspecified: goal heading = travel heading +- this on every tile without ``heading_any`` (all tiles by default; else uniform)."""
LINE_Y_JITTER = 0.05
"""Narrow pit crossings (beam, stepping / double stones, pallets, discrete platforms; 2026-12-12 user, bug fix): the spawn and the goal lie on the
line of the crossing, +- this laterally [m]. Before, both were drawn +-1.0 m around y = 0 independently, so the straight spawn -> goal line (the
direction of the goal command) stayed on a level-0 beam in 4 % and passed over all stones in 12 % of the episodes: the robot was sent into the pit."""
LINE_YAW_RANGE = 0.05
"""Pit crossings (the tiles above and gaps; 2026-12-12 user): spawn heading and goal heading = travel heading +- this [rad] (``GoalTile.yaw_range``)."""
SPAWN_DIST = 0.5
"""Gap, beam, stepping stones, ladder (2026-12-17, user): the spawn is this far [m] before the first obstacle edge of the tile (the first gap, the
start of the beam, the edge of the start platform, the front face of the lowest rung: ``first_obstacle_x``), not jittered along the travel
direction; the lateral jitter and the heading range of the tile are kept. Before, the spawn patch was +- 0.8 m around x = -4.5 (gap) / -4.7 (beam,
stones), 1.2 - 5.2 m before the edge, and 1.9 - 2.9 m before the lowest rung of the ladder. The other tiles keep their spawn patches."""

TERRAIN_TYPES = (
    "platform", "stairs_up", "stairs_down", "walled_stairs_up", "walled_stairs_down", "walkup_platform", "gap", "beam", "pallets",
    "double_stones", "discrete_platforms", "box_ascent", "box_descent", "uneven_climb", "ladder", "vault", "stepping_stones", "climb_over",
    "getup",
)  # fmt: skip
NUM_TYPES = len(TERRAIN_TYPES)
ARENA_TYPES = ("stairs_up", "stairs_down", "gap", "beam", "ladder", "stepping_stones", "climb_over", "getup")
"""The terrain types of the training arena (``GoalArenaCfg.types``, in the order of ``TERRAIN_TYPES``), branch ``acp_origin_reconstruct_g1``
(2026-12-07, user): only the terrains of the reference data acp_origin_reconstruct_g1_v1, with the parameter ranges of its clips (see the
builders): stairs (``stairs``), gaps (``precision_stepping/gaps``), beam (``balance_beams``), stepping stones in two staggered rows (``precision_stepping/stepping_stones``), climbing over a high
box (``climbing``), ladder (``ladder_climbing``, added in v2), get-up (``ground_recovery``; back in the arena now that the data has get-up clips).
Not in the arena (builders kept): platform, walled stairs, walk-up ramp, pallets, discrete platforms, uneven climb, vault (no such data), and
``REMOVED_TYPES`` (box up / down, double stones: removed from Stage 3 training and evaluation, 2026-12-12, user)."""
REMOVED_TYPES = ("double_stones", "box_ascent", "box_descent")
"""Terrain types removed from Stage 3 training AND evaluation (2026-12-12, user): not in ``ARENA_TYPES``, and ``eval_goal`` /
``eval_planner_use`` / ``render_goal`` refuse them (``select_eval_types``). The builders are kept (``check_goal_terrains``)."""
assert all(t in TERRAIN_TYPES for t in ARENA_TYPES) and list(ARENA_TYPES) == sorted(ARENA_TYPES, key=TERRAIN_TYPES.index)
assert not set(REMOVED_TYPES) & set(ARENA_TYPES)


def select_eval_types(pattern: str | None) -> tuple[str, ...]:
    """Terrain types of an evaluation: ``ARENA_TYPES`` when ``pattern`` is None (the training arena), else the types of ``TERRAIN_TYPES``
    whose name matches the regex ``pattern``, without ``REMOVED_TYPES``. Raises ``SystemExit`` when nothing matches."""
    import re

    if pattern is None:
        return ARENA_TYPES
    types = tuple(t for t in TERRAIN_TYPES if re.search(pattern, t) and t not in REMOVED_TYPES)
    if not types:
        raise SystemExit(f"no terrain type matches {pattern!r} (removed: {REMOVED_TYPES}): {TERRAIN_TYPES}")
    return types


def arena_draw_order() -> tuple[str, ...]:
    """Order in which an evaluation draws the tiles of every type from one generator: ``ARENA_TYPES`` first (the order of ``GoalArena``, so
    with the training seed and difficulties every arena tile is the one of training), then the other types."""
    return ARENA_TYPES + tuple(t for t in TERRAIN_TYPES if t not in ARENA_TYPES)
STAIR_TYPES = ("stairs_up", "stairs_down", "walled_stairs_up", "walled_stairs_down")

ARENA_GEOM_PREFIX = "arena_"


def lerp(a: float, b: float, d: float) -> float:
    return a + (b - a) * d


# ----------------------------------------------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Box:
    """Collision box in the tile frame (``half`` sizes, orientation as a quaternion (w, x, y, z))."""

    pos: np.ndarray
    half: np.ndarray
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))


@dataclass
class Patch:
    """Rectangle on a surface the reset samples a point from: center (x, y, surface z), half extents along the patch axes, yaw."""

    center: tuple[float, float, float]
    half: tuple[float, float]
    yaw: float = 0.0
    weight: float = 1.0


@dataclass
class GoalTile:
    boxes: list[Box]
    spawn: list[Patch]
    goal: list[Patch]
    face: float = 0.0
    """Nominal heading of the robot at the spawn (the direction towards the goal side of the tile)."""
    z_low: float = 0.0
    """Lowest walkable surface height of the tile."""
    foot: bool = True
    """Dense / sparse foot terrain: the ``flat_orientation`` and ``ang_vel_xy`` style terms apply and a tilt / low pelvis terminates."""
    stumble: bool = True
    slip: bool = True
    getup: bool = False
    lying: bool = False
    heading_any: bool = False
    """Goal heading uniform in +-pi (else the travel heading ``face`` +- ``FORWARD_HEADING_RANGE``). Default False on every tile: with a
    uniform heading the policy turned to the goal heading early and walked backwards / sideways to the goal (``move2goal`` rewards the
    velocity towards the goal whatever the body faces, ``standatgoal`` needs the goal heading), so all terrains are crossed facing forward."""
    v_max: float = 2.0
    """Speed cap [m/s] of ``move2goal``'s gate: 0.8 on the stairs and (2026-12-12, user: crossed by speed instead of footholds) on beam and
    stepping_stones, 2.0 elsewhere."""
    foot_miss: bool = False
    """2026-12-12 (user): a foot landing farther than the commanded-contact radius (0.1 m) from its frozen planner target is a missed foothold, counted
    by ``commanded_contact_miss`` (``ACP_S3_FOOT_MISS``, Stage 3 default on): gap, beam, stepping_stones, stairs up / down."""
    yaw_range: float | None = None
    """Spawn heading and goal heading = ``face`` +- this [rad] on this tile (None: the env's ``reset_yaw_range`` and ``FORWARD_HEADING_RANGE``);
    ``LINE_YAW_RANGE`` on the pit crossings."""
    fall_floor: float | None = None
    """2026-12-13 (user): the episode also terminates (``goal_fall``) when the pelvis is lower than this [m] above the floor of the tile
    (``z_low``), on any tile (None: off). The ladder (``ladder_fall_floor``): a robot that fell off the ladder used to sit / lie under it until the goal
    time-out, because the tilt / clearance checks are off there (``foot=False``)."""
    params: dict = field(default_factory=dict)


EDGE_SIDE = 0.3
"""Lateral offset [m] from the centre line at which a drop (the pit beside a beam / stepping stones) counts as an obstacle edge."""


def first_obstacle_x(tile: GoalTile) -> float | None:
    """Tile-frame x of the first obstacle edge on the line from the tile's spawn point to its goal point (y of the spawn point): the first x
    behind the spawn point where the surface under the line (top of the highest axis-aligned box covering it) differs from the spawn height by
    more than 3 cm, or where the surface beside the line (+- ``EDGE_SIDE``) drops below the spawn height (a pit beside a flush beam / stones). Rotated
    boxes (vault wall) are ignored. None: no edge up to the goal (flat tile, get-up)."""
    sp, gl = np.array(tile.spawn[0].center), np.array(tile.goal[0].center)
    aa = [b for b in tile.boxes if np.allclose(np.abs(b.quat), (1.0, 0.0, 0.0, 0.0))]

    def height(x: float, dy: float = 0.0) -> float:
        tops = [b.pos[2] + b.half[2] for b in aa if abs(x - b.pos[0]) <= b.half[0] and abs(sp[1] + dy - b.pos[1]) <= b.half[1]]
        return max(tops) if tops else -np.inf

    for x in np.arange(sp[0], gl[0], 0.01):
        if abs(height(float(x)) - sp[2]) > 0.03 or any(height(float(x), dy) < sp[2] - 0.03 for dy in (-EDGE_SIDE, EDGE_SIDE)):
            return float(x)
    return None


def yaw_quat(a: float) -> np.ndarray:
    return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def pitch_quat(a: float) -> np.ndarray:
    """Rotation about +y by ``a`` (takes +x to (cos a, 0, -sin a))."""
    return np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])  # fmt: skip


def euler_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    qx = np.array([math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0])
    return quat_mul(yaw_quat(yaw), quat_mul(pitch_quat(pitch), qx))


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


def block(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Box:
    """Axis-aligned box spanning [x0, x1] x [y0, y1] x [z0, z1]."""
    return Box(np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]), np.array([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]))


def slab(x0: float, x1: float, z_top: float = 0.0, y0: float = -HY, y1: float = HY, thickness: float = 1.0) -> Box:
    return block(x0, x1, y0, y1, z_top - thickness, z_top)


def pit_floor(x0: float = -HX, x1: float = HX) -> Box:
    return block(x0, x1, -HY, HY, -PIT_DEPTH - 0.5, -PIT_DEPTH)


# ----------------------------------------------------------------------------------------------------------------------------------
# tile builders: (difficulty d in [0, 1], rng) -> GoalTile
# ----------------------------------------------------------------------------------------------------------------------------------
def build_platform(d: float, rng: np.random.Generator) -> GoalTile:
    """Square platform of random orientation (paper: platforms with randomized orientation) to step up onto."""
    h = lerp(0.10, 0.30, d)  # ACP-unspecified
    half = rng.uniform(0.8, 1.2)
    cx, cy, yaw = rng.uniform(1.5, 3.0), rng.uniform(-0.6, 0.6), rng.uniform(-math.pi, math.pi)
    boxes = [slab(-HX, HX), Box(np.array([cx, cy, h - 0.5]), np.array([half, half, 0.5]), yaw_quat(yaw))]
    return GoalTile(boxes, [Patch((-5.0, 0.0, 0.0), (0.6, 1.0))], [Patch((cx, cy, h), (half - 0.35, half - 0.35), yaw)],
                    params=dict(height=h, size=2 * half, yaw=yaw))  # fmt: skip


def build_stairs(d: float, rng: np.random.Generator, walled: bool, down: bool) -> GoalTile:
    """Stairs up to a platform (``down``: from the platform to the ground), optionally bounded by side walls.

    G1 data (acp_origin_reconstruct_g1_v1 ``stairs``, 60 clips, 2026-12-07): rise 0.13 - 0.20 m (median 0.18), tread 0.10 - 0.22 m (median 0.16,
    shorter than the foot), 2 - 11 steps, 0.6 - 2.2 m total, flight width 0.9 - 1.8 m. Level 0 -> 9: rise 0.10 -> 0.20 m, tread 0.30 -> 0.16 m,
    6 -> 11 steps (0.60 -> 2.20 m), width U(1.0, 1.8) m (walled: 1.4 m)."""
    h = lerp(0.10, 0.20, d)
    n, tread = int(round(lerp(6, 11, d))), lerp(0.30, 0.16, d)
    width = 1.4 if walled else float(rng.uniform(1.0, 1.8))
    x_start, x_top = -1.5, -1.5 + n * tread
    y0, y1 = -width / 2, width / 2
    boxes = [slab(-HX, HX)]
    for k in range(n):
        boxes.append(block(x_start + k * tread, x_start + (k + 1) * tread, y0, y1, 0.0, (k + 1) * h))
    top = n * h
    boxes.append(block(x_top, 4.5, y0 if walled else -1.2, y1 if walled else 1.2, 0.0, top))
    if walled:  # ACP-unspecified wall: 0.2 m thick, 0.9 m above the platform
        boxes.append(block(x_start, 4.5, width / 2, width / 2 + 0.2, -0.5, top + 0.9))
        boxes.append(block(x_start, 4.5, -width / 2 - 0.2, -width / 2, -0.5, top + 0.9))
    tile = GoalTile(boxes, [Patch((-5.0, 0.0, 0.0), (0.6, 1.0))], [Patch((2.4, 0.0, top), (1.5, width / 2 - 0.25))], v_max=0.8, foot_miss=not walled,
                    params=dict(step_height=h, num_steps=n, tread=tread, width=width))  # fmt: skip
    return reverse(tile) if down else tile


def build_walkup_platform(d: float, rng: np.random.Generator) -> GoalTile:
    """Platform reached by walking up a 15 deg ramp."""
    h = lerp(0.20, 0.80, d)  # ACP-unspecified
    alpha = math.radians(15.0)
    x_r0 = -1.0
    run = h / math.tan(alpha)
    x_r1 = x_r0 + run
    length, thick = h / math.sin(alpha), 0.3
    nrm = np.array([-math.sin(alpha), math.cos(alpha)])  # normal of the ramp top surface in the (x, z) plane
    mid = np.array([(x_r0 + x_r1) / 2, h / 2]) - 0.5 * thick * nrm
    ramp = Box(np.array([mid[0], 0.0, mid[1]]), np.array([length / 2, 1.0, thick / 2]), pitch_quat(-alpha))
    boxes = [slab(-HX, HX), ramp, block(x_r1, x_r1 + 3.0, -1.0, 1.0, 0.0, h)]
    return GoalTile(boxes, [Patch((-5.0, 0.0, 0.0), (0.6, 1.0))], [Patch((x_r1 + 1.5, 0.0, h), (1.0, 0.7))],
                    params=dict(height=h, ramp_deg=15.0))  # fmt: skip


GAP_WIDTH = (0.30, 0.65)
"""Gap width of level 0 and level 9 [m] (2026-12-17, user: wider easy gaps; was 0.10 - 0.65, the easy ones were walked over with an ordinary stride)."""


def build_gap(d: float, rng: np.random.Generator) -> GoalTile:
    """Gaps over a pit, ground level on both sides and between them.

    G1 data (``precision_stepping/gaps``, 39 terrains of sets/g1_main/v10): 1 - 3 gaps each, width 0.08 - 0.66 m (median 0.32 over the 73 gaps).
    Level 0 -> 9: width 0.30 -> 0.65 m (``GAP_WIDTH``), 1 gap (levels 0 - 2), 2 (3 - 6), 3 (7 - 9), platforms between the gaps U(1.0, 1.6) m; the spawn is
    ``SPAWN_DIST`` before the first gap."""
    w, n = lerp(*GAP_WIDTH, d), 1 + int(round(2 * d))
    plats = [float(rng.uniform(1.0, 1.6)) for _ in range(n - 1)]
    x = x_edge = -(n * w + sum(plats)) / 2  # the first gap edge
    boxes, x0 = [pit_floor()], -HX
    for k in range(n):
        boxes.append(slab(x0, x))
        x0 = x = x + w
        if k < n - 1:
            x += plats[k]
    boxes.append(slab(x0, HX))
    return GoalTile(boxes, [Patch((x_edge - SPAWN_DIST, 0.0, 0.0), (0.0, 1.0))], [Patch((4.5, 0.0, 0.0), (0.8, 1.0))], heading_any=False, foot_miss=True,
                    yaw_range=LINE_YAW_RANGE, params=dict(gap=w, num_gaps=n))  # fmt: skip


BEAM_WIDTH_HARDEST = 0.17
"""Beam width of the hardest level (level 9) [m] (2026-12-08, user: the G1 beam data is 0.17 m wide)."""
BEAM_WIDTH_STEP = 0.005
"""Each easier level is this much wider [m] (level 0: 0.215 m)."""


def build_beam(d: float, rng: np.random.Generator) -> GoalTile:
    """Balance beam over a pit (the pit keeps the robot from walking beside the beam).

    G1 data (``balance_beams``): sets/g1_main/v7 keeps four 2.475 m beams, all widened to 0.17 m (2026-12-08, user). Level 0 -> 9: width
    0.215 -> 0.17 m (the hardest level is BEAM_WIDTH_HARDEST, each easier level BEAM_WIDTH_STEP wider; 2026-12-08, user; was 0.30 -> 0.12 m),
    length 2.5 -> 4.0 m, lateral offset U(+-0.3) m; the spawn is ``SPAWN_DIST`` before the start of the beam."""
    level = int(round(d * (NUM_LEVELS - 1)))
    b, length = BEAM_WIDTH_HARDEST + BEAM_WIDTH_STEP * (NUM_LEVELS - 1 - level), lerp(2.5, 4.0, d)
    cy = rng.uniform(-0.3, 0.3)
    x = length / 2
    boxes = [slab(-HX, -x), slab(x, HX), pit_floor(), block(-x, x, cy - b / 2, cy + b / 2, -0.15, 0.0)]
    return GoalTile(boxes, [Patch((-x - SPAWN_DIST, cy, 0.0), (0.0, LINE_Y_JITTER))], [Patch((4.7, cy, 0.0), (0.8, LINE_Y_JITTER))], heading_any=False,
                    v_max=0.8, foot_miss=True, yaw_range=LINE_YAW_RANGE, params=dict(width=b, length=length, center_y=cy))  # fmt: skip


def build_pallets(d: float, rng: np.random.Generator) -> GoalTile:
    """Separated narrow slats across the walking direction."""
    sx, gap = 0.14, lerp(0.05, 0.35, d)  # ACP-unspecified
    n = int(4.0 / (sx + gap))
    boxes = [pit_floor()]
    xs = -2.0 + sx / 2 + np.arange(n) * (sx + gap)
    for x in xs:
        boxes.append(block(x - sx / 2, x + sx / 2, -0.7, 0.7, -0.1, 0.0))
    x_end = float(xs[-1] + sx / 2 + gap)
    boxes += [slab(-HX, -2.0), slab(x_end, HX)]
    return GoalTile(boxes, [Patch((-4.7, 0.0, 0.0), (0.8, LINE_Y_JITTER))], [Patch((x_end + 2.2, 0.0, 0.0), (0.8, LINE_Y_JITTER))], heading_any=False,
                    yaw_range=LINE_YAW_RANGE, params=dict(slat_width=sx, gap=gap, num_slats=n))  # fmt: skip


def build_double_stones(d: float, rng: np.random.Generator) -> GoalTile:
    """Pairs of stepping stones (one per foot) at growing pitch."""
    pitch = lerp(0.40, 0.65, d)  # ACP-unspecified
    n = int(4.0 / pitch) + 1
    boxes = [pit_floor()]
    for k in range(n):
        x = -2.0 + k * pitch + rng.uniform(-0.04, 0.04) * d
        for s in (-0.2, 0.2):
            y = s + rng.uniform(-0.03, 0.03)
            boxes.append(block(x - 0.15, x + 0.15, y - 0.15, y + 0.15, -0.2, 0.0))
    x_end = -2.0 + (n - 1) * pitch + 0.15 + 0.3
    boxes += [slab(-HX, -2.3), slab(x_end, HX)]
    return GoalTile(boxes, [Patch((-4.7, 0.0, 0.0), (0.8, LINE_Y_JITTER))], [Patch((x_end + 1.6, 0.0, 0.0), (0.8, LINE_Y_JITTER))], heading_any=False,
                    yaw_range=LINE_YAW_RANGE, params=dict(pitch=pitch, num_pairs=n))  # fmt: skip


def build_discrete_platforms(d: float, rng: np.random.Generator) -> GoalTile:
    """Separated square platforms of varying height over a pit; the goal is on the last one."""
    k_num, size, gap = 5, 1.0, lerp(0.15, 0.65, d)  # ACP-unspecified
    dz = lerp(0.0, 0.30, d)
    x0 = -3.0
    z, boxes, tops, centers = 0.0, [pit_floor()], [], []
    for k in range(k_num):
        z = float(np.clip(z + rng.uniform(-1.0, 1.0) * dz, -0.3, 0.4)) if k > 0 else 0.0
        cx, cy = x0 + k * (size + gap), rng.uniform(-0.3, 0.3) * d
        sx = 1.4 if k == k_num - 1 else size
        boxes.append(block(cx - sx / 2, cx + sx / 2, cy - size / 2, cy + size / 2, z - 0.4, z))
        tops.append(z), centers.append((cx, cy, sx))
    boxes.append(slab(-HX, x0 - size / 2 - gap))
    cx, cy, sx = centers[-1]
    return GoalTile(boxes, [Patch((-5.6, centers[0][1], 0.0), (0.6, LINE_Y_JITTER))], [Patch((cx, cy, tops[-1]), (sx / 2 - 0.25, size / 2 - 0.25))],
                    z_low=min(0.0, min(tops)), heading_any=False, yaw_range=LINE_YAW_RANGE, params=dict(gap=gap, height_step=dz, tops=tops))  # fmt: skip


def build_box_ascent(d: float, rng: np.random.Generator, h_max: float = 0.85) -> GoalTile:
    """Box to step up onto (goal on top).

    G1 data (``steps/ascent``, 41 clips): 0.35 m (35 clips), 0.46 m, 0.70 - 0.85 m (the high ones partly with the hands). Level 0 -> 9: height
    0.15 -> ``h_max`` (0.85 m; ``build_box_descent``: 0.90 m, ``steps/descent`` 0.46 - 0.90 m)."""
    h = lerp(0.15, h_max, d)
    boxes = [slab(-HX, HX), block(0.0, 2.0, -1.2, 1.2, 0.0, h)]
    return GoalTile(boxes, [Patch((-4.0, 0.0, 0.0), (0.8, 1.0))], [Patch((1.0, 0.0, h), (0.6, 0.8))], foot=False, stumble=False,
                    slip=True, params=dict(height=h))  # fmt: skip


CLIMB_OVER_H = (0.55, 1.00)
"""Box height [m] of ``climb_over`` at level 0 and level 9 (0.05 m per level)."""


def build_climb_over(d: float, rng: np.random.Generator) -> GoalTile:
    """Box across the whole tile width (no way around) to climb onto with the hands and get down on the far side; the goal is on the ground
    behind it.

    G1 data (``climbing`` in sets/g1_main/v10, 5 clips): box 0.59 / 0.76 (3 clips) / 0.94 m high, 0.7 - 1.3 m deep along the travel direction, every
    clip climbs up with the hands and ends on the ground behind it. Level 0 -> 9: height 0.55 -> 1.00 m (2026-12-16 user: just around the data's
    0.59 - 0.94 m; was 0.40 -> 0.95 m, levels 0 - 3 below the lowest box), depth U(0.7, 1.3) m."""
    h, depth = lerp(*CLIMB_OVER_H, d), float(rng.uniform(0.7, 1.3))
    boxes = [slab(-HX, HX), block(0.0, depth, -HY, HY, 0.0, h)]
    return GoalTile(boxes, [Patch((-3.5, 0.0, 0.0), (0.8, 1.0))], [Patch((depth + 2.5, 0.0, 0.0), (0.8, 1.0))], foot=False, stumble=False,
                    slip=True, heading_any=False, params=dict(height=h, depth=depth))  # fmt: skip


STONE_STEP_LIMITS = (0.18, 0.56)
"""Range of one step between stepping stones along the travel direction [m] (G1 data ``precision_stepping/stepping_stones``, sets/g1_main/v9)."""


STONE_IRREGULAR_MAX_LEVEL = 5
"""Levels up to this one have a broken rhythm (2026-12-17, user: an ordinary periodic gait crossed the easy stone fields without aiming)."""
STONE_IRREGULAR_STEP = 0.12
"""Levels 0 - ``STONE_IRREGULAR_MAX_LEVEL``: every step is drawn on its own from U(a - this, a + this), cut to ``STONE_STEP_LIMITS`` [m]."""
STONE_IRREGULAR_OUT = 0.05
"""Levels 0 - ``STONE_IRREGULAR_MAX_LEVEL``: every stone is moved away from the path by its own U(0, this) [m] (outwards only: the rows never merge)."""


def stone_steps(a: float, m: int, level: int, rng: np.random.Generator) -> tuple[str, list[float]]:
    """``m`` steps between consecutive stones along the travel direction. Levels 0 - 5: ``irregular``, every step on its own
    U(a - 0.12, a + 0.12) cut to ``STONE_STEP_LIMITS`` (2026-12-17, user; where the cut applies the mean step is not ``a``: 0.25 m at level 0).
    Levels 6 - 9: mean ``a``, by the spacing patterns of the G1 stone clips (2026-12-14, user): ``equal`` (posts_equal_28 / 32), ``closing``
    (shorter towards the end: posts_closing, posts_close_32_24_16_8), ``opening`` (longer towards the end: expanded_posts_62cm), ``alternate``
    (short / long: posts_alternate_12_36, _14_48), ``stretch`` (longest in the middle: posts_stretch_14_26_44_26_14), amplitude 0.08 -> 0.12 m,
    cut so that every step stays inside ``STONE_STEP_LIMITS``."""
    if level <= STONE_IRREGULAR_MAX_LEVEL:
        lo, hi = max(STONE_STEP_LIMITS[0], a - STONE_IRREGULAR_STEP), min(STONE_STEP_LIMITS[1], a + STONE_IRREGULAR_STEP)
        return "irregular", [float(v) for v in rng.uniform(lo, hi, size=m)]
    pattern = str(rng.choice(("equal", "closing", "opening", "alternate", "stretch")))
    u = np.linspace(-1.0, 1.0, m)
    shape = {"equal": np.zeros(m), "closing": -u, "opening": u, "alternate": np.where(np.arange(m) % 2 == 0, -1.0, 1.0),
             "stretch": 1.0 - 2.0 * np.abs(u)}[pattern]  # fmt: skip
    shape = shape - shape.mean()
    if np.abs(shape).max() > 0:
        shape = shape / np.abs(shape).max()
    amp = lerp(0.08, 0.12, (level - 6) / 3)
    amp = min(amp, STONE_STEP_LIMITS[1] - a, a - STONE_STEP_LIMITS[0])
    return pattern, [float(a + amp * v) for v in shape]


def build_stepping_stones(d: float, rng: np.random.Generator) -> GoalTile:
    """Stepping stones over a pit in two staggered rows (left / right foot alternating), from a ground platform to a ground platform.

    G1 data (``precision_stepping/stepping_stones``, the 9 clips of sets/g1_main/v9): 5 - 6 stones, alternately left and right of the path
    (row centre distance 0.24 - 0.33 m, ~0.28 m), round posts of 0.20 m (also 0.22 m squares, 0.24 - 0.28 m stakes), step along the travel
    direction 0.18 - 0.56 m with equal / closing / opening / alternating / stretched spacing, tops level with the ground in all 9 clips.
    2026-12-14 (user): was one row of stones (independent lateral jitter, not alternating), which looks like a broken beam in the heightmap and
    called the beam skill. Level 0 -> 9: step parameter a 0.20 -> 0.50 m (the spacing: ``stone_steps``), square stones 0.26 -> 0.20 m, 5 (levels
    0 - 3) / 6 (4 - 6) / 7 (7 - 9) stones, row centre distance U(0.26, 0.32) m per tile (at least 2 cm between the rows), lateral jitter per stone U(+-(0 -> 0.03)) m,
    on levels 0 - 5 also an outward offset U(0, 0.05) m per stone (``STONE_IRREGULAR_OUT``, 2026-12-17, user), tops level
    with the ground up to level 6 and U(+-0.03) m on levels 7 - 9; the first stone is left or right at random. The platform edges are one mean
    step a before the first stone centre and after the last one; the spawn is ``SPAWN_DIST`` before the edge of the start platform."""
    level = int(round(d * (NUM_LEVELS - 1)))
    a, s = lerp(0.20, 0.50, d), lerp(0.26, 0.20, d)
    n = 5 if level <= 3 else 6 if level <= 6 else 7
    jit, dz = lerp(0.0, 0.03, d), 0.03 if level >= 7 else 0.0
    w = float(rng.uniform(max(0.26, s + 2 * jit + 0.02), 0.32))  # at least 2 cm between the rows (no merged strip on the easy levels)
    pattern, steps = stone_steps(a, n - 1, level, rng)
    side = 1.0 if rng.random() < 0.5 else -1.0  # side of the first stone (+y: left)
    x_start = -(2 * a + sum(steps)) / 2  # the start platform edge
    xs = x_start + a + np.concatenate(([0.0], np.cumsum(steps)))
    x_end = float(xs[-1] + a)
    boxes, tops, centers = [pit_floor()], [], []
    for k, x in enumerate(xs):
        row = side * (1 if k % 2 == 0 else -1)
        out = float(rng.uniform(0.0, STONE_IRREGULAR_OUT)) if level <= STONE_IRREGULAR_MAX_LEVEL else 0.0
        y = row * (w / 2 + out) + float(rng.uniform(-jit, jit))
        z = float(rng.uniform(-dz, dz))
        boxes.append(block(x - s / 2, x + s / 2, y - s / 2, y + s / 2, z - 0.4, z))
        tops.append(z), centers.append((float(x), y))
    boxes += [slab(-HX, x_start), slab(x_end, HX)]
    return GoalTile(boxes, [Patch((x_start - SPAWN_DIST, 0.0, 0.0), (0.0, LINE_Y_JITTER))], [Patch((4.7, 0.0, 0.0), (0.8, LINE_Y_JITTER))], z_low=min(0.0, min(tops)),
                    heading_any=False, v_max=0.8, foot_miss=True, yaw_range=LINE_YAW_RANGE,
                    params=dict(size=s, pitch=a, num_stones=n, pattern=pattern, steps=steps, row_distance=w, lateral=jit, height_jitter=dz,
                                first_side=side, tops=tops, centers=centers, start_edge=float(x_start), end_edge=x_end))  # fmt: skip


def build_uneven_climb(d: float, rng: np.random.Generator) -> GoalTile:
    """Climbing obstacle with an irregular top (6 x 6 columns of random height)."""
    hb, delta = lerp(0.15, 0.55, d), lerp(0.03, 0.12, d)  # ACP-unspecified
    boxes = [slab(-HX, HX), block(0.0, 2.4, -1.2, 1.2, 0.0, hb - delta)]
    for i in range(6):
        for j in range(6):
            x0, y0 = i * 0.4, -1.2 + j * 0.4
            boxes.append(block(x0, x0 + 0.4, y0, y0 + 0.4, hb - delta, hb - delta + rng.uniform(0.0, delta)))
    return GoalTile(boxes, [Patch((-4.0, 0.0, 0.0), (0.8, 1.0))], [Patch((1.2, 0.0, hb - delta / 2), (0.6, 0.8))], foot=False,
                    stumble=False, slip=True, params=dict(height=hb, roughness=delta))  # fmt: skip


LADDER_EDGE = 0.02
"""The platform face is this far behind the rung line at the platform height: the platform top is level with the top rung and starts right
behind it (G1 ladder_climbing data, every clip: face 0.00 - 0.02 m behind the top rung centre, the rung radius)."""
LADDER_RUNG_LENGTH = 3.00
"""Rung length [m]. 2026-12-12 (user): widened from the data's 1.50 m (G1 ladder_climbing, every clip; the paper's 1 - 2 m) to 3.00 m, together
with the platform (``LADDER_PLATFORM_WIDTH``), so that a lateral offset or yaw on the way up does not run the hands / feet off the rung ends.
No side rails (none in the G1 data, the hands hold the rungs)."""
LADDER_PLATFORM_WIDTH = 5.00
"""Width (y) of the platform behind the ladder [m]; 2026-12-12 (user): 2.40 -> 5.00 m (the tile is 6 m wide)."""
LADDER_RUNGS_LEVEL0 = 6
"""Rungs of the level-0 ladder; every level adds one (level 9: 15). The difficulty is the climb only (2026-12-02, user): the same ladder at every
level (inclination, rung distance, first rung), more rungs and a higher platform."""
LADDER_INCLINATION_DEG = 50.0
"""Inclination of the Stage 3 ladders, the same at every level (2026-12-08, user: 50 deg; was 54). G1 ladder_climbing in sets/g1_main/v7:
7 clips, 46 - 58 deg, median 51.6 (v2: 10 clips, 46 - 68 deg)."""
LADDER_PITCH = 0.25
"""Rung distance along the ladder [m] (G1: 0.22 - 0.27, median 0.25); 0.192 m vertically at 50 deg."""
LADDER_FIRST_RUNG = 0.22
"""Height of the lowest rung [m] (G1: every clip 0.22 m)."""
LADDER_PLATFORM_X = 2.0
"""Tile-frame x of the rung line at the platform height (``build_ladder``'s ``x_t``): the ladder centerline runs straight from
(``x_b``, 0) at the ground to (``LADDER_PLATFORM_X``, ``height``) at the platform, at ``LADDER_INCLINATION_DEG``."""


def ladder_height(n_rungs: int) -> float:
    """Platform height [m] of a ladder with ``n_rungs`` rungs: the top rung's height (the platform is level with it, G1 data)."""
    return LADDER_FIRST_RUNG + (n_rungs - 1) * LADDER_PITCH * math.sin(math.radians(LADDER_INCLINATION_DEG))


def build_ladder(d: float, rng: np.random.Generator) -> GoalTile:
    """Ladder (rungs only, no rails) leaning against a platform; branch ``acp_origin_reconstruct_g1``, from the G1 ladder_climbing data (10 clips:
    46 - 68 deg, rung distance 0.22 - 0.27 m, 1.50 m rungs, lowest rung 0.22 m, platform level with the top rung; the two top-out clips climb 6 - 7
    rungs onto a 1.26 - 1.35 m platform, the eight long climbs reach the feet to 2.96 - 3.77 m without topping out). Level ``l`` (d = l / 9) has
    ``LADDER_RUNGS_LEVEL0 + l`` rungs (6 ... 15), everything else is the same at every level (2026-12-02, user: the difficulty is the climb only):
    ``LADDER_INCLINATION_DEG`` 50 deg, ``LADDER_PITCH`` 0.25 m, ``LADDER_FIRST_RUNG`` 0.22 m, the platform face ``LADDER_EDGE`` behind the top rung,
    rungs ``LADDER_RUNG_LENGTH`` 3.00 m and the platform ``LADDER_PLATFORM_WIDTH`` 5.00 m wide (2026-12-12, user; were 1.50 / 2.40 m); spawn and goal
    on the centre line, facing the ladder (``LINE_Y_JITTER``, ``LINE_YAW_RANGE``), the spawn ``SPAWN_DIST`` before the front face of the lowest rung.
    Platform height 0.22 + (n - 1) x 0.192 m: 1.18 m (6 rungs) ... 2.90 m (15 rungs). The rungs are 4 cm square boxes (the data: 2 cm radius
    cylinders; the arena has boxes only). ``rng`` is not used."""
    del rng
    level = int(round(d * (NUM_LEVELS - 1)))
    n = LADDER_RUNGS_LEVEL0 + level
    theta, pitch, length = math.radians(LADDER_INCLINATION_DEG), LADDER_PITCH, LADDER_RUNG_LENGTH
    height = ladder_height(n)
    x_t = LADDER_PLATFORM_X  # the rung line at the platform height (= the top rung)
    x_b = x_t - height / math.tan(theta)
    top_len = height / math.sin(theta)  # along the ladder, floor -> top rung
    u = np.array([math.cos(theta), math.sin(theta)])
    boxes = [slab(-HX, HX), block(x_t + LADDER_EDGE, x_t + LADDER_EDGE + 3.5, -LADDER_PLATFORM_WIDTH / 2, LADDER_PLATFORM_WIDTH / 2, 0.0, height)]
    for k in range(n):  # rungs 4 cm square, downwards from the top rung at the platform height
        c = np.array([x_b, 0.0]) + u * (top_len - k * pitch)
        boxes.append(Box(np.array([c[0], 0.0, c[1]]), np.array([0.02, length / 2, 0.02])))
    x_rung = float(x_b + u[0] * (top_len - (n - 1) * pitch) - 0.02)  # front face of the lowest rung
    # spawn and goal on the ladder's centre line (+- LINE_Y_JITTER), headings = straight at the ladder (+- LINE_YAW_RANGE); 2026-12-12 (user, bug
    # fix as 9aa5571 for the pit crossings): before, both y were drawn +-0.8 m independently and the heading +-0.4 rad, so the robot often
    # reached the ladder at an angle (spawn -> goal line up to ~18 deg off the ladder normal at level 0)
    return GoalTile(boxes, [Patch((x_rung - SPAWN_DIST, 0.0, 0.0), (0.0, LINE_Y_JITTER))], [Patch((x_t + 1.8, 0.0, height), (0.9, LINE_Y_JITTER))], foot=False,
                    stumble=False, slip=False, heading_any=False, yaw_range=LINE_YAW_RANGE, fall_floor=ladder_fall_floor(),
                    params=dict(height=height, inclination_deg=LADDER_INCLINATION_DEG, rung_distance=pitch, rung_length=length, rungs=n,
                                first_rung=height - (n - 1) * pitch * math.sin(theta), edge=LADDER_EDGE))  # fmt: skip


LADDER_GOAL_MIN_RUNGS = 5
"""ACP-unspecified: rung count of a ladder's lowest training sub-goal (``goal_mdp``'s per-env goal-height curriculum, ``ACP_S3_LADDER_GOAL``).
A low sub-goal must not be reachable by stepping or climbing without the ladder: ``climb_over`` trains up to 0.95 m (``box_ascent``, up to
0.85 m, was in the arena until 2026-12-12), so the lowest sub-goal is the 5th rung (``LADDER_GOAL_MIN_HEIGHT`` = 0.99 m), below every level's platform (level 0, 6 rungs: 1.18 m)."""
LADDER_GOAL_MIN_HEIGHT = ladder_height(LADDER_GOAL_MIN_RUNGS)
"""Height [m] of the lowest training sub-goal: the height of the ``LADDER_GOAL_MIN_RUNGS``-th rung (the platform convention: level with the top
rung): 0.22 + 4 x 0.25 x sin(50 deg) ~= 0.99 m."""


def ladder_subgoal(height_full: torch.Tensor, frac: torch.Tensor) -> torch.Tensor:
    """Height [m] of a ladder's training sub-goal: linear interpolation from ``LADDER_GOAL_MIN_HEIGHT`` (``frac`` 0) to ``height_full``
    (``frac`` 1, the tile's own platform height). Clamped so the low end never exceeds ``height_full`` (irrelevant in practice: every level
    has at least ``LADDER_RUNGS_LEVEL0`` = 6 rungs, above ``LADDER_GOAL_MIN_RUNGS`` = 5)."""
    low = torch.minimum(torch.full_like(height_full, LADDER_GOAL_MIN_HEIGHT), height_full)
    return low + (height_full - low) * frac


def ladder_x_of_height(height_full: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Tile-frame x of the point on a ladder's centerline (y = 0) at height ``h`` (0 at the ground, ``height_full`` at the platform): the
    ladder runs straight from (x_b, 0) to (``LADDER_PLATFORM_X``, ``height_full``) at ``LADDER_INCLINATION_DEG`` (``build_ladder``)."""
    tan_theta = math.tan(math.radians(LADDER_INCLINATION_DEG))
    x_b = LADDER_PLATFORM_X - height_full / tan_theta
    return x_b + h / tan_theta


def build_vault(d: float, rng: np.random.Generator) -> GoalTile:
    """Low thin wall to vault over with hand support, flanked by high walls so that it cannot be walked around."""
    thick, width = rng.uniform(0.16, 0.22), rng.uniform(1.2, 2.0)
    height = lerp(0.25, 0.50, d) + rng.uniform(-0.03, 0.03) * d  # top level: 0.47 - 0.53 m (paper)
    roll, pitch, yaw = (math.radians(rng.uniform(-m, m)) * d for m in (5.0, 3.0, 10.0))
    boxes = [slab(-HX, HX),
             Box(np.array([0.0, 0.0, (height - 0.5) / 2]), np.array([thick / 2, width / 2, (height + 0.5) / 2]), euler_quat(roll, pitch, yaw))]  # fmt: skip
    boxes += [block(-thick / 2, thick / 2, width / 2, HY, 0.0, 1.2), block(-thick / 2, thick / 2, -HY, -width / 2, 0.0, 1.2)]
    return GoalTile(boxes, [Patch((-3.5, 0.0, 0.0), (0.8, 0.8))], [Patch((3.5, 0.0, 0.0), (0.8, 0.8))], foot=False, stumble=False,
                    slip=False, heading_any=False, params=dict(thickness=thick, width=width, height=height))  # fmt: skip


def build_getup(d: float, rng: np.random.Generator) -> GoalTile:
    """Flat ground, the robot starts lying (face up or face down) and has to stand up at a goal 0 - 2.5 m away."""
    dist = lerp(0.0, 2.5, d)  # ACP-unspecified
    return GoalTile([slab(-HX, HX)], [Patch((-1.5, 0.0, 0.0), (0.4, 0.4))], [Patch((-1.5 + dist, 0.0, 0.0), (0.3, 0.3))], foot=False,
                    stumble=False, slip=False, getup=True, lying=True, params=dict(distance=dist))  # fmt: skip


def reverse(tile: GoalTile) -> GoalTile:
    """Mirror the tile in x and swap spawn and goal: the same obstacle crossed in the opposite sense (stairs down, box descent)."""
    for b in tile.boxes:
        b.pos = b.pos * np.array([-1.0, 1.0, 1.0])
        b.quat = np.array([b.quat[0], b.quat[1], -b.quat[2], -b.quat[3]])  # mirror in x: (w, x, y, z) -> (w, x, -y, -z)
    flip = lambda p: Patch((-p.center[0], p.center[1], p.center[2]), p.half, math.pi - p.yaw, p.weight)  # noqa: E731
    tile.spawn, tile.goal = [flip(p) for p in tile.goal], [flip(p) for p in tile.spawn]
    return tile


def build_box_descent(d: float, rng: np.random.Generator) -> GoalTile:
    return reverse(build_box_ascent(d, rng, h_max=0.90))


BUILDERS = {
    "platform": build_platform,
    "stairs_up": lambda d, rng: build_stairs(d, rng, walled=False, down=False),
    "stairs_down": lambda d, rng: build_stairs(d, rng, walled=False, down=True),
    "walled_stairs_up": lambda d, rng: build_stairs(d, rng, walled=True, down=False),
    "walled_stairs_down": lambda d, rng: build_stairs(d, rng, walled=True, down=True),
    "walkup_platform": build_walkup_platform,
    "gap": build_gap,
    "beam": build_beam,
    "pallets": build_pallets,
    "double_stones": build_double_stones,
    "discrete_platforms": build_discrete_platforms,
    "box_ascent": build_box_ascent,
    "box_descent": build_box_descent,
    "uneven_climb": build_uneven_climb,
    "ladder": build_ladder,
    "vault": build_vault,
    "stepping_stones": build_stepping_stones,
    "climb_over": build_climb_over,
    "getup": build_getup,
}
assert tuple(BUILDERS) == TERRAIN_TYPES


# ----------------------------------------------------------------------------------------------------------------------------------
# analytic surface height of a tile (tests, heightmap cross-check)
# ----------------------------------------------------------------------------------------------------------------------------------
def surface_height(boxes: list[Box], xy: np.ndarray, floor: float = -100.0) -> np.ndarray:
    """Top surface height of the union of the boxes under the points ``xy`` (K, 2) in the box frame (vertical ray from above)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    top = np.full(len(xy), floor)
    for b in boxes:
        R = quat_to_mat(b.quat)
        o = np.concatenate((xy - b.pos[None, :2], np.full((len(xy), 1), -b.pos[2])), -1)  # point at z = 0 relative to the box center
        p0 = o @ R  # R^T (x - c) for row vectors
        dz = R[2]  # R^T e_z: direction of the vertical ray in the box frame
        lo, hi = np.full(len(xy), -np.inf), np.full(len(xy), np.inf)
        ok = np.ones(len(xy), dtype=bool)
        for i in range(3):
            if abs(dz[i]) < 1e-9:
                ok &= np.abs(p0[:, i]) <= b.half[i]
            else:
                t0, t1 = (-b.half[i] - p0[:, i]) / dz[i], (b.half[i] - p0[:, i]) / dz[i]
                lo, hi = np.maximum(lo, np.minimum(t0, t1)), np.minimum(hi, np.maximum(t0, t1))
        ok &= lo <= hi
        top = np.where(ok, np.maximum(top, hi), top)
    return top


# ----------------------------------------------------------------------------------------------------------------------------------
# arena
# ----------------------------------------------------------------------------------------------------------------------------------
@dataclass(kw_only=True)
class GoalArenaCfg:
    seed: int = 0
    """Seed of the tile randomization (the geometry is a deterministic function of the cfg)."""
    origin: tuple[float, float] | None = None
    """World position of the center of the tile (type 0, level 0). ``None`` (default): beside the reference tiles, from their actual grid: the arena
    lies on the +y side of the reference grid rectangle, ``reference_gap`` away from it and centred on x = 0 (levels along x, types along y)."""
    reference_gap: float = 10.0
    """ACP-unspecified: clear distance [m] between the reference tile grid and the arena (the scans reach 3 m, the robot may fall off a tile edge)."""
    types: tuple[str, ...] = ARENA_TYPES
    """Terrain types of the arena, in the order of ``TERRAIN_TYPES`` (the tiles are drawn in this order from one generator): ``ARENA_TYPES``."""


def _spec_geom_aabb(geom) -> tuple[np.ndarray, np.ndarray] | None:
    """World xy (lo, hi) of a box / cylinder / capsule geom of a (not yet compiled) spec, ``None`` for any other type."""
    names = {mujoco.mjtGeom.mjGEOM_BOX: "box", mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder", mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule"}
    kind = names.get(geom.type)
    if kind is None:
        return None
    quat = np.asarray(geom.quat, dtype=np.float64)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat / np.linalg.norm(quat))
    R = R.reshape(3, 3)
    size = np.asarray(geom.size, dtype=np.float64)
    if kind == "box":
        half = np.abs(R) @ size
    else:
        axis = np.abs(R[:, 2])
        half = size[1] * axis + size[0] * (1.0 if kind == "capsule" else np.sqrt(np.clip(1.0 - axis**2, 0.0, 1.0)))
    pos = np.asarray(geom.pos, dtype=np.float64)
    return pos[:2] - half[:2], pos[:2] + half[:2]


class GoalArena:
    """All tiles of the arena: ``tiles[type][level]``; tile id = ``type * NUM_LEVELS + level``.

    ``reference_bounds`` (a callable returning the (lo, hi) xy rectangle of the reference tile grid) places the arena when ``cfg.origin`` is ``None``; it is
    evaluated when the layout is used (spec build, tables), i.e. after the task cfg and the command line have fixed the tile size and count."""

    def __init__(self, cfg: GoalArenaCfg, reference_bounds: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None):
        self.cfg = cfg
        self.types = cfg.types
        self._reference_bounds = reference_bounds
        rng = np.random.default_rng(cfg.seed)
        self.tiles: list[list[GoalTile]] = []
        for name in self.types:
            self.tiles.append([BUILDERS[name](level / (NUM_LEVELS - 1), rng) for level in range(NUM_LEVELS)])

    @property
    def num_types(self) -> int:
        return len(self.types)

    @property
    def origin(self) -> np.ndarray:
        """World xy of the center of the tile (type 0, level 0)."""
        if self.cfg.origin is not None:
            return np.asarray(self.cfg.origin, dtype=np.float64)
        if self._reference_bounds is None:
            raise ValueError("GoalArenaCfg.origin is None: the arena needs the reference tile grid (reference_bounds) to be placed.")
        _, ref_hi = self._reference_bounds()
        x_lo = -NUM_LEVELS * TILE_SIZE[0] / 2  # centred on the x = 0 line of the (origin-centred) reference grid
        y_lo = ref_hi[1] + self.cfg.reference_gap
        return np.array([x_lo + TILE_SIZE[0] / 2, y_lo + TILE_SIZE[1] / 2])

    def tile_center(self, type_idx: int, level: int) -> np.ndarray:
        o = self.origin
        return np.array([o[0] + level * TILE_SIZE[0], o[1] + type_idx * TILE_SIZE[1], 0.0])

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) xy extent of the arena."""
        o = self.origin
        lo = o - np.array(TILE_SIZE) / 2
        hi = o + np.array([(NUM_LEVELS - 1) * TILE_SIZE[0], (self.num_types - 1) * TILE_SIZE[1]]) + np.array(TILE_SIZE) / 2
        return lo, hi

    def check_disjoint(self, spec: mujoco.MjSpec | None = None) -> None:
        """Assert that the arena rectangle does not intersect the reference tile grid and, with a ``spec``, none of the terrain geoms already in it
        (the reference tiles); AABB test, so it is conservative. Called with the spec before the arena geoms are added."""
        lo, hi = self.bounds
        if self._reference_bounds is not None:
            ref_lo, ref_hi = self._reference_bounds()
            if np.all(lo < ref_hi) and np.all(ref_lo < hi):
                raise AssertionError(f"Goal arena [{lo}, {hi}] overlaps the reference tile grid [{ref_lo}, {ref_hi}].")
        if spec is not None:
            for geom in spec.body("terrain").geoms:
                box = _spec_geom_aabb(geom)
                if box is not None and np.all(lo < box[1]) and np.all(box[0] < hi):
                    raise AssertionError(f"Terrain geom {geom.name!r} at [{box[0]}, {box[1]}] overlaps the goal arena [{lo}, {hi}].")

    def add_to_spec(self, spec: mujoco.MjSpec) -> None:
        """Add the boxes of all tiles to the ``terrain`` body (geoms named ``arena_<n>``)."""
        self.check_disjoint(spec)
        body = spec.body("terrain")
        n = 0
        for i in range(self.num_types):
            for level in range(NUM_LEVELS):
                c = self.tile_center(i, level)
                for b in self.tiles[i][level].boxes:
                    geom = body.add_geom(name=f"{ARENA_GEOM_PREFIX}{n}", type=mujoco.mjtGeom.mjGEOM_BOX, size=b.half, pos=b.pos + c, quat=b.quat)
                    geom.mass = 0
                    geom.rgba[:] = (0.62, 0.64, 0.68, 1.0)
                    n += 1

    def tables(self, device: str) -> "GoalArenaTables":
        return GoalArenaTables(self, device)


def goal_v_max_override() -> float:
    """``ACP_S3_VMAX`` [m/s]: cap of the ``move2goal`` speed gate on every tile (unset / 0: the tiles' own caps, 2.0 m/s and 0.8 on stairs).
    ``move2goal`` pays only below the cap. yzq's PartyMimic A.40: at 2.0 m/s the policy jumps 85 cm boxes and bounds
    up ladders; 0.8 caps every terrain at walking pace (alone it does not slow the box mounts: that is ``ACP_S3_QDX``)."""
    raw = os.environ.get("ACP_S3_VMAX", "").strip().lower()
    return 0.0 if raw in ("", "0", "off", "false", "no") else float(raw)


LADDER_FALL_FLOOR = 0.45
"""Default of ``ladder_fall_floor`` [m]: the G1 ladder / climb clips of sets/g1_main/v9 keep the pelvis >= 0.68 m above the floor (standing 0.75);
sitting on the bottom rung or lying under the ladder is below it."""


def ladder_fall_floor() -> float | None:
    """``ACP_S3_LADDER_FALL`` [m] (2026-12-13, user; default on, ``LADDER_FALL_FLOOR`` 0.45): pelvis height above the floor of a ladder tile below which
    a goal env has fallen (``GoalTile.fall_floor``). ``0`` / ``off`` restores the old ladder (no fall termination short of the floor - 0.25 m)."""
    raw = os.environ.get("ACP_S3_LADDER_FALL", "").strip().lower()
    if raw == "":
        return LADDER_FALL_FLOOR
    return None if raw in ("0", "off", "false", "no") else float(raw)


class GoalArenaTables:
    """Per-tile sampling data on the device: patches, headings and the style / termination masks."""

    def __init__(self, arena: GoalArena, device: str):
        self.device = device
        T = arena.num_types * NUM_LEVELS
        self.num_tiles = T
        flat = [(i, level, arena.tiles[i][level]) for i in range(arena.num_types) for level in range(NUM_LEVELS)]
        kmax_s = max(len(t.spawn) for _, _, t in flat)
        kmax_g = max(len(t.goal) for _, _, t in flat)

        def patches(attr: str, kmax: int) -> torch.Tensor:
            out = torch.zeros(T, kmax, 7)  # (cx, cy, z, hx, hy, yaw, weight), tile frame
            for n, (_, _, t) in enumerate(flat):
                for k, p in enumerate(getattr(t, attr)):
                    out[n, k] = torch.tensor([*p.center, *p.half, p.yaw, p.weight])
            return out

        to = lambda x: x.to(device)  # noqa: E731
        self.spawn, self.goal = to(patches("spawn", kmax_s)), to(patches("goal", kmax_g))
        # ``goal_progress`` (2026-12-05): 3D distance of a tile between the weighted patch centres of the spawn and the goal (the
        # potential is ``1 - d3 / progress_ref``; the per-episode samples lie within the patches, the centre distance is the scale)
        cs = (self.spawn[..., :3] * self.spawn[..., 6:7]).sum(-2) / self.spawn[..., 6].sum(-1, keepdim=True).clamp(min=1e-6)
        cg = (self.goal[..., :3] * self.goal[..., 6:7]).sum(-2) / self.goal[..., 6].sum(-1, keepdim=True).clamp(min=1e-6)
        self.progress_ref = (cg - cs).norm(dim=-1).clamp(min=0.3)
        self.origin = to(torch.tensor(np.stack([arena.tile_center(i, level) for i, level, _ in flat]), dtype=torch.float32))
        col = lambda f: to(torch.tensor([f(t) for _, _, t in flat]))  # noqa: E731
        self.face = col(lambda t: t.face).float()
        self.z_low = col(lambda t: t.z_low).float()
        self.v_max = col(lambda t: t.v_max).float()
        cap = goal_v_max_override()
        if cap > 0:  # ``ACP_S3_VMAX`` (2026-12-10, yzq's ``--goal_v_max``): walking pace on every tile (the stair tiles keep min(0.8, cap))
            self.v_max = self.v_max.clamp(max=cap)
        self.foot, self.stumble, self.slip = col(lambda t: t.foot), col(lambda t: t.stumble), col(lambda t: t.slip)
        self.foot_miss = col(lambda t: t.foot_miss)
        self.fall_floor = col(lambda t: float("nan") if t.fall_floor is None else t.fall_floor).float()
        """Per tile ``GoalTile.fall_floor`` [m above ``z_low``], NaN = off."""
        self.getup, self.lying, self.heading_any = col(lambda t: t.getup), col(lambda t: t.lying), col(lambda t: t.heading_any)
        self.yaw_range = col(lambda t: float("nan") if t.yaw_range is None else t.yaw_range).float()
        """Per tile spawn / goal heading range [rad] (``GoalTile.yaw_range``), NaN = the defaults."""
        self.type_of_tile = to(torch.tensor([i for i, _, _ in flat]))
        self.level_of_tile = to(torch.tensor([level for _, level, _ in flat]))
        self.num_types = arena.num_types

    def tile_id(self, terrain_type: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        return terrain_type * NUM_LEVELS + level

    def _sample(self, table: torch.Tensor, tile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Uniform point in a weight-chosen patch of each tile: world xyz (surface z) and the patch yaw."""
        n = len(tile)
        patch = table[tile]  # (n, K, 7)
        k = torch.multinomial(patch[..., 6], 1).squeeze(-1)
        p = patch[torch.arange(n, device=self.device), k]
        u = (2 * torch.rand(n, device=self.device) - 1) * p[:, 3]
        v = (2 * torch.rand(n, device=self.device) - 1) * p[:, 4]
        c, s = torch.cos(p[:, 5]), torch.sin(p[:, 5])
        xyz = self.origin[tile] + torch.stack((p[:, 0] + c * u - s * v, p[:, 1] + s * u + c * v, p[:, 2]), -1)
        return xyz, p[:, 5]

    def sample_spawn(self, tile: torch.Tensor) -> torch.Tensor:
        """World position (n, 3) of the spawn point (surface z) on each tile."""
        return self._sample(self.spawn, tile)[0]

    def sample_goal(self, tile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World goal position (n, 3) (x, y, surface z) and heading (n,) on each tile (``heading_any``: uniform, else travel heading +-
        ``FORWARD_HEADING_RANGE``, or +- the tile's ``yaw_range``)."""
        xyz, _ = self._sample(self.goal, tile)
        n = len(tile)
        uniform = (2 * torch.rand(n, device=self.device) - 1) * math.pi
        rng_ = torch.nan_to_num(self.yaw_range[tile], nan=FORWARD_HEADING_RANGE)
        forward = self.face[tile] + (2 * torch.rand(n, device=self.device) - 1) * rng_
        return xyz, torch.where(self.heading_any[tile], uniform, forward)

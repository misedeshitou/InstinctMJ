"""Recover the obstacles of the LAFAN obstacle takes from the reference motion (RP1) and put them into the terrain of the clips.

LAFAN1's obstacle takes (and a few others) were captured on real obstacles (boxes, walls, platforms, steep stairs), but the RP1 dataset
(``acp_motions_rp1_lafan_v*``, ``split_lafan`` clips of whole takes) has a flat floor only: the robot stands, sits and climbs in the air.
This script recovers the obstacles of a take from the motion and writes them as primitive boxes into the clips' terrains.

    python -m instinct_mj.scripts.acp.lafan_obstacles infer <dataset> --segments <SEGMENTS.tsv> --takes <take> [...] --work <dir> [--workers N]
    python -m instinct_mj.scripts.acp.lafan_obstacles build <dataset> --segments <SEGMENTS.tsv> --work <dir> --out <new dataset>
    python -m instinct_mj.scripts.acp.lafan_obstacles check <dataset> [--clips REGEX] [--out report.csv]

Run with ``CUDA_VISIBLE_DEVICES=""`` (CPU kinematics only).

Frames. ``split_lafan`` cut every take into clips and moved each clip in xy (``shift_x`` / ``shift_y`` of SEGMENTS.tsv, no rotation).
The obstacles are recovered once per take in the take frame (clip xy minus the shift), from all clips of the take together, so that
every clip of a take gets the same set of obstacles and adjacent clips agree at their common boundary.

infer (per take; all geometry is the robot's collision capsules of ``assets/acp_rp1``, each sampled by ``NS`` spheres along its axis):
  1. Support events: a contact link whose lowest point is more than ``Z_MIN`` above the floor and at rest (20th percentile of the speed
     of its points within 1.5 cm of the lowest one < ``V_STATIC``) for at least ``MIN_FRAMES`` frames. Feet (ankle roll links) always
     count. Pelvis (base_link) counts when its lowest point is below ``SIT_Z`` for at least ``SIT_FRAMES`` (sitting on something). The
     other contact links (knees, hands, elbows, pelvis) count only in the frames where nothing else carries the robot: no point of the
     robot within ``FLOOR_D`` of the floor and no foot event under way (a hand on a box in a vault, a knee on a box while climbing up).
     A static hand / knee / standing pelvis while the feet are on the floor or on an obstacle says nothing (arms held still).
     Height of an event = median lowest point over its frames; footprint = the horizontal discs of its spheres within 1.5 cm of the
     lowest point, over its frames.
  2. Free space: on a ``RES`` grid of the take, ``ceil(c)`` = lowest bottom (centre z - radius) of every sphere of the robot whose
     horizontal disc covers cell c, over the whole take. The spheres of an event's link during the event (+- ``PAD`` frames) go into a
     separate per-event map, so an obstacle may rise to its own contacts but not into the contacts of another obstacle.
  3. Obstacles are floor-standing boxes (top at the event height, bottom on the floor, any yaw). Events of similar height
     (``H_TOL``) close to each other (``LINK_D``) are one cluster; the box of a cluster covers its footprint cells and every cell
     inside it must be free up to the top (``ceil >= top - CEIL_TOL``, own events excluded). For every yaw of a ``YAW_STEP`` grid the
     bounding rectangle of the footprint is grown side by side in ``RES`` steps, at most ``GROW`` beyond the footprint, while it stays
     free; the yaw with the largest grown rectangle wins (ties: the smallest footprint rectangle, then the take's main yaw). A cluster
     whose rectangle is not free at any yaw is split in two (k-means on the event centres) and retried; single events that still do not
     fit are reported ("unfit"). Boxes of the same height whose union rectangle is free are merged.
  4. Residual: frames where no point of the robot is within ``FLOOR_D`` of the new terrain (floor or boxes) for more than 0.5 s are
     reported with the CoM vertical acceleration (a ballistic flight has ~ -g: a real jump, not a missing obstacle).
  Output ``<work>/<take>.yaml``: the boxes (take frame), the events, the unfit events, the residual flights.

build: a copy of the dataset where the clips of the inferred takes that touch a box (an event of the take falls into the clip) get their
own terrain ``terrains/<clip>.{geoms.yaml,stl}`` = the floor of the source terrain + all boxes of the take moved by the clip's shift;
their motion files are copied unchanged (sidecars are relabelled afterwards with ``label_contacts --robot rp1``); every other clip and
sidecar is a symlink to the source. ``obstacles.yaml``: per changed clip the boxes in the clip frame.

check (per clip, any terrain of geoms.yaml boxes): longest whole-body flight (sidecar ``min_dist`` of the nine contact links > 3 cm, the
definition of the termination analysis), the same with every collision capsule; penetration of the robot into the boxes
(``mj_geomDistance`` between every collision geom of the robot and every box, not the contact solver); distance of the feet / hands
to the box they are labelled on (sidecar ``min_dist`` in contact frames with the contact above the floor); sliding of the feet in
contact on a box (contact position speed).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import multiprocessing
import os
import re
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy import ndimage

FPS = 50.0
NS = 7  # spheres per capsule
RES = 0.02  # grid [m]
Z_MIN = 0.05  # an event's lowest point is above this
V_STATIC = 0.3  # m/s
MIN_FRAMES = 4
SIT_Z = 0.55  # pelvis lowest point below this while at rest: sitting
SIT_FRAMES = 15
FLOOR_D = 0.03  # a point of the robot this close to the floor carries it
PAD = 3  # frames around an event that belong to it in the free-space map
H_TOL = 0.03  # events closer than this in height may share a box ...
H_SPAN = 0.04  # ... and the events of one box span at most this much (split at the largest height gap otherwise)
LINK_D = 0.6  # events of one box are at most this far apart (footprints)
CEIL_TOL = 0.02  # a box may rise this much above the lowest passing point (retargeting noise)
H_SLACK = 0.015  # m, the discs of the free-space map are this much smaller than the spheres (a toe may touch a riser)
YAW_STEP = 3.0  # deg
GROW = 0.4  # m, growth of a box beyond its footprint per side
MIN_SIDE = 0.1  # m, a box narrower than this is not made (its events are reported as unfit; a wider box may still be narrow, see the report)
AIR_S = 0.5
TOP_PEN = 0.015  # m, see the top refinement
TOP_HOVER = 0.02  # m

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
OTHER = ("left_wrist_link", "right_wrist_link", "left_knee_link", "right_knee_link", "base_link", "left_elbow_link", "right_elbow_link")


# ----------------------------------------------------------------------------------------------------------------------------- robot
class Robot:
    def __init__(self):
        from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

        self.spec_fn = get_acp_rp1_spec
        self.m = get_acp_rp1_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.names = [self.m.joint(i).name for i in range(1, self.m.njnt)]
        self.coll = [g for g in range(self.m.ngeom) if self.m.geom_contype[g]]
        if any(self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE for g in self.coll):
            raise SystemExit("expected capsule collision geoms only")
        self.link = np.array([self.m.body(self.m.geom_bodyid[g]).name for g in self.coll])
        self.r = np.repeat(self.m.geom_size[self.coll, 0], NS)  # per sphere
        self.sphere_link = np.repeat(self.link, NS)

    def spheres(self, P: np.ndarray, Q: np.ndarray, J: np.ndarray) -> np.ndarray:
        """Sphere centres (T, G * NS, 3) of the collision capsules."""
        s = np.linspace(-1, 1, NS)
        out = np.zeros((len(P), len(self.coll), NS, 3))
        m, d = self.m, self.d
        for t in range(len(P)):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = P[t], Q[t], J[t]
            mujoco.mj_kinematics(m, d)
            ax = d.geom_xmat[self.coll].reshape(-1, 3, 3)[:, :, 2] * m.geom_size[self.coll, 1:2]
            out[t] = d.geom_xpos[self.coll][:, None] + s[None, :, None] * ax[:, None]
        return out.reshape(len(P), -1, 3)


def load_motion(path: Path, names: list[str]):
    mo = np.load(path)
    jn = [str(n) for n in mo["joint_names"]]
    return (mo["base_pos_w"].astype(np.float64), mo["base_quat_w"].astype(np.float64), mo["joint_pos"][:, [jn.index(n) for n in names]].astype(np.float64))


def read_segments(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or line.startswith("clip\t") or not line.strip():
            continue
        f = line.split("\t")
        rows.append(dict(clip=f[0], take=f[1], start=int(f[2]), end=int(f[3]), shift=np.array([float(f[6]), float(f[7])])))
    return rows


def dataset_entries(ds: Path) -> dict[str, dict]:
    meta = yaml.safe_load((ds / "metadata.yaml").read_text())
    terr = {t["terrain_id"]: t for t in meta["terrains"]}
    return {Path(e["motion_file"]).stem: dict(entry=e, terrain=terr[e["terrain_id"]]) for e in meta["motion_files"]}


# ------------------------------------------------------------------------------------------------------------------------- grid maps
class Grid:
    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo = np.floor(lo / RES) * RES - 0.5
        self.n = np.ceil((hi + 0.5 - self.lo) / RES).astype(int) + 1

    def idx(self, xy: np.ndarray) -> np.ndarray:
        return np.floor((xy - self.lo) / RES).astype(int)

    def centres(self, i0, i1, j0, j1) -> np.ndarray:
        x = self.lo[0] + (np.arange(i0, i1) + 0.5) * RES
        y = self.lo[1] + (np.arange(j0, j1) + 0.5) * RES
        return np.stack(np.meshgrid(x, y, indexing="ij"), -1)


def min_map(grid: Grid, xy: np.ndarray, zb: np.ndarray, r: np.ndarray, box=None) -> tuple[np.ndarray, tuple]:
    """Lowest bottom over the discs (xy, radius r) of spheres with bottoms zb, on the grid (or the sub-box (i0, i1, j0, j1))."""
    ij = grid.idx(xy)
    if box is None:
        pad = int(np.ceil(r.max() / RES)) + 1 if len(r) else 1
        box = (max(ij[:, 0].min() - pad, 0), min(ij[:, 0].max() + pad + 1, grid.n[0]), max(ij[:, 1].min() - pad, 0), min(ij[:, 1].max() + pad + 1, grid.n[1]))
    i0, i1, j0, j1 = box
    out = np.full((i1 - i0, j1 - j0), np.inf)
    for rv in np.unique(r):
        k = r == rv
        loc = ij[k] - [i0, j0]
        ok = (loc[:, 0] >= 0) & (loc[:, 0] < i1 - i0) & (loc[:, 1] >= 0) & (loc[:, 1] < j1 - j0)
        cm = np.full(out.shape, np.inf)
        np.minimum.at(cm, (loc[ok, 0], loc[ok, 1]), zb[k][ok])
        rr = int(np.ceil(rv / RES))
        yy, xx = np.mgrid[-rr : rr + 1, -rr : rr + 1]
        fp = (xx**2 + yy**2) * RES**2 <= (rv + RES * 0.71) ** 2
        out = np.minimum(out, ndimage.grey_erosion(cm, footprint=fp, mode="constant", cval=np.inf))
    return out, box


# ------------------------------------------------------------------------------------------------------------------------- inference
def lowest_and_speed(C: np.ndarray, zb: np.ndarray):
    """Per frame lowest bottom of a link's spheres, the mask of its spheres within 1.5 cm of it and their 20th percentile speed."""
    low = zb.min(1)
    near = zb <= low[:, None] + 0.015
    v = np.linalg.norm(np.gradient(C, 1 / FPS, axis=0), axis=-1)
    vm = np.where(near, v, np.nan)
    sp = np.nanpercentile(vm, 20, axis=1)
    return low, near, sp


def runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, t, T = [], 0, len(mask)
    while t < T:
        if mask[t]:
            u = t
            while u < T and mask[u]:
                u += 1
            if u - t >= min_len:
                out.append((t, u))
            t = u
        else:
            t += 1
    return out


def rect_cells(uv: np.ndarray, rect) -> np.ndarray:
    return (uv[..., 0] >= rect[0]) & (uv[..., 0] <= rect[1]) & (uv[..., 1] >= rect[2]) & (uv[..., 1] <= rect[3])


def in_box(xy: np.ndarray, b: dict) -> np.ndarray:
    y = np.radians(b["yaw"])
    Rm = np.array([[np.cos(y), np.sin(y)], [-np.sin(y), np.cos(y)]])
    uv = (xy - b["centre"]) @ Rm.T
    return np.all(np.abs(uv) <= np.asarray(b["half"]) + 1e-9, axis=-1)


def fit_box(cent: np.ndarray, free: np.ndarray, sup: np.ndarray, yaws: list[float], main_yaw: float | None):
    """Largest free rectangle (any yaw of ``yaws``) that covers the free part of the support cells ``sup`` (local grid of cell centres
    ``cent``; ``free``: cells where the box may stand). Per yaw: the bounding rectangle of the free support cells, shrunk side by side
    (the side that loses the fewest support cells) until it is free, then grown side by side up to ``GROW``. Best yaw: most support
    cells covered, then the largest area, then the smallest seed rectangle, then the take's main yaw. Returns dict(yaw, centre, half,
    covered = fraction of the support cells under the box) or None."""
    sp_all = cent[sup]
    sp = cent[sup & free]
    if not len(sp) or len(sp) < 0.2 * len(sp_all):
        return None
    best = None
    h = RES / 2
    for yd in yaws:
        y = np.radians(yd)
        Rm = np.array([[np.cos(y), np.sin(y)], [-np.sin(y), np.cos(y)]])  # world -> box frame
        uv = cent @ Rm.T
        su = sp @ Rm.T
        rect = [su[:, 0].min() - h, su[:, 0].max() + h, su[:, 1].min() - h, su[:, 1].max() + h]
        area0 = (rect[1] - rect[0]) * (rect[3] - rect[2])
        while rect[0] < rect[1] and rect[2] < rect[3]:
            inside = rect_cells(uv, rect)
            if free[inside].all():
                break
            nb = int((~free[inside]).sum())
            cand = []
            for s in range(4):
                trial = list(rect)
                trial[s] += -RES if s % 2 else RES
                ins = rect_cells(uv, trial)
                cand.append((int((~free[ins]).sum()), -int(rect_cells(su, trial).sum()), s, trial))
            # among the moves that free a cell: most support kept, then fewest blocked cells left
            cand = [c for c in cand if c[0] < nb] or cand
            cand.sort(key=lambda c: (c[1], c[0]))
            rect = cand[0][3]
        if not (rect[0] < rect[1] and rect[2] < rect[3]):
            continue
        n_cov = int(rect_cells(su, rect).sum())
        if n_cov < 0.2 * len(sp_all):
            continue
        r0 = list(rect)
        lim = [r0[0] - GROW, r0[1] + GROW, r0[2] - GROW, r0[3] + GROW]
        grow = [True] * 4
        while any(grow):
            for s in range(4):
                if not grow[s]:
                    continue
                trial = list(rect)
                trial[s] += RES if s % 2 else -RES
                if (s % 2 and trial[s] > lim[s]) or (not s % 2 and trial[s] < lim[s]):
                    grow[s] = False
                    continue
                if free[rect_cells(uv, trial)].all():
                    rect = trial
                else:
                    grow[s] = False
        n_cov = int(rect_cells(su, rect).sum())
        area = (rect[1] - rect[0]) * (rect[3] - rect[2])
        dyaw = 0.0 if main_yaw is None else abs(((yd - main_yaw) + 45) % 90 - 45)
        key = (round(n_cov / max(len(sp_all), 1) * 20), round(area / 0.02), -round(area0 / 0.002), -dyaw)
        if best is None or key > best[0]:
            cu, cv = (rect[0] + rect[1]) / 2, (rect[2] + rect[3]) / 2
            c = np.array([cu, cv]) @ Rm  # box frame -> world
            best = (key, dict(yaw=float(yd), centre=c, half=np.array([(rect[1] - rect[0]) / 2, (rect[3] - rect[2]) / 2]),
                              covered=n_cov / max(len(sp_all), 1)))  # fmt: skip
    return None if best is None else best[1]


def infer_take(args_tuple) -> dict:
    ds, seg_path, take, work = args_tuple
    ds, work = Path(ds), Path(work)
    robot = Robot()
    segs = [s for s in read_segments(Path(seg_path)) if s["take"] == take]
    ent = dataset_entries(ds)
    segs = [s for s in segs if s["clip"] in ent]
    P, Q, J, clip_of = [], [], [], []
    bounds = {}
    for s in segs:
        p, q, j = load_motion(ds / ent[s["clip"]]["entry"]["motion_file"], robot.names)
        p = p.copy()
        p[:, :2] -= s["shift"]
        bounds[s["clip"]] = (len(clip_of), len(clip_of) + len(p))
        P.append(p), Q.append(q), J.append(j)
        clip_of += [s["clip"]] * len(p)
    P, Q, J = np.concatenate(P), np.concatenate(Q), np.concatenate(J)
    T = len(P)
    C = robot.spheres(P, Q, J)  # (T, S, 3)
    R = robot.r
    ZB = C[..., 2] - R
    on_floor = ZB.min(1) < FLOOR_D

    # 1. events
    events = []
    foot_active = np.zeros(T, bool)
    link_data = {}
    for l in FEET + OTHER:
        k = robot.sphere_link == l
        low, near, sp = lowest_and_speed(C[:, k], ZB[:, k])
        link_data[l] = (k, low, near, sp)
    for l in FEET:
        k, low, near, sp = link_data[l]
        for t0, t1 in runs((low > Z_MIN) & (sp < V_STATIC), MIN_FRAMES):
            events.append(dict(link=l, t0=t0, t1=t1))
            foot_active[t0:t1] = True
    unsupported = ~on_floor & ~foot_active
    for l in OTHER:
        k, low, near, sp = link_data[l]
        stat = (low > Z_MIN) & (sp < V_STATIC)
        for t0, t1 in runs(stat, MIN_FRAMES):
            sit = l == "base_link" and (t1 - t0) >= SIT_FRAMES and np.median(low[t0:t1]) < SIT_Z
            if sit or unsupported[t0:t1].mean() >= 0.5:
                events.append(dict(link=l, t0=t0, t1=t1, why="sit" if sit else "unsupported"))
    for e in events:
        k, low, near, sp = link_data[e["link"]]
        t0, t1 = e["t0"], e["t1"]
        e["h"] = float(np.median(low[t0:t1]))
        cc = C[t0:t1][:, k][near[t0:t1]]
        rr = np.broadcast_to(R[k], near[t0:t1].shape)[near[t0:t1]]
        e["fp_xy"], e["fp_r"] = cc[:, :2], rr
        e["xy"] = cc[:, :2].mean(0)
        e["clip"] = clip_of[t0]
        e["dur"] = (t1 - t0) / FPS
    # 2. free space
    xy_all = C[..., :2].reshape(-1, 2)
    grid = Grid(xy_all.min(0), xy_all.max(0))
    owner = np.full(C.shape[:2], -1)
    for i, e in enumerate(events):
        k = link_data[e["link"]][0]
        a, b = max(e["t0"] - PAD, 0), min(e["t1"] + PAD, T)
        # only the spheres of the link within 1.5 cm of its lowest point (the touching ones), and not far below the event (a foot that is
        # still on the floor in the padding frames carves the box as any other point)
        near = link_data[e["link"]][2][a:b] & (ZB[a:b][:, k] >= e["h"] - 2 * CEIL_TOL)
        sub = owner[a:b][:, k]
        sub[(sub < 0) & near] = i
        owner[a:b, np.where(k)[0]] = sub
    rr = np.broadcast_to(np.maximum(R - H_SLACK, 0.0), owner.shape)
    m = owner < 0
    ceil_free, _ = min_map(grid, C[..., :2][m], ZB[m], rr[m], box=(0, grid.n[0], 0, grid.n[1]))
    ev_maps = []
    for i, e in enumerate(events):
        mm = owner == i
        mp, box = min_map(grid, C[..., :2][mm], ZB[mm], rr[mm])
        ev_maps.append((mp, box))
        # footprint cells: cells whose centre is inside a footprint disc
        fpm, fbox = min_map(grid, e["fp_xy"], np.zeros(len(e["fp_r"])), np.asarray(e["fp_r"]))
        e["fp_box"], e["fp_cells"] = fbox, np.isfinite(fpm)
        e["fp_pts"] = grid.centres(*fbox)[e["fp_cells"]]

    # 3. clusters -> boxes
    n = len(events)
    order = sorted(range(n), key=lambda i: events[i]["h"])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(n):
        for b in range(a + 1, n):
            ea, eb = events[order[a]], events[order[b]]
            if eb["h"] - ea["h"] > H_TOL:
                break
            dmin = np.min(np.linalg.norm(ea["fp_xy"][::5, None] - eb["fp_xy"][None, ::5], axis=-1))
            if dmin <= LINK_D:
                parent[find(order[a])] = find(order[b])
    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    clusters = list(clusters.values())

    yaws = list(np.arange(0.0, 90.0, YAW_STEP))

    def try_cluster(idx: list[int], main_yaw, yaws_try=None):
        hs = np.array([events[i]["h"] for i in idx])
        w = np.array([events[i]["dur"] for i in idx])
        top = float((hs.min() + hs.max()) / 2)  # mid-range: every event within H_SPAN / 2 of the top
        # local grid around the footprints
        bx = np.array([events[i]["fp_box"] for i in idx])
        # the window must hold every rectangle fit_box may try (a rotated bounding rectangle of the footprint reaches up to half the
        # diagonal of its axis-aligned box beyond it, plus the growth along the rotated axes); cells outside the window are not checked
        diag = np.hypot(bx[:, 1].max() - bx[:, 0].min(), bx[:, 3].max() - bx[:, 2].min()) * RES
        g = int(np.ceil((0.5 * diag + 1.42 * GROW + 0.1) / RES))
        i0, i1 = max(bx[:, 0].min() - g, 0), min(bx[:, 1].max() + g, grid.n[0])
        j0, j1 = max(bx[:, 2].min() - g, 0), min(bx[:, 3].max() + g, grid.n[1])
        ceil = ceil_free[i0:i1, j0:j1].copy()
        own = set(idx)
        for k2, (mp, (a0, a1, b0, b1)) in enumerate(ev_maps):
            if k2 in own:
                continue
            u0, u1, v0, v1 = max(a0, i0), min(a1, i1), max(b0, j0), min(b1, j1)
            if u0 < u1 and v0 < v1:
                ceil[u0 - i0 : u1 - i0, v0 - j0 : v1 - j0] = np.minimum(ceil[u0 - i0 : u1 - i0, v0 - j0 : v1 - j0], mp[u0 - a0 : u1 - a0, v0 - b0 : v1 - b0])
        free = ceil >= top - CEIL_TOL
        sup = np.zeros(ceil.shape, bool)
        for i in idx:
            a0, a1, b0, b1 = events[i]["fp_box"]
            u0, u1, v0, v1 = max(a0, i0), min(a1, i1), max(b0, j0), min(b1, j1)
            sup[u0 - i0 : u1 - i0, v0 - j0 : v1 - j0] |= events[i]["fp_cells"][u0 - a0 : u1 - a0, v0 - b0 : v1 - b0]
        cent = grid.centres(i0, i1, j0, j1)
        fit = fit_box(cent, free, sup, yaws_try or yaws, main_yaw)
        if fit is not None and 2 * min(fit["half"]) < MIN_SIDE - 1e-6:
            fit = None
        if fit is not None:
            fit["top"] = top
            cov = {i: float(in_box(events[i]["fp_pts"], fit).mean()) for i in idx}
            fit["events"] = [i for i in idx if cov[i] >= 0.2]
            fit["left"] = [i for i in idx if cov[i] < 0.2]
            if not fit["events"]:
                return None
        return fit

    def kmeans2(idx):
        pts = np.array([events[i]["xy"] for i in idx])
        c = pts[[0, int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))]]
        for _ in range(20):
            lab = np.argmin(np.linalg.norm(pts[:, None] - c[None], axis=-1), 1)
            if lab.min() == lab.max():
                break
            c = np.array([pts[lab == q].mean(0) for q in range(2)])
        return [[i for i, q in zip(idx, lab) if q == 0], [i for i, q in zip(idx, lab) if q == 1]]

    def fit_all(main_yaw, yaws_first):
        boxes, unfit = [], []
        stack = sorted(clusters, key=lambda c: -sum(events[i]["dur"] for i in c))
        while stack:
            idx = stack.pop(0)
            hs = sorted(idx, key=lambda i: events[i]["h"])
            if events[hs[-1]]["h"] - events[hs[0]]["h"] > H_SPAN:
                g = int(np.argmax(np.diff([events[i]["h"] for i in hs]))) + 1
                stack = [hs[:g], hs[g:]] + stack
                continue
            fit = try_cluster(idx, main_yaw, yaws_first) if yaws_first else None
            if fit is None:
                fit = try_cluster(idx, main_yaw)
            if fit is not None:
                boxes.append(fit)
                if main_yaw is None:
                    main_yaw = fit["yaw"]
                if fit["left"]:
                    stack = [fit["left"]] + stack
                continue
            if len(idx) == 1:
                unfit.append(idx[0])
                continue
            parts = kmeans2(idx)
            if not parts[0] or not parts[1]:
                parts = [[i] for i in idx]
            stack = parts + stack
        return boxes, unfit, main_yaw

    # pass 1: any yaw; the take's main yaw (mod 90, weighted by events); pass 2: yaws near the main yaw first
    boxes, unfit, main_yaw = fit_all(None, None)
    if boxes:
        w = np.array([len(b["events"]) for b in boxes], float)
        ang = np.radians(np.array([b["yaw"] for b in boxes]) * 4)
        main_yaw = float(np.degrees(np.arctan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum())) / 4) % 90
        main_yaw = round(main_yaw / YAW_STEP) * YAW_STEP % 90
        near = [(main_yaw + k * YAW_STEP) % 90 for k in (0, -1, 1)]
        boxes, unfit, _ = fit_all(main_yaw, near)
    # merge boxes of the same height whose union fits
    merged = True
    while merged:
        merged = False
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                hh = [events[i]["h"] for i in boxes[a]["events"] + boxes[b]["events"]]
                if max(hh) - min(hh) > H_SPAN:
                    continue
                if np.linalg.norm(boxes[a]["centre"] - boxes[b]["centre"]) > np.linalg.norm(boxes[a]["half"]) + np.linalg.norm(boxes[b]["half"]) + LINK_D:
                    continue
                fit = try_cluster(boxes[a]["events"] + boxes[b]["events"], main_yaw, [boxes[a]["yaw"], boxes[b]["yaw"]])
                if fit is not None and not fit["left"]:
                    boxes[a] = fit
                    del boxes[b]
                    merged = True
                    break
            if merged:
                break

    # 3b. top refinement: a stance foot sinks a few cm into its support now and then (retargeting); lower a box whose top is pierced by
    # more than TOP_PEN (99th percentile over the frames of the take) by the excess, as long as its events stay within TOP_HOVER above it
    for bxd in boxes:
        y = np.radians(bxd["yaw"])
        Rm = np.array([[np.cos(y), np.sin(y)], [-np.sin(y), np.cos(y)]])
        uv = (C[..., :2] - bxd["centre"]) @ Rm.T
        inside = np.all(np.abs(uv) <= bxd["half"], axis=-1)
        pen = np.where(inside & (ZB > bxd["top"] - 0.15), bxd["top"] - ZB, 0.0).max(1)
        pen = pen[pen > 0]
        bxd["top0"] = bxd["top"]
        if len(pen):
            ex = float(np.percentile(pen, 99)) - TOP_PEN
            hmax = max(events[i]["h"] for i in bxd["events"])
            if ex > 0:
                bxd["top"] = max(bxd["top"] - ex, hmax - TOP_HOVER, bxd["top"] - 0.03)

    # 4. residual flights over the new terrain: gap of every sphere to the floor and to the box columns
    def box_gap(bxd, Cs, Rs):
        y = np.radians(bxd["yaw"])
        Rm = np.array([[np.cos(y), np.sin(y)], [-np.sin(y), np.cos(y)]])
        uv = (Cs[..., :2] - bxd["centre"]) @ Rm.T
        du = np.maximum(np.abs(uv) - bxd["half"], 0)
        dz = np.maximum(Cs[..., 2] - bxd["top"], 0)
        return np.sqrt((du**2).sum(-1) + dz**2) - Rs

    gaps = np.stack([box_gap(bxd, C, R).min(1) for bxd in boxes], 1) if boxes else np.full((T, 0), np.inf)
    gap = np.minimum(ZB.min(1), gaps.min(1) if boxes else np.inf)
    com_z = P[:, 2]
    flights = []
    for t0, t1 in runs(gap > FLOOR_D, int(AIR_S * FPS) + 1):
        az = np.gradient(np.gradient(com_z[t0:t1], 1 / FPS), 1 / FPS)
        flights.append(dict(clip=clip_of[t0], t0=int(t0 - bounds[clip_of[t0]][0]), frames=int(t1 - t0), base_az=round(float(np.median(az)), 2),
                            gap_med=round(float(np.median(gap[t0:t1])), 3)))  # fmt: skip
    # clips that touch a box: an event of the clip belongs to a box, or the robot is within FLOOR_D of a box for MIN_FRAMES frames
    touch = {events[i]["clip"] for bxd in boxes for i in bxd["events"]}
    for c, (a0, a1) in bounds.items():
        if boxes and any(len(runs(gaps[a0:a1, q] < FLOOR_D, MIN_FRAMES)) for q in range(len(boxes))):
            touch.add(c)
    clips_touch = sorted(touch)
    def blocker(i):
        """What occupies the footprint of an unfit event below its height: links, clips, frames of the lowest passing spheres."""
        e = events[i]
        a0, a1, b0, b1 = e["fp_box"]
        cells = np.argwhere(e["fp_cells"]) + [a0, b0]
        ij = grid.idx(C[..., :2].reshape(-1, 2)).reshape(T, -1, 2)
        hit = np.zeros(C.shape[:2], bool)
        key = set(map(tuple, cells))
        lo = cells.min(0) - 3
        hi = cells.max(0) + 3
        cand = (ij[..., 0] >= lo[0]) & (ij[..., 0] <= hi[0]) & (ij[..., 1] >= lo[1]) & (ij[..., 1] <= hi[1]) & (ZB < e["h"] - CEIL_TOL) & (owner != i)
        tt, ss = np.nonzero(cand)
        sel = [(t, s_) for t, s_ in zip(tt, ss) if tuple(ij[t, s_]) in key]
        if not sel:
            return "none"
        tt = np.array([t for t, _ in sel])
        links = sorted({robot.sphere_link[s_] for _, s_ in sel})
        zz = min(ZB[t, s_] for t, s_ in sel)
        cl = sorted({clip_of[t] for t in tt})
        return f"{len(tt)} spheres, lowest {zz:.2f}, links {','.join(l.replace('_link', '') for l in links)}, take frames {tt.min()}-{tt.max()}, clips {','.join(c.split('_')[-1] for c in cl)}"

    out = dict(
        take=take, frames=int(T), main_yaw=main_yaw,
        boxes=[dict(centre=[round(float(v), 4) for v in b["centre"]], half=[round(float(v), 4) for v in b["half"]], top=round(float(b["top"]), 4), top_fit=round(float(b["top0"]), 4),
                    yaw=round(float(b["yaw"]), 2), n_events=len(b["events"]),
                    clips=sorted({events[i]["clip"] for i in b["events"]}),
                    links=sorted({events[i]["link"] for i in b["events"]})) for b in boxes],
        unfit=[dict(clip=events[i]["clip"], link=events[i]["link"], t0=int(events[i]["t0"] - bounds[events[i]["clip"]][0]), frames=int(events[i]["t1"] - events[i]["t0"]),
                    h=round(events[i]["h"], 3), xy=[round(float(v), 3) for v in events[i]["xy"]], why=blocker(i)) for i in unfit],
        events=[dict(clip=e["clip"], link=e["link"], t0=int(e["t0"] - bounds[e["clip"]][0]), frames=int(e["t1"] - e["t0"]), h=round(e["h"], 3),
                     xy=[round(float(v), 3) for v in e["xy"]], why=e.get("why", "foot")) for e in events],
        clips_touch=clips_touch, flights=flights,
    )  # fmt: skip
    work.mkdir(parents=True, exist_ok=True)
    (work / f"{take}.yaml").write_text(yaml.safe_dump(out, sort_keys=False, width=200))
    print(f"{take}: {T} frames, {len(events)} events, {len(boxes)} boxes, {len(unfit)} unfit, {len(flights)} flights > {AIR_S} s", flush=True)
    return out


# ----------------------------------------------------------------------------------------------------------------------------- build
def box_geom(c, half, top, yaw) -> dict:
    y = np.radians(yaw)
    r5 = lambda v: round(float(v), 5)  # noqa: E731
    return {"type": "box", "pos": [r5(c[0]), r5(c[1]), r5(top / 2)], "quat": [r5(np.cos(y / 2)), 0.0, 0.0, r5(np.sin(y / 2))],
            "size": [r5(half[0]), r5(half[1]), r5(top / 2)]}  # fmt: skip


def write_stl(geoms: list[dict], path: Path) -> None:
    mesh = []
    for g in geoms:
        q = np.asarray(g.get("quat", [1, 0, 0, 0]), float)
        T = trimesh.transformations.quaternion_matrix(q)
        T[:3, 3] = g["pos"]
        mesh.append(trimesh.creation.box(extents=2 * np.asarray(g["size"], float), transform=T))
    trimesh.util.concatenate(mesh).export(path)


def build(args) -> None:
    src, out, work = args.dataset.resolve(), args.out, args.work
    if out.exists():
        raise SystemExit(f"{out} exists")
    segs = {s["clip"]: s for s in read_segments(args.segments)}
    meta = yaml.safe_load((src / "metadata.yaml").read_text())
    terr = {t["terrain_id"]: t for t in meta["terrains"]}
    takes = {}
    for f in sorted(work.glob("*.yaml")):
        d = yaml.safe_load(f.read_text())
        if "take" in d and d["boxes"]:
            takes[d["take"]] = d
    (out / "motions").mkdir(parents=True)
    (out / "terrains").mkdir()
    for f in (src / "terrains").iterdir():
        os.symlink(f.resolve(), out / "terrains" / f.name)
    new_meta = {"terrains": list(meta["terrains"]), "motion_files": []}
    tid = max(terr) + 1
    changed = {}
    for e in meta["motion_files"]:
        clip = Path(e["motion_file"]).stem
        s = segs.get(clip)
        d = takes.get(s["take"]) if s else None
        stem = e["motion_file"][: -len(".npz")]
        if d is None or clip not in set(d["clips_touch"]) | set(args.extra_clips or []):
            for suf in (".npz", ".contacts.npz"):
                p = src / (stem + suf)
                if p.exists():
                    os.symlink(p.resolve(), out / (stem + suf))
            new_meta["motion_files"].append(e)
            continue
        floor = yaml.safe_load((src / terr[e["terrain_id"]]["terrain_geoms"]).read_text())
        geoms = list(floor) + [box_geom(np.asarray(b["centre"]) + s["shift"], b["half"], b["top"], b["yaw"]) for b in d["boxes"]]
        name = f"terrains/{clip}"
        (out / f"{name}.geoms.yaml").write_text(yaml.safe_dump(geoms, sort_keys=False))
        write_stl(geoms, out / f"{name}.stl")
        new_meta["terrains"].append({"terrain_id": tid, "terrain_file": f"{name}.stl", "terrain_geoms": f"{name}.geoms.yaml"})
        shutil.copy2((src / e["motion_file"]).resolve(), out / e["motion_file"])
        new_meta["motion_files"].append({**e, "terrain_id": tid})
        changed[clip] = dict(take=s["take"], terrain=f"{name}.geoms.yaml", boxes=geoms[len(floor) :])
        tid += 1
    (out / "metadata.yaml").write_text(yaml.safe_dump(new_meta, sort_keys=False))
    (out / "obstacles.yaml").write_text(yaml.safe_dump(dict(source=str(src), date=str(datetime.date.today()), clips=changed), sort_keys=False, width=200))
    # staging dataset for label_contacts (only the changed clips)
    st = out / "_relabel"
    st.mkdir()
    os.symlink(out / "motions", st / "motions")
    os.symlink(out / "terrains", st / "terrains")
    sm = {"terrains": [t for t in new_meta["terrains"] if t["terrain_id"] >= max(terr) + 1],
          "motion_files": [e for e in new_meta["motion_files"] if Path(e["motion_file"]).stem in changed]}  # fmt: skip
    (st / "metadata.yaml").write_text(yaml.safe_dump(sm, sort_keys=False))
    print(f"{len(changed)} clips with obstacles -> {out} (relabel: label_contacts --dataset {st} --robot rp1)")


# ----------------------------------------------------------------------------------------------------------------------------- check
def check_clip(args_tuple):
    ds, clip, mf, tg = args_tuple
    ds = Path(ds)
    robot = Robot()
    geoms = yaml.safe_load((ds / tg).read_text())
    boxes = geoms[1:]
    floor_top = geoms[0]["pos"][2] + geoms[0]["size"][2]
    P, Q, J = load_motion(ds / mf, robot.names)
    sc = np.load(ds / mf.replace(".npz", ".contacts.npz"))
    T = len(P)
    md = sc["min_dist"]
    low9 = md.min(1)
    air9 = runs(low9 > 0.03, 1)
    air9_longest = max([(b - a) for a, b in air9], default=0) / FPS
    res = dict(clip=clip, frames=T, n_boxes=len(boxes), air9_longest_s=round(air9_longest, 2), air9_frac=round(float((low9 > 0.03).mean()), 4))
    zb = robot.spheres(P, Q, J)[..., 2] - robot.r
    fl = np.maximum(floor_top - zb.min(1), 0)
    res.update(floor_pen_max_cm=round(float(fl.max()) * 100, 2), floor_pen_p99_cm=round(float(np.percentile(fl, 99)) * 100, 2))
    if boxes:
        spec = robot.spec_fn()
        for i, g in enumerate(boxes):
            spec.worldbody.add_geom(name=f"obst{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=g["size"], pos=g["pos"], quat=g.get("quat", [1, 0, 0, 0]), contype=0, conaffinity=0)
        m = spec.compile()
        d = mujoco.MjData(m)
        coll = [g for g in range(m.ngeom) if m.geom_contype[g]]
        bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obst{i}") for i in range(len(boxes))]
        bc = np.array([b["pos"] for b in boxes])
        brad = np.array([np.linalg.norm(b["size"]) for b in boxes])
        pen = np.zeros(T)
        pen_link = []
        allgap = np.full(T, np.inf)
        for t in range(T):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = P[t], Q[t], J[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_updateGeomXPos(m, d) if hasattr(mujoco, "mj_updateGeomXPos") else None
            gx = d.geom_xpos[coll]
            near = np.linalg.norm(gx[:, None] - bc[None], axis=-1) < (m.geom_rbound[coll][:, None] + brad[None] + 0.05)
            worst, wl = 0.0, ""
            gmin = np.inf
            for a, b in zip(*np.nonzero(near)):
                dist = mujoco.mj_geomDistance(m, d, coll[a], bids[b], 0.05, None)
                gmin = min(gmin, dist)
                if dist < worst:
                    worst, wl = dist, m.body(m.geom_bodyid[coll[a]]).name
            pen[t] = -worst
            allgap[t] = gmin
            if worst < -0.02:
                pen_link.append(wl)
        res.update(pen_max_cm=round(float(pen.max()) * 100, 2), pen_p99_cm=round(float(np.percentile(pen, 99)) * 100, 2),
                   pen_frames_gt2cm=int((pen > 0.02).sum()), pen_links=",".join(sorted(set(pen_link)))[:80])  # fmt: skip
        # contacts on boxes (contact above the floor)
        f, cp = sc["contact_flag"], sc["contact_pos_w"]
        onbox = f & (cp[..., 2] > floor_top + 0.03)
        dd = md[onbox]
        res.update(box_contact_frames=int(onbox.sum()), box_contact_links="".join("KkPLRelHh"[k] for k in range(9) if onbox[:, k].any()),
                   box_dist_p50_cm=round(float(np.median(dd)) * 100, 2) if len(dd) else None,
                   box_dist_p95_cm=round(float(np.percentile(dd, 95)) * 100, 2) if len(dd) else None)  # fmt: skip
        sl = []
        for k in (3, 4):
            on = onbox[:, k]
            v = np.linalg.norm(np.diff(cp[:, k, :2], axis=0), axis=-1) * FPS
            both = on[1:] & on[:-1] & (sc["contact_flag"][1:, k]) & (np.linalg.norm(sc["onset_pos_w"][1:, k] - sc["onset_pos_w"][:-1, k], axis=-1) < 1e-6)
            sl.append(v[both])
        sl = np.concatenate(sl)
        res.update(box_slide_p50=round(float(np.median(sl)), 3) if len(sl) else None, box_slide_p95=round(float(np.percentile(sl, 95)), 3) if len(sl) else None)
    return res


def check(args) -> None:
    ds = args.dataset
    ent = dataset_entries(ds)
    jobs = [(str(ds), c, v["entry"]["motion_file"], v["terrain"]["terrain_geoms"]) for c, v in sorted(ent.items()) if re.search(args.clips, c)]
    with multiprocessing.Pool(args.workers) as pool:
        rows = pool.map(check_clip, jobs)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(" ".join(f"{k}={r.get(k)}" for k in keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("infer")
    a.add_argument("dataset", type=Path)
    a.add_argument("--segments", type=Path, required=True)
    a.add_argument("--takes", nargs="+", required=True)
    a.add_argument("--work", type=Path, required=True)
    a.add_argument("--workers", type=int, default=1)
    b = sub.add_parser("build")
    b.add_argument("dataset", type=Path)
    b.add_argument("--segments", type=Path, required=True)
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--extra-clips", nargs="*", default=None, help="clips that get the take's boxes although no event falls into them")
    c = sub.add_parser("check")
    c.add_argument("dataset", type=Path)
    c.add_argument("--clips", default=".*")
    c.add_argument("--out", type=Path, default=None)
    c.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.cmd == "infer":
        jobs = [(str(args.dataset), str(args.segments), t, str(args.work)) for t in args.takes]
        if args.workers > 1:
            with multiprocessing.Pool(args.workers) as pool:
                pool.map(infer_take, jobs)
        else:
            for j in jobs:
                infer_take(j)
    elif args.cmd == "build":
        build(args)
    else:
        check(args)


if __name__ == "__main__":
    main()

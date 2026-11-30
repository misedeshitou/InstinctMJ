"""Real balance-beam mocap (AMASS KIT ``balance_on_beam`` / ``go_over_beam``) retargeted to RP1 by human-humanoid-tools (raw Newton IK CSV,
no IK repair) -> an ACP TerrainMotion beam dataset.

    python -m instinct_mj.scripts.acp.beam_mocap --csv-root <hhtools out> --out <dataset dir> [--width 0.30 | --margin 0.02] [--clips KIT/513/balance_on_beam01_poses ...]
    python -m instinct_mj.scripts.acp.beam_mocap --csv-root <hhtools out> --report       # per-clip beam and checks, nothing written

Input: ``<csv-root>/KIT/<subject>/<take>_poses.csv`` (``batch_mimic_retarget.py --robot rp1 --dataset amass``, 100 Hz, the 28-DoF RP1 joints).
Per clip:
  * joints: as ``r2r_to_acp`` (24-DoF ACP RP1, the wrist roll kept as the single wrist joint); 100 Hz -> 50 Hz (every 2nd frame). The joint
    angles and the body motion are not changed (no IK), the clip is only moved as a rigid body (yaw about z, translation).
  * stances: runs of >= ``NMIN`` frames in which a foot (``*_ankle_roll_link``) moves slower than ``VMAX``; the sole height of a stance is the
    median over its frames of the lowest point of the foot collision capsules. The floor is the median height of the lowest stances (within
    ``FLOOR_BAND`` of the lowest one); stances at least ``MIN_STEP`` above the floor are on the beam.
  * beam: its axis is the principal direction of the on-beam stance centres (oriented along the walk), the clip is turned so that it is +x.
    Width (user decision 2026-11-30: the motion is not changed, the beam is as wide as the feet of the raw retarget need): the lateral range of
    the on-beam footprints (per stance the median over its frames of the lowest / highest footprint y, the foot capsules +- their radius) plus
    ``--margin`` on each side; the clip is shifted so that the middle of that range is y = 0. hhtools puts the RP1 feet ~10 cm apart side by
    side where the human walks heel-to-toe on the beam, so these widths (0.18-0.30 m) are much wider than the human's beam. ``--width``
    gives every beam the same width instead (still centred on that range; a clip whose range plus the margin does not fit, beyond
    ``WIDTH_TOL``, is left out);
    acp_motions_rp1_beam_mocap_v1 uses ``--width 0.25`` (41 of the 94 clips fit; user decision 2026-12-01), the other 53 are kept in
    acp_motions_rp1_beam_mocap_wide_v1 (``--width 0.30 --clips ...``, not trained on). The beam starts halfway
    between the toe of the last floor stance before it and the heel of the first on-beam stance (at least ``END_GAP`` before that heel;
    ``END_PAD`` when there is no floor stance), and ends likewise. Top: the median on-beam sole height above the floor. The clip is shifted
    so that the floor top is z = 0 and the beam is centred at x = 0. Clips that step back onto the floor between two on-beam stances, or have
    a stance foot over the pit in the final layout (stepping down off the side of the beam), are left out.
  * terrain (as ``beam_to_train``, but the beam top is above the floor by the step of the mocap instead of flush with it): floor (top z = 0,
    0.5 m thick, the full tile width of ``terrain_layout.TILE_SIZE``) before and after the beam, a pit along the beam (its x extent, the full
    tile width) with its bottom ``goal_terrains.PIT_DEPTH`` below the floor, and the beam from the pit bottom up to its top.
Clips with fewer than 2 on-beam stances are left out. ``build.yaml`` records per clip the transform, the beam, the stances and the checks
(footprint outside the beam, stance feet over the pit, lowest point below the terrain). Contact sidecars: ``label_contacts --robot rp1``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
from instinct_mj.scripts.acp.beam_to_train import box, write_stl
from instinct_mj.scripts.acp.r2r_to_acp import FEET, capsule_bottoms, read_r2r_csv
from instinct_mj.tasks.acp.goal_terrains import PIT_DEPTH
from instinct_mj.tasks.acp.terrain_layout import TILE_SIZE

FPS_IN, FPS = 100.0, 50.0
VMAX, NMIN = 0.15, 3  # m/s, frames @ 50 Hz: a stance foot
FLOOR_BAND, MIN_STEP = 0.02, 0.02  # m
END_GAP, END_PAD = 0.02, 0.30  # m
CAPSULE_R = 0.01  # m, radius of the RP1 foot capsules (footprint = capsule end centres +- this)
WIDTH_TOL = 0.0005  # m, --width: a clip needing up to this much more (margin >= 1.975 cm instead of 2 cm) still fits


def runs(mask: np.ndarray, nmin: int) -> list[tuple[int, int]]:
    out, j = [], 0
    while j < len(mask):
        if mask[j]:
            k = j
            while k < len(mask) and mask[k]:
                k += 1
            if k - j >= nmin:
                out.append((j, k))
            j = k
        else:
            j += 1
    return out


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)  # fmt: skip


def load_clip(csv: Path, model: mujoco.MjModel) -> dict:
    meta, header, rows = read_r2r_csv(csv)
    if abs(float(meta.get("sample_rate", 0)) - FPS_IN) > 1e-6:
        raise ValueError(f"{csv}: sample_rate {meta.get('sample_rate')} != {FPS_IN}")
    rows = rows[:: int(round(FPS_IN / FPS))]
    col = {n: i for i, n in enumerate(header)}
    names = [model.joint(i).name for i in range(1, model.njnt)]
    joint_pos = np.stack([rows[:, col["dof_" + n.replace("_wrist_joint", "_wrist_roll_joint")]] for n in names], 1).astype(np.float64)
    base_pos = rows[:, [col["root_x"], col["root_y"], col["root_z"]]].astype(np.float64)
    base_quat = rows[:, [col["root_qw"], col["root_qx"], col["root_qy"], col["root_qz"]]].astype(np.float64)
    return dict(names=names, joint_pos=joint_pos, base_pos=base_pos, base_quat=base_quat)


def foot_kinematics(clip: dict, model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame and foot: body position (T, 2, 3), capsule bottom points (T, 2, P, 3); lowest point of all collision capsules (T, 3)."""
    data = mujoco.MjData(model)
    coll = [g for g in range(model.ngeom) if model.geom_contype[g] and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    feet = [[g for g in coll if model.geom_bodyid[g] == model.body(f).id] for f in FEET]
    T = len(clip["base_pos"])
    body, pts, low = np.zeros((T, 2, 3)), np.zeros((T, 2, 2 * len(feet[0]), 3)), np.zeros((T, 3))
    for t in range(T):
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = clip["base_pos"][t], clip["base_quat"][t], clip["joint_pos"][t]
        mujoco.mj_kinematics(model, data)
        for k, f in enumerate(FEET):
            body[t, k] = data.xpos[model.body(f).id]
            pts[t, k] = capsule_bottoms(model, data, feet[k])
        allp = capsule_bottoms(model, data, coll)
        low[t] = allp[allp[:, 2].argmin()]
    return body, pts, low


def stances(body: np.ndarray, pts: np.ndarray) -> list[dict]:
    out = []
    for k in range(2):
        speed = np.linalg.norm(np.gradient(body[:, k], 1.0 / FPS, axis=0), axis=-1)
        for a, b in runs(speed < VMAX, NMIN):
            out.append(dict(foot=k, a=a, b=b, h=float(np.median(pts[a:b, k, :, 2].min(-1))), c=np.median(body[a:b, k, :2], 0)))
    return sorted(out, key=lambda s: s["a"])


def place(clip: dict, body: np.ndarray, pts: np.ndarray, st: list[dict], margin: float) -> dict | str:
    """Beam frame of the clip: yaw, shift, beam extent and top; or the reason to leave the clip out."""
    hs = np.array([s["h"] for s in st])
    if len(hs) == 0:
        return "no stance"
    floor = float(np.median(hs[hs < hs.min() + FLOOR_BAND]))
    on = [s for s in st if s["h"] - floor >= MIN_STEP]
    if len(on) < 2:
        return f"{len(on)} stance(s) on the beam"
    c = np.array([s["c"] for s in on])
    d = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0]
    if d @ (clip["base_pos"][-1, :2] - clip["base_pos"][0, :2]) < 0:
        d = -d
    yaw = float(np.arctan2(d[1], d[0]))
    R = np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]])

    def xs(s: dict) -> np.ndarray:  # footprint x (beam frame) over a stance
        return (pts[s["a"] : s["b"], s["foot"], :, :2].reshape(-1, 2) @ R.T)[:, 0]

    ys = [(pts[s["a"] : s["b"], s["foot"], :, :2] @ R.T)[..., 1] for s in on]  # (frames, points) per on-beam stance
    lo = min(float(np.median(y.min(-1))) for y in ys) - CAPSULE_R
    hi = max(float(np.median(y.max(-1))) for y in ys) + CAPSULE_R
    y0 = (lo + hi) / 2

    a_on, b_on = on[0]["a"], on[-1]["b"]
    heel0, toe1 = float(xs(on[0]).min()) - CAPSULE_R, float(xs(on[-1]).max()) + CAPSULE_R
    before = [s for s in st if s["h"] - floor < MIN_STEP and s["b"] <= a_on]
    after = [s for s in st if s["h"] - floor < MIN_STEP and s["a"] >= b_on]
    x0 = heel0 - END_PAD if not before else min(heel0 - END_GAP, (max(float(xs(s).max()) + CAPSULE_R for s in before) + heel0) / 2)
    x1 = toe1 + END_PAD if not after else max(toe1 + END_GAP, (min(float(xs(s).min()) - CAPSULE_R for s in after) + toe1) / 2)
    xm = (x0 + x1) / 2
    mid = [s for s in st if s["h"] - floor < MIN_STEP and s["a"] >= a_on and s["b"] <= b_on]
    if mid:
        return f"{len(mid)} floor stance(s) between the on-beam stances (steps off the beam)"
    return dict(yaw=yaw, R=R, shift=np.array([-xm, -y0, -floor]), x0=x0 - xm, x1=x1 - xm, top=float(np.median([s["h"] for s in on])) - floor,
                half_w=(hi - lo) / 2 + margin, on=on, before=len(before), after=len(after))


def transform(clip: dict, P: dict) -> dict:
    R, s = P["R"], P["shift"]
    pos = clip["base_pos"].copy()
    pos[:, :2] = pos[:, :2] @ R.T
    pos += s
    quat = quat_mul(yaw_quat(-P["yaw"])[None], clip["base_quat"])
    return {**clip, "base_pos": pos, "base_quat": quat / np.linalg.norm(quat, axis=-1, keepdims=True)}


def terrain_height(geoms: list[dict], xy: np.ndarray) -> np.ndarray:
    """Top of the highest axis-aligned box over each xy (-inf outside every box)."""
    h = np.full(xy.shape[:-1], -np.inf)
    for g in geoms:
        p, sz = np.asarray(g["pos"], float), np.asarray(g["size"], float)
        inside = (np.abs(xy[..., 0] - p[0]) <= sz[0]) & (np.abs(xy[..., 1] - p[1]) <= sz[1])
        h = np.where(inside, np.maximum(h, p[2] + sz[2]), h)
    return h


def checks(P: dict, pts: np.ndarray, low: np.ndarray, st: list[dict], geoms: list[dict]) -> dict:
    """In the beam frame (after transform): footprint spread on the beam, stance feet over the pit, lowest point below the terrain."""
    on_frames = [(s["foot"], t) for s in P["on"] for t in range(s["a"], s["b"])]
    lat = np.array([np.abs(pts[t, k, :, 1]).max() + CAPSULE_R for k, t in on_frames])
    out_frac = np.array([np.mean(np.abs(pts[t, k, :, 1]) > P["half_w"]) for k, t in on_frames])
    over_pit = 0
    for s in st:
        for t in range(s["a"], s["b"]):
            h = terrain_height(geoms, pts[t, s["foot"], :, :2])
            over_pit += int(np.mean(h < -PIT_DEPTH / 2) > 0.5)
    gap = low[:, 2] - terrain_height(geoms, low[:, :2])
    on_gap = np.array([(pts[t, k, :, 2] - terrain_height(geoms, pts[t, k, :, :2])).min() for k, t in on_frames])
    return dict(
        on_beam_frames=len(on_frames), foot_half_span_p50=float(np.median(lat)), foot_half_span_p95=float(np.quantile(lat, 0.95)),
        foot_half_span_max=float(lat.max()), frames_half_sole_off=int((out_frac > 0.5).sum()), frames_any_off=int((out_frac > 0).sum()),
        stance_frames_over_pit=over_pit, lowest_point_min=float(gap.min()), frames_below_2cm=int((gap < -0.02).sum()),
        on_beam_sole_gap_p05_p50=[float(np.quantile(on_gap, 0.05)), float(np.median(on_gap))],
    )  # fmt: skip


def clip_name(rel: str) -> str:
    subject, take = Path(rel).parts[-2], Path(rel).name.removesuffix("_poses")
    return f"beam_kit{subject}_{take}"


def terrain_geoms(P: dict) -> list[dict]:
    hx, hy = TILE_SIZE[0] / 2, TILE_SIZE[1] / 2
    x0, x1, top, half_w = P["x0"], P["x1"], P["top"], P["half_w"]
    return [box(-hx, x0, -hy, hy, -0.5, 0.0), box(x1, hx, -hy, hy, -0.5, 0.0), box(-hx, hx, -hy, hy, -PIT_DEPTH - 0.5, -PIT_DEPTH),
            box(x0, x1, -half_w, half_w, -PIT_DEPTH, top)]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-root", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--margin", type=float, default=0.02, help="beam beyond the footprints on each side (m)")
    ap.add_argument("--width", type=float, default=None, help="the same beam width for every clip (m); default: footprint range + margin")
    ap.add_argument("--clips", nargs="*", help="KIT/<subject>/<take>_poses (default: every csv under --csv-root)")
    ap.add_argument("--group", default="beam")
    ap.add_argument("--report", action="store_true", help="only print the per-clip beam and checks")
    args = ap.parse_args()
    root = args.csv_root.expanduser()
    rels = args.clips or sorted(str(p.relative_to(root).with_suffix("")) for p in root.rglob("*.csv"))
    model = get_acp_rp1_spec().compile()
    if not args.report:
        if args.out is None or args.out.exists():
            raise SystemExit(f"--out missing or exists: {args.out}")
        (args.out / "motions").mkdir(parents=True)
        (args.out / "terrains").mkdir()
    meta, build, dropped = {"terrains": [], "motion_files": []}, {}, {}
    for rel in rels:
        clip = load_clip(root / f"{rel}.csv", model)
        body, pts, _ = foot_kinematics(clip, model)
        st = stances(body, pts)
        P = place(clip, body, pts, st, args.margin)
        name = clip_name(rel)
        if isinstance(P, str):
            dropped[name] = P
            print(f"{name}: left out ({P})", flush=True)
            continue
        if args.width is not None:
            if 2 * P["half_w"] > args.width + WIDTH_TOL:
                dropped[name] = f"footprints + margin need {2 * P['half_w']:.3f} m > --width {args.width}"
                print(f"{name}: left out ({dropped[name]})", flush=True)
                continue
            P["half_w"] = args.width / 2
        clip = transform(clip, P)
        body, pts, low = foot_kinematics(clip, model)
        st = stances(body, pts)
        geoms = terrain_geoms(P)
        c = checks(P, pts, low, st, geoms)
        print(f"{name}: T={len(clip['base_pos'])} on-beam stances {len(P['on'])} (floor before {P['before']}, after {P['after']}) "
              f"beam x [{P['x0']:+.2f}, {P['x1']:+.2f}] top {P['top'] * 100:.1f} cm width {2 * P['half_w'] * 100:.1f} cm | foot half-span p50 "
              f"{c['foot_half_span_p50'] * 100:.1f} p95 {c['foot_half_span_p95'] * 100:.1f} max {c['foot_half_span_max'] * 100:.1f} cm, "
              f"frames >half sole off {c['frames_half_sole_off']}/{c['on_beam_frames']}, stance frames over pit {c['stance_frames_over_pit']}, "
              f"lowest {c['lowest_point_min'] * 100:+.1f} cm", flush=True)
        if c["stance_frames_over_pit"] > 0:  # e.g. steps down off the side of the beam onto the floor
            dropped[name] = f"{c['stance_frames_over_pit']} stance frames with the foot over the pit"
            print(f"{name}: left out ({dropped[name]})", flush=True)
            continue
        if args.report:
            continue
        np.savez(args.out / "motions" / f"{name}.npz", framerate=np.array(FPS), joint_names=np.array(clip["names"]),
                 joint_pos=clip["joint_pos"].astype(np.float32), base_pos_w=clip["base_pos"].astype(np.float32),
                 base_quat_w=clip["base_quat"].astype(np.float32))  # fmt: skip
        with open(args.out / "terrains" / f"{name}.geoms.yaml", "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        write_stl(geoms, args.out / "terrains" / f"{name}.stl")
        tid = len(meta["terrains"])
        meta["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{name}.stl", "terrain_geoms": f"terrains/{name}.geoms.yaml"})
        meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{name}.npz", "group": args.group})
        build[name] = dict(source=f"{rel}.csv", frames=len(clip["base_pos"]), yaw_removed_deg=round(float(np.degrees(P["yaw"])), 2),
                           shift_m=[round(float(v), 4) for v in P["shift"]], beam_x=[round(P["x0"], 4), round(P["x1"], 4)],
                           beam_top=round(P["top"], 4), beam_width=round(2 * P["half_w"], 4), stances_on_beam=len(P["on"]),
                           floor_stances_before=P["before"], floor_stances_after=P["after"],
                           checks={k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if isinstance(v, list) else v)
                                   for k, v in c.items()})  # fmt: skip
    if not args.report:
        with open(args.out / "metadata.yaml", "w") as f:
            yaml.safe_dump(meta, f, sort_keys=False)
        with open(args.out / "build.yaml", "w") as f:
            yaml.safe_dump({"csv_root": str(root), "margin": args.margin, "width": args.width, "clips": build, "left_out": dropped}, f, sort_keys=False)
        print(f"{len(meta['motion_files'])} clips ({len(dropped)} left out) -> {args.out}")


if __name__ == "__main__":
    main()

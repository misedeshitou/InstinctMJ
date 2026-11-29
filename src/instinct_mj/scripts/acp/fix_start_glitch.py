"""Start-of-clip glitch of ACP TerrainMotion datasets: check every clip, and trim the glitched start of the clips of a source dataset.

Some retargeting pipelines leave a warm-up at the start of a clip: the IK of the first frame starts from a default pose and converges over the
next frames (stepstones_v1: pelvis 0.7-3.6 cm and joints up to 0.9 rad between frame 0 and 1, then the joints settle and the standing feet slide
into place over 2-20 frames; parkour_v1: pelvis 2 cm and joints 0.25 rad between frame 0 and 1, then both feet slide 10-25 cm on the floor for
6-17 frames while the pelvis stands still). The reset takes the reference velocity of the start frame (``velocity_estimation_method``
"frontbackward": (x[1] - x[0]) / (2 dt) at frame 0), so the robot starts with the speed of the jump while the reference then stands still, and
the evaluation episodes (phase 0) start right there.

Per clip, with the forward steps of the reference at 50 Hz (index t = the step from frame t to t + 1):

- ``dv[t]``: pelvis velocity change between step t and step t + 1 [m/s] (|v(t+1 -> t+2) - v(t -> t+1)|, a one-frame jump of the pelvis),
- ``jdv[t]``: largest joint velocity change between step t and step t + 1 [rad/s],
- ``qd[t]``: largest joint speed of step t [rad/s], ``v[t]``: pelvis speed of step t [m/s].

``check``: a clip *fails* if ``dv > ERROR_DV`` (0.6 m/s) or ``jdv > ERROR_JDV`` (25 rad/s) in the first ``CHECK_FRAMES`` (3) steps, and is
*flagged* (warning) if frame 0 has ``dv > WARN_DV`` (0.3 m/s) or ``jdv > WARN_JDV`` (8 rad/s). The levels are set from the RP1 datasets of
2026-11-29 (1307 clips of ..._amassstairs_v3): at the clip start the sources without the glitch stay below 0.5 m/s / 21 rad/s (LAFAN segments
cut inside fast dances, the walk-in of beam_v2), the glitched clips reach 0.33-1.8 m/s / 3-42 rad/s (EKUT stepstones are the weakest), so
the error level has no false positive and the warning level catches every glitched clip plus a few fast natural starts. A pelvis / joint
*speed* threshold does not work: beam_v2 starts walking at ~0.9 m/s and LAFAN segments in the middle of a motion.
Whole clip (unless ``--start-only``): the velocity spike of every step (``repair_glitch_frames.spike``: the step velocity differs from both
neighbouring steps in the same direction; a landing does not count, a frame that is off or a foot that teleports does) of the ankles and of
the pelvis; a clip fails at an ankle spike > ``BODY_FOOT_FAIL`` (1.2 m/s) or a pelvis spike > ``BODY_PELVIS_FAIL`` (0.5 m/s), the steps above
0.8 / 0.25 m/s are listed. ``--only REGEX`` (on ``<source>/<clip>``) restricts the check. Exit status 1 if a clip fails.

``fix``: a copy of a source dataset where every flagged clip starts at frame ``N``: the first frame from which ``KEEP`` (3) steps in a row have
``dv <= WARN_DV``, ``jdv <= WARN_JDV``, ``qd <= max(SETTLE_QD, p99 of the clip's own qd from frame 20 on)`` and, while the pelvis is slower than
``SKATE_PELVIS_V`` (0.25 m/s, standing), no foot sliding on the terrain (sidecar: ``min_dist`` < 2 cm and ``contact_speed`` > 0.5 m/s, the v_max
of label_contacts), i.e. after the jump, the joint settling and the feet sliding into place; but never into a step of the clip: at most
``LIFT_LEAD`` (3) frames before the first frame where a foot that was on the terrain after frame 1 rises > ``LIFT_D`` (2.5 cm) for 3 frames (a
swing already under way at frame 1 does not count), and never less than the end of the jump; at most ``--max-trim`` (25 frames = 0.5 s; reported
as "cap"). ``why`` in the notes: settled / before lift-off / jump / cap. Every frame-aligned array of the motion (joint_pos, base_pos_w, base_quat_w) and of its ``.contacts.npz`` sidecar (contact flags,
positions, onsets, normals, distances, support status, com, ...) is cut the same way; the scalar / per-body fields are kept. The clips not flagged
are symlinked, ``terrains/`` is a symlink to the source's (nothing about the terrain changes), ``metadata.yaml`` is copied (its entries hold no frame
counts). ``FIX_NOTES.md`` + ``start_fix.yaml`` record the source, the command, the commit and, per clip, the frames cut, the metrics before / after
and the start checks: the largest foot displacement between frame 1 and the new start (the sliding that was cut), whether a foot was lifted
(> 3 cm) in the cut frames, the feet in contact at the new start, the smallest distance of the contact bodies to the terrain at the new start
(sidecar ``min_dist``) and the horizontal margin of each foot (ankle) to the edge of the box it stands on (``<terrain>.geoms.yaml``, "floor" for
the floor slab), at the new and at the old start. Cutting the sidecar equals relabelling the cut motion (label_contacts on the 64 cut
stepstones / parkour clips of 2026-11-29: identical except the first 1-3 frames of 4 clips).

    python -m instinct_mj.scripts.acp.fix_start_glitch check <dataset> [--per-clip] [--out report.yaml]
    python -m instinct_mj.scripts.acp.fix_start_glitch fix <source dataset> --out <new dataset> [--max-trim 25]

Run with ``CUDA_VISIBLE_DEVICES=""``: mujoco forward kinematics on the CPU only.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ERROR_DV, ERROR_JDV, CHECK_FRAMES = 0.6, 25.0, 3
WARN_DV, WARN_JDV = 0.3, 8.0
# whole clip (velocity spike of a step, repair_glitch_frames.spike): ankle / pelvis. Clean sources of 2026-11-29 reach ankle 0.41 (stairs_v1),
# 0.36 (ladder_v2), 1.08 m/s (amass_stairs_v2), pelvis 0.13 / 0.18 / 0.89 m/s; the hhtools stepstones 3.5 / 0.8 m/s
BODY_FOOT_FAIL, BODY_FOOT_FLAG, BODY_PELVIS_FAIL, BODY_PELVIS_FLAG = 1.2, 0.8, 0.5, 0.25
SETTLE_QD, KEEP, BODY_FROM = 5.0, 3, 20
# a foot within 2 cm of the terrain whose touching points move faster than label_contacts' v_max skates, counted while the pelvis is slower than
# SKATE_PELVIS_V (a standing body does not slide its feet; in a walk the low swing foot of a retargeted clip passes close over the terrain)
SKATE_D, SKATE_V, SKATE_PELVIS_V = 0.02, 0.5, 0.25
# the cut stops LIFT_LEAD frames before a foot starts a new step (rises > LIFT_D above the terrain): no step of the clip is cut
LIFT_D, LIFT_LEAD = 0.025, 3
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_IDX = (3, 4)  # left_foot / right_foot in the sidecar body order (CONTACT_BODIES)
NAME_KEYS = ("joint_names", "body_names", "link_names")


def start_metrics(joint_pos: np.ndarray, base_pos: np.ndarray, fps: float) -> dict[str, np.ndarray]:
    q, p = joint_pos.astype(np.float64), base_pos.astype(np.float64)
    vq, vp = np.diff(q, axis=0) * fps, np.diff(p, axis=0) * fps
    return {"qd": np.abs(vq).max(1), "v": np.linalg.norm(vp, axis=1), "jdv": np.abs(np.diff(vq, axis=0)).max(1), "dv": np.linalg.norm(np.diff(vp, axis=0), axis=1)}


def classify(m: dict[str, np.ndarray]) -> tuple[bool, bool]:
    """(fails the error level, flagged at the warning level)"""
    fail = bool((m["dv"][:CHECK_FRAMES] > ERROR_DV).any() or (m["jdv"][:CHECK_FRAMES] > ERROR_JDV).any())
    return fail, bool(m["dv"][0] > WARN_DV or m["jdv"][0] > WARN_JDV)


def skating(side: dict | None, length: int) -> np.ndarray:
    """per frame: a foot on the terrain slides (sidecar ``min_dist`` / ``contact_speed`` of left_foot / right_foot)"""
    if side is None:
        return np.zeros(length, bool)
    i = list(FOOT_IDX)
    return ((side["min_dist"][:, i] < SKATE_D) & (side["contact_speed"][:, i] > SKATE_V)).any(1)


def first_lift(side: dict | None, max_frame: int) -> int | None:
    """first frame (>= 2) where a foot that was on the terrain (min_dist < LIFT_D) after frame 1 starts a step: min_dist > LIFT_D for
    ``KEEP`` frames in a row (a swing already under way at frame 1 does not count)"""
    if side is None:
        return None
    best = None
    for i in FOOT_IDX:
        d = side["min_dist"][: max_frame + KEEP + 1, i]
        down = False
        for t in range(1, len(d) - KEEP + 1):
            if d[t] < LIFT_D:
                down = True
            elif down and (d[t:t + KEEP] > LIFT_D).all():
                best = t if best is None else min(best, t)
                break
    return best


def trim_frames(m: dict[str, np.ndarray], skate: np.ndarray, lift: int | None, max_trim: int) -> tuple[int, str]:
    """frames to cut and why: the first frame after the jump with ``KEEP`` settled steps ("settled"), but not into a new step: at most
    ``lift - LIFT_LEAD`` ("before lift-off"), and never before the jump is over ("jump"); "cap": did not settle within ``max_trim``"""
    body = m["qd"][BODY_FROM:] if len(m["qd"]) > BODY_FROM + 10 else m["qd"]
    q_ok = max(SETTLE_QD, float(np.percentile(body, 99)))
    n = len(m["dv"])
    jump_ok = (m["dv"] <= WARN_DV) & (m["jdv"] <= WARN_JDV)
    ok = jump_ok & (m["qd"][:n] <= q_ok) & ~(skate[:n] & (m["v"][:n] < SKATE_PELVIS_V))
    first = lambda mask: next((s for s in range(1, max_trim + 1) if mask[s:s + KEEP].all()), None)
    n_jump = first(jump_ok) or max_trim
    n_settle = first(ok)
    why = "settled" if n_settle is not None else "cap"
    n_trim = n_settle if n_settle is not None else max_trim
    if lift is not None and lift - LIFT_LEAD < n_trim:
        n_trim, why = max(1, lift - LIFT_LEAD), "before lift-off"
    if n_trim < n_jump:
        n_trim, why = n_jump, "jump"
    return n_trim, why


def load_clip(dataset: Path, motion_file: str):
    z = np.load(dataset / motion_file)
    side = dataset / Path(motion_file).with_name(Path(motion_file).stem + ".contacts.npz")
    c = np.load(side) if side.exists() else None
    return {k: z[k] for k in z.files}, ({k: c[k] for k in c.files} if c is not None else None), side


def cut(arrays: dict[str, np.ndarray], n: int, length: int) -> dict[str, np.ndarray]:
    return {k: (v[n:] if v.ndim >= 1 and v.shape[0] == length and k not in NAME_KEYS else v) for k, v in arrays.items()}


def source_of(e: dict) -> str:
    return e.get("dataset") or e.get("group") or "all"


def git_commit() -> str:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.check_output(["git", "-C", str(here), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(here), "status", "--porcelain", "--", str(Path(__file__).resolve())], text=True).strip()
        return sha + (" (script modified)" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


# ---------------------------------------------------------------- check


def cmd_check(args) -> int:
    ds = args.dataset.expanduser().resolve()
    meta = yaml.safe_load(open(ds / "metadata.yaml"))
    per = collections.defaultdict(list)
    report = {"dataset": str(ds), "levels": {"error_dv": ERROR_DV, "error_jdv": ERROR_JDV, "check_frames": CHECK_FRAMES, "warn_dv": WARN_DV, "warn_jdv": WARN_JDV,
                                             "body_foot_fail": BODY_FOOT_FAIL, "body_foot_flag": BODY_FOOT_FLAG, "body_pelvis_fail": BODY_PELVIS_FAIL,
                                             "body_pelvis_flag": BODY_PELVIS_FLAG}, "clips": {}}
    kin = None
    for e in meta["motion_files"]:
        name = Path(e["motion_file"]).stem
        if args.only and not re.search(args.only, f"{source_of(e)}/{name}"):
            continue
        z = np.load(ds / e["motion_file"])
        m = start_metrics(z["joint_pos"], z["base_pos_w"], float(z["framerate"]))
        fail, flag = classify(m)
        row = {"source": source_of(e), "frames": int(len(z["joint_pos"])), "fail": fail, "flag": flag, "dv0": round(float(m["dv"][0]), 3), "jdv0": round(float(m["jdv"][0]), 2),
               "v0": round(float(m["v"][0]), 3), "qd0": round(float(m["qd"][0]), 2), "dv_max3": round(float(m["dv"][:CHECK_FRAMES].max()), 3), "jdv_max3": round(float(m["jdv"][:CHECK_FRAMES].max()), 2)}
        if not args.start_only:  # whole clip: velocity spikes (repair_glitch_frames.spike) of the ankles and the pelvis
            from instinct_mj.scripts.acp.repair_glitch_frames import Kin, spike

            kin = kin if kin is not None and list(kin_names) == list(z["joint_names"]) else Kin(z["joint_names"])
            kin_names = z["joint_names"]
            fp, _ = kin.feet_traj({k: z[k] for k in ("joint_pos", "base_pos_w", "base_quat_w")})
            fps = float(z["framerate"])
            fs, ps = spike(fp, fps).max(1), spike(z["base_pos_w"][:, None].astype(float), fps)[:, 0]
            bad = np.nonzero((fs > BODY_FOOT_FLAG) | (ps > BODY_PELVIS_FLAG))[0]
            row.update({"body_foot_spike": round(float(fs.max()), 2), "body_pelvis_spike": round(float(ps.max()), 3),
                        "body_fail": bool(fs.max() > BODY_FOOT_FAIL or ps.max() > BODY_PELVIS_FAIL), "body_flag_steps": [int(t) for t in bad]})
        report["clips"][name] = row
        per[row["source"]].append(row)
    print(f"{ds}\nstart  fail: dv > {ERROR_DV} m/s or jdv > {ERROR_JDV} rad/s in the first {CHECK_FRAMES} steps; flag: frame 0 dv > {WARN_DV} m/s or jdv > {WARN_JDV} rad/s")
    if not args.start_only:
        print(f"body   fail: an ankle velocity spike > {BODY_FOOT_FAIL} m/s or a pelvis spike > {BODY_PELVIS_FAIL} m/s anywhere in the clip; "
              f"flagged steps: > {BODY_FOOT_FLAG} / {BODY_PELVIS_FLAG} m/s")
    print(f"{'source':48s} {'clips':>5s} {'fail':>5s} {'flag':>5s} | dv0 p50 / max [m/s] | jdv0 p50 / max [rad/s] | v0 p50 | qd0 p50"
          + ("" if args.start_only else " | body fail clips, flagged steps, max ankle / pelvis spike [m/s]"))
    n_fail = 0
    summary = {}
    for s in sorted(per):
        rs = per[s]
        dv0, jdv0 = np.array([r["dv0"] for r in rs]), np.array([r["jdv0"] for r in rs])
        nf, ng = sum(r["fail"] for r in rs), sum(r["flag"] for r in rs)
        n_fail += nf
        summary[s] = {"clips": len(rs), "fail": nf, "flag": ng}
        line = (f"{s:48s} {len(rs):5d} {nf:5d} {ng:5d} | {np.median(dv0):6.3f} {dv0.max():6.3f} | {np.median(jdv0):6.2f} {jdv0.max():6.2f} | "
                f"{np.median([r['v0'] for r in rs]):5.2f} | {np.median([r['qd0'] for r in rs]):5.2f}")
        if not args.start_only:
            bf, steps = sum(r["body_fail"] for r in rs), sum(len(r["body_flag_steps"]) for r in rs)
            n_fail += bf
            summary[s].update({"body_fail": bf, "body_flag_steps": steps})
            line += f" | {bf:4d} {steps:5d} {max(r['body_foot_spike'] for r in rs):5.2f} {max(r['body_pelvis_spike'] for r in rs):5.2f}"
        print(line)
    report["summary"] = summary
    if args.per_clip:
        for name, r in report["clips"].items():
            if r["fail"] or r["flag"]:
                print(f"  {'FAIL' if r['fail'] else 'flag'} start {r['source']:40s} {name:44s} dv0 {r['dv0']:.3f} jdv0 {r['jdv0']:.2f} dv_max3 {r['dv_max3']:.3f} jdv_max3 {r['jdv_max3']:.2f}")
            if r.get("body_fail") or r.get("body_flag_steps"):
                print(f"  {'FAIL' if r['body_fail'] else 'flag'} body  {r['source']:40s} {name:44s} ankle {r['body_foot_spike']:.2f} pelvis {r['body_pelvis_spike']:.3f} steps {r['body_flag_steps'][:12]}")
    if args.out:
        with open(args.out, "w") as f:
            yaml.safe_dump(report, f, sort_keys=False)
    print(f"{n_fail} failure(s) (start + body)")
    return 1 if n_fail else 0


# ---------------------------------------------------------------- fix


class StartGeometry:
    """Forward kinematics of the RP1 feet and the box geoms of a terrain (start checks of ``fix``)."""

    def __init__(self):
        import mujoco

        from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

        self.mujoco = mujoco
        self.model = get_acp_rp1_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.feet = [self.model.body(n).id for n in FEET]

    def feet_xyz(self, motion: dict, frames) -> np.ndarray:
        adr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in motion["joint_names"]]
        out = []
        for t in frames:
            self.data.qpos[:3] = motion["base_pos_w"][t]
            self.data.qpos[3:7] = motion["base_quat_w"][t]
            self.data.qpos[adr] = motion["joint_pos"][t]
            self.mujoco.mj_kinematics(self.model, self.data)
            out.append(self.data.xpos[self.feet].copy())
        return np.array(out)

    @staticmethod
    def edge_margin(xyz: np.ndarray, boxes: list[dict]) -> float | str | None:
        """horizontal distance from the foot to the edge of the highest axis-aligned box top below it ("floor": the floor slab, a box wider than
        2 m; None: no box below)"""
        best = None
        for b in boxes:
            if b.get("type") != "box" or "quat" in b and not np.allclose(np.abs(b["quat"][0]), 1.0):
                continue
            c, h = np.asarray(b["pos"], float), np.asarray(b["size"], float)
            inside = np.abs(xyz[:2] - c[:2]) <= h[:2]
            top = c[2] + h[2]
            if inside.all() and top <= xyz[2] + 0.02 and (best is None or top > best[0]):
                best = (top, float(np.min(h[:2] - np.abs(xyz[:2] - c[:2]))))
        if best is not None and best[1] > 1.0:
            return "floor"
        return None if best is None else best[1]


def cmd_fix(args) -> int:
    src = args.source.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(src / "metadata.yaml"))
    terrains = {int(t["terrain_id"]): t for t in meta["terrains"]}
    geo = StartGeometry()
    (out / "motions").mkdir(parents=True)
    shutil.copy2(src / "metadata.yaml", out / "metadata.yaml")
    (out / "terrains").symlink_to(src / "terrains", target_is_directory=True)
    rows = {}
    for e in meta["motion_files"]:
        name = Path(e["motion_file"]).stem
        motion, side, side_path = load_clip(src, e["motion_file"])
        T = len(motion["joint_pos"])
        fps = float(motion["framerate"])
        m = start_metrics(motion["joint_pos"], motion["base_pos_w"], fps)
        fail, flag = classify(m)
        dst = out / e["motion_file"]
        dst_side = dst.with_name(name + ".contacts.npz")
        if not (fail or flag):
            dst.symlink_to(src / e["motion_file"])
            if side is not None:
                dst_side.symlink_to(side_path)
            rows[name] = {"trim": 0, "frames": T}
            continue
        n, why = trim_frames(m, skating(side, T), first_lift(side, args.max_trim + LIFT_LEAD), args.max_trim)
        if side is not None and len(side["contact_flag"]) != T:
            raise SystemExit(f"{name}: sidecar has {len(side['contact_flag'])} frames, motion {T}")
        np.savez(dst, **cut(motion, n, T))
        if side is not None:
            np.savez(dst_side, **cut(side, n, T))
        new = start_metrics(motion["joint_pos"][n:], motion["base_pos_w"][n:], fps)
        feet = geo.feet_xyz(motion, range(0, n + 1))
        moved = float(np.linalg.norm(feet[1:] - feet[1], axis=2).max()) if n >= 1 else 0.0
        row = {"trim": int(n), "frames": T, "new_frames": T - n, "why": why,
               "before": {"dv0": round(float(m["dv"][0]), 3), "jdv0": round(float(m["jdv"][0]), 2), "v0": round(float(m["v"][0]), 3), "qd0": round(float(m["qd"][0]), 2)},
               "after": {"dv0": round(float(new["dv"][0]), 3), "jdv0": round(float(new["jdv"][0]), 2), "v0": round(float(new["v"][0]), 3), "qd0": round(float(new["qd"][0]), 2),
                         "fail": classify(new)[0], "flag": classify(new)[1]},
               "pelvis_moved_cut_m": round(float(np.linalg.norm(motion["base_pos_w"][n] - motion["base_pos_w"][1])) if n >= 1 else 0.0, 4),
               "foot_moved_cut_m": round(moved, 4)}
        if side is not None:
            row["feet_contact_new_start"] = [bool(side["contact_flag"][n, i]) for i in FOOT_IDX]
            row["feet_contact_all_cut"] = [bool(side["contact_flag"][:n + 1, i].all()) for i in FOOT_IDX]
            row["foot_lifted_in_cut"] = [bool((side["min_dist"][1:n + 1, i] > 0.03).any()) for i in FOOT_IDX]
            row["min_dist_new_start_m"] = round(float(side["min_dist"][n].min()), 4)
            row["min_dist_old_start_m"] = round(float(side["min_dist"][0].min()), 4)
        geoms = terrains[int(e["terrain_id"])].get("terrain_geoms")
        if geoms:
            boxes = yaml.safe_load(open(src / geoms)) or []
            boxes = boxes if isinstance(boxes, list) else boxes.get("geoms", [])
            for key, t in (("foot_edge_margin_new_start_m", n), ("foot_edge_margin_old_start_m", 0)):
                row[key] = [round(x, 3) if isinstance(x, float) else x for x in (geo.edge_margin(feet[t][i], boxes) for i in range(2))]
        rows[name] = row
    trimmed = {k: r for k, r in rows.items() if r["trim"]}
    record = {"source": str(src), "source_metadata_sha256": __import__("hashlib").sha256((src / "metadata.yaml").read_bytes()).hexdigest(),
              "out": str(out), "date": datetime.date.today().isoformat(), "commit": git_commit(),
              "command": "python -m instinct_mj.scripts.acp.fix_start_glitch " + " ".join(sys.argv[1:]),
              "levels": {"warn_dv": WARN_DV, "warn_jdv": WARN_JDV, "error_dv": ERROR_DV, "error_jdv": ERROR_JDV, "settle_qd": SETTLE_QD, "keep": KEEP,
                         "skate_d": SKATE_D, "skate_v": SKATE_V, "skate_pelvis_v": SKATE_PELVIS_V, "lift_d": LIFT_D, "lift_lead": LIFT_LEAD, "max_trim": args.max_trim},
              "clips": rows}
    with open(out / "start_fix.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False)
    write_notes(out, record, trimmed)
    hist = collections.Counter(r["trim"] for r in rows.values())
    print(f"{len(trimmed)} of {len(rows)} clips trimmed, frames cut: {dict(sorted(hist.items()))} -> {out}")
    for k, r in trimmed.items():
        if r["why"] == "cap" or r["after"]["fail"] or r["after"]["flag"] or r["foot_moved_cut_m"] > 0.03:
            print(f"  check {k}: {r}")
    return 0


def write_notes(out: Path, rec: dict, trimmed: dict) -> None:
    rows = rec["clips"]
    n = np.array([r["trim"] for r in trimmed.values()]) if trimmed else np.zeros(1)
    lines = [f"# {out.name}: start-glitch fix (not finalized)", "",
             f"Made {rec['date']} from `{rec['source']}` (metadata.yaml sha256 `{rec['source_metadata_sha256']}`) by",
             f"InstinctMJ `src/instinct_mj/scripts/acp/fix_start_glitch.py` at commit `{rec['commit']}`:", "",
             f"    {rec['command']}", "",
             "Everything else (how the clips and terrains were made) is in the README of the source dataset. Not finalized: no README, not packed,",
             "not on the NAS (waits for the user's review).", "",
             "## What changed", "",
             f"- {len(trimmed)} of {len(rows)} clips start later: the first frames of the retargeting warm-up jump are cut from the motion and from its",
             "  `.contacts.npz` sidecar (every frame-aligned array). The other clips are symlinks to the source files; `terrains/` is a symlink to the",
             "  source's; `metadata.yaml` is a copy (no frame counts in it).",
             f"- frames cut per trimmed clip: min {int(n.min())}, median {float(np.median(n)):g}, max {int(n.max())} (50 Hz); histogram "
             f"{dict(sorted(collections.Counter(n.tolist()).items()))}.",
             f"- rule (module docstring of the script): a clip is trimmed if frame 0 has a pelvis velocity change dv > {WARN_DV} m/s or a joint velocity",
             f"  change jdv > {WARN_JDV} rad/s; it then starts at the first frame from which {KEEP} steps in a row have dv <= {WARN_DV}, jdv <= {WARN_JDV}, the",
             f"  fastest joint <= max({SETTLE_QD} rad/s, the clip's own p99 from frame {BODY_FROM} on) and, while the pelvis is slower than {SKATE_PELVIS_V} m/s,",
             f"  no foot sliding on the terrain (min_dist < {100 * SKATE_D:g} cm, contact_speed > {SKATE_V} m/s): `settled`; but at most {LIFT_LEAD} frames before",
             f"  a foot starts a step (rises > {100 * LIFT_D:g} cm): `before lift-off`; never before the jump is over: `jump`; at most {rec['levels']['max_trim']} frames: `cap`.",
             "- columns: `foot moved` = largest foot displacement between frame 1 and the new start (the sliding that was cut); `foot lifted in cut` =",
             "  a foot > 3 cm above the terrain in the cut frames (a swing already under way at the clip start); `feet contact` = sidecar contact flags",
             "  at the new start; `min_dist` = smallest distance of the contact bodies to the terrain at the new start (sidecar, > 0: nothing inside the",
             "  terrain); `edge margin` = horizontal distance of each ankle to the edge of the box under it at the new start (in brackets: at the old",
             "  frame 0), `floor` = on the floor slab. `start_fix.yaml` has all fields.", "",
             "## Per clip", "",
             "| clip | frames | cut | dv0 before -> after [m/s] | jdv0 before -> after [rad/s] | qd0 before -> after [rad/s] | foot moved [cm] | foot lifted in cut | feet contact | min_dist [cm] | edge margin L / R [cm] (old start) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in trimmed.items():
        b, a = r["before"], r["after"]
        edge = r.get("foot_edge_margin_new_start_m", [None, None])
        edge0 = r.get("foot_edge_margin_old_start_m", [None, None])
        fmt = lambda x: x if isinstance(x, str) else ("-" if x is None else f"{100 * x:.1f}")
        lines.append(f"| {k} | {r['frames']} -> {r['new_frames']} | {r['trim']} ({r['why']}) | {b['dv0']:.2f} -> {a['dv0']:.2f} | {b['jdv0']:.1f} -> {a['jdv0']:.1f} | "
                     f"{b['qd0']:.1f} -> {a['qd0']:.1f} | {100 * r['foot_moved_cut_m']:.1f} | {''.join('LR'[i] if c else '-' for i, c in enumerate(r.get('foot_lifted_in_cut', [])))} | "
                     f"{''.join('LR'[i] if c else '-' for i, c in enumerate(r.get('feet_contact_new_start', [])))} | "
                     f"{100 * r.get('min_dist_new_start_m', float('nan')):.1f} | {fmt(edge[0])} / {fmt(edge[1])} ({fmt(edge0[0])} / {fmt(edge0[1])}) |")
    (out / "FIX_NOTES.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="start-glitch check of every clip of a dataset (exit 1 if a clip fails)")
    p.add_argument("dataset", type=Path)
    p.add_argument("--per-clip", action="store_true", help="list the failing / flagged clips")
    p.add_argument("--out", type=Path, default=None, help="per-clip report (yaml)")
    p.add_argument("--only", default=None, help="regex on <source>/<clip>: check only these clips")
    p.add_argument("--start-only", action="store_true", help="only the start check (no forward kinematics of the whole clip)")
    p = sub.add_parser("fix", help="copy of a source dataset with the glitched starts cut")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-trim", type=int, default=25, help="most frames cut from a clip")
    args = parser.parse_args()
    sys.exit(cmd_check(args) if args.cmd == "check" else cmd_fix(args))


if __name__ == "__main__":
    main()

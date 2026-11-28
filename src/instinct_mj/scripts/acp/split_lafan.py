"""Split the whole LAFAN takes of an ACP TerrainMotion dataset (``acp_motions_rp1_lafan_v2``) into short clips (``acp_motions_rp1_lafan_v3``).

    python -m instinct_mj.scripts.acp.split_lafan --data ~/Datasets/acp/acp_motions_rp1_lafan_v2 --out ~/Datasets/acp/acp_motions_rp1_lafan_v3 \
        [--dry-run]

Why: the takes last 100-306 s. Stage 3 (``AcpReferenceContactsCfg.require_full_clip``) needs every clip shorter than the episode
(``AcpTrackEnvCfg.episode_length_s`` = 120 s), and its reference envs start at phase 0 and only feed the planner replay buffer after 90 % of
a clip, so minute-long clips contribute almost nothing. The other RP1 sources last 4-12 s per clip, the G1 data at most 18.7 s.

Cuts (per take, a dynamic programme over the frames):
* a segment lasts ``--min-len`` .. ``--max-len`` s (hard, default 4 / 20 s), ``--target-lo`` .. ``--target-hi`` s (default 8 / 15 s) costs
  nothing, ``--w-len`` (default 0.15) per second outside it;
* a cut at frame c costs the pelvis horizontal speed (m/s, moving average over ``--smooth`` s) + ``--w-qd`` x the RMS joint speed (rad/s),
  + 0.5 if the pelvis moves faster than ``--v-still``, + 1 if not both feet are in contact (``<stem>.contacts.npz`` ``contact_flag`` of
  left_foot / right_foot), + 1 if another body (knee, pelvis, elbow, hand) is in contact, + 3 if the robot is not upright (base z <
  ``--upright-z`` or the base z axis tilted more than ``--upright-tilt`` deg). A "good" cut has none of the additions; where a window has none
  the cheapest frame, i.e. the slowest pelvis, is taken;
* the ``fallAndGetUp`` takes (``--getup`` regex) are repeated falls and get-ups: they are cut only inside upright, both-feet stances that
  last at least ``--getup-run`` s, ``--getup-inset`` s away from the ends of the stance, so every fall -> get-up stays whole in one clip;
  their segments may exceed ``--max-len`` (penalised 3 x ``--w-len`` per second beyond it), up to ``--getup-max-len`` s (< the 120 s episode).
The segments tile the take: frames [start, end) without overlap or gap, so the total duration is unchanged.

Per segment: the motion arrays and the contact sidecar arrays are sliced by the same frame range; the clip is translated in xy (``--recenter``,
default on) so that the centre of its root xy bounding box is the origin (the tile centre, shift rounded to 1 mm); all clips share the one flat floor of the source,
so the translation changes nothing physically. ``base_pos_w``, ``com_w`` and (where a contact is on, the convention of ``label_contacts``)
``contact_pos_w`` / ``onset_pos_w`` move with it; normals, distances, speeds, flags are invariant. ``onset_pos_w`` of a contact segment
that is cut at the clip start is reset to the contact position of the first frame (its definition: the position at the first frame of the
segment). Names ``<take>_segNN``, ``group`` = the group of the take, terrains copied. ``SEGMENTS.tsv`` records the source take, frame range
and xy shift of every clip. A verification pass re-reads every written clip and compares it with the source frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml

FEET = (3, 4)  # left_foot, right_foot (label_contacts CONTACT_BODIES order)
OTHER = (0, 1, 2, 5, 6, 7, 8)
BODY_NAMES = ("left_knee", "right_knee", "pelvis", "left_foot", "right_foot", "left_elbow", "right_elbow", "left_hand", "right_hand")
MOTION_KEYS = ("framerate", "joint_names", "joint_pos", "base_pos_w", "base_quat_w")


def tilt_deg(q: np.ndarray) -> np.ndarray:
    """Angle between the base z axis and the world z axis, wxyz quaternions (T, 4)."""
    x, y = q[:, 1], q[:, 2]
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def features(mo: dict, ct: dict, fps: float, args) -> dict:
    P = mo["base_pos_w"].astype(float)
    v = np.linalg.norm(np.gradient(P[:, :2], axis=0), axis=1) * fps
    v = moving_average(v, max(1, round(args.smooth * fps)))
    qd = np.sqrt((np.gradient(mo["joint_pos"].astype(float), axis=0) * fps) ** 2).mean(1)
    qd = moving_average(qd, max(1, round(args.smooth * fps)))
    fl = ct["contact_flag"].astype(bool)
    both = fl[:, FEET[0]] & fl[:, FEET[1]]
    other = fl[:, list(OTHER)].any(1)
    up = (P[:, 2] > args.upright_z) & (tilt_deg(mo["base_quat_w"].astype(float)) < args.upright_tilt) & ~other
    return dict(v=v, qd=qd, both=both, other=other, up=up)


def runs(mask: np.ndarray) -> np.ndarray:
    """(start, end) of the True runs, end exclusive."""
    return np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0])).reshape(-1, 2)


def stable_upright(up: np.ndarray, fps: float, min_run_s: float, inset_s: float) -> np.ndarray:
    out = np.zeros_like(up)
    inset = round(inset_s * fps)
    for a, b in runs(up):
        if b - a >= min_run_s * fps:
            out[a + inset : b - inset] = True
    return out


def plan(T: int, fps: float, cost: np.ndarray, allowed: np.ndarray, lmin_s: float, lmax_s: float, args, soft_max_s: float) -> list[int]:
    """Boundaries 0 = b0 < b1 < ... < bk = T minimising sum(cost[b_i], 0 < i < k) + length penalties."""
    lmin, lmax = round(lmin_s * fps), round(lmax_s * fps)
    best = np.full(T + 1, np.inf)
    prev = np.full(T + 1, -1, dtype=np.int64)
    best[0] = 0.0
    node_cost = np.r_[0.0, cost[1:T], 0.0]
    ok = np.r_[True, allowed[1:T], True]
    for b in np.flatnonzero(ok)[1:]:
        lo, hi = max(0, b - lmax), b - lmin
        if hi < lo:
            continue
        a = np.arange(lo, hi + 1)
        L = (b - a) / fps
        pen = args.w_len * (np.maximum(0.0, args.target_lo - L) + np.maximum(0.0, L - args.target_hi)) + 3.0 * args.w_len * np.maximum(0.0, L - soft_max_s)
        c = best[a] + node_cost[a] + pen
        i = int(np.argmin(c))
        if np.isfinite(c[i]):
            best[b], prev[b] = c[i], a[i]
    if not np.isfinite(best[T]):
        raise RuntimeError("no admissible segmentation")
    cuts = [T]
    while cuts[-1] > 0:
        cuts.append(int(prev[cuts[-1]]))
    return cuts[::-1]


def slice_contacts(ct: dict, a: int, b: int, shift: np.ndarray) -> dict:
    T = len(ct["contact_flag"])
    out = {}
    for k, val in ct.items():
        out[k] = val[a:b].copy() if (val.ndim >= 1 and val.shape[0] == T and k not in ("body_names", "link_names")) else val.copy()
    flag = out["contact_flag"].astype(bool)
    # onset of a contact segment cut at the clip start: the first frame of the clip
    on = out["onset_pos_w"]
    for j in range(flag.shape[1]):
        if flag[0, j]:
            r = runs(flag[:, j])[0][1]
            same = np.all(on[:r, j] == on[0, j], axis=-1)
            n = r if same.all() else int(np.argmin(same))
            on[:n, j] = out["contact_pos_w"][0, j]
    for k in ("contact_pos_w", "onset_pos_w"):
        arr = out[k].astype(np.float64)
        arr[..., :2] += np.where(flag[..., None], shift, 0.0)
        out[k] = arr.astype(ct[k].dtype)
    if "com_w" in out:
        arr = out["com_w"].astype(np.float64)
        arr[:, :2] += shift
        out["com_w"] = arr.astype(ct["com_w"].dtype)
    return out


def git_rev() -> str:
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())], cwd=here, capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def verify(src: Path, out: Path, rows: list[dict], recenter: bool) -> list[str]:
    """Re-read every written clip and compare it with the source frames; the clips of a take must tile it."""
    errs = []
    by_take: dict[str, list[dict]] = {}
    for r in rows:
        by_take.setdefault(r["source"], []).append(r)
    for take, rs in by_take.items():
        mo = dict(np.load(src / "motions" / f"{take}.npz", allow_pickle=True))
        ct = dict(np.load(src / "motions" / f"{take}.contacts.npz", allow_pickle=True))
        T = len(mo["base_pos_w"])
        bounds = [(r["start"], r["end"]) for r in rs]
        if bounds[0][0] != 0 or bounds[-1][1] != T or any(bounds[i][1] != bounds[i + 1][0] for i in range(len(bounds) - 1)):
            errs.append(f"{take}: segments do not tile [0, {T})")
        for r in rs:
            a, b = r["start"], r["end"]
            shift = np.array([r["shift_x"], r["shift_y"], 0.0])
            m = np.load(out / "motions" / f"{r['clip']}.npz", allow_pickle=True)
            c = np.load(out / "motions" / f"{r['clip']}.contacts.npz", allow_pickle=True)
            if sorted(m.files) != sorted(MOTION_KEYS):
                errs.append(f"{r['clip']}: motion keys {m.files}")
            if float(m["framerate"]) != float(mo["framerate"]) or list(m["joint_names"]) != list(mo["joint_names"]):
                errs.append(f"{r['clip']}: framerate / joint_names")
            if not np.array_equal(m["joint_pos"], mo["joint_pos"][a:b]) or not np.array_equal(m["base_quat_w"], mo["base_quat_w"][a:b]):
                errs.append(f"{r['clip']}: joint_pos / base_quat_w differ from the source frames")
            d = np.abs(m["base_pos_w"].astype(float) - shift - mo["base_pos_w"][a:b].astype(float)).max()
            if d > 1e-5 or not np.array_equal(m["base_pos_w"][:, 2], mo["base_pos_w"][a:b, 2]):
                errs.append(f"{r['clip']}: base_pos_w differs from the shifted source by {d:.2e}")
            n = len(m["base_pos_w"])
            if n != b - a or len(c["contact_flag"]) != n:
                errs.append(f"{r['clip']}: {n} motion frames, {len(c['contact_flag'])} contact frames, range {b - a}")
            for k in c.files:
                ref = ct[k]
                if k in ("framerate", "params", "body_names", "link_names"):
                    if not np.array_equal(c[k], ref):
                        errs.append(f"{r['clip']}: {k}")
                    continue
                ref = ref[a:b]
                if k in ("contact_pos_w", "onset_pos_w", "com_w"):
                    got = c[k].astype(float)
                    sh = shift if k == "com_w" else np.where(c["contact_flag"][..., None], shift, 0.0)
                    got = got - sh
                    if k == "onset_pos_w":  # the reset leading segments: compare with the contact position of the first frame instead
                        ok = np.isclose(got, ref.astype(float), atol=1e-5).all(-1) | np.isclose(got, ct["contact_pos_w"][a].astype(float)[None], atol=1e-5).all(-1)
                        if not ok.all():
                            errs.append(f"{r['clip']}: onset_pos_w")
                    elif np.abs(got - ref.astype(float)).max() > 1e-5:
                        errs.append(f"{r['clip']}: {k}")
                elif not np.array_equal(c[k], ref):
                    errs.append(f"{r['clip']}: {k}")
            if recenter:
                P = m["base_pos_w"][:, :2].astype(float)
                if np.abs((P.min(0) + P.max(0)) / 2).max() > 1e-3:
                    errs.append(f"{r['clip']}: not centred")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the cuts, write nothing")
    ap.add_argument("--min-len", type=float, default=4.0)
    ap.add_argument("--max-len", type=float, default=20.0)
    ap.add_argument("--target-lo", type=float, default=8.0)
    ap.add_argument("--target-hi", type=float, default=15.0)
    ap.add_argument("--w-len", type=float, default=0.15, help="cost per second outside the target length")
    ap.add_argument("--smooth", type=float, default=0.2, help="moving average of the pelvis / joint speeds [s]")
    ap.add_argument("--w-qd", type=float, default=0.05)
    ap.add_argument("--v-still", type=float, default=0.2, help="pelvis horizontal speed of a good cut [m/s]")
    ap.add_argument("--upright-z", type=float, default=0.55)
    ap.add_argument("--upright-tilt", type=float, default=25.0)
    ap.add_argument("--getup", default=r"fallAndGetUp", help="regex on the take name: cut only in sustained upright stances")
    ap.add_argument("--getup-run", type=float, default=2.0)
    ap.add_argument("--getup-inset", type=float, default=0.5)
    ap.add_argument("--getup-max-len", type=float, default=60.0)
    ap.add_argument("--no-recenter", dest="recenter", action="store_false")
    args = ap.parse_args()
    src, out = args.data.expanduser().resolve(), args.out.expanduser()
    if args.getup_max_len >= 120.0:
        raise SystemExit("--getup-max-len must stay below the 120 s Stage 3 episode")
    if not args.dry_run and out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(src / "metadata.yaml"))
    if len(meta["terrains"]) != 1:
        raise SystemExit("expected the one shared floor terrain of the LAFAN dataset (the xy recentring relies on it)")
    if not args.dry_run:
        (out / "motions").mkdir(parents=True)
        shutil.copytree(src / "terrains", out / "terrains")
    new_meta = {"terrains": meta["terrains"], "motion_files": []}
    rows = []
    for mf in meta["motion_files"]:
        take = Path(mf["motion_file"]).stem
        mo = dict(np.load(src / mf["motion_file"], allow_pickle=True))
        ct = dict(np.load(src / "motions" / f"{take}.contacts.npz", allow_pickle=True))
        if sorted(mo) != sorted(MOTION_KEYS):
            raise SystemExit(f"{take}: unexpected motion keys {sorted(mo)}")
        if tuple(str(n) for n in ct["body_names"]) != BODY_NAMES:
            raise SystemExit(f"{take}: unexpected contact bodies {ct['body_names']}")
        fps, T = float(mo["framerate"]), len(mo["base_pos_w"])
        if len(ct["contact_flag"]) != T or float(ct["framerate"]) != fps:
            raise SystemExit(f"{take}: contacts not aligned with the motion")
        f = features(mo, ct, fps, args)
        cost = f["v"] + args.w_qd * f["qd"] + 0.5 * (f["v"] >= args.v_still) + 1.0 * ~f["both"] + 1.0 * f["other"] + 3.0 * ~f["up"]
        good = f["both"] & ~f["other"] & f["up"] & (f["v"] < args.v_still)
        getup = re.search(args.getup, take) is not None
        if getup:
            allowed = stable_upright(f["up"], fps, args.getup_run, args.getup_inset) & f["both"]
            cuts = plan(T, fps, cost, allowed, args.min_len, args.getup_max_len, args, args.max_len)
        else:
            cuts = plan(T, fps, cost, np.ones(T, bool), args.min_len, args.max_len, args, args.max_len)
        lens = np.diff(cuts) / fps
        inner = cuts[1:-1]
        n_good = int(sum(good[c] for c in inner))
        print(f"{take:36s} {T / fps:6.1f} s -> {len(lens):3d} clips {lens.min():5.1f}..{lens.max():5.1f} s (median {np.median(lens):4.1f});"
              f" good cuts {n_good}/{len(inner)}" + (" [getup]" if getup else ""))
        for c in inner:
            if not good[c]:
                print(f"    fallback cut at {c / fps:7.2f} s: v {f['v'][c]:.2f} m/s both {bool(f['both'][c])} other {bool(f['other'][c])} upright {bool(f['up'][c])}")
        for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            clip = f"{take}_seg{i:02d}"
            P = mo["base_pos_w"][a:b].astype(np.float64)
            shift = np.zeros(2)
            if args.recenter:
                shift = np.round(-(P[:, :2].min(0) + P[:, :2].max(0)) / 2, 3)  # 1 mm, written exactly to SEGMENTS.tsv
            row = dict(clip=clip, source=take, start=int(a), end=int(b), frames=int(b - a), duration_s=(b - a) / fps, shift_x=float(shift[0]),
                       shift_y=float(shift[1]), getup=getup, start_cut="take start" if a == 0 else ("good" if good[a] else "fallback"),
                       start_v=float(f["v"][a]), start_up=bool(f["up"][a]), end_up=bool(f["up"][b - 1]),
                       lying=int(sum(1 for s, e in runs(~f["up"][a:b]) if e - s >= fps // 2 and P[s:e, 2].min() < 0.4)))  # fmt: skip
            rows.append(row)
            if args.dry_run:
                continue
            m = {k: mo[k] for k in MOTION_KEYS}
            m["joint_pos"], m["base_quat_w"] = mo["joint_pos"][a:b].copy(), mo["base_quat_w"][a:b].copy()
            P[:, :2] += shift
            m["base_pos_w"] = P.astype(mo["base_pos_w"].dtype)
            m["base_pos_w"][:, 2] = mo["base_pos_w"][a:b, 2]
            np.savez(out / "motions" / f"{clip}.npz", **m)
            np.savez(out / "motions" / f"{clip}.contacts.npz", **slice_contacts(ct, a, b, shift))
            new_meta["motion_files"].append({**mf, "motion_file": f"motions/{clip}.npz"})
    dur = np.array([r["duration_s"] for r in rows])
    print(f"{len(rows)} clips, {dur.sum() / 60:.2f} min; length min {dur.min():.2f} median {np.median(dur):.2f} max {dur.max():.2f} s;"
          f" {int((dur > args.max_len).sum())} > {args.max_len:g} s")
    g = [r for r in rows if r["getup"]]
    if g:
        print("getup clips:")
        for r in g:
            print(f"  {r['clip']:40s} {r['start'] / 50:6.1f}-{r['end'] / 50:6.1f} s ({r['duration_s']:5.1f} s) lying phases {r['lying']}"
                  f" upright at start / end {r['start_up']} / {r['end_up']}")
    if args.dry_run:
        return
    with open(out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(new_meta, fh, sort_keys=False)
    sha = hashlib.sha256((src / "metadata.yaml").read_bytes()).hexdigest()
    params = {k: v for k, v in vars(args).items() if k not in ("data", "out", "dry_run")}
    cols = ["clip", "source", "start", "end", "frames", "duration_s", "shift_x", "shift_y", "start_cut", "start_v", "lying"]
    with open(out / "SEGMENTS.tsv", "w") as fh:
        fh.write(f"# source {src} (metadata.yaml sha256 {sha}), {len(meta['motion_files'])} takes -> {len(rows)} clips\n")
        fh.write(f"# scripts/acp/split_lafan.py @ {git_rev()} {json.dumps(params)}\n")
        fh.write("# frames [start, end) of the source take at 50 Hz; shift_x / shift_y added to the world xy of the clip (base_pos_w, com_w,"
                 " contact_pos_w, onset_pos_w); start_cut: quality of the cut at the clip start; start_v: pelvis xy speed there [m/s];"
                 " lying: falls (< 0.4 m, >= 0.5 s) in the clip\n")
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    errs = verify(src, out, rows, args.recenter)
    print("verify: " + ("OK, every clip equals its source frames and the clips tile every take" if not errs else f"{len(errs)} errors"))
    for e in errs[:50]:
        print("  " + e)
    if errs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Make hhtools use the real Mixamo rest pose for GLB clips: prepend it to each clip NPZ, retarget, cut it off the CSV.

hhtools (build_scaler_config_from_calibration, GLB branch) takes the *clip's frame 0* as the source rest pose that is matched to
the robot calibration pose (q_src[j, 0] . q_offset[j] = q_rbt_rest[j]). The Mixamo ladder clips open mid-climb (elbows bent
55-90 deg, arms half raised), so every frame was retargeted as a delta from that pose onto a straight-arm T-pose robot: elbows
came out ~50 deg straighter, upper arms 20-50 deg higher. Its bind-pose fallback does not work for GLB (identity locals = arms up).

    prepend: <clip>.npz -> [rest x --hold] + [rest -> frame 0 blend x --blend] + clip  (rest yawed to the frame-0 heading,
             hips xy at frame 0, its lowest foot joint on the clip's lowest foot height; global quaternions slerped)
    cut:     drop the first --hold + --blend rows of each retargeted CSV and restart the time column at 0

    python rest_prepend.py prepend --rest <mixamo_rest.npz> --in <npz50> --out <npz50_rest> clips...
    hhtools retarget run <npz50_rest> --robot rp1 -o <csv_raw> --calibration-reference glb ...
    python rest_prepend.py cut --in <csv_raw> --out <csv> clips...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

FEET = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")


def short(names):
    return [str(n).split(":")[-1] for n in names]


def heading(P, names):
    lat = P[names.index("LeftUpLeg")] - P[names.index("RightUpLeg")]
    fwd = np.cross(lat, [0.0, 0.0, 1.0])
    return np.arctan2(fwd[1], fwd[0])


def prepend(args):
    r = np.load(args.rest, allow_pickle=True)
    for clip in args.clips:
        d = np.load(args.inp / f"{clip}.npz", allow_pickle=True)
        names = short(d["bone_names"])
        if short(r["bone_names"]) != names:
            raise SystemExit(f"{clip}: bone names differ from the rest pose")
        P, Q = d["positions"], d["quaternions"]
        Pr, Qr = r["positions"][0].astype(np.float64), r["quaternions"][0].astype(np.float64)
        hips = names.index("Hips")
        feet = [names.index(f) for f in FEET]
        yaw = heading(P[0], names) - heading(Pr, names)
        Rz = Rot.from_euler("z", yaw)
        Pr = Rz.apply(Pr - Pr[hips])
        Pr[:, :2] += P[0, hips, :2]
        Pr[:, 2] += P[:, feet, 2].min() - Pr[feet, 2].min()
        Qr = (Rz * Rot.from_quat(Qr)).as_quat()
        hold, blend = args.hold, args.blend
        a = np.arange(1, blend + 1) / (blend + 1)
        a = a * a * (3 - 2 * a)  # smoothstep
        Pb = (1 - a)[:, None, None] * Pr[None] + a[:, None, None] * P[0][None]
        Qb = np.stack([Slerp([0, 1], Rot.from_quat([Qr[j], Q[0, j]]))(a).as_quat() for j in range(len(names))], 1)
        out = {k: d[k] for k in d.files}
        out["positions"] = np.concatenate([np.repeat(Pr[None], hold, 0), Pb, P]).astype(P.dtype)
        out["quaternions"] = np.concatenate([np.repeat(Qr[None], hold, 0), Qb, Q]).astype(Q.dtype)
        if "meta_json" in d.files:
            meta = json.loads(str(d["meta_json"]))
            meta["rest_prepend"] = {"rest": str(args.rest), "hold": hold, "blend": blend, "yaw_deg": float(np.degrees(yaw))}
            out["meta_json"] = np.array(json.dumps(meta))
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez(args.out / f"{clip}.npz", **out)
        print(f"{clip}: +{hold + blend} rest frames ({len(P)} -> {len(out['positions'])}), rest yaw {np.degrees(yaw):+.1f} deg")


def cut(args):
    n = args.hold + args.blend
    args.out.mkdir(parents=True, exist_ok=True)
    for clip in args.clips:
        lines = (args.inp / f"{clip}.csv").read_text().splitlines()
        com = [ln for ln in lines if ln.startswith("#")]
        body = [ln for ln in lines if not ln.startswith("#")]
        header, rows = body[0], body[1:]
        if len(rows) <= n:
            raise SystemExit(f"{clip}: only {len(rows)} rows")
        cols = header.split(",")
        ti = cols.index("time") if "time" in cols else None
        kept = [r.split(",") for r in rows[n:]]
        if ti is not None:
            t0 = float(kept[0][ti])
            for r in kept:
                r[ti] = f"{float(r[ti]) - t0:.6f}"
        com.append(f"# rest_prepend_cut: dropped the first {n} rows (Mixamo rest + blend, see rest_prepend.py)")
        (args.out / f"{clip}.csv").write_text("\n".join(com + [header] + [",".join(r) for r in kept]) + "\n")
        print(f"{clip}: {len(rows)} -> {len(kept)} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("prepend", "cut"))
    ap.add_argument("--rest", type=Path)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hold", type=int, default=10)
    ap.add_argument("--blend", type=int, default=40)
    ap.add_argument("clips", nargs="+")
    args = ap.parse_args()
    if args.mode == "prepend":
        if args.rest is None:
            ap.error("prepend needs --rest")
        prepend(args)
    else:
        cut(args)


if __name__ == "__main__":
    main()

"""Prepend a real RP1 walk (soma walk_forward_stop) to each fitted ladder-climb clip, so the robot walks up to the ladder and stops
instead of floating in. All RP1, same skeleton / 50 Hz, no G1 detour.

    python prepend_walk.py --data <rp1_ladder_fit|pin dir> --walk <soma dir> --out <dir> [--walk-clip walk_forward_stop_001__A030] [clips...]

Per climb clip:
1. Walk source: trim the walk to [start .. settle], where settle = first frame after the robot has stopped (speed < 0.08 m/s for 0.3 s);
   keep ``--stand`` s of standing after it. This is the "walk, then stand at the ladder" part.
2. Align: rotate + translate the whole walk (root xy + yaw) so the walk's last frame root (xy, yaw) matches the climb's first frame root
   (xy, yaw); the walk keeps its own z (it is on the floor, as the climb start is).
3. Blend: a ``--blend`` s cross-fade between the walk tail and the climb head (root pos slerp-free lerp, root quat slerp, joints lerp with a
   min-jerk weight) so there is no pop. The climb is unchanged after the blend; the walk is unchanged before it.
Writes <out>/motions/<clip>.npz (joined), copies the climb's .targets.npz shifted by the walk length (pins only exist in the climb part),
terrains and metadata.yaml. Report: walk frames kept, blend frames, total duration.
"""
from __future__ import annotations

import argparse
import glob
import shutil
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp


def yaw_of(q_wxyz):
    return Rotation.from_quat(q_wxyz[[1, 2, 3, 0]]).as_euler("ZYX")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--walk", type=Path, required=True, help="soma dataset root (walk npz: root_pos, root_rot xyzw, dof_pos, fps)")
    ap.add_argument("--walk-clip", default="walk_forward_stop_001__A030")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--stand", type=float, default=0.3, help="seconds of standing kept after the walk settles")
    ap.add_argument("--blend", type=float, default=0.3)
    ap.add_argument("--quat", choices=("xyzw", "wxyz"), default="xyzw")
    ap.add_argument("--foot-z", type=float, default=0.02, help="planted foot: ankle within this of its lowest height (de-slide)")
    ap.add_argument("--plant-speed", type=float, default=0.4, help="planted foot: horizontal ankle speed below this [m/s]")
    ap.add_argument("--no-deslide", action="store_true")
    ap.add_argument("--walk-cut", default="", help="A:B - drop walk frames A..B-1 (same gait phase) to shorten the walk")
    ap.add_argument("--cut-blend", type=float, default=0.2)
    args = ap.parse_args()
    import mujoco
    from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
    model = get_acp_rp1_spec().compile()
    data = mujoco.MjData(model)
    jnames = [model.joint(i).name for i in range(1, model.njnt)]
    FEET = ("left_ankle_roll_link", "right_ankle_roll_link")

    def deslide(joined, upto, fps):
        """Hold each planted stance foot (ankle below --foot-z) still by shifting the root xy so the foot does not drift while
        planted; only up to frame ``upto`` (the walk + blend, not the pinned climb). Removes the soma retarget's foot skate."""
        cols = [jnames.index(n) for n in jnames]  # joined uses the climb joint order == model order
        fp = np.zeros((upto, 2, 3))
        for t in range(upto):
            data.qpos[:3], data.qpos[3:7], data.qpos[7:] = joined[t, :3], joined[t, 3:7], joined[t, 7:]
            mujoco.mj_kinematics(model, data)
            fp[t] = [data.xpos[model.body(b).id] for b in FEET]
        # planted = near the foot's lowest height AND slow horizontally (the soma swing foot rises only ~14 cm, so height alone
        # also locks the swing foot and cancels the whole walk)
        vh = np.linalg.norm(np.gradient(fp[:, :, :2], axis=0), axis=2) * fps
        planted = (fp[:, :, 2] < fp[:, :, 2].min(0) + args.foot_z) & (vh < args.plant_speed)
        shift = np.zeros((upto, 2))
        anchor = [None, None]
        acc = np.zeros(2)
        for t in range(upto):
            drift = []
            for k in range(2):
                if planted[t, k]:
                    if anchor[k] is None:
                        anchor[k] = fp[t, k, :2] + acc
                    drift.append((fp[t, k, :2] + acc) - anchor[k])
                else:
                    anchor[k] = None
            if drift:
                step = -np.mean(drift, 0)
                acc += step
            shift[t] = acc
        shift -= shift[upto - 1]  # end the correction at 0 so the seam with the climb is unchanged
        joined[:upto, :2] += shift
        return float(np.abs(np.diff(shift, axis=0)).sum())
    meta = yaml.safe_load(open(args.data / "metadata.yaml"))
    (args.out / "motions").mkdir(parents=True, exist_ok=True)
    (args.out / "terrains").mkdir(parents=True, exist_ok=True)

    wg = glob.glob(str(args.walk / "*" / f"{args.walk_clip}.npz")) + glob.glob(str(args.walk / f"{args.walk_clip}.npz"))
    wd = np.load(wg[0])
    wfps = float(wd["fps"])
    wrot = wd["root_rot"] if args.quat == "wxyz" else wd["root_rot"][:, [3, 0, 1, 2]]
    wq = np.concatenate([wd["root_pos"], wrot, wd["dof_pos"]], 1).astype(float)
    wnames = [str(n) for n in wd["joint_names"]]
    v = np.linalg.norm(np.diff(wq[:, :2], axis=0), axis=1) * wfps
    nstill = max(1, round(0.3 * wfps))
    moving = np.where(v > 0.15)[0]
    last_move = int(moving[-1]) if len(moving) else len(v) - 1  # end of the walking
    settle = next((t for t in range(last_move, len(v) - nstill) if (v[t:t + nstill] < 0.08).all()), len(v) - 1)  # first still after walking
    wq = wq[: settle + 1 + round(args.stand * wfps)]
    if args.walk_cut:
        # shorten the walk: drop frames a..b-1 (a, b at the same gait phase), shift the part after b back so the root is continuous,
        # and blend the joints / height / rotation over --cut-blend s after the seam
        a, b = (int(x) for x in args.walk_cut.split(":"))
        rest = wq[b:].copy()
        dyaw_c = yaw_of(wq[a, 3:7]) - yaw_of(wq[b, 3:7])
        Rc = Rotation.from_euler("z", dyaw_c)
        rest[:, :3] = wq[a, :3] + Rc.apply(rest[:, :3] - wq[b, :3])
        rest[:, 3:7] = (Rc * Rotation.from_quat(rest[:, 3:7][:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
        nbc = min(round(args.cut_blend * wfps), len(rest) - 1)
        d_z, d_j = wq[a, 2] - rest[0, 2], wq[a, 7:] - rest[0, 7:]
        d_r = (Rotation.from_quat(wq[a, 3:7][[1, 2, 3, 0]]) * Rotation.from_quat(rest[0, 3:7][[1, 2, 3, 0]]).inv()).as_rotvec()
        for i in range(nbc):
            w_ = 1 - (lambda s_: s_ ** 3 * (10 - 15 * s_ + 6 * s_ ** 2))(i / nbc)
            rest[i, 2] += w_ * d_z
            rest[i, 7:] += w_ * d_j
            rest[i, 3:7] = (Rotation.from_rotvec(w_ * d_r) * Rotation.from_quat(rest[i, 3:7][[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
        wq = np.concatenate([wq[:a], rest], 0)

    out_meta = {"terrains": [], "motion_files": []}
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if args.clips and stem not in args.clips:
            continue
        mo = np.load(args.data / e["motion_file"])
        fps = float(mo["framerate"])
        cnames = [str(n) for n in mo["joint_names"]]
        cq = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        # reorder the walk joints into the climb joint order
        wj = wq[:, 7:][:, [wnames.index(n) if n in wnames else wnames.index(n.replace("_wrist_joint", "_wrist_roll_joint")) for n in cnames]]
        W = np.concatenate([wq[:, :7], wj], 1)
        # align the walk's last frame (xy, yaw) to the climb's first frame
        dyaw = yaw_of(cq[0, 3:7]) - yaw_of(W[-1, 3:7])
        Rz = Rotation.from_euler("z", dyaw)
        pivot = W[-1, :3].copy()
        W[:, :3] = cq[0, :3] + Rz.apply(W[:, :3] - pivot)
        W[:, :3][:, 2] = W[:, :3][:, 2] - W[-1, 2] + cq[0, 2]  # match z at the seam (both on the floor)
        W[:, 3:7] = (Rz * Rotation.from_quat(W[:, 3:7][:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
        # blend: last nb walk frames with first nb climb frames (replace the walk tail; the climb stays intact)
        nb = round(args.blend * fps)
        nb = min(nb, len(W) - 1, len(cq) - 1)
        s = (np.arange(1, nb + 1) / (nb + 1))
        w = s ** 3 * (10 - 15 * s + 6 * s ** 2)  # min-jerk 0->1
        tail = W[-nb:] if nb else W[:0]
        head = cq[:nb]
        key = Slerp([0, 1], Rotation.from_quat(np.stack([tail[:, 3:7][:, [1, 2, 3, 0]], head[:, 3:7][:, [1, 2, 3, 0]]])[:, 0]))  # placeholder
        bl = tail.copy()
        for i in range(nb):
            bl[i, :3] = (1 - w[i]) * tail[i, :3] + w[i] * head[i, :3]
            r2 = Rotation.from_quat(np.stack([tail[i, 3:7][[1, 2, 3, 0]], head[i, 3:7][[1, 2, 3, 0]]]))
            bl[i, 3:7] = Slerp([0, 1], r2)([w[i]]).as_quat()[0][[3, 0, 1, 2]]
            bl[i, 7:] = (1 - w[i]) * tail[i, 7:] + w[i] * head[i, 7:]
        joined = np.concatenate([W[:-nb] if nb else W, bl, cq[nb:]], 0)
        walk_len = len(W) - nb  # frames of pure walk before the blended region
        if not args.no_deslide:
            deslide(joined, walk_len + nb, fps)  # de-skate the walk + blend; the climb part keeps its pins
        np.savez(args.out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=mo["joint_names"],
                 joint_pos=joined[:, 7:].astype(np.float32), base_pos_w=joined[:, :3].astype(np.float32), base_quat_w=joined[:, 3:7].astype(np.float32))
        tf = args.data / "motions" / f"{stem}.targets.npz"
        if tf.exists():
            td = dict(np.load(tf))
            pad = len(joined) - len(cq)
            for k in ("pin", "track"):
                if k in td:
                    nanpad = np.full((pad,) + td[k].shape[1:], np.nan, td[k].dtype)
                    td[k] = np.concatenate([nanpad, td[k]], 0)
            np.savez(args.out / "motions" / f"{stem}.targets.npz", **td)
        ter = meta["terrains"][e["terrain_id"]]
        for key_ in ("terrain_geoms", "terrain_file"):
            shutil.copy(args.data / ter[key_], args.out / "terrains" / Path(ter[key_]).name)
        tid = len(out_meta["terrains"])
        out_meta["terrains"].append({"terrain_id": tid, **{k: ter[k] for k in ("terrain_file", "terrain_geoms")}})
        out_meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        print(f"{stem}: walk {walk_len} + blend {nb} + climb {len(cq) - nb} = {len(joined)} frames ({len(joined) / fps:.1f} s), "
              f"walk yaw aligned by {np.degrees(dyaw):+.0f} deg", flush=True)
    with open(args.out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(out_meta, fh, sort_keys=False)


if __name__ == "__main__":
    main()

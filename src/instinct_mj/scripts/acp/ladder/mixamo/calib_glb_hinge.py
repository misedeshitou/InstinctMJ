"""GLB (Mixamo) -> RP1 calibration with the upper-arm rotation fixed by the elbow hinge axis.

A straight-arm T-pose does not determine the rotation of the upper arm about its own axis, so propose_calibration_pose leaves
shoulder_yaw at an arbitrary value (+-1.21 rad here, the same numbers as the smpl calibration) and the robot elbow then bends in a
different plane than the human one. Here, per arm:
  1. the human elbow hinge axis in the upper-arm (*Arm) bone frame: mean of normalize(upper x fore) over the frames of the given
     Mixamo clips with elbow flexion > --min-flex deg (its spread is printed: Mixamo elbows are near-perfect hinges);
  2. that axis at the Mixamo rest (bind) pose, in a body frame (up = hips -> mid shoulders, lateral = left - right shoulder);
  3. the RP1 arm (shoulder pitch / roll / yaw) that points shoulder -> wrist like the human rest arm and puts the elbow flexion axis
     (joint axis x sign of d flexion / dq) on the human hinge axis, elbow at its most extended angle (the human rest arm is straight).
Legs / waist / wrists of the base calibration are kept. Writes retarget_calibration_glb.yaml into a *copy* of the preset dir.

    python calib_glb_hinge.py --rest <mixamo_rest.npz> --clips <npz50>/Climbing.npz ... --src ~/rp1_resources/hhtools_robots/rp1 \
        --dst ~/rp1_resources/hhtools_robots_ladder/rp1
then run hhtools with HHTOOLS_ROBOT_PATH=<dst parent>. Needs the hhtools env (yourdfpy, scipy).
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import yaml
import yourdfpy
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

SIDES = {"left": ("LeftArm", "LeftForeArm", "LeftHand"), "right": ("RightArm", "RightForeArm", "RightHand")}
LINKS = ["base_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_elbow_link", "right_elbow_link",
         "left_wrist_pitch_link", "right_wrist_pitch_link"]


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def body_frame(pel, ls, rs):
    """Rows: forward, lateral (left), up."""
    up = unit((ls + rs) / 2 - pel)
    lat = ls - rs
    lat = unit(lat - (lat * up).sum(-1, keepdims=True) * up)
    return np.stack([np.cross(lat, up), lat, up], -2)


def load_human(path):
    d = np.load(path, allow_pickle=True)
    names = [str(n).split(":")[-1] for n in d["bone_names"]]
    return names, d["positions"], d["quaternions"]  # global positions, global xyzw quaternions


def human_hinge(clips, side, min_flex):
    """Elbow hinge axis in the upper-arm bone frame (mean over flexed frames) and its spread."""
    a, f, h = SIDES[side]
    ns = []
    for c in clips:
        names, P, Qg = load_human(c)
        u, fo = unit(P[:, names.index(f)] - P[:, names.index(a)]), unit(P[:, names.index(h)] - P[:, names.index(f)])
        flex = np.degrees(np.arccos(np.clip((u * fo).sum(-1), -1, 1)))
        k = flex > min_flex
        n_world = unit(np.cross(u[k], fo[k]))
        ns.append(Rot.from_quat(Qg[k, names.index(a)]).inv().apply(n_world))
    ns = np.concatenate(ns)
    m = unit(ns.mean(0))
    spread = np.degrees(np.arccos(np.clip(ns @ m, -1, 1)))
    return m, len(ns), spread


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rest", type=Path, required=True)
    ap.add_argument("--clips", type=Path, nargs="+", required=True)
    ap.add_argument("--src", type=Path, required=True, help="preset dir with rp1.urdf, robot.yaml, retarget_calibration_glb.yaml")
    ap.add_argument("--dst", type=Path, required=True, help="preset dir copy to write (created from --src)")
    ap.add_argument("--min-flex", type=float, default=40.0)
    args = ap.parse_args()
    if args.dst.resolve() == args.src.resolve():
        raise SystemExit("--dst must differ from --src")

    urdf = yourdfpy.URDF.load(str(args.src / "rp1.urdf"), load_meshes=False, build_collision_scene_graph=False,
                              load_collision_meshes=False)
    lim = {j.name: (j.limit.lower, j.limit.upper) for j in urdf.robot.joints if j.limit is not None}
    base = yaml.safe_load(open(args.src / "retarget_calibration_glb.yaml"))
    q0 = dict(base["calibrated_joint_q"])

    def fk(q):
        urdf.update_cfg(q)
        return {ln: urdf.get_transform(ln, "base_link") for ln in LINKS}

    # human rest: arm directions and hinge axes in the body frame
    names, P, Qg = load_human(args.rest)
    J = lambda b: P[0, names.index(b)]
    Bh = body_frame(J("Hips"), J("LeftArm"), J("RightArm"))
    target = {}
    for side, (a, f, h) in SIDES.items():
        n_arm, n, spread = human_hinge(args.clips, side, args.min_flex)
        axis_rest = Bh @ Rot.from_quat(Qg[0, names.index(a)]).apply(n_arm)
        arm_rest = Bh @ unit(J(h) - J(a))
        print(f"human {side}: hinge axis from {n} frames, spread median {np.median(spread):.1f} / p90 {np.quantile(spread, .9):.1f} deg; "
              f"rest arm (fwd,lat,up) {np.round(arm_rest, 3)}, hinge {np.round(axis_rest, 3)}, arm.hinge {arm_rest @ axis_rest:+.3f}")
        target[side] = (arm_rest, axis_rest)

    ang = lambda a, b: np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
    q = dict(q0)
    for side in ("left", "right"):
        jn = [f"{side}_shoulder_pitch_joint", f"{side}_shoulder_roll_joint", f"{side}_shoulder_yaw_joint"]
        ej = f"{side}_elbow_joint"
        sh, el, wr = f"{side}_shoulder_pitch_link", f"{side}_elbow_link", f"{side}_wrist_pitch_link"
        # most extended elbow angle (max shoulder-wrist distance); flexion goes toward the far limit
        lo, hi = lim[ej]
        grid = np.linspace(lo, hi, 121)
        dist = []
        for g in grid:
            T = fk({**q, ej: g})
            dist.append(np.linalg.norm(T[wr][:3, 3] - T[sh][:3, 3]))
        q[ej] = float(grid[int(np.argmax(dist))])
        sign = 1.0 if (hi - q[ej]) >= (q[ej] - lo) else -1.0
        e_axis = np.asarray(urdf.joint_map[ej].axis, dtype=float)

        def robot(x):
            T = fk({**q, **dict(zip(jn, x))})
            Br = body_frame(T["base_link"][:3, 3], T["left_shoulder_pitch_link"][:3, 3], T["right_shoulder_pitch_link"][:3, 3])
            arm = Br @ unit(T[wr][:3, 3] - T[sh][:3, 3])
            axis = Br @ (T[el][:3, :3] @ e_axis) * sign
            return arm, axis

        arm_h, axis_h = target[side]

        def cost(x):
            arm, axis = robot(x)
            return 10.0 * (1 - arm @ arm_h) + (1 - axis @ axis_h)

        bounds = [lim[j] for j in jn]
        starts = np.stack(np.meshgrid(*[np.linspace(b0 + 0.05, b1 - 0.05, 5) for b0, b1 in bounds]), -1).reshape(-1, 3)
        best = None
        for s in starts:
            r = minimize(cost, s, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        arm, axis = robot(best.x)
        old_arm, old_axis = robot([q0[j] for j in jn])
        print(f"rp1 {side}: elbow {q0[ej]:+.3f} -> {q[ej]:+.3f} (most extended, flexion sign {sign:+.0f}); "
              f"pitch/roll/yaw {[round(q0[j], 3) for j in jn]} -> {[round(float(v), 3) for v in best.x]}")
        print(f"         arm direction error {ang(old_arm, arm_h):.1f} -> {ang(arm, arm_h):.1f} deg, "
              f"elbow axis error {ang(old_axis, axis_h):.1f} -> {ang(axis, axis_h):.1f} deg")
        q.update(dict(zip(jn, map(float, best.x))))

    # preset copy (meshes stay a symlink) + calibration written by hhtools so `derived` is consistent
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    if not args.dst.exists():
        shutil.copytree(args.src, args.dst, symlinks=True)
    os.environ["HHTOOLS_ROBOT_PATH"] = str(args.dst.parent)
    from hhtools.cli.retarget import _load_input_motion
    from hhtools.retarget.calibration import RobotRetargetCalibration, derive_calibration_params, save_calibration_for_preset
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset
    from hhtools.robot.registry import refresh

    refresh()
    preset = get_preset("rp1")
    if Path(preset.urdf_path).parent.resolve() != args.dst.resolve():
        raise SystemExit(f"registry resolved rp1 to {preset.urdf_path}, not {args.dst}")
    model = load_robot(preset)
    cal = RobotRetargetCalibration(robot=preset.name, reference="glb", calibrated_joint_q=q,
                                   notes=f"calib_glb_hinge: arms = Mixamo rest {args.rest.name}, elbow axis = hinge from "
                                         f"{', '.join(c.stem for c in args.clips)}; rest of the pose from {args.src}")
    derived = derive_calibration_params(cal, model, reference_motion=_load_input_motion(args.rest))
    print("saved", save_calibration_for_preset(cal, preset, derived=derived))


if __name__ == "__main__":
    main()

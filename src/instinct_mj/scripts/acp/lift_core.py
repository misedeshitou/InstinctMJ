"""Lift the base of flat-floor ACP reference motions so that the pelvis / torso stay above the floor (z = 0).

    python -m instinct_mj.scripts.acp.lift_core --dataset DATA --out OUT [--robot rp1] [--clearance 0.005] [--window 0.3] [--sigma 0.05]

Retargets without a floor term (e.g. the BONES-SEED GMR getting-up clips) sink the lying torso into the floor. Only the core, the collision
geoms outside the limb subtrees (hip pitch / shoulder pitch links and below: ``leg_ik_fix.LIMB_ROOTS``), sets the lift; the limbs are left
to ``leg_ik_fix --limbs legs arms`` (which keeps the pelvis pose). Per frame the lift is the depth of the core's lowest capsule point below
z = 0 plus ``--clearance``; it is widened by a running max over ``--window`` s and smoothed by a Gaussian of ``--sigma`` s whose support
lies inside that window, so the smoothed lift is never below the per-frame one. Frames that need none stay unchanged up to the ramps.
Only ``base_pos_w`` z changes; the floor terrain, ``metadata.yaml`` and the other arrays are copied. Contact sidecars are dropped
(relabel with ``label_contacts``). Writes ``lift_core.json`` with the lift per clip.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

from instinct_mj.scripts.acp.r2r_to_acp import capsule_bottoms

LIMB_ROOTS = ("left_hip_pitch_link", "right_hip_pitch_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link")


def robot_model(robot: str) -> mujoco.MjModel:
    if robot == "rp1":
        from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

        return get_acp_rp1_spec().compile()
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    return get_spec().compile()


def core_geoms(model: mujoco.MjModel, with_links: tuple[str, ...] = ()) -> list[int]:
    limbs = {model.body(r).id for r in LIMB_ROOTS}
    for b in range(model.nbody):
        if model.body_parentid[b] in limbs:
            limbs.add(b)
    limbs -= {model.body(f"{side}_{link}").id for side in ("left", "right") for link in with_links}
    return [g for g in range(model.ngeom) if model.geom_contype[g] and model.geom_bodyid[g] not in limbs]


def smooth_lift(need: np.ndarray, fps: float, window: float, sigma: float) -> np.ndarray:
    half = max(1, int(round(window * fps / 2)))
    pad = np.pad(need, half, mode="edge")
    wide = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1).max(-1)
    s = sigma * fps
    k = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (k / s) ** 2) if s > 0 else (k == 0).astype(float)
    kernel /= kernel.sum()
    # the kernel's support (2 * half + 1) is inside the running-max window, so wide >= need at every frame it touches
    out = np.convolve(np.pad(wide, half, mode="edge"), kernel, mode="valid")
    return np.maximum(out, need)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--robot", default="rp1", choices=("rp1", "g1"))
    ap.add_argument("--clearance", type=float, default=0.005, help="m above the floor for the core's lowest point")
    ap.add_argument("--window", type=float, default=0.3, help="s of the running max (and the smoothing support)")
    ap.add_argument("--sigma", type=float, default=0.05, help="s, Gaussian smoothing of the lift")
    ap.add_argument("--with-links", nargs="*", default=[],
                    help="limb links (without the left_ / right_ prefix) counted as core too, e.g. the hip / shoulder links a side-lying body "
                         "rests on, which the limb IK cannot move: hip_pitch_link hip_roll_link hip_yaw_link shoulder_pitch_link shoulder_roll_link")  # fmt: skip
    args = ap.parse_args()
    model = robot_model(args.robot)
    data = mujoco.MjData(model)
    core = core_geoms(model, tuple(args.with_links))
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    shutil.copytree(args.dataset, args.out, ignore=shutil.ignore_patterns("*.contacts.npz"))
    report = {"source": str(args.dataset.resolve()), "clearance": args.clearance, "window": args.window, "sigma": args.sigma, "with_links": args.with_links,
              "core_bodies": sorted({model.body(model.geom_bodyid[g]).name for g in core}), "clips": {}}  # fmt: skip
    for path in sorted((args.out / "motions").glob("*.npz")):
        motion = dict(np.load(path))
        fps = float(motion["framerate"])
        T = len(motion["joint_pos"])
        low = np.zeros(T)
        for t in range(T):
            data.qpos[:3], data.qpos[3:7], data.qpos[7:] = motion["base_pos_w"][t], motion["base_quat_w"][t], motion["joint_pos"][t]
            mujoco.mj_kinematics(model, data)
            low[t] = capsule_bottoms(model, data, core)[:, 2].min()
        need = np.maximum(args.clearance - low, 0.0)
        need[low >= 0.0] = 0.0  # a core already on or above the floor is not lifted for the clearance alone
        lift = smooth_lift(need, fps, args.window, args.sigma) if need.any() else need
        motion["base_pos_w"] = motion["base_pos_w"].copy()
        motion["base_pos_w"][:, 2] += lift.astype(motion["base_pos_w"].dtype)
        np.savez(path, **motion)
        row = dict(frames=T, core_min_cm=round(float(low.min()) * 100, 2), lift_max_cm=round(float(lift.max()) * 100, 2),
                   lifted_frames=int((lift > 1e-4).sum()))  # fmt: skip
        report["clips"][path.stem] = row
        print(f"{path.stem}: core lowest {row['core_min_cm']:+.1f} cm, lift max {row['lift_max_cm']:.1f} cm on {row['lifted_frames']} / {T} frames")
    (args.out / "lift_core.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

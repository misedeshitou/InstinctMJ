"""Smoke test: a handful of straight-walk AMASS KIT clips, retargeted to ACP G1 and narrowed onto a beam terrain.

    python -m instinct_mj.scripts.acp.amass_to_beam --out ~/Datasets/acp/acp_beam_smoke_v0 <amass *_poses.npz files...>

Writes <out>/motions/<stem>.retargetted.npz (framerate, joint_names, joint_pos, base_pos_w, base_quat_w wxyz), a single
"beam_v0" terrain (<out>/terrains/beam_v0.geoms.yaml + .stl, a 4 m x 2*BEAM_HALF_WIDTH m x 0.15 m box) and <out>/metadata.yaml
(TerrainMotion format). Retargeting is `HumanoidSmplRotationalIK` (already used by amass_filter.py / amass_visualize.py) on the
unitree_g1 29-dof chain, restricted to the ACP G1's 23 joint names (wrists excluded: ACP G1 welds them). Each clip is yaw-rotated
and shifted so its walking direction is +x, centred on y=0, starting near the beam's -x end -- narrow_stance.py (run separately)
then nudges the ankles onto the beam's centreline.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import trimesh
import yaml

from instinct_mj.assets.unitree_g1 import G1_MJCF_PATH
from instinct_mj.utils.humanoid_ik import HumanoidSmplRotationalIK

# G1_MJCF_PATH is MJCF with a free root joint; HumanoidSmplRotationalIK's path-loading branch builds the chain
# with pk.build_chain_from_urdf, which needs an actual URDF with no joint at the root (this one's
# `floating_base_joint` is commented out, so `pelvis` is the root link) -- use the matching URDF instead.
G1_URDF_PATH = os.path.normpath(
    os.path.join(os.path.dirname(G1_MJCF_PATH), "../urdf/g1_29dof_torsobase_simplified.urdf")
)

# instinct_mj.assets.acp_g1's g1_29dof.xml actuated joints, in MJCF document order (wrists welded, not included).
ACP_G1_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
]  # fmt: skip

BEAM_HALF_WIDTH = 0.05  # m: approved width is 0.10 m total -- barely wider than one sole (narrow_stance.py pulls both ankles to y=0)
BEAM_HALF_LENGTH = 2.0
BEAM_HALF_HEIGHT = 0.075
BEAM_START_X = -1.8


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([w, x, y, z], axis=-1)


def align_to_beam(root_trans: np.ndarray, root_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Yaw-rotate (about world z) and translate so the clip walks +x, y centred on 0, starting at BEAM_START_X."""
    dxy = root_trans[-1, :2] - root_trans[0, :2]
    heading = float(np.arctan2(dxy[1], dxy[0]))
    corr = -heading
    c, s = np.cos(corr), np.sin(corr)
    xy = root_trans[:, :2].copy()
    rot_xy = np.stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]], axis=-1)
    yaw_quat = np.array([np.cos(corr / 2), 0.0, 0.0, np.sin(corr / 2)])
    new_quat = quat_mul_wxyz(np.broadcast_to(yaw_quat, root_quat.shape), root_quat)
    shift = np.array([BEAM_START_X, 0.0]) - rot_xy[0]
    rot_xy = rot_xy + shift
    new_trans = np.concatenate([rot_xy, root_trans[:, 2:3]], axis=-1)
    return new_trans, new_quat


def retarget_clip(ik: HumanoidSmplRotationalIK, path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    raw = np.load(path)
    poses = torch.as_tensor(raw["poses"][:, : 24 * 3], dtype=torch.float32).reshape(-1, 24, 3)
    trans = torch.as_tensor(raw["trans"], dtype=torch.float32)
    framerate = float(raw["mocap_framerate"])
    joint_pos, root_poses = ik(poses, trans)
    root_trans = root_poses[:, :3].numpy()
    root_quat = root_poses[:, 3:].numpy()
    root_trans, root_quat = align_to_beam(root_trans, root_quat)
    return joint_pos.numpy().astype(np.float32), root_trans.astype(np.float32), root_quat.astype(np.float32), framerate


def write_beam_terrain(out_dir: str) -> None:
    terrains_dir = os.path.join(out_dir, "terrains")
    os.makedirs(terrains_dir, exist_ok=True)
    geoms = [
        {
            "type": "box",
            "pos": [0.0, 0.0, -BEAM_HALF_HEIGHT],
            "size": [BEAM_HALF_LENGTH, BEAM_HALF_WIDTH, BEAM_HALF_HEIGHT],
        }
    ]
    with open(os.path.join(terrains_dir, "beam_v0.geoms.yaml"), "w") as f:
        yaml.safe_dump(geoms, f)
    box = trimesh.creation.box(
        extents=[2 * BEAM_HALF_LENGTH, 2 * BEAM_HALF_WIDTH, 2 * BEAM_HALF_HEIGHT],
    )
    box.apply_translation([0.0, 0.0, -BEAM_HALF_HEIGHT])
    box.export(os.path.join(terrains_dir, "beam_v0.stl"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", nargs="+", help="AMASS *_poses.npz files to retarget")
    parser.add_argument("--out", required=True, help="output TerrainMotion dataset dir")
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out))
    motions_dir = os.path.join(out_dir, "motions")
    os.makedirs(motions_dir, exist_ok=True)
    write_beam_terrain(out_dir)

    ik = HumanoidSmplRotationalIK(robot_chain=G1_URDF_PATH, joint_names=ACP_G1_JOINT_NAMES)

    motion_files = []
    seen_stems: set[str] = set()
    for clip_path in args.clips:
        # KIT subject folders reuse clip names (e.g. several subjects each have a "walking_run09"): prefix the
        # subject id so clips from different people don't collide and silently overwrite each other's .npz.
        subject = os.path.basename(os.path.dirname(clip_path))
        clip_stem = os.path.splitext(os.path.basename(clip_path))[0].removesuffix("_poses")
        stem = f"{subject}_{clip_stem}"
        if stem in seen_stems:
            raise ValueError(f"duplicate output stem {stem!r} from {clip_path}")
        seen_stems.add(stem)
        joint_pos, root_trans, root_quat, framerate = retarget_clip(ik, clip_path)

        n_nan = int(np.isnan(joint_pos).sum() + np.isnan(root_trans).sum() + np.isnan(root_quat).sum())
        x_range = (float(root_trans[:, 0].min()), float(root_trans[:, 0].max()))
        y_abs_max = float(np.abs(root_trans[:, 1]).max())
        print(
            f"{stem}: {len(joint_pos)} frames @ {framerate:.1f} Hz, "
            f"root x [{x_range[0]:+.2f}, {x_range[1]:+.2f}] m, |y| max {y_abs_max:.3f} m, nan={n_nan}"
        )
        if n_nan:
            raise ValueError(f"{stem}: retargeting produced NaNs")

        rel = f"motions/{stem}.retargetted.npz"
        np.savez(
            os.path.join(out_dir, rel),
            framerate=framerate,
            joint_names=np.array(ACP_G1_JOINT_NAMES),
            joint_pos=joint_pos,
            base_pos_w=root_trans,
            base_quat_w=root_quat,
        )
        motion_files.append({"motion_file": rel, "terrain_id": "beam_v0", "weight": 1.0})

    metadata = {
        "terrains": [
            {
                "terrain_id": "beam_v0",
                "terrain_geoms": "terrains/beam_v0.geoms.yaml",
                "terrain_file": "terrains/beam_v0.stl",
            }
        ],
        "motion_files": motion_files,
    }
    with open(os.path.join(out_dir, "metadata.yaml"), "w") as f:
        yaml.safe_dump(metadata, f, sort_keys=False)
    print(f"wrote {len(motion_files)} clips to {out_dir}")


if __name__ == "__main__":
    main()

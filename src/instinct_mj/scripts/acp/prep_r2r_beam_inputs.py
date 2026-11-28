"""R2R inputs for ACP G1 23-joint TerrainMotion clips (wrists welded, not retargeted -- see ``amass_to_beam.py``): <out>/<clip>/<clip>.csv
(G1 CSV in PartyMimic's g1csv layout, the full 28-DoF joint order, the clip's fps) and <clip>_terrain.obj (the box terrain of the clip's
geoms.yaml as a mesh, floor slab limited to the clip area), so that the interaction-mesh retarget and the ACP simulation see the same
geometry. Adapted from ``~/acp_rp1_scratch/prep_r2r_inputs.py``: that script assumes all 28 G1 joints (incl. the 6 wrist roll/pitch/yaw) are
present in the clip; our beam clips only carry the 23 joints ACP G1 actuates (no wrists), so the 6 missing wrist columns are filled with 0
(a static identity wrist does not change the leg / torso retarget that the beam task cares about).

    python prep_r2r_beam_inputs.py <dataset dir> <geoms dir> <out dir> <clip npz relative path> [...]
"""

import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml

G1_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # fmt: skip
FLOOR_MARGIN = 2.0  # m around the clip's root path


def terrain_mesh(geoms: list[dict], root_xy: np.ndarray) -> trimesh.Trimesh:
    lo, hi = root_xy.min(0) - FLOOR_MARGIN, root_xy.max(0) + FLOOR_MARGIN
    parts = []
    for i, g in enumerate(geoms):
        assert g["type"] == "box" and np.allclose(g.get("quat", [1, 0, 0, 0]), [1, 0, 0, 0]), g
        pos, half = np.array(g["pos"], float), np.array(g["size"], float)
        if i == 0:  # the floor slab: the clip area only
            pos[:2], half[:2] = (lo + hi) / 2, (hi - lo) / 2
        parts.append(trimesh.creation.box(extents=2 * half, transform=trimesh.transformations.translation_matrix(pos)))
    return trimesh.util.concatenate(parts)


def main() -> None:
    dataset, geoms_dir, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser()
    meta = yaml.safe_load(open(dataset / "metadata.yaml"))
    terrain_of = {t["terrain_id"]: t["terrain_file"] for t in meta["terrains"]}
    clip_terrain = {m["motion_file"]: terrain_of[m["terrain_id"]] for m in meta["motion_files"]}
    for rel in sys.argv[4:]:
        d = np.load(dataset / rel, allow_pickle=True)
        names = [str(n) for n in d["joint_names"]]
        cols = [names.index(n) if n in names else None for n in G1_JOINTS]
        missing = [n for n, c in zip(G1_JOINTS, cols) if c is None]
        q = np.zeros((len(d["joint_pos"]), len(G1_JOINTS)), dtype=d["joint_pos"].dtype)
        for i, c in enumerate(cols):
            if c is not None:
                q[:, i] = d["joint_pos"][:, c]
        rows = np.concatenate((d["base_pos_w"], d["base_quat_w"], q), -1)  # base_quat_w is wxyz
        stem = Path(rel).parent.name + "__" + Path(rel).stem
        clip_dir = out / stem
        clip_dir.mkdir(parents=True, exist_ok=True)
        header = ["root_pos_x(m)", "root_pos_y(m)", "root_pos_z(m)", "root_rot_w", "root_rot_x", "root_rot_y", "root_rot_z"] + [f"dof_{n}(rad)" for n in G1_JOINTS]
        np.savetxt(clip_dir / f"{stem}.csv", rows, delimiter=",", fmt="%.6f", header=",".join(header), comments="")
        geoms = yaml.safe_load(open(geoms_dir / (Path(clip_terrain[rel]).stem + ".geoms.yaml")))
        terrain_mesh(geoms, d["base_pos_w"][:, :2]).export(clip_dir / f"{stem}_terrain.obj")
        print(f"{rel}: {len(rows)} frames @ {float(d['framerate'])} Hz -> {clip_dir} (missing joints zero-filled: {missing})")


if __name__ == "__main__":
    main()

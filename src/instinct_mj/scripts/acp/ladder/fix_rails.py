"""Rebuild the two rails of fitted ladder terrains so they follow the rungs (rp1_ladder_fit.py tilted them the wrong way: the rails
crossed the rung line in an X). Rewrites terrains/<clip>.geoms.yaml and the .stl in place; the floor and the rungs are untouched.

    python fix_rails.py <dataset dir> [...]

Rails: the rung centres are fitted by a line c(z) = c0 + s z (xy vs z); rail axis = normalize([s, 1]); rails at the rung line
+- (rung half-length + 3 cm) along the rung axis, from z = 0 to the old rail top, same box cross-section.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation as Rot


def write_stl(geoms, path):
    meshes = []
    for g in geoms:
        tf, mq = np.eye(4), np.zeros(9)
        mujoco.mju_quat2Mat(mq, np.array(g["quat"], float))
        tf[:3, :3], tf[:3, 3] = mq.reshape(3, 3), g["pos"]
        mesh = trimesh.creation.box(extents=2 * np.array(g["size"])) if g["type"] == "box" else trimesh.creation.cylinder(g["size"][0], 2 * g["size"][1], sections=16)
        mesh.apply_transform(tf)
        meshes.append(mesh)
    trimesh.util.concatenate(meshes).export(path)


for root in map(Path, sys.argv[1:]):
    n = 0
    for f in sorted((root / "terrains").glob("*.geoms.yaml")):
        geoms = yaml.safe_load(open(f))
        rungs = [g for g in geoms if g["type"] == "cylinder"]
        rails = [i for i, g in enumerate(geoms[1:], 1) if g["type"] == "box" and g["size"][0] < 0.05]  # thin boxes; a platform block is not a rail
        if len(rungs) < 2 or len(rails) != 2:
            print(f"{f.name}: {len(rungs)} rungs / {len(rails)} rails, skipped")
            continue
        P = np.array([g["pos"] for g in rungs])
        s = np.polyfit(P[:, 2], P[:, :2], 1)  # rows: slope, intercept
        lat = Rot.from_quat(rungs[0]["quat"], scalar_first=True).as_matrix()[:, 2]
        half = float(rungs[0]["size"][1])
        along = np.array([s[0, 0], s[0, 1], 1.0])
        along /= np.linalg.norm(along)
        x = lat - (lat @ along) * along
        x /= np.linalg.norm(x)
        y = np.cross(along, x)
        # box local x = lateral (thin, 1.5 cm), local y = in the ladder plane normal (3 cm), local z = along the rail
        qr = Rot.from_matrix(np.stack([x, y, along], 1)).as_quat(scalar_first=True)
        old = geoms[rails[0]]
        top = 2 * float(old["pos"][2])
        zm = top / 2
        cm = np.array([s[0, 0] * zm + s[1, 0], s[0, 1] * zm + s[1, 1], zm])
        L2 = zm / along[2]
        for i, sx in zip(rails, (-1, 1)):
            c = cm + sx * (half + 0.03) * x
            geoms[i] = {"type": "box", "pos": [round(float(v), 5) for v in c], "quat": qr.round(6).tolist(),
                        "size": [old["size"][0], old["size"][1], round(float(L2), 5)]}
        with open(f, "w") as fh:
            yaml.safe_dump(geoms, fh, sort_keys=False)
        write_stl(geoms, f.with_name(f.name.replace(".geoms.yaml", ".stl")))
        n += 1
    print(f"{root}: {n} terrains fixed")

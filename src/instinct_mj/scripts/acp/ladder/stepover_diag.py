"""Step-over geometry of top_synth clips: for each foot's first platform hold, the previous rung hold of that foot, the horizontal / vertical
travel, how far behind the platform edge it lands, and how far the platform face is behind the last rung.

    python stepover_diag.py <dataset dir with motions/*.targets.npz + terrains>
"""
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

root = Path(sys.argv[1])
meta = yaml.safe_load(open(root / "metadata.yaml"))
print(f"{'clip':40s} foot  z_plat  rung->plat: dh   dz   behind-edge  | face-to-top-rung  top-rung below plat")
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    tg = np.load(root / "motions" / f"{stem}.targets.npz")
    pin = tg["pin"]
    geoms = yaml.safe_load(open(root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    boxes = [g for g in geoms[1:] if g["type"] == "box" and min(g["size"]) > 0.1]
    plat = max(boxes, key=lambda g: g["pos"][2] + g["size"][2])
    zt = plat["pos"][2] + plat["size"][2]
    Rp = Rotation.from_quat(np.array(plat["quat"], float), scalar_first=True)
    rungs = sorted([g for g in geoms if g["type"] == "cylinder"], key=lambda g: g["pos"][2])
    top = np.array(rungs[-1]["pos"], float)
    # platform local frame: the face is the side nearest the top rung
    loc = Rp.inv().apply(top - np.array(plat["pos"], float))
    ax = int(np.argmax(np.abs(loc[:2] / np.array(plat["size"][:2]))))
    sgn = np.sign(loc[ax])
    face_d = abs(loc[ax]) - plat["size"][ax]
    for k, nm in ((0, "L"), (1, "R")):
        p = pin[:, k]
        on_plat = ~np.isnan(p[:, 0]) & (np.abs(np.nan_to_num(p[:, 2]) - zt) < 0.08)
        if not on_plat.any():
            continue
        t1 = int(np.argmax(on_plat))
        prev = np.where(~np.isnan(p[:t1, 0]) & (p[:t1, 2] < zt - 0.03))[0]
        if not len(prev):
            continue
        a = p[prev[-1]]; b = p[t1]
        lb = Rp.inv().apply(b - np.array(plat["pos"], float))
        behind = plat["size"][ax] - sgn * lb[ax]
        print(f"{stem[-30:]:40s}  {nm}   {zt:.2f}   {np.linalg.norm((b - a)[:2]):.2f}  {b[2] - a[2]:.2f}   {behind:.2f}       |  {face_d:.2f}            {zt - top[2]:.2f}")

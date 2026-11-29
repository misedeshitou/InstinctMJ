"""Time split per clip: walk (before the first rung contact), mount (first rung contact -> both feet off the floor), climb (after).
Also rungs climbed (highest foot rung index reached). python phase_split.py <dataset dir>"""
import sys
from pathlib import Path
import numpy as np, yaml
L = Path(sys.argv[1]); meta = yaml.safe_load(open(L / "metadata.yaml"))
tot = np.zeros(4)
for e in meta["motion_files"]:
    s = Path(e["motion_file"]).stem; pin = np.load(L / "motions" / f"{s}.targets.npz")["pin"]; T = len(pin)
    g = yaml.safe_load(open(L / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    RP = np.array(sorted([x["pos"] for x in g if x["type"] == "cylinder"], key=lambda p: p[2]))
    held = ~np.isnan(pin[..., 0])
    on_rung = held & (np.nan_to_num(pin[..., 2]) > 0.06)
    t_first = int(np.argmax(on_rung.any(1)))
    feet_up = np.where(on_rung[:, :2].all(1))[0]
    t_climb = int(feet_up[0]) if len(feet_up) else T
    blk = [x for x in g[1:] if x["type"] == "box" and x["size"][0] > 0.05]
    t_top = T
    if blk:  # top platform: from the first foot on the platform top on
        zt = blk[0]["pos"][2] + blk[0]["size"][2]
        on_p = held[:, :2] & (np.abs(np.nan_to_num(pin[:, :2, 2], nan=-9) - zt) < 0.06)
        on_p[:t_climb] = False
        if on_p.any():
            t_top = int(np.argmax(on_p.any(1)))
    rung_feet = on_rung[:, :2] & (np.nan_to_num(pin[:, :2, 2]) < RP[:, 2].max() + 0.1)
    fz = np.nanmax(np.where(rung_feet, pin[:, :2, 2], np.nan))
    top_rung = int(np.argmin(np.abs(RP[:, 2] - fz))) + 1
    ph = np.array([t_first, t_climb - t_first, t_top - t_climb, T - t_top]) / 50
    tot = tot + ph if tot.shape == ph.shape else ph.copy()
    print(f"{s[25:]:15s} {T / 50:5.1f} s | walk {ph[0]:4.1f} s  mount {ph[1]:4.1f} s  climb {ph[2]:4.1f} s ({ph[2] / ph.sum() * 100:.0f}%)  "
          f"top {ph[3]:4.1f} s | feet reach rung {top_rung} of {len(RP)}")
print(f"TOTAL {tot.sum():.1f} s | walk {tot[0]:.1f} ({tot[0] / tot.sum() * 100:.0f}%)  mount {tot[1]:.1f} ({tot[1] / tot.sum() * 100:.0f}%)  "
      f"climb {tot[2]:.1f} ({tot[2] / tot.sum() * 100:.0f}%)  top {tot[3]:.1f} ({tot[3] / tot.sum() * 100:.0f}%)")

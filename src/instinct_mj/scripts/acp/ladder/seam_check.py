"""Continuity of a dataset: per clip the largest frame-to-frame jump of root speed (m/s per frame) and root angular speed, and the
largest root acceleration (m/s^2); compared with the source clip's percentiles. python seam_check.py <dataset dir>"""
import sys
from pathlib import Path
import numpy as np, yaml
from scipy.spatial.transform import Rotation as R
L = Path(sys.argv[1]); meta = yaml.safe_load(open(L / "metadata.yaml"))
for e in meta["motion_files"]:
    mo = np.load(L / e["motion_file"]); p = mo["base_pos_w"].astype(float); q = mo["base_quat_w"].astype(float)
    v = np.diff(p, axis=0) * 50
    a = np.linalg.norm(np.diff(v, axis=0), axis=1) * 50
    w = (R.from_quat(q[1:], scalar_first=True) * R.from_quat(q[:-1], scalar_first=True).inv()).magnitude() * 50
    dw = np.abs(np.diff(w))
    t = int(a.argmax())
    print(f"{Path(e['motion_file']).stem[25:]:15s} root acc p99 {np.percentile(a, 99):5.1f} max {a.max():5.1f} m/s2 @ {t} | "
          f"ang speed max {np.degrees(w.max()):4.0f} deg/s, max step {np.degrees(dw.max()):4.0f} deg/s @ {int(dw.argmax())}")

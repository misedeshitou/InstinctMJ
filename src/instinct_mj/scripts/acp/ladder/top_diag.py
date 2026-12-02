"""Where the step-over onto the platform goes wrong: per clip of a built group (ladder_<g>_<ver>, its _stages/walk = before depen,
qa.json for the phases, build log for the top_synth splice), numbers for the climb proper vs the top part (from the climb-proper end
- 0.5 s to the clip end).

    python top_diag.py <work dir> <group> <ver>
"""
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

W, G, V = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
D, PRE = W / f"ladder_{G}_{V}", W / f"ladder_{G}_{V}_stages" / "walk"
qa = {x["clip"]: x for x in json.load(open(D / "qa.json"))}
log = open(W / f"build_{G}_{V}.log").read()
splice = {m.group(1): (float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5))
          for m in re.finditer(r"^(R_\S+)\s+ref (\S+)\s+splice .*?mismatch root ([\d.]+) cm ([\d.]+) deg joints ([\d.]+) deg", log, re.M)
          for _ in [0]} if False else {}
for m in re.finditer(r"^(R_\S+)\s+ref (\S+)\s+splice .*?mismatch root ([\d.]+) cm ([\d.]+) deg joints ([\d.]+) deg.*?top ([\d.]+) s", log, re.M):
    splice[m.group(1)] = dict(ref=m.group(2), root=float(m.group(3)), rot=float(m.group(4)), joints=float(m.group(5)), top_s=float(m.group(6)))
model = get_acp_rp1_spec().compile()
data = mujoco.MjData(model)
names = [model.joint(j).name for j in range(1, model.njnt)]
hy = [names.index(n) for n in ("left_hip_yaw_joint", "right_hip_yaw_joint")]
meta = yaml.safe_load(open(D / "metadata.yaml"))
print(f"{'clip':16s} {'ref':22s} splice-joints | top s | yaw on platform | trunk tilt climb/top max | joint speed p95 climb/top deg/s | "
      f"depen change climb/top: root cm, joint deg | hip yaw>25 climb/top frames")
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    key = stem.replace("ladder_climbing_up_start_", "")
    x = qa.get(stem) or next(v for k, v in qa.items() if k.endswith(key))
    mo = np.load(D / e["motion_file"])
    pre = np.load(PRE / e["motion_file"])
    cols = [list(mo["joint_names"]).index(n) for n in names]
    fps = float(mo["framerate"])
    T = len(mo["base_pos_w"])
    t_top = max(0, x["tc1"] - round(0.5 * fps))
    climb = slice(x["tc0"], t_top)
    top = slice(t_top, T)
    q = mo["joint_pos"][:, cols]
    R = Rot.from_quat(mo["base_quat_w"], scalar_first=True)
    tilt = np.degrees(np.arccos(np.clip(R.apply([0, 0, 1])[:, 2], -1, 1)))
    fwd = R.apply([1, 0, 0]); yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0])))
    # facing on the platform (last 1 s) relative to the facing during the climb proper
    yaw_rel = float(np.median(yaw[-round(fps):]) - np.median(yaw[climb]))
    vj = np.degrees(np.abs(np.diff(q, axis=0)).max(1)) * fps
    p95c, p95t = np.percentile(vj[climb], 95), np.percentile(vj[top.start:T - 1], 95)
    if len(pre["base_pos_w"]) == T:
        qp = pre["joint_pos"][:, [list(pre["joint_names"]).index(n) for n in names]]
        dr = np.linalg.norm(mo["base_pos_w"] - pre["base_pos_w"], axis=1) * 100
        dj = np.degrees(np.abs(q - qp).max(1))
        dep = f"{dr[climb].max():4.0f}/{dr[top].max():4.0f} cm, {dj[climb].max():4.0f}/{dj[top].max():4.0f} deg"
    else:
        dep = "length differs"
    yo = (np.abs(np.degrees(q[:, hy])) > 25).any(1)
    sp = splice.get(key, {})
    print(f"{key:16s} {sp.get('ref', '?')[:22]:22s} {sp.get('joints', float('nan')):5.0f} deg | {(T - t_top) / fps:4.1f} | {yaw_rel:+5.0f} deg | "
          f"{tilt[climb].max():3.0f}/{tilt[top].max():3.0f} deg | {p95c:4.0f}/{p95t:4.0f} | {dep} | {yo[climb].sum():3d}/{yo[top].sum():3d}")

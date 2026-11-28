"""Verify the README numbers of a ladder dataset: pin error, joint speed, mount timeline, contacts."""
import sys, glob
from pathlib import Path
import mujoco, numpy as np, yaml
from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
L = Path(sys.argv[1]); meta = yaml.safe_load(open(L / "metadata.yaml"))
m = get_acp_rp1_spec().compile(); d = mujoco.MjData(m)
LIMBS = [("left_ankle_roll_link", [0.08, 0, -0.045]), ("right_ankle_roll_link", [0.08, 0, -0.045]), ("left_wrist_link", [0.1, 0, 0]), ("right_wrist_link", [0.1, 0, 0])]
allerr, cf = [], []
for e in meta["motion_files"]:
    s = Path(e["motion_file"]).stem; mo = np.load(L / e["motion_file"]); tg = np.load(L / "motions" / f"{s}.targets.npz")
    q = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1); T = len(q)
    err = []
    for t in range(T):
        d.qpos[:] = q[t]; mujoco.mj_kinematics(m, d)
        for k, (b, lp) in enumerate(LIMBS):
            if not np.isnan(tg["pin"][t, k, 0]):
                bid = m.body(b).id; err.append(np.linalg.norm(d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ lp - tg["pin"][t, k]))
    err = np.array(err); allerr.append(err)
    v = np.degrees(np.abs(np.diff(mo["joint_pos"], axis=0))).max(1) * 50
    on = (~np.isnan(tg["pin"][..., 0])) & (np.nan_to_num(tg["pin"][..., 2]) > 0.06)
    first = [int(np.argmax(on[:, k])) for k in range(4)]
    c = np.load(L / "motions" / f"{s}.contacts.npz"); cf.append(c["contact_flag"] > 0)
    print(f"{s[25:]:15s} T{T} pin err p95 {np.quantile(err, .95) * 100:.2f} max {err.max() * 100:.1f} cm, >3cm {(err > 0.03).sum()} | "
          f"joint speed max {v.max():.0f}, >1000: {(v > 1000).sum()} | first rung LF RF LH RH {first} (s {np.round(np.array(first) / 50, 2).tolist()})")
a = np.concatenate(allerr); c = np.concatenate(cf)
print("ALL pin err p95 %.2f p99 %.2f cm" % (np.quantile(a, .95) * 100, np.quantile(a, .99) * 100))
print("contact % per body:", dict(zip([str(x) for x in np.load(L / "motions" / f"{s}.contacts.npz")["body_names"]], (c.mean(0) * 100).round(0).tolist())))

"""Per-clip QA of RP1 ladder reference motions: hand support on the ladder, hip yaw / foot-vs-rung angle, joint spikes.

    python ladder_qa.py <dataset dir> [clip substrings ...] [--json out.json] [--frames]

Phases (geometric, from the motion and its terrain geoms):
  climb start  first frame a foot ball (ankle-roll frame [0.08, 0, -0.045]) is >= 6 cm above the floor and <= 10 cm from a rung top;
  climb end    first frame from which both feet stand on the top platform (ball <= 6 cm above its top face, inside its footprint)
               for >= 10 frames with speed < 0.3 m/s (no platform: clip end);
  walk         frames before the climb start minus 0.5 s (both feet near the floor), the reference for the hip / foot statistics.
"Hand on the ladder" at a frame: the hand grip point (wrist frame [0.10, 0, 0], the point the pipeline pins) is <= r + 6 cm + 3 cm
from a rung axis (6 cm is the pinned grip offset), or the wrist capsule is <= 3 cm from a rung / rail (label_contacts d_on); and the grip point moves
< 0.4 m/s (a hand sweeping past a rung is not holding it). The ACP contact label (contacts.npz, hand flag) is reported next to it.
A "both hands off" run is a run of climb frames with neither hand on the ladder; hands resting on the platform are listed apart.
Hip yaw: |left/right_hip_yaw_joint|. Foot angle: angle between the horizontal projection of the foot forward axis (ankle-roll x) and
the rung axis, 90 deg = foot straight on (perpendicular to the rung), 0 deg = foot parallel to the rung; reported over the climb frames
where that foot is on a rung (stance) and over all climb frames. Spikes: |q[t+1] - 2 q[t] + q[t-1]| > --spike rad on any joint.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_grip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("clips", nargs="*")
ap.add_argument("--json", type=Path)
ap.add_argument("--frames", action="store_true")
ap.add_argument("--yaw-thr", type=float, default=25.0, help="hip yaw (deg) counted as a turned thigh")
ap.add_argument("--foot-thr", type=float, default=60.0, help="foot-vs-rung angle (deg) below which a foot on a rung counts as turned")
ap.add_argument("--spike", type=float, default=0.10)
ap.add_argument("--dbg", default="", help="a:b, print per-frame hand / foot state every 4 frames")
ap.add_argument("--hands", default="dh116s", choices=("dh116s", "capsule"), help="dh116s (v8): grip centre / hand geoms of hand_grip.py")
ap.add_argument("--frames-dir", type=Path, help="write the per-frame arrays (hand on ladder, hip yaw, foot angle, phases) to <dir>/<clip>.npz")
args = ap.parse_args()

meta = yaml.safe_load(open(args.root / "metadata.yaml"))
model = get_acp_rp1_spec().compile()
data = mujoco.MjData(model)
names = [model.joint(j).name for j in range(1, model.njnt)]
FOOT_LP = np.array([0.08, 0.0, -0.045])
HAND_LP = np.array([0.10, 0.0, 0.0])
FEET = [model.body(b).id for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
HANDS = [model.body(b).id for b in ("left_wrist_link", "right_wrist_link")]
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}


def runs(mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def q2m(q):
    m9 = np.zeros(9)
    mujoco.mju_quat2Mat(m9, np.asarray(q, float))
    return m9.reshape(3, 3)


results = []


def pct(a, q):
    return float(np.percentile(a, q)) if a.size else float("nan")
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if args.clips and not any(c in stem for c in args.clips):
        continue
    geoms = yaml.safe_load(open(args.root / meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    rungs, rails, plats = [], [], []
    for g in geoms:
        if g["type"] == "cylinder":
            rungs.append((np.array(g["pos"], float), q2m(g["quat"])[:, 2], g["size"][0]))
        elif g["type"] == "box" and g["size"][0] < 0.05:
            rails.append(g)
        elif g["type"] == "box" and 0.05 < g["size"][0] < 5 and g["size"][1] < 5:
            plats.append((np.array(g["pos"], float), q2m(g["quat"]), np.array(g["size"], float)))
    spec = get_acp_rp1_spec()
    if args.hands == "dh116s":
        hand_grip.add_hands(spec)
    lad_specs = [g for g in geoms if g["type"] == "cylinder" or (g["type"] == "box" and g["size"][0] < 0.05)]
    for i, g in enumerate(lad_specs):
        spec.worldbody.add_geom(name=f"lad{i}", type=TYPES[g["type"]], pos=g["pos"], quat=g["quat"],
                                size=list(g["size"]) + [0] * (3 - len(g["size"])), contype=0, conaffinity=0)
    for i, (c, R, s) in enumerate(plats):
        spec.worldbody.add_geom(name=f"plat{i}", type=TYPES["box"], pos=c, quat=Rotation.from_matrix(R).as_quat(scalar_first=True),
                                size=s, contype=0, conaffinity=0)
    m2 = spec.compile()
    d2 = mujoco.MjData(m2)
    lad_ids = [m2.geom(f"lad{i}").id for i in range(len(lad_specs))]
    # world geoms added to the spec come first in the compiled model: robot geom ids differ from `model`, look them up in m2
    WRIST_G = [[g for g in range(m2.ngeom) if m2.geom_bodyid[g] == b and m2.geom_contype[g]] for b in HANDS]
    hgeo = hand_grip.hand_geom_ids(m2) if args.hands == "dh116s" else {}
    bars = [(c, ax) for c, ax, r in rungs] + [(np.array(g_["pos"], float), q2m(g_["quat"])[:, 2]) for g_ in rails]
    plat_ids = [m2.geom(f"plat{i}").id for i in range(len(plats))]
    rung_ax = rungs[0][1] if rungs else np.array([1.0, 0, 0])
    mo = np.load(args.root / e["motion_file"])
    fps = float(mo["framerate"])
    cols = [list(mo["joint_names"]).index(n) for n in names]
    T = len(mo["base_pos_w"])
    qj = mo["joint_pos"][:, cols].astype(float)
    footP = np.zeros((T, 2, 3)); handP = np.zeros((T, 2, 3)); footX = np.zeros((T, 2, 3))
    hand_wd = np.full((T, 2), 9.0); hand_pd = np.full((T, 2), 9.0)
    closed = hand_grip.hand_closed_from(args.root, e["motion_file"], T) if args.hands == "dh116s" else np.zeros((T, 2), bool)
    hand_other = np.full((T, 2), 9.0)  # dh116s: hand geoms vs every bar but the one it holds (closed) / every bar (open)
    fromto = np.zeros(6)
    for t in range(T):
        d2.qpos[:3], d2.qpos[3:7], d2.qpos[7:] = mo["base_pos_w"][t], mo["base_quat_w"][t], qj[t]
        mujoco.mj_kinematics(m2, d2)
        for k in range(2):
            R = d2.xmat[FEET[k]].reshape(3, 3)
            footP[t, k] = d2.xpos[FEET[k]] + R @ FOOT_LP
            footX[t, k] = R[:, 0]
            Rh = d2.xmat[HANDS[k]].reshape(3, 3)
            handP[t, k] = d2.xpos[HANDS[k]] + Rh @ (hand_grip.CENTER[k] if args.hands == "dh116s" else HAND_LP)
            if args.hands == "dh116s":
                gs_ = hgeo[(k, "closed" if closed[t, k] else "open")]
                held_l = None
                if closed[t, k]:
                    dd_ = [np.linalg.norm((handP[t, k] - c_) - ((handP[t, k] - c_) @ a_) * a_) for c_, a_ in bars]
                    held_l = lad_ids[int(np.argmin(dd_))] if dd_ and min(dd_) < 0.06 else None  # bars = rungs then rails = lad_specs order
                for g in gs_:
                    for l in lad_ids:
                        dist_ = mujoco.mj_geomDistance(m2, d2, g, l, 0.1, fromto)
                        hand_wd[t, k] = min(hand_wd[t, k], dist_)
                        if l != held_l:
                            hand_other[t, k] = min(hand_other[t, k], dist_)
                    for l in plat_ids:
                        hand_pd[t, k] = min(hand_pd[t, k], mujoco.mj_geomDistance(m2, d2, g, l, 0.1, fromto))
            elif np.linalg.norm(handP[t, k] - footP[t].mean(0)) < 4.0:
                for g in WRIST_G[k]:
                    for l in lad_ids:
                        hand_wd[t, k] = min(hand_wd[t, k], mujoco.mj_geomDistance(m2, d2, g, l, 0.1, fromto))
                    for l in plat_ids:
                        hand_pd[t, k] = min(hand_pd[t, k], mujoco.mj_geomDistance(m2, d2, g, l, 0.1, fromto))

    def rung_axis_dist(p):
        best = 9.0
        for c, ax, r in rungs:
            dd = p - c
            if abs(dd @ ax) > 0.45:
                continue
            best = min(best, np.linalg.norm(dd - (dd @ ax) * ax) - r)
        return best

    def rung_top_dist(p):
        best = 9.0
        for c, ax, r in rungs:
            dd = p - c
            if abs(dd @ ax) > 0.45:
                continue
            top = c + (dd @ ax) * ax + np.array([0, 0, r])
            best = min(best, np.linalg.norm(p - top))
        return best

    hand_ax = np.array([[rung_axis_dist(handP[t, k]) for k in range(2)] for t in range(T)])

    def bar_axis_dist(p):
        best = 9.0
        for c, ax in bars:
            dd = p - c
            best = min(best, np.linalg.norm(dd - (dd @ ax) * ax))
        return best

    hand_bar = np.array([[bar_axis_dist(handP[t, k]) for k in range(2)] for t in range(T)])
    hspd = np.linalg.norm(np.gradient(handP, 1 / fps, axis=0), axis=2)
    fspd = np.linalg.norm(np.gradient(footP, 1 / fps, axis=0), axis=2)
    # wrist capsule within 3 cm of a rung / rail = the d_on of label_contacts (the hand contact label), or the grip point near a rung axis
    on_lad = ((hand_ax <= 0.06 + 0.03) | (hand_wd <= 0.03)) & (hspd < 0.4)
    if args.hands == "dh116s":
        # v8: the bar axis within --on-bar of the grip centre (the hand closed round it), grip centre slower than 0.4 m/s
        on_lad = (hand_bar <= hand_grip.GRIP["on_bar_dist"]) & (hspd < 0.4)
    on_plat_h = (hand_pd <= 0.02) & (hspd < 0.4)
    foot_rung = np.array([[rung_top_dist(footP[t, k]) <= 0.10 and footP[t, k, 2] > 0.06 for k in range(2)] for t in range(T)])

    def on_platform(p):
        for c, R, s in plats:
            loc = R.T @ (p - c)
            if abs(loc[0]) <= s[0] + 0.02 and abs(loc[1]) <= s[1] + 0.02 and -0.03 <= loc[2] - s[2] <= 0.06:
                return True
        return False

    foot_plat = np.array([[on_platform(footP[t, k]) for k in range(2)] for t in range(T)])
    st = np.flatnonzero(foot_rung.any(1))
    tm = int(st[0]) if len(st) else T  # first foot on a rung (mount starts)
    # climb starts when the second foot leaves the floor (no foot ball within 6 cm of the floor for >= 5 frames)
    offf = (footP[:, :, 2] > 0.06).all(1)
    t0 = next((max(i, tm) for i, j in runs(offf) if j - max(i, tm) >= 5), T)
    both = foot_plat.all(1) & (fspd < 0.3).all(1)
    t1 = T
    for i, j in runs(both):
        if i > t0 and j - i >= 10:
            t1 = i
            break
    walk_end = max(0, tm - int(0.5 * fps))
    climb = np.zeros(T, bool); climb[t0:t1] = True
    walk = np.zeros(T, bool); walk[:walk_end] = True
    # contact labels
    lab = None
    cp = args.root / e["motion_file"].replace(".npz", ".contacts.npz")
    if cp.exists():
        c = np.load(cp)
        ln = list(c["link_names"])
        idx = [next((i for i, n in enumerate(ln) if s in n), None) for s in ("left_wrist", "right_wrist")]
        if None not in idx:
            lab = c["contact_flag"][:, idx]
    # v7 rule: the hands-off count covers the climb proper only - from both feet off the floor with both hands on the ladder (each hand
    # on it at least once since the mount) to the start of the step-over (the last rung frame of the first foot that lands on the
    # platform); the mount and the step-over keep the source / reference hand timing
    seen = np.maximum.accumulate(on_lad & (np.arange(T) >= max(0, tm - int(1.0 * fps)))[:, None], axis=0)
    tc0 = next((t for t in range(t0, t1) if seen[t].all()), t1)
    tpl = next((t for t in range(t0, T) if foot_plat[t].any()), t1)
    kp = int(np.argmax(foot_plat[tpl])) if tpl < T else 0
    tc1 = next((t + 1 for t in range(tpl - 1, t0, -1) if foot_rung[t, kp]), tpl)
    tc1 = min(tc1, t1)
    climb_h = np.zeros(T, bool); climb_h[tc0:tc1] = True
    off_h = climb_h & ~on_lad.any(1)
    off_h_runs = runs(off_h)
    # a hand on the platform top (grabbing the landing edge before the step-over) is support too: "neither" = no hand on the ladder
    # nor on the platform
    off_hn = climb_h & ~on_lad.any(1) & ~on_plat_h.any(1)
    off_hn_runs = runs(off_hn)
    off = climb & ~on_lad.any(1)
    off_runs = [(i, j) for i, j in runs(off)]
    off_np = climb & ~on_lad.any(1) & ~on_plat_h.any(1)
    off_np_runs = runs(off_np)
    lab_off = runs(climb & ~lab.any(1)) if lab is not None else []
    # hips / feet
    yaw = np.degrees(np.abs(qj[:, [names.index("left_hip_yaw_joint"), names.index("right_hip_yaw_joint")]]))
    fh = footX.copy(); fh[..., 2] = 0
    fh /= np.maximum(np.linalg.norm(fh, axis=2, keepdims=True), 1e-6)
    ang = np.degrees(np.arccos(np.clip(np.abs(fh @ rung_ax), 0, 1)))  # 90 = perpendicular to the rung
    stance = foot_rung & climb[:, None]
    dq2 = np.abs(qj[2:] - 2 * qj[1:-1] + qj[:-2])
    spk = np.flatnonzero(dq2.max(1) > args.spike) + 1
    spk_j = [names[j].replace("_joint", "") for j in dq2[spk - 1].argmax(1)] if len(spk) else []
    vmax = np.degrees(np.abs(np.diff(qj, axis=0)).max()) * fps
    mount_nohand = int((~on_lad[tm:t0].any(1)).sum())
    # rung phase: climb frames before the first foot touches the platform (the step-over itself follows the reference, which may
    # turn the body / feet on the platform; the rung-avoidance question is about the rung phase)
    tp = next((t for t in range(t0, t1) if foot_plat[t].any()), t1)
    rung = np.zeros(T, bool); rung[t0:tp] = True
    stance_r = foot_rung & rung[:, None]
    arm = [i_ for i_, n_ in enumerate(names) if any(x in n_ for x in ("shoulder", "elbow", "wrist"))]
    lo_a, hi_a = model.jnt_range[1:, 0][arm], model.jnt_range[1:, 1][arm]
    fr_a = np.abs(qj[:, arm] - 0.5 * (lo_a + hi_a)) / (0.5 * (hi_a - lo_a))
    gd = hand_bar[closed]
    ho = np.where(np.isfinite(hand_other) & (hand_other < 9), hand_other, 9.0)
    r = dict(clip=stem, T=T, tm=tm, t0=t0, t1=t1,
             grip_n=int(closed.sum()), grip_p50=float(np.median(gd)) if gd.size else float("nan"),
             grip_p90=float(np.percentile(gd, 90)) if gd.size else float("nan"), grip_max=float(gd.max()) if gd.size else float("nan"),
             hand_other_min=float(ho.min()), hand_other_frames=int((ho < -0.005).any(1).sum()),
             arm_soft_frames=int((fr_a[t0:t1] > 0.9).any(1).sum()), arm_frac_max=float(fr_a[t0:t1].max()) if t1 > t0 else float("nan"), climb_frames=int(climb.sum()), mount_nohand=mount_nohand,
             tc0=tc0, tc1=tc1, climbh_frames=int(climb_h.sum()), offh_frames=int(off_h.sum()),
             offh_max=max((j - i for i, j in off_h_runs), default=0) / fps, offh_runs=off_h_runs,
             offhn_frames=int(off_hn.sum()), offhn_max=max((j - i for i, j in off_hn_runs), default=0) / fps, offhn_runs=off_hn_runs,
             first_rung_top=float(min(c_[2] + r_ for c_, ax_, r_ in rungs)) if rungs else float("nan"),
             off_frames=int(off.sum()), off_max=max((j - i for i, j in off_runs), default=0) / fps, off_runs=off_runs,
             off_noplat_frames=int(off_np.sum()), off_noplat_max=max((j - i for i, j in off_np_runs), default=0) / fps,
             lab_off_frames=int(sum(j - i for i, j in lab_off)), lab_off_max=max((j - i for i, j in lab_off), default=0) / fps,
             yaw_walk_p95=float(np.percentile(yaw[walk], 95)) if walk.any() else float("nan"),
             yaw_climb_p50=pct(yaw[climb], 50), yaw_climb_p95=pct(yaw[climb], 95),
             yaw_climb_max=pct(yaw[climb], 100), yaw_over=int((yaw[climb] > args.yaw_thr).any(1).sum()),
             ang_walk_p5=float(np.percentile(ang[walk], 5)) if walk.any() else float("nan"),
             ang_stance_p5=float(np.percentile(ang[stance], 5)) if stance.any() else float("nan"),
             ang_stance_min=float(ang[stance].min()) if stance.any() else float("nan"),
             ang_climb_min=pct(ang[climb], 0),
             ang_turned=int(((ang < args.foot_thr) & stance).any(1).sum()),
             tp=tp, rung_frames=int(rung.sum()),
             yaw_rung_p95=float(np.percentile(yaw[rung], 95)) if rung.any() else float("nan"),
             yaw_rung_max=float(yaw[rung].max()) if rung.any() else float("nan"),
             yaw_rung_over=int((yaw[rung] > args.yaw_thr).any(1).sum()),
             ang_rung_p5=float(np.percentile(ang[stance_r], 5)) if stance_r.any() else float("nan"),
             ang_rung_min=float(ang[stance_r].min()) if stance_r.any() else float("nan"),
             ang_rung_turned=int(((ang < args.foot_thr) & stance_r).any(1).sum()),
             spikes=len(spk), spike_list=[(int(f), j, float(np.degrees(dq2[f - 1].max()))) for f, j in zip(spk, spk_j)],
             vmax_deg_s=float(vmax))
    results.append(r)
    if args.frames_dir:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.frames_dir / f"{stem}.npz", on_lad=on_lad, on_plat_h=on_plat_h, hip_yaw=yaw, foot_ang=ang, foot_rung=foot_rung,
                 foot_plat=foot_plat, climb=climb, tm=tm, t0=t0, t1=t1, tp=tp)
    print(f"{stem.replace('ladder_climbing_up_start_', ''):40s} mount {tm} ({mount_nohand}f no hand yet) climb [{t0}-{t1}) {r['climb_frames']:4d}f | hands off ladder "
          f"{r['off_frames']:3d}f max {r['off_max']:.2f}s, climb proper [{tc0}-{tc1}) {r['offh_frames']}f max {r['offh_max']:.2f}s (no hand on ladder nor platform {r['offhn_frames']}f {r['offhn_max']:.2f}s) (excl. platform {r['off_noplat_frames']}f {r['off_noplat_max']:.2f}s; label "
          f"{r['lab_off_frames']}f) | hip yaw walk p95 {r['yaw_walk_p95']:.0f} climb p50/p95/max {r['yaw_climb_p50']:.0f}/{r['yaw_climb_p95']:.0f}/"
          f"{r['yaw_climb_max']:.0f} deg, >{args.yaw_thr:.0f}: {r['yaw_over']}f | foot-rung walk p5 {r['ang_walk_p5']:.0f}, on rung p5/min "
          f"{r['ang_stance_p5']:.0f}/{r['ang_stance_min']:.0f}, <{args.foot_thr:.0f}: {r['ang_turned']}f | rung phase [{t0}-{tp}): yaw p95/max "
          f"{r['yaw_rung_p95']:.0f}/{r['yaw_rung_max']:.0f} >{args.yaw_thr:.0f}: {r['yaw_rung_over']}f, foot p5/min {r['ang_rung_p5']:.0f}/"
          f"{r['ang_rung_min']:.0f} <{args.foot_thr:.0f}: {r['ang_rung_turned']}f | spikes {len(spk)} vmax {vmax:.0f} deg/s",
          flush=True)
    if args.dbg:
        a, b = (int(x) for x in args.dbg.split(":"))
        for t in range(a, min(b, T), 4):
            print(f"   t{t} ax {hand_ax[t, 0] * 100:5.1f} {hand_ax[t, 1] * 100:5.1f} wd {hand_wd[t, 0] * 100:5.1f} {hand_wd[t, 1] * 100:5.1f} "
                  f"pd {hand_pd[t, 0] * 100:5.1f} {hand_pd[t, 1] * 100:5.1f} v {hspd[t, 0]:.2f} {hspd[t, 1]:.2f} "
                  f"lab {lab[t].astype(int) if lab is not None else None} hz {handP[t, :, 2].round(2)} fz {footP[t, :, 2].round(2)} "
                  f"frung {foot_rung[t].astype(int)} fplat {foot_plat[t].astype(int)} yaw {yaw[t].round(0)} ang {ang[t].round(0)}")
    if args.frames:
        print("    off runs:", off_runs, "| climb proper:", off_h_runs, "| neither ladder nor platform:", off_hn_runs)
        print("    spikes:", r["spike_list"][:20])
        yr = runs(((yaw > args.yaw_thr).any(1)) & climb)
        print("    yaw runs:", [(i, j, round(float(yaw[i:j].max()), 0)) for i, j in yr])
if args.json:
    json.dump(results, open(args.json, "w"), indent=1)

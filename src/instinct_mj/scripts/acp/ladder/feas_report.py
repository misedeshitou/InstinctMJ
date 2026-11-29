"""Mount / climb acceptance of ladder clips from mount_feasibility.py output + a legal-start check, one markdown table per call.

    python feas_report.py <label> <group>=<dataset dir>:<feas out dir> ... [--json out.json]

Per clip (events from mount_feasibility summary.yaml):
  phases     walk (0.5 s .. 1 s before the first of lead lift / first grab), lead swing (lift .. lead on rung), foot on rung + second foot
             on the floor (lead settled .. second off), second foot off (first 1 s), climbing (1-2 s after); per phase the share of frames whose
             root wrench the labelled contacts can give (residual < 0.05 mg and < 5 N m): push-only contacts / hands that may pull;
  clearance  mount_feasibility min_clearance_before_touchdown (lead foot / shank vs every rung before it lands) and the min leg (thigh, knee,
             shank) distance to the rungs from 0.5 s before the lift to 0.2 s after the second foot leaves the floor (mount window);
  limits     frames of the mount window with a joint beyond 0.9 of its range (the task's soft limit);
  legal      the legal-start rule of training (``legal_start_max_penetration`` 1 cm): deepest robot-geom vs terrain penetration
             (mj_geomDistance against every terrain geom: floor, rungs, rails, platform) <= 1 cm; share of legal frames per phase and over
             the whole clip.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_grip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("groups", nargs="+")
ap.add_argument("--json", type=Path)
ap.add_argument("--legal-tol", type=float, default=0.01)
ap.add_argument("--hands", default="dh116s", choices=("dh116s", "capsule"))
args = ap.parse_args()
TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
LEG = ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link", "ankle_pitch_link")


def legal_depth(root, e):
    geoms = yaml.safe_load(open(root / yaml.safe_load(open(root / "metadata.yaml"))["terrains"][e["terrain_id"]]["terrain_geoms"]))
    spec = get_acp_rp1_spec()
    if args.hands == "dh116s":
        hand_grip.add_hands(spec)
    for i, g in enumerate(geoms):
        spec.worldbody.add_geom(name=f"ter{i}", type=TYPES[g["type"]], pos=g["pos"], quat=g["quat"], size=list(g["size"]) + [0] * (3 - len(g["size"])),
                                contype=0, conaffinity=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    ter = [m.geom(f"ter{i}").id for i in range(len(geoms))]
    rungs = [m.geom(f"ter{i}").id for i, g in enumerate(geoms) if g["type"] == "cylinder"]
    rob = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] != 0]
    leg = [g for g in rob if m.body(m.geom_bodyid[g]).name.endswith(LEG)]
    mo = np.load(root / e["motion_file"])
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cols = [list(mo["joint_names"]).index(n) for n in names]
    T = len(mo["base_pos_w"])
    depth, legd = np.zeros(T), np.full(T, 9.0)
    hgeo = hand_grip.hand_geom_ids(m) if args.hands == "dh116s" else {}
    closed = hand_grip.hand_closed_from(root, e["motion_file"], T) if hgeo else np.zeros((T, 2), bool)
    hbody = [m.body(b).id for b in hand_grip.HANDS]
    bars_ = [i for i, g in enumerate(geoms) if g["type"] == "cylinder" or (g["type"] == "box" and g["size"][0] < 0.05)]
    ft = np.zeros(6)
    for f in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = mo["base_pos_w"][f], mo["base_quat_w"][f], mo["joint_pos"][f, cols]
        mujoco.mj_kinematics(m, d)
        best = 0.0
        skip = hand_grip.inactive_hand_geoms(hgeo, closed[f]) if hgeo else set()
        held = {}
        for k in range(2):
            if hgeo and closed[f, k]:
                pc = d.xpos[hbody[k]] + d.xmat[hbody[k]].reshape(3, 3) @ hand_grip.CENTER[k]
                dd = [(np.linalg.norm((pc - d.geom_xpos[ter[i]]) - ((pc - d.geom_xpos[ter[i]]) @ d.geom_xmat[ter[i]].reshape(3, 3)[:, 2])
                                      * d.geom_xmat[ter[i]].reshape(3, 3)[:, 2]), ter[i]) for i in bars_]
                if dd and min(dd)[0] < 0.06:
                    held[hbody[k]] = min(dd)[1]
        for g in rob:
            if g in skip:
                continue
            for t in ter:
                if held.get(m.geom_bodyid[g]) == t:
                    continue
                best = min(best, mujoco.mj_geomDistance(m, d, g, t, 0.02, ft))
        depth[f] = -best
        for g in leg:
            for t in rungs:
                legd[f] = min(legd[f], mujoco.mj_geomDistance(m, d, g, t, 0.2, ft))
    return depth, legd


rows, allres = [], {}
for arg in args.groups:
    g, rest = arg.split("=", 1)
    root, fdir = (Path(x) for x in rest.split(":"))
    meta = yaml.safe_load(open(root / "metadata.yaml"))
    summ = yaml.safe_load(open(fdir / "summary.yaml"))
    acc = {}
    per = {}
    for e in meta["motion_files"]:
        stem = Path(e["motion_file"]).stem
        if stem not in summ:
            continue
        s = summ[stem]
        ev = s["events"]
        dd = np.load(fdir / f"{stem}.npz")
        t = dd["t"]
        grabs = [v for v in ev["hand_grab_s"].values() if v is not None]
        g0 = min(grabs) if grabs else ev["second_off_s"]
        first = min(ev["lead_lift_s"], g0)
        ph = {"walk": (0.5, first - 1.0), "swing": (ev["lead_lift_s"], ev["lead_on_rung_s"]),
              "rung_floor": (ev["lead_settled_s"], ev["second_off_s"]), "off1": (ev["second_off_s"], ev["second_off_s"] + 1.0),
              "off2": (ev["second_off_s"] + 1.0, ev["second_off_s"] + 2.0)}
        depth, legd = legal_depth(root, e)
        fps = 1.0 / (t[1] - t[0])
        r = dict(lead_on=ev["lead_on_rung_s"], grab=g0, first_rung_top=s["ladder"]["first_rung_top"],
                 clear_td=s["swing"]["min_clearance_before_touchdown"])
        w0, w1 = int((min(ev["lead_lift_s"], g0) - 0.5) * fps), int((max(ev["second_off_s"], ev["lead_on_rung_s"]) + 0.2) * fps)
        w0, w1 = max(0, w0), max(w1, max(0, w0) + 1)
        r["leg_clear_mount"] = float(legd[w0:w1].min())
        # joints beyond 0.9 of their range over the same mount window (mount_feasibility counts its whole --pad window, which with
        # a long pad includes standing with straight knees, outside the 0.9 range of the knee)
        mm = get_acp_rp1_spec().compile()
        lo, hi = mm.jnt_range[1:, 0], mm.jnt_range[1:, 1]
        qj = dd["qpos"][:, 7:]
        frac = np.abs(qj - 0.5 * (lo + hi)) / (0.5 * (hi - lo))
        r["beyond_soft"] = int((frac[w0:w1] > 0.9).any(1).sum())
        r["beyond_soft_joints"] = sorted({mm.joint(j + 1).name for j in np.nonzero((frac[w0:w1] > 0.9).any(0))[0]})
        r["events_ok"] = bool(ev["lead_lift_s"] < ev["lead_on_rung_s"] <= ev["second_off_s"] + 0.5 and np.isfinite(r["clear_td"] or np.inf) and (r["clear_td"] or 9) < 1)
        r["legal_all"] = float((depth <= args.legal_tol).mean())
        for name, (a, b) in ph.items():
            msk = (t >= a) & (t < b)
            fin = msk & np.isfinite(dd["res_force_push"])
            okp = (dd["res_force_push"] < 0.05) & (dd["res_torque_push"] < 5)
            okg = (dd["res_force_grasp"] < 0.05) & (dd["res_torque_grasp"] < 5)
            okc = (dd["res_force_graspcap"] < 0.05) & (dd["res_torque_graspcap"] < 5) if "res_force_graspcap" in dd else np.zeros_like(okg)
            fr = np.arange(len(depth)) / fps
            lm = (fr >= a) & (fr < b)
            r[f"{name}_n"] = int(fin.sum())
            r[f"{name}_push"] = float(okp[fin].mean()) if fin.any() else float("nan")
            r[f"{name}_grasp"] = float(okg[fin].mean()) if fin.any() else float("nan")
            r[f"{name}_graspcap"] = float(okc[fin].mean()) if fin.any() else float("nan")
            if "hand_grasp_force_max" in dd:  # 95th percentile over the phase of the largest hand force of the unbounded grasp solution [N]
                hf = dd["hand_grasp_force_max"][fin]
                r[f"{name}_hand_force_p95"] = float(np.nanpercentile(hf, 95)) if np.isfinite(hf).any() else float("nan")
            r[f"{name}_legal"] = float((depth[lm] <= args.legal_tol).mean()) if lm.any() else float("nan")
            for k in ("push", "grasp", "graspcap", "legal"):
                if k != "legal" and not r["events_ok"]:
                    continue
                acc.setdefault(f"{name}_{k}", []).append((r[f"{name}_{k}"], r[f"{name}_n"] if k != "legal" else int(lm.sum())))
        per[stem] = r
        print(f"  {g} {stem[25:]}: events {'ok' if r['events_ok'] else 'NOT DETECTED (excluded from the dynamics columns)'}, rung1 {r['first_rung_top']:.2f} m, clear td {r['clear_td'] * 100:.1f} cm, leg clear mount "
              f"{r['leg_clear_mount'] * 100:.1f} cm, beyond soft {r['beyond_soft']} {r['beyond_soft_joints']} | push/grasp swing {r['swing_push']:.2f}/{r['swing_grasp']:.2f} "
              f"off1 {r['off1_push']:.2f}/{r['off1_grasp']:.2f} | legal rung_floor {r['rung_floor_legal']:.2f} all {r['legal_all']:.2f}", flush=True)

    def wmean(key):
        v = [(x, n) for x, n in acc.get(key, []) if np.isfinite(x) and n > 0]
        return sum(x * n for x, n in v) / max(sum(n for _, n in v), 1) if v else float("nan")

    P = list(per.values())
    Pe = [r for r in P if r["events_ok"]] or P
    rows.append(f"| {g} | {len(P)} | {min(r['first_rung_top'] for r in P):.2f}-{max(r['first_rung_top'] for r in P):.2f} | "
                f"{min(r['clear_td'] for r in Pe) * 100:.1f} | {min(r['leg_clear_mount'] for r in Pe) * 100:.1f} | {sum(r['beyond_soft'] for r in P)} | "
                f"{len(Pe)}/{len(P)} | "
                f"{wmean('walk_push'):.2f} | {wmean('swing_push'):.2f} | {wmean('rung_floor_push'):.2f} | {wmean('off1_push'):.2f} / {wmean('off1_graspcap'):.2f} / {wmean('off1_grasp'):.2f} | "
                f"{wmean('off2_push'):.2f} / {wmean('off2_graspcap'):.2f} / {wmean('off2_grasp'):.2f} | {wmean('rung_floor_legal'):.2f} | {wmean('off1_legal'):.2f} | "
                f"{np.mean([r['legal_all'] for r in P]):.2f} |")
    allres[g] = per
print(f"\n### {args.label}\n")
print("| group | clips | first rung top [m] | lead foot/shank min clearance before touchdown [cm] | leg-rung min clearance, mount window [cm] | "
      "mount frames beyond 0.9 soft limit | clips with detected mount events | dyn. feasible: walk (push) | lead swing (push) | foot on rung, 2nd foot on floor (push) | "
      "2nd foot off, 1st s (push / grasp <= cap / free pull) | next 1 s (push / grasp <= cap / free pull) | legal start: foot on rung, 2nd on floor | legal: 2nd foot off 1st s | legal: whole clip |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
if args.json:
    json.dump(allres, open(args.json, "w"), indent=1)

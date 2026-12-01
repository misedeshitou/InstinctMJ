"""BONES-SEED ladder clips retargeted to RP1 by hhtools (``retarget run``, 28-DoF CSV) -> a ladder fitted to each clip's own contacts.

    python fit_ladder.py <work dir> [clip stem ...]

<work>/rp1_csv/<stem>.csv (hhtools), <work>/npz50/<stem>.npz (hhtools NPZ of the source BVH). Writes <work>/fit/:
  motions/<stem>.npz   the retarget, unchanged except one constant root-z shift per clip (see below); 28 DoF, 50 Hz
  terrains/<stem>.geoms.yaml / .stl   floor + rungs + rails (+ top platform), robot frame
  contacts/<stem>.yaml the contacts the fit used (frames, points, role) for the renderer
  fit_summary.yaml     the fitted numbers per clip; metadata.yaml (ACP TerrainMotion layout)

Root height. hhtools anchors every clip's frame 0 near the robot standing pelvis height and adds the scaled source displacement
(root z = a_clip + k * source Hips z, residual ~1 mm, k ~ 0.768), so a clip that starts 2.4 m up the ladder ends 1.1 m under the floor.
The only change to the motion is to undo that anchor: root z += c0 - a_clip, one constant per clip (every joint angle and every
relative motion unchanged; k, a_clip by least squares per clip, the global k for clips whose Hips barely move). c0 is one value for
all clips: the floor (source toes static below 3 cm) lands at z = 0 (median of the RP1 sole heights there).

Ladder, from the shifted RP1 contacts (no motion edit): static intervals (speed < 0.12 m/s, >= 5 frames) of the foot (lowest sole
vertex) and the hand (palm = centroid of the wrist_pitch_link mesh); a hand counts only when it is above the pelvis (a hand hanging at
the side while standing is static too). u = horizontal coordinate along the climb direction (mean palm - pelvis).
  - rung or platform: decided on the SOURCE, whose ladder is clean (vertical, regular rungs): a RANSAC line through the source toe
    contacts (most distinct heights first); a source toe contact > 15 cm behind it at the top is on the platform. Each RP1 foot
    contact takes the class of the source toe contact it overlaps most (same side);
  - RP1 foot contacts above 6 cm that are not platform: RANSAC line u = a + b z (inliers within 6 cm) = the rung line;
  - spacing s / phase: 1-D search over the inlier rung-centre heights (sole - R), s within +-15 % of 0.768 x the source rung spacing
    of the take group (A300 0.350 m, A301 0.382 m; pooled source toe contacts) so it cannot alias to half / double;
  - a clip is "well determined" when its inliers span >= 0.5 m and give >= 3 distinct rungs (mean height residual < 2 cm). The others
    take the spacing from the median of the well-determined clips of the same take group; the angle from a joint fit of the feet and
    the palms (palms corrected by the median palm-to-rung offset of the well-determined clips) when those span >= 0.8 m, else the
    group median too; position and phase from the feet (no rung foot contact: the corrected palms);
  - platform: box from the floor to the median platform sole height, front edge just behind the rungs, >= 1 m deep;
  - with no ladder contact at all at 0.12 m/s x 5 frames (jump-downs that leave at once), contacts at 0.25 m/s x 3 frames;
  - ladder centred laterally between the hands; half width from the widest hand / foot contact + 5 cm, in [0.20, 0.35] m;
  - rungs from the first one >= 10 cm above the floor up to the highest contact (platform: up to 5 cm under its top);
  - rails from the floor to max(top rung, highest palm, platform) + 10 cm.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contacts import contacts, trajectories  # noqa: E402

R = 0.02          # rung radius
FLOOR_Z = 0.06    # foot contacts below this are on the floor
INLIER = 0.06     # RANSAC inlier distance (along u) to the rung line
PLAT_GAP = 0.10   # foot contact this far behind the rung line, at the top = on a platform
K_GLOBAL = 0.768


def human(work: Path, stem: str):
    d = np.load(work / "npz50" / f"{stem}.npz", allow_pickle=True)
    n = [str(x) for x in d["bone_names"]]
    p = d["positions"]
    toes = p[:, [n.index("LeftToeBase"), n.index("RightToeBase")]]
    hands = p[:, [n.index("LeftHand"), n.index("RightHand")]]
    return p[:, n.index("Hips")], toes, hands


def human_classes(fps, hips, toes, hands):
    """Source contacts -> per foot side a list of (start, end, class): the source ladder is clean (vertical, regular rungs), so it
    tells a rung foothold from the top platform. Line by RANSAC over the toe contacts above 8 cm, platform = > 15 cm behind it at the top."""
    cs = contacts(fps, toes, hands)
    hc = [x for x in cs if x[0] == "hand" and x[4][2] > hips[x[2]:x[3], 2].mean() + 0.05]
    if not hc:
        return None, None
    dv = np.concatenate([hands[a:b, k, :2] - hips[a:b, :2] for _, k, a, b, _ in hc]).mean(0)
    dh = dv / np.linalg.norm(dv)
    up = [x for x in cs if x[0] == "foot" and x[4][2] > 0.08]
    z = np.array([x[4][2] for x in up])
    u = np.array([x[4][:2] @ dh for x in up])
    line = ransac_line(z, u, inlier=0.08) if len(up) >= 2 else None
    cls = {0: [], 1: []}
    for i, x in enumerate([x for x in cs if x[0] == "foot"]):
        if x[4][2] <= 0.08:
            c = "floor"
        elif line is None:
            c = "rung"
        else:
            b, a, inl = line
            ztop = z[inl].max()
            r = x[4][:2] @ dh - (a + b * x[4][2])
            c = "platform" if (r > 0.15 and x[4][2] > ztop - 0.15) else "rung"
        cls[x[1]].append((x[2], x[3], c))
    zr = np.array([x[4][2] for x in up if cls[x[1]] and (x[2], x[3], "rung") in cls[x[1]]])
    return cls, zr


def robot_class(hcls, side, a, b):
    """class of the source toe contact overlapping robot frames [a, b) most, None if none overlaps."""
    best, bo = None, 0
    for s, e, c in (hcls or {}).get(side, []):
        o = min(b, e) - max(a, s)
        if o > bo:
            best, bo = c, o
    return best


def floor_frames(toe: np.ndarray, fps: float) -> np.ndarray:  # toe: (T,) lower toe height
    return (toe < 0.03) & (np.abs(np.gradient(toe, 1 / fps)) < 0.1)


def fit_spacing(zc, s_range=(0.18, 0.42)):  # noqa: D103
    best = None
    for s in np.arange(s_range[0], s_range[1], 0.001):
        ph = np.angle(np.exp(2j * np.pi * zc / s).mean()) * s / (2 * np.pi)
        res = np.abs(((zc - ph + s / 2) % s) - s / 2)
        if best is None or res.mean() < best[0]:
            best = (res.mean(), s, ph, res.max())
    return best


def fit_phase(zc, s):
    ph = np.angle(np.exp(2j * np.pi * np.asarray(zc) / s).mean()) * s / (2 * np.pi)
    res = np.abs(((np.asarray(zc) - ph + s / 2) % s) - s / 2)
    return ph, res.max()


def ransac_line(z, u, inlier=None):
    """-> (b, a, inlier mask) of u = a + b z with the most inliers (ties: smaller residual); None when < 2 points span 0.2 m."""
    best = None
    n = len(z)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(z[i] - z[j]) < 0.2:
                continue
            b = (u[j] - u[i]) / (z[j] - z[i])
            a = u[i] - b * z[i]
            tol = inlier or INLIER
            inl = np.abs(u - (a + b * z)) < tol
            if inl.sum() >= 2:
                b2, a2 = np.polyfit(z[inl], u[inl], 1)
                inl = np.abs(u - (a2 + b2 * z)) < tol
                if inl.sum() < 2 or np.ptp(z[inl]) < 0.2:
                    continue
                b2, a2 = np.polyfit(z[inl], u[inl], 1)
                r = np.abs(u[inl] - (a2 + b2 * z[inl])).mean()
                key = (len(np.unique(np.round(z[inl] / 0.1))), inl.sum(), -r)  # most distinct heights first
                if best is None or key > best[0]:
                    best = (key, b2, a2, inl)
    return None if best is None else best[1:]


def geoms_to_stl(geoms, path):
    meshes = []
    for g in geoms:
        tf, mq = np.eye(4), np.zeros(9)
        mujoco.mju_quat2Mat(mq, np.array(g["quat"], float))
        tf[:3, :3], tf[:3, 3] = mq.reshape(3, 3), g["pos"]
        mesh = trimesh.creation.box(extents=2 * np.array(g["size"])) if g["type"] == "box" else \
            trimesh.creation.cylinder(g["size"][0], 2 * g["size"][1], sections=16)
        mesh.apply_transform(tf)
        meshes.append(mesh)
    trimesh.util.concatenate(meshes).export(path)


def group_of(stem):
    return stem.rsplit("__", 1)[-1]


def main():
    work = Path(sys.argv[1])
    stems = sys.argv[2:] or sorted(p.stem for p in (work / "rp1_csv").glob("*.csv"))
    out = work / "fit"
    for sub in ("motions", "terrains", "contacts"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ---- pass 1: undo the per-clip anchor, contacts, own line / spacing fit
    C = {}
    floor_sole = []
    for stem in stems:
        fps, pos, quat, jp, m, foot, hand = trajectories(str(work / "rp1_csv" / f"{stem}.csv"))
        hips, toes, hands = human(work, stem)
        T = min(len(pos), len(hips))
        pos, quat, jp, foot, hand, hips, toes, hands = pos[:T], quat[:T], jp[:T], foot[:T], hand[:T], hips[:T], toes[:T], hands[:T]
        H, toe = hips[:, 2], toes[:, :, 2].min(1)
        hcls, hzr = human_classes(fps, hips, toes, hands)
        if np.ptp(H) > 0.1:
            k, a = np.polyfit(H, pos[:, 2], 1)
        else:
            k, a = K_GLOBAL, float(np.median(pos[:, 2] - K_GLOBAL * H))
        resid = float(np.std(pos[:, 2] - (a + k * H)))
        ff = floor_frames(toe, fps)
        if ff.any():
            floor_sole.append(foot[ff, :, 2].min(1) - a)
        C[stem] = dict(hcls=hcls, hzr=hzr, fps=fps, pos=pos, quat=quat, jp=jp, foot=foot, hand=hand, k=float(k), a=float(a), resid=resid, model=m)
    c0 = -float(np.median(np.concatenate(floor_sole)))
    print(f"c0 = {c0:+.4f} m (from {sum(len(x) for x in floor_sole)} source floor frames)")
    s_range, s_src = {}, {}
    for g in sorted({group_of(s) for s in stems}):
        zz = np.concatenate([C[s]["hzr"] for s in stems if group_of(s) == g and C[s]["hzr"] is not None and len(C[s]["hzr"])])
        _, sh, phh, _ = fit_spacing(zz, (0.25, 0.50))
        s_src[g] = float(sh)
        s_range[g] = (0.85 * K_GLOBAL * sh, 1.15 * K_GLOBAL * sh)
        print(f"source rungs {g}: spacing {sh:.3f} m ({len(zz)} toe contacts) -> RP1 spacing searched in [{s_range[g][0]:.3f}, {s_range[g][1]:.3f}]")

    for stem, c in C.items():
        dz = c0 - c["a"]
        c["dz"] = dz
        c["pos"] = c["pos"].copy()
        c["pos"][:, 2] += dz
        c["foot"][..., 2] += dz
        c["hand"][..., 2] += dz
        pos, fps = c["pos"], c["fps"]
        cs = contacts(fps, c["foot"], c["hand"])
        hc = [x for x in cs if x[0] == "hand" and x[4][2] > pos[x[2]:x[3], 2].mean() + 0.05]
        c["relaxed"] = False
        if not hc and not [x for x in cs if x[0] == "foot" and x[4][2] >= FLOOR_Z]:
            # brief holds (jump down right away): speed < 0.25 m/s for >= 3 frames
            cs = contacts(fps, c["foot"], c["hand"], vmax=0.25, nmin=3)
            hc = [x for x in cs if x[0] == "hand" and x[4][2] > pos[x[2]:x[3], 2].mean() + 0.05]
            c["relaxed"] = True
            print(f"{stem}: no ladder contact at 0.12 m/s x 5 frames, relaxed to 0.25 m/s x 3 frames")
        c["hand_low"] = [x for x in cs if x[0] == "hand" and x not in hc]
        if hc:
            dv = np.concatenate([c["hand"][a:b, k, :2] - pos[a:b, :2] for _, k, a, b, _ in hc]).mean(0)
        else:  # no hand above the pelvis: towards the raised feet, else towards any static hand
            raised = [x[4][:2] - pos[x[2], :2] for x in cs if x[0] == "foot" and x[4][2] >= FLOOR_Z]
            dv = np.mean(raised or [x[4][:2] - pos[x[2], :2] for x in cs if x[0] == "hand"], 0)
            print(f"{stem}: no hand above the pelvis ({len(raised)} raised foot contacts)")
        dirh = dv / np.linalg.norm(dv)
        c.update(hc=hc, dirh=dirh, lat=np.array([-dirh[1], dirh[0]]))
        fc = [x for x in cs if x[0] == "foot"]
        c["floor_f"] = [x for x in fc if x[4][2] < FLOOR_Z]
        cand = [x for x in fc if x[4][2] >= FLOOR_Z]
        hc_cls = [robot_class(c["hcls"], x[1], x[2], x[3]) for x in cand]
        plat = [x for x, k in zip(cand, hc_cls) if k == "platform"]
        cand = [x for x, k in zip(cand, hc_cls) if k != "platform"]  # rung, floor-in-source (robot foot above 6 cm) or unmatched
        c["plat"] = plat
        z = np.array([x[4][2] - R for x in cand])
        u = np.array([x[4][:2] @ dirh for x in cand])
        line = ransac_line(z, u) if len(cand) >= 2 else None
        c["own"] = None
        if line is not None:
            b, a, inl = line
            rung = [cand[i] for i in range(len(cand)) if inl[i]]
            zr = np.array([x[4][2] - R for x in rung])
            res, sp, ph, rmax = fit_spacing(zr, s_range[group_of(stem)])
            nr = len(np.unique(np.round((zr - ph) / sp)))
            good = np.ptp(zr) >= 0.5 and nr >= 3 and res < 0.02
            c["own"] = dict(b=b, a=a, s=sp, ph=ph, res=res, rmax=rmax, nr=nr, good=good)
            c["rung_f"] = rung
            c["off_f"] = [cand[i] for i in range(len(cand)) if not inl[i]]
        else:
            c["rung_f"], c["off_f"] = cand, []

    # ---- priors per take group from the well-determined clips
    prior = {}
    for g in sorted({group_of(s) for s in stems}):
        good = [s for s in stems if group_of(s) == g and C[s]["own"] and C[s]["own"]["good"]]
        if not good:
            continue
        bs = np.array([C[s]["own"]["b"] for s in good])
        ss = np.array([C[s]["own"]["s"] for s in good])
        # palm vs rung: u offset to the line, z offset to the nearest rung centre
        du, dzh = [], []
        for s in good:
            o = C[s]["own"]
            for x in C[s]["hc"]:
                p = x[4]
                du.append(p[:2] @ C[s]["dirh"] - (o["a"] + o["b"] * p[2]))
                dzh.append(((p[2] - o["ph"] + o["s"] / 2) % o["s"]) - o["s"] / 2)
        prior[g] = dict(b=float(np.median(bs)), s=float(np.median(ss)), du_hand=float(np.median(du)), dz_hand=float(np.median(dzh)),
                        n=len(good), clips=good)
        print(f"prior {g}: {len(good)} clips, angle {np.degrees(np.arctan2(1, np.median(bs))):.1f} deg (spread {np.degrees(np.ptp(np.arctan2(1, bs))):.1f}),"
              f" spacing {np.median(ss):.3f} (spread {np.ptp(ss) * 100:.1f} cm), palm du {np.median(du) * 100:+.1f} cm dz {np.median(dzh) * 100:+.1f} cm")

    # ---- pass 2: final ladder per clip
    summary, meta = {}, {"terrains": [], "motion_files": []}
    for tid, stem in enumerate(stems):
        c = C[stem]
        fps, pos, dirh, lat, hc = c["fps"], c["pos"], c["dirh"], c["lat"], c["hc"]
        o, P = c["own"], prior.get(group_of(stem))
        rung_f, plat = c["rung_f"], c["plat"]
        zf = np.array([x[4][2] - R for x in rung_f])
        uf = np.array([x[4][:2] @ dirh for x in rung_f])
        zh = np.array([x[4][2] for x in hc])
        uh = np.array([x[4][:2] @ dirh for x in hc])
        if o and o["good"]:
            src = "own"
            b, a, s, ph, rmax = o["b"], o["a"], o["s"], o["ph"], o["rmax"]
        else:
            # feet (rung centre = sole - R) + palms corrected by the palm-to-rung offsets of the well-determined clips
            zj = np.r_[zf, zh - P["dz_hand"]]
            uj = np.r_[uf, uh - P["du_hand"]]
            if len(zj) >= 3 and np.ptp(zj) >= 0.8:
                b, a = np.polyfit(zj, uj, 1)
                src = "angle: feet+palms; spacing: prior"
            else:
                b = P["b"]
                a = float(np.median(uj - b * zj)) if len(zj) else float(np.median(pos[:, :2] @ dirh))
                src = "angle+spacing: prior"
            s = P["s"]
            if len(zf):
                ph, rmax = fit_phase(zf, s)
            elif len(zh):
                ph, rmax = fit_phase(zh - P["dz_hand"], s)
                src += "; phase from palms"
            else:
                ph, rmax = fit_phase([0.0], s)
                src += "; NO CONTACT, phase 0"
        line_res = float(np.abs(uf - (a + b * zf)).max()) if len(zf) else None
        hl = np.array([x[4][:2] @ lat for x in hc])
        xc = float((hl.max() + hl.min()) / 2) if len(hl) and np.ptp(hl) > 0.15 else float(np.median(pos[:, :2] @ lat))
        wl = np.abs(np.r_[hl, [x[4][:2] @ lat for x in rung_f]] - xc)
        half_w = float(np.clip(wl.max() + 0.05, 0.20, 0.35))
        plat_z = float(np.median([x[4][2] for x in plat])) if plat else None
        z_hi = plat_z - 0.05 if plat else max(list(zf) + list(zh - (P["dz_hand"] if P else 0.0)) + [0.3]) + 0.05
        zs = ph + s * np.arange(np.ceil((0.10 - ph) / s), np.floor((z_hi - ph) / s) + 1)
        rail_top = max([zs.max() if len(zs) else 0.0] + list(zh) + ([plat_z] if plat else [])) + 0.10

        yaw = np.arctan2(dirh[1], dirh[0])
        q_yaw = Rot.from_euler("z", yaw)
        geoms = [{"type": "box", "pos": [0.0, 0.0, -0.05], "quat": [1, 0, 0, 0], "size": [20.0, 20.0, 0.05]}]
        qc = (q_yaw * Rot.from_euler("x", np.pi / 2)).as_quat(scalar_first=True)
        for z in zs:
            p = (a + b * z) * dirh + xc * lat
            geoms.append({"type": "cylinder", "pos": [round(float(p[0]), 5), round(float(p[1]), 5), round(float(z), 5)],
                          "quat": qc.round(6).tolist(), "size": [R, round(half_w, 4)]})
        tilt = float(np.arctan2(1.0, b))  # rail angle to the floor (90 = vertical, < 90 leans away from the climber)
        L = rail_top / np.sin(tilt)
        qr = (q_yaw * Rot.from_euler("y", np.pi / 2 - tilt)).as_quat(scalar_first=True)
        for sx in (-1, 1):
            zm = rail_top / 2
            p = (a + b * zm) * dirh + (xc + sx * (half_w + 0.03)) * lat
            geoms.append({"type": "box", "pos": [round(float(p[0]), 5), round(float(p[1]), 5), round(float(zm), 5)],
                          "quat": qr.round(6).tolist(), "size": [0.015, 0.03, round(float(L / 2), 5)]})
        if plat:
            edge = a + b * plat_z + R + 0.02  # just behind the rungs at the platform height
            pu = np.array([x[4][:2] @ dirh for x in plat])
            depth = max(1.0, float(pu.max() - edge) + 0.5)
            p = (edge + depth / 2) * dirh + xc * lat
            geoms.append({"type": "box", "pos": [round(float(p[0]), 5), round(float(p[1]), 5), round(plat_z / 2, 5)],
                          "quat": q_yaw.as_quat(scalar_first=True).round(6).tolist(),
                          "size": [round(depth / 2, 4), 1.0, round(plat_z / 2, 5)]})
        with open(out / "terrains" / f"{stem}.geoms.yaml", "w") as fh:
            yaml.safe_dump(geoms, fh, sort_keys=False)
        geoms_to_stl(geoms, out / "terrains" / f"{stem}.stl")
        m = c["model"]
        names = [m.joint(j).name for j in range(1, m.njnt)]
        np.savez(out / "motions" / f"{stem}.npz", framerate=np.array(fps), joint_names=np.array(names), joint_pos=c["jp"].astype(np.float32),
                 base_pos_w=pos.astype(np.float32), base_quat_w=c["quat"].astype(np.float32), z_shift=np.array(c["dz"]))
        role = lambda lst, r: [dict(kind=x[0], side="LR"[x[1]], frames=[int(x[2]), int(x[3])], role=r,  # noqa: E731
                                    point=[round(float(v), 4) for v in x[4]]) for x in lst]
        with open(out / "contacts" / f"{stem}.yaml", "w") as fh:
            yaml.safe_dump(role(rung_f, "rung") + role(plat, "platform") + role(c["floor_f"], "floor") + role(c["off_f"], "unused")
                           + role(hc, "hand") + role(c["hand_low"], "hand_below_pelvis_unused"), fh, sort_keys=False)
        meta["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{stem}.stl", "terrain_geoms": f"terrains/{stem}.geoms.yaml"})
        meta["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{stem}.npz"})
        info = dict(relaxed_contacts=c["relaxed"], frames=len(pos), seconds=round(len(pos) / fps, 2), z_shift=round(c["dz"], 4), k=round(c["k"], 4),
                    anchor_resid_m=round(c["resid"], 4), fit=src, climb_dir_deg=round(float(np.degrees(yaw)), 1),
                    ladder_angle_deg=round(float(np.degrees(tilt)), 1), rung_spacing=round(float(s), 4), rung_phase=round(float(ph), 4),
                    rung_height_resid_max_cm=round(float(rmax) * 100, 1), rung_line_resid_max_cm=round(line_res * 100, 1) if line_res is not None else None,
                    n_rungs=len(zs), first_rung_top=round(float(zs[0] + R), 3) if len(zs) else None, half_width=round(half_w, 3),
                    rail_top=round(float(rail_top), 3), platform_top=round(plat_z, 3) if plat else None,
                    contacts=dict(foot_rung=len(rung_f), foot_floor=len(c["floor_f"]), foot_platform=len(plat), foot_unused=len(c["off_f"]),
                                  hand=len(hc), hand_below_pelvis=len(c["hand_low"])),
                    floor_sole_z_cm=[round(float(x[4][2]) * 100, 1) for x in c["floor_f"]])
        if o:
            info["own_fit"] = dict(angle_deg=round(float(np.degrees(np.arctan2(1, o["b"]))), 1), spacing=round(float(o["s"]), 4),
                                   rungs_seen=int(o["nr"]), resid_mean_cm=round(float(o["res"]) * 100, 2), well_determined=bool(o["good"]))
        summary[stem] = info
        print(f"{stem[7:]:40s} dz {c['dz']:+.3f} | {src[:28]:28s} {np.degrees(tilt):5.1f} deg s {s:.3f} "
              f"| res h {rmax * 100:4.1f} line {line_res * 100 if line_res is not None else -1:4.1f} cm | {len(zs)} rungs first {zs[0] + R if len(zs) else 0:.2f}"
              f" | w {2 * half_w:.2f} | plat {plat_z if plat else 0:.2f} | f/fl/pl/off/h {len(rung_f)}/{len(c['floor_f'])}/{len(plat)}/{len(c['off_f'])}/{len(hc)}")
    with open(out / "metadata.yaml", "w") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False)
    with open(out / "fit_summary.yaml", "w") as fh:
        yaml.safe_dump({"c0": round(c0, 4), "source_rung_spacing": s_src, "priors": {g: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}
                                                       for g, p in prior.items()}, "clips": summary}, fh, sort_keys=False)


if __name__ == "__main__":
    main()

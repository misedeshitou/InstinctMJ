"""Add the walk onto and off the beam to the RP1 beam clips (``acp_beam_rp1_batch_v1``), on a per-clip floor / beam / floor terrain.

    python -m instinct_mj.scripts.acp.beam_onoff --data ~/Datasets/acp/acp_beam_rp1_batch_v1 --walk <soma walk dir> --out <dir>
    python -m instinct_mj.scripts.acp.label_contacts --dataset <dir> --robot rp1
    python -m instinct_mj.scripts.acp.narrow_stance --dataset <dir> --robot rp1 --mode beam --target-half 0.0 --max-move 0.15 --backup-tag raw
    python -m instinct_mj.scripts.acp.label_contacts --dataset <dir> --robot rp1 --overwrite

The KIT clips stand, walk ~2 m and stop (a few start or end in motion). Per clip, from the pre-narrowing R2R output (normal stance,
``<data>/_backup_raw_rp1_v1``):

1. Approach / exit walk. An RP1 soma walk (``--walk``: npz with fps, root_pos, root_rot_xyzw, dof_pos, joint_names; the walk_forward_stop /
   start / loop / ... clips of rp1_soma_uniform_seed_nomirror_50hz) is joined before the clip and another one after it. The seam frame is
   picked by motion matching over all walk frames: leg joints, ankles relative to the pelvis (heading frame) and their velocities, pelvis
   velocity and height, compared at the seam and 5 / 10 frames into the overlap (best seam per walk clip; one of the ``--top`` best walk
   clips within ``--cost-ratio`` of the best is drawn, seeded by the clip name, for variety). A clip that starts standing thus gets a walk that stops
   (the robot walks up to the beam and stands), one that starts walking gets a walk in the same gait phase; the same at the end. The walk is
   rotated / translated so its seam frame coincides with the clip's first (last) frame, and a ``--blend`` s cross-fade (min-jerk; root lerp,
   quat slerp, joints lerp) runs over the overlap. ``--walk-dist`` m of walk are kept on each side, and only seams whose kept walk comes in / goes out straight
   along the seam heading with the arms down are candidates (``--max-lateral``, ``--max-turn``, ``--max-arm-roll``; the loop takes
   walk in circles, some takes hold the arms out at their start / end). The foot skate of the walk part (and the
   cross-fade) is removed by shifting the root by the mean displacement of the planted feet, zero at the seam so the clip is not moved.
2. Terrain. The stances of the clip part are the foot contacts of its source sidecar (``.contacts.npz``). The stances held at the start of the clip stay on the floor and
   the beam starts halfway between their toes and the heel of the next stance (the first step lands on the beam); the stances held at the end
   are on the floor and the beam ends halfway between the toe of the last stance before them and their heels (the last step lands on the
   floor). Floor (z = 0, flush with the beam top, 0.5 m thick, the full tile width) before and after the beam, a pit along the beam with its
   bottom slab ``goal_terrains.PIT_DEPTH`` below, the beam box of the source (0.10 m wide, 0.15 m tall) between. The motion is shifted so the
   beam is centred at x = 0. Clips whose beam would be shorter than ``--min-beam`` or carry fewer than 2 stances are left out.
3. narrow_stance (beam mode, the parameters of acp_beam_rp1_batch_v1) pulls the ankles onto the beam centreline on the beam and fades the
   correction out over its ``--ramp`` before / after the beam, so the walk on the floor keeps the normal stance; then label the contacts.

``<out>/beam_onoff.yaml`` records per clip the walk clips and frames used, the matching costs, the beam extent and the frame ranges.
"""

from __future__ import annotations

import argparse
import glob
import zlib
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from instinct_mj.rl.acp.robot_profile import get_profile
from instinct_mj.scripts.acp.beam_to_train import box, clip_name, write_stl
from instinct_mj.tasks.acp.goal_terrains import PIT_DEPTH
from instinct_mj.tasks.acp.terrain_layout import TILE_SIZE

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
LEG = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
OFFSETS = (0, 5, 10)  # frames into the overlap at which the seam candidates are compared


def xyzw(q: np.ndarray) -> np.ndarray:
    return q[..., [1, 2, 3, 0]]


def wxyz(q: np.ndarray) -> np.ndarray:
    return q[..., [3, 0, 1, 2]]


def yaw_of(q_wxyz: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(xyzw(q_wxyz)).as_euler("ZYX")[..., 0]


def min_jerk(s: np.ndarray) -> np.ndarray:
    return s**3 * (10 - 15 * s + 6 * s**2)


def runs(flag: np.ndarray, max_gap: int, min_len: int) -> list[tuple[int, int]]:
    """[start, stop) runs of True, bridging gaps up to ``max_gap`` frames, dropping runs shorter than ``min_len``."""
    idx = np.nonzero(flag)[0]
    if len(idx) == 0:
        return []
    out = [[int(idx[0]), int(idx[0]) + 1]]
    for i in idx[1:]:
        if i - out[-1][1] <= max_gap:
            out[-1][1] = int(i) + 1
        else:
            out.append([int(i), int(i) + 1])
    return [(a, b) for a, b in out if b - a >= min_len]


class Kin:
    """RP1 kinematics: ankle positions and the fore-aft extent of the foot collision geoms per frame."""

    def __init__(self, names: list[str]) -> None:
        self.model = get_profile("rp1").get_spec().compile()
        self.data = mujoco.MjData(self.model)
        joints = [i for i in range(self.model.njnt) if self.model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
        self.adr = np.array([self.model.jnt_qposadr[i] for i in joints])
        self.cols = np.array([names.index(self.model.joint(i).name) for i in joints])
        self.feet = [self.model.body(b).id for b in FEET]
        self.geoms = [[g for g in np.nonzero(self.model.geom_bodyid == b)[0] if self.model.geom_contype[g] or self.model.geom_conaffinity[g]]
                      for b in self.feet]  # fmt: skip

    def run(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Q (T, 7 + J) [pos, quat wxyz, joints in ``names`` order] -> ankle positions (T, 2, 3), foot x extent (T, 2, 2) [min, max]."""
        m, d = self.model, self.data
        ank = np.zeros((len(Q), 2, 3))
        ext = np.zeros((len(Q), 2, 2))
        corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        for t, q in enumerate(Q):
            d.qpos[:7] = q[:7]
            d.qpos[self.adr] = q[7:][self.cols]
            mujoco.mj_kinematics(m, d)
            for k in range(2):
                ank[t, k] = d.xpos[self.feet[k]]
                xs = []
                for g in self.geoms[k]:
                    c, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
                    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                        for e in (c + R[:, 2] * s[1], c - R[:, 2] * s[1]):
                            xs += [e[0] - s[0], e[0] + s[0]]
                    elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                        xs += list((c + (corners * s) @ R.T)[:, 0])
                    else:
                        xs += [c[0] - m.geom_rbound[g], c[0] + m.geom_rbound[g]]
                ext[t, k] = (min(xs), max(xs))
        return ank, ext


def floor_level(ank: np.ndarray) -> float:
    return float(np.percentile(ank[:, :, 2].min(1), 5))


def features(Q: np.ndarray, ank: np.ndarray, leg_cols: list[int], fps: float) -> np.ndarray:
    """Per-frame matching features in the heading frame of the frame (weights: 1 / rad, 4 / m, 1 and 0.5 / (m/s))."""
    yaw = yaw_of(Q[:, 3:7])
    c, s = np.cos(-yaw)[:, None], np.sin(-yaw)[:, None]

    def rot(v: np.ndarray) -> np.ndarray:  # (T, ..., 2) by the per-frame -yaw
        shape = v.shape
        v = v.reshape(len(v), -1, 2)
        return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1).reshape(shape)

    rel = rot(ank[:, :, :2] - Q[:, None, :2])
    vroot = rot(np.gradient(Q[:, :2], axis=0) * fps)
    vank = rot(np.gradient(ank[:, :, :2], axis=0) * fps)
    return np.concatenate([Q[:, 7:][:, leg_cols], 4 * rel.reshape(len(Q), -1), 4 * ank[:, :, 2], vroot, 0.5 * vank.reshape(len(Q), -1),
                           4 * Q[:, 2:3]], 1)  # fmt: skip


def align(W: np.ndarray, f: int, target: np.ndarray) -> np.ndarray:
    """Rotate (yaw) / translate (xy) the walk so its frame ``f`` has the root xy and yaw of ``target``; z is kept."""
    W = W.copy()
    R = Rotation.from_euler("z", yaw_of(target[3:7]) - yaw_of(W[f, 3:7]))
    W[:, :2] = R.apply(W[:, :3] - W[f, :3])[:, :2] + target[:2]
    W[:, 3:7] = wxyz((R * Rotation.from_quat(xyzw(W[:, 3:7]))).as_quat())
    return W


def blend(A: np.ndarray, B: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Frame-wise cross-fade A -> B with weights ``w`` (0 = A, 1 = B)."""
    out = (1 - w[:, None]) * A + w[:, None] * B
    for i in range(len(w)):
        out[i, 3:7] = wxyz(Slerp([0, 1], Rotation.from_quat(xyzw(np.stack([A[i, 3:7], B[i, 3:7]]))))([w[i]]).as_quat()[0])
    return out


def deslide(Q: np.ndarray, ank: np.ndarray, lo: int, hi: int, anchor: int, fps: float, foot_z: float, plant_speed: float) -> float:
    """Remove the skate of planted feet in [lo, hi) by shifting the root xy: every frame cancels the mean displacement of the feet that
    are planted in this and the previous frame, zero at frame ``anchor``. Velocity based on purpose: per-foot anchors (as in
    ladder/prepend_walk.py) accumulate the disagreement of two planted feet that move against each other (the cross-fade moves them)
    and release it in one frame when a foot lifts (2-6 cm root jumps)."""
    fp = ank[lo:hi]
    vh = np.linalg.norm(np.gradient(fp[:, :, :2], axis=0), axis=2) * fps
    planted = (fp[:, :, 2] < fp[:, :, 2].min(0) + foot_z) & (vh < plant_speed)
    shift = np.zeros((hi - lo, 2))
    acc = np.zeros(2)
    for t in range(1, hi - lo):
        both = planted[t] & planted[t - 1]
        if both.any():
            acc = acc - (fp[t, both, :2] - fp[t - 1, both, :2]).mean(0)
        shift[t] = acc
    shift -= shift[anchor - lo]
    Q[lo:hi, :2] += shift
    return float(np.linalg.norm(np.diff(shift, axis=0), axis=1).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--raw", default="_backup_raw_rp1_v1", help="subfolder of --data with the pre-narrowing clips")
    ap.add_argument("--walk", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--walk-dist", type=float, default=1.8, help="m of walk kept before / after the clip")
    ap.add_argument("--blend", type=float, default=0.4, help="s of cross-fade at each seam")
    ap.add_argument("--max-still", type=float, default=0.8, help="s of standing allowed between the walk and the seam")
    ap.add_argument("--max-lateral", type=float, default=0.2, help="m: the kept walk stays this close to the seam heading line")
    ap.add_argument("--max-turn", type=float, default=20.0, help="deg: 90th percentile of the kept walk's yaw off the seam heading")
    ap.add_argument("--max-arm-roll", type=float, default=0.9, help="rad: no |shoulder roll| above this in the kept walk (arms out)")
    ap.add_argument("--top", type=int, default=6, help="draw the walk among this many best-matching walk clips")
    ap.add_argument("--cost-ratio", type=float, default=1.5, help="... whose matching cost is within this factor of the best")
    ap.add_argument("--min-beam", type=float, default=0.8, help="m: shortest beam kept")
    ap.add_argument("--gap", type=float, default=0.04, help="m: least clearance between a floor stance and a beam stance at a beam end")
    ap.add_argument("--foot-z", type=float, default=0.02)
    ap.add_argument("--plant-speed", type=float, default=0.4)
    ap.add_argument("--group", default="beam")
    args = ap.parse_args()
    data, out = args.data.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = yaml.safe_load(open(data / "metadata.yaml"))
    beam_src = yaml.safe_load(open(data / meta["terrains"][0]["terrain_geoms"]))[0]
    beam_hw, beam_h = float(beam_src["size"][1]), 2 * float(beam_src["size"][2])
    first = np.load(data / args.raw / meta["motion_files"][0]["motion_file"])
    names = [str(n) for n in first["joint_names"]]
    fps = float(first["framerate"])
    kin = Kin(names)
    leg_cols = [names.index(j) for j in LEG]
    nb = round(args.blend * fps)
    max_still = round(args.max_still * fps)

    # the walk library: all frames of all walk clips, with features and the per-frame validity of an approach / exit seam
    lib = []
    for f in sorted(glob.glob(str(args.walk.expanduser() / "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if abs(float(z["fps"]) - fps) > 1e-6:
            continue
        wn = [str(n) for n in z["joint_names"]]
        cols = [wn.index(n) if n in wn else wn.index(n.replace("_wrist_joint", "_wrist_roll_joint")) for n in names]
        W = np.concatenate([z["root_pos"], wxyz(z["root_rot_xyzw"]), z["dof_pos"][:, cols]], 1).astype(float)
        ank, _ = kin.run(W)
        dz = -floor_level(ank)
        W[:, 2] += dz
        ank[:, :, 2] += dz
        T = len(W)
        step = np.linalg.norm(np.diff(W[:, :2], axis=0), axis=1)
        sp = np.convolve(step * fps, np.ones(10) / 10, mode="same")
        moving = np.append(sp > 0.15, sp[-1] > 0.15)
        cum = np.concatenate([[0.0], np.cumsum(step)])
        idx = np.arange(T)
        last_mov = np.maximum.accumulate(np.where(moving, idx, -(10**6)))
        next_mov = np.minimum.accumulate(np.where(moving, idx, 10**6)[::-1])[::-1]
        app_ok = (cum >= args.walk_dist) & (idx - last_mov <= max_still) & (idx + max(OFFSETS) + nb < T)
        ext_ok = (cum[-1] - cum >= args.walk_dist) & (next_mov - idx <= max_still) & (idx - max(OFFSETS) - nb >= 0)
        # the kept walk must come in (go out) straight along the heading of the seam frame (the loop / long takes turn around), and
        # with the arms down (some takes hold the arms out, T-pose like, at their start / end)
        yaw = yaw_of(W[:, 3:7])
        arms_out = np.abs(W[:, 7:][:, [names.index("left_shoulder_roll_joint"), names.index("right_shoulder_roll_joint")]]).max(1) > args.max_arm_roll
        bad = np.concatenate([[0], np.cumsum(arms_out)])
        for fr in np.nonzero(app_ok | ext_ok)[0]:
            hd = np.array([np.cos(yaw[fr]), np.sin(yaw[fr])])
            for ok, lo, hi, sign in ((app_ok, int(np.searchsorted(cum, cum[fr] - args.walk_dist, side="right")) - 1, fr + 1, -1),
                                     (ext_ok, fr, int(np.searchsorted(cum, cum[fr] + args.walk_dist, side="left")) + 1, 1)):  # fmt: skip
                if not ok[fr]:
                    continue
                d = W[lo:hi, :2] - W[fr, :2]
                along, lat = d @ hd, d @ np.array([-hd[1], hd[0]])
                dyaw = np.abs(np.angle(np.exp(1j * (yaw[lo:hi] - yaw[fr]))))
                b0, b1 = (lo, fr + max(OFFSETS) + nb + 1) if sign < 0 else (fr - max(OFFSETS) - nb, hi)
                ok[fr] = (np.abs(lat).max() <= args.max_lateral and (sign * along).min() >= -0.05
                          and np.percentile(dyaw, 90) <= np.radians(args.max_turn) and bad[min(b1, T)] - bad[max(b0, 0)] == 0)  # fmt: skip
        lib.append(dict(name=Path(f).stem, W=W, F=features(W, ank, leg_cols, fps), cum=cum, app_ok=app_ok, ext_ok=ext_ok))
    print(f"walk library: {len(lib)} clips, {sum(len(c['W']) for c in lib)} frames, "
          f"{sum(int(c['app_ok'].sum()) for c in lib)} approach / {sum(int(c['ext_ok'].sum()) for c in lib)} exit seam candidates")  # fmt: skip

    def best_seam(Fc: np.ndarray, sign: int, seed: str) -> tuple[int, int, float]:
        """sign +1: approach (clip frames 0, 5, 10 vs walk f, f+5, f+10); -1: exit (clip T-1, T-6, T-11 vs walk g, g-5, g-10).
        The best seam of every walk clip; one of the ``--top`` best clips within ``--cost-ratio`` of the best is drawn (seeded by the
        clip name) so the clips do not all get the same walk."""
        per_clip = []
        for li, c in enumerate(lib):
            cand = np.nonzero(c["app_ok"] if sign > 0 else c["ext_ok"])[0]
            if len(cand) == 0:
                continue
            cost = np.zeros(len(cand))
            for k in OFFSETS:
                ref = Fc[k] if sign > 0 else Fc[len(Fc) - 1 - k]
                cost += ((c["F"][cand + sign * k] - ref) ** 2).sum(1)
            i = int(np.argmin(cost))
            per_clip.append((float(cost[i]), li, int(cand[i])))
        per_clip.sort()
        pool = [p for p in per_clip[: args.top] if p[0] <= per_clip[0][0] * args.cost_ratio]
        cost, li, f = pool[np.random.default_rng(zlib.crc32(seed.encode())).integers(len(pool))]
        return li, f, cost

    (out / "motions").mkdir(parents=True)
    (out / "terrains").mkdir()
    hx, hy = TILE_SIZE[0] / 2, TILE_SIZE[1] / 2
    new = {"terrains": [], "motion_files": []}
    report = {}
    for e in meta["motion_files"]:
        name = clip_name(e["motion_file"])
        mo = np.load(data / args.raw / e["motion_file"])
        C = np.concatenate([mo["base_pos_w"], mo["base_quat_w"], mo["joint_pos"]], 1).astype(float)
        T = len(C)
        ankc, _ = kin.run(C)
        fc = floor_level(ankc)  # the walk library is stored with its stance ankles at z = 0: match on the same footing, then lift it
        Cn, ankn = C.copy(), ankc.copy()
        Cn[:, 2] -= fc
        ankn[:, :, 2] -= fc
        Fc = features(Cn, ankn, leg_cols, fps)
        w = min_jerk(np.arange(1, nb + 1) / (nb + 1))
        # approach: walk frame fa == clip frame 0
        la, fa, ca = best_seam(Fc, +1, name + ":in")
        A = lib[la]
        Wa = align(A["W"], fa, C[0])
        Wa[:, 2] += fc
        sa = int(np.searchsorted(A["cum"], A["cum"][fa] - args.walk_dist, side="right")) - 1
        head = blend(Wa[fa:fa + nb], C[:nb], w)
        # exit: walk frame gx == clip frame T-1
        lx, gx, cx = best_seam(Fc, -1, name + ":out")
        X = lib[lx]
        Wx = align(X["W"], gx, C[-1])
        Wx[:, 2] += fc
        ex = min(int(np.searchsorted(X["cum"], X["cum"][gx] + args.walk_dist, side="left")), len(X["W"]) - 1)
        tail = blend(C[T - nb:], Wx[gx - nb + 1:gx + 1], w)
        J = np.concatenate([Wa[sa:fa], head, C[nb:T - nb], tail, Wx[gx + 1:ex + 1]], 0)
        a0, a1 = fa - sa, fa - sa + T  # the clip part of J
        ank, _ = kin.run(J)
        slide_a = deslide(J, ank, 0, a0 + nb, a0 + nb - 1, fps, args.foot_z, args.plant_speed)
        slide_x = deslide(J, ank, a1 - nb, len(J), a1 - nb, fps, args.foot_z, args.plant_speed)
        ank, ext = kin.run(J)

        # stances of the clip part (the foot contacts of the source's label_contacts sidecar: the R2R stance foot skates, so ankle
        # height / speed thresholds miss them) -> beam extent; heel / toe = the extremes over the middle half of the stance (the
        # R2R foot skates 0.1-0.2 m around touch-down / lift-off, where the contact band of the labels also starts / ends)
        con = np.load(data / args.raw / (e["motion_file"][:-4] + ".contacts.npz"))
        bodies = [str(b) for b in con["body_names"]]
        st = []
        for k, body in enumerate(("left_foot", "right_foot")):
            for a, b in runs(con["contact_flag"][:, bodies.index(body)], max_gap=3, min_len=4):
                a, b = a + a0, b + a0
                q0, q1 = a + (b - a) // 4, max(b - (b - a) // 4, a + (b - a) // 4 + 1)
                st.append(dict(foot=k, a=a, b=b, heel=float(ext[q0:q1, k, 0].min()), toe=float(ext[q0:q1, k, 1].max())))
        st.sort(key=lambda s: s["a"])
        start = [s for s in st if s["a"] <= a0 + nb]
        end = [s for s in st if s["b"] >= a1 - nb and s not in start]
        mid = [s for s in st if s not in start and s not in end]
        while mid and min(s["heel"] for s in mid) - max(s["toe"] for s in start) < args.gap:
            start.append(mid.pop(0))
        while mid and end and min(s["heel"] for s in end) - max(s["toe"] for s in mid) < args.gap:
            end.insert(0, mid.pop())
        info = dict(walk_in=A["name"], walk_in_frame=fa, walk_in_cost=round(ca, 3), walk_out=X["name"], walk_out_frame=gx,
                    walk_out_cost=round(cx, 3), frames=len(J), clip_frames=[a0, a1], deslide_in_m=round(slide_a, 3),
                    deslide_out_m=round(slide_x, 3), beam_stances=len(mid))  # fmt: skip
        if len(mid) < 2 or not start or not end:
            print(f"{name}: SKIP, {len(mid)} stance(s) left for the beam")
            report[name] = {**info, "skipped": "fewer than 2 beam stances"}
            continue
        xa = (max(s["toe"] for s in start) + min(s["heel"] for s in mid)) / 2
        xb = (max(s["toe"] for s in mid) + min(s["heel"] for s in end)) / 2
        if xb - xa < args.min_beam:
            print(f"{name}: SKIP, beam {xb - xa:.2f} m < {args.min_beam} m")
            report[name] = {**info, "skipped": f"beam {xb - xa:.2f} m"}
            continue
        xc = (xa + xb) / 2
        J[:, 0] -= xc
        xa, xb = xa - xc, xb - xc
        geoms = [box(-hx, xa, -hy, hy, -0.5, 0.0), box(xb, hx, -hy, hy, -0.5, 0.0), box(-hx, hx, -hy, hy, -PIT_DEPTH - 0.5, -PIT_DEPTH),
                 box(xa, xb, -beam_hw, beam_hw, -beam_h, 0.0)]  # fmt: skip
        with open(out / "terrains" / f"{name}.geoms.yaml", "w") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        write_stl(geoms, out / "terrains" / f"{name}.stl")
        tid = len(new["terrains"])
        new["terrains"].append({"terrain_id": tid, "terrain_file": f"terrains/{name}.stl", "terrain_geoms": f"terrains/{name}.geoms.yaml"})
        new["motion_files"].append({"terrain_id": tid, "motion_file": f"motions/{name}.npz", "group": args.group})
        np.savez(out / "motions" / f"{name}.npz", framerate=np.array(fps), joint_names=mo["joint_names"], joint_pos=J[:, 7:].astype(np.float32),
                 base_pos_w=J[:, :3].astype(np.float32), base_quat_w=J[:, 3:7].astype(np.float32))  # fmt: skip
        info.update(beam_x=[round(xa, 3), round(xb, 3)], beam_len=round(xb - xa, 3),
                    x_range=[round(float(J[:, 0].min()), 2), round(float(J[:, 0].max()), 2)])  # fmt: skip
        report[name] = info
        print(f"{name}: in {A['name']}@{fa} ({ca:.2f}), out {X['name']}@{gx} ({cx:.2f}) | {len(J)} frames ({len(J) / fps:.1f} s, "
              f"clip {a0}-{a1}) | beam {xb - xa:.2f} m, {len(mid)} stances | deslide {slide_a:.2f} / {slide_x:.2f} m", flush=True)  # fmt: skip
    with open(out / "metadata.yaml", "w") as f:
        yaml.safe_dump(new, f, sort_keys=False)
    with open(out / "beam_onoff.yaml", "w") as f:
        yaml.safe_dump(report, f, sort_keys=False)
    print(f"{len(new['motion_files'])} clips -> {out}")


if __name__ == "__main__":
    main()

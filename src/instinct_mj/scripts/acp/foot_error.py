"""Decomposition of the ``foot_pos_too_far`` error (3-D world distance of a robot foot to the reference foot) of a tracker episode.

``feet_far_from_ref`` compares the ankle-roll link of the robot with the reference ankle in the world (terrain) frame, and the reference keeps its own
global trajectory (it is not re-anchored to the robot). With the pelvis position ``p`` / yaw ``psi`` of the robot, ``p*`` / ``psi*`` of the reference and
the foot in the pelvis yaw frame ``l = Rz(-psi) (x - p)``, ``l* = Rz(-psi*) (x* - p*)``, the error splits exactly into

    e = x - x* = [dp_xy + (Rz(psi) - Rz(psi*)) l*_xy]   (a) global drift: horizontal pelvis error + the displacement of the yaw error
               + [Rz(psi) (l - l*)]_xy                  (b) local pose: horizontal foot error relative to the pelvis (the leg posture)
               + [0, 0, x_z - x*_z]                       (c) height: the foot height error (lift-off / touch-down timing, terrain height)

(``a``, ``b`` horizontal, ``c`` vertical, ``a + b + c = e``). ``share_k = (k . e) / |e|^2`` (signed, the three sum to 1) says how much of the error
each part makes. ``rel`` = ``|l - l*|``: the foot error in the pelvis yaw frame (z relative to the pelvis), i.e. what a pelvis-relative
``foot_pos_too_far`` would test. All arrays are numpy, quaternions (w, x, y, z).
"""

from __future__ import annotations

import numpy as np


def yaw_of(q: np.ndarray) -> np.ndarray:
    """Heading of quaternions (..., 4) (w, x, y, z)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rot_z(yaw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (..., 3) about z by yaw (broadcast against v[..., 0])."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]), -1)


def wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def decompose(base_pos, base_quat, foot_pos, ref_base_pos, ref_base_quat, ref_foot_pos) -> dict[str, np.ndarray]:
    """base_pos / ref_base_pos (T, 3), base_quat / ref_base_quat (T, 4), foot_pos / ref_foot_pos (T, F, 3) -> dict of (T, F, 3) vectors
    ``e``, ``a`` (= ``a_pos`` + ``a_yaw``), ``b``, ``c`` and (T, F) norms / shares (see the module docstring), ``rel`` (T, F), ``dyaw`` (T,)."""
    psi, psi_r = yaw_of(base_quat), yaw_of(ref_base_quat)
    dp = (base_pos - ref_base_pos)[:, None, :]
    l = rot_z(-psi[:, None], foot_pos - base_pos[:, None])
    l_r = rot_z(-psi_r[:, None], ref_foot_pos - ref_base_pos[:, None])
    e = foot_pos - ref_foot_pos
    a_pos = np.broadcast_to(dp * np.array([1.0, 1.0, 0.0]), e.shape).copy()
    a_yaw = (rot_z(psi[:, None], l_r) - rot_z(psi_r[:, None], l_r)) * np.array([1.0, 1.0, 0.0])
    a = a_pos + a_yaw
    b = rot_z(psi[:, None], l - l_r) * np.array([1.0, 1.0, 0.0])
    c = e * np.array([0.0, 0.0, 1.0])
    e2 = np.maximum((e * e).sum(-1), 1e-12)
    out = dict(e=e, a=a, a_pos=a_pos, a_yaw=a_yaw, b=b, c=c, rel=np.linalg.norm(l - l_r, axis=-1), dyaw=wrap(psi - psi_r))
    for k in ("e", "a", "a_pos", "a_yaw", "b", "c"):
        out["n_" + k] = np.linalg.norm(out[k], axis=-1)
    for k in ("a", "b", "c"):
        out["share_" + k] = (out[k] * e).sum(-1) / e2
    return out


def along_cross(base_pos, ref_base_pos, ref_vel) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal pelvis error along the reference pelvis velocity (> 0: the robot is ahead) and across it, (T,) each; along = 0 where the
    reference stands (< 0.1 m/s)."""
    d = (base_pos - ref_base_pos)[:, :2]
    v = ref_vel[:, :2]
    sp = np.linalg.norm(v, axis=-1)
    u = np.where(sp[:, None] > 0.1, v / np.maximum(sp[:, None], 1e-9), 0.0)
    along = (d * u).sum(-1)
    cross = np.where(sp > 0.1, np.abs(d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]), np.linalg.norm(d, axis=-1))
    return along, cross


def best_time_shift(foot_pos, ref_foot_pos, t: int, max_shift: int) -> tuple[int, float]:
    """The shift k in [-max_shift, max_shift] steps that minimises max_f |foot(t) - ref_foot(t + k)| (within the recording) and that error:
    a small error at a small |k| means the robot does the motion at the right place, only early / late."""
    T = len(foot_pos)
    best_k, best = 0, float("inf")
    for k in range(-max_shift, max_shift + 1):
        if 0 <= t + k < T:
            v = float(np.linalg.norm(foot_pos[t] - ref_foot_pos[t + k], axis=-1).max())
            if v < best:
                best_k, best = k, v
    return best_k, best


def first_exceed(v: np.ndarray, thr, persist: int = 1) -> int | None:
    """First step >= 1 (step 0 is the reset state) from which ``v > thr`` holds for ``persist`` steps in a row."""
    run = 0
    over = v > thr
    for i in range(1, len(v)):
        run = run + 1 if over[i] else 0
        if run >= persist:
            return i - persist + 1
    return None


RULES = {
    "world": "current: max world foot error > 0.5 m (feet_far_from_ref)",
    "persist0.5s": "world foot error > 0.5 m for 0.5 s in a row",
    "speed": "world foot error > 0.5 m + 0.25 s * reference pelvis speed",
    "pelvis_frame": "foot error in the pelvis yaw frame > 0.5 m",
    "pelvis_frame_xy1": "pelvis-frame foot error > 0.5 m, base_xy_too_far at 1.0 m",
    "no_foot": "no foot termination (the other tracking terminations kept)",
    "fall_only": "only a fall ends the episode",
}


def counterfactual(ep: dict, info: dict, thresholds: dict) -> dict[str, bool]:
    """Success of a ``replay_episodes --free`` episode under the termination rules of ``RULES`` (success = no rule fires, the clip end is reached
    without a fall and the final pelvis xy error is < 0.5 m)."""
    feet = [3, 4]
    dt = float(ep["control_dt"])
    D = decompose(ep["base_pos"], ep["base_quat"], ep["link_pos"][:, feet], ep["ref_base_pos"], ep["ref_base_quat"], ep["ref_link_pos"][:, feet])
    ef, rel = D["n_e"].max(-1), D["rel"].max(-1)
    sp = np.linalg.norm(np.gradient(ep["ref_base_pos"][:, :2], dt, axis=0), axis=-1) if len(ef) > 2 else np.zeros(len(ef))
    tf = thresholds.get("foot_pos_too_far", {}).get("distance_threshold", 0.5)
    tz = thresholds.get("base_pos_too_far", {}).get("distance_threshold", 0.25)
    txy = thresholds.get("base_xy_too_far", {}).get("distance_threshold", 0.5)
    tpg = thresholds.get("base_pg_too_far", {}).get("projected_gravity_threshold", 0.8)
    z, pg = first_exceed(ep["e_z"], tz), first_exceed(ep["e_pg"], tpg)
    xy, xy1 = first_exceed(ep["e_xy"], txy), first_exceed(ep["e_xy"], 1.0)
    ok = bool(info["reached_end"] and info["end_e_xy"] < 0.5)
    rule_fires = {
        "world": (first_exceed(ef, tf), xy), "persist0.5s": (first_exceed(ef, tf, int(round(0.5 / dt))), xy), "speed": (first_exceed(ef - 0.25 * sp, tf), xy),
        "pelvis_frame": (first_exceed(rel, tf), xy), "pelvis_frame_xy1": (first_exceed(rel, tf), xy1), "no_foot": (None, xy),
    }
    out = {k: ok and foot is None and pxy is None and z is None and pg is None for k, (foot, pxy) in rule_fires.items()}
    out["fall_only"] = ok
    return out


def main() -> None:
    """Counterfactual success rates of a directory of ``replay_episodes --free`` episodes, per clip-name prefix group."""
    import argparse, os, re, collections
    import yaml
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("replay_dir")
    p.add_argument("--mode", default="robust_free", help="mode tag of the summary (summary_<mode>.yaml)")
    p.add_argument("--group", default=r"^(lafan_[A-Za-z]+|[a-z]+)", help="regex on the clip name: its first match is the group")
    a = p.parse_args()
    S = yaml.safe_load(open(os.path.join(a.replay_dir, f"summary_{a.mode}.yaml")))
    meta = S.pop("_meta")
    assert meta.get("free"), "needs a --free replay (the episodes must run past the tracking terminations)"
    agg = collections.defaultdict(collections.Counter)
    for tag, info in S.items():
        f = os.path.join(a.replay_dir, tag + ".npz")
        if not os.path.exists(f):
            continue
        res = counterfactual(dict(np.load(f)), info, meta["thresholds"])
        m = re.match(a.group, info["clip"])
        for g in (m.group(0) if m else "other", "ALL"):
            agg[g]["n"] += 1
            agg[g].update({k: int(v) for k, v in res.items()})
    print(f"{'group':22s} {'n':>5s} " + " ".join(f"{k:>16s}" for k in RULES))
    for g in sorted(agg, key=lambda x: (x == "ALL", x)):
        c = agg[g]
        print(f"{g:22s} {c['n']:5d} " + " ".join(f"{c[k] / c['n']:16.2f}" for k in RULES))
    for k, v in RULES.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

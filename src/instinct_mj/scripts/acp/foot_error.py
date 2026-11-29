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

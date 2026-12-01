"""Hand / foot static contacts of the RP1 hhtools retarget (28-DoF URDF with meshes), robot frame.

    python contacts.py <csv> [...]          prints the contacts per clip
Foot point: lowest vertex of the ankle_roll_link mesh. Hand point: centroid of the wrist_pitch_link mesh (palm).
Static: point speed < VMAX for >= NMIN frames.
"""
import os
import sys

import mujoco
import numpy as np

URDF = os.environ.get("RP1_URDF", os.path.expanduser("~/rp1_resources/hhtools_robots/rp1/rp1.urdf"))
VMAX, NMIN = 0.12, 5
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
HANDS = ("left_wrist_pitch_link", "right_wrist_pitch_link")


def rp1_spec():
    """The rp1 URDF hhtools retargets to (28 DoF), with visual meshes, a free base and no collisions."""
    xml = open(URDF).read().replace('meshdir="."', 'meshdir="%s"' % os.path.dirname(URDF), 1)
    spec = mujoco.MjSpec.from_string(xml)
    spec.worldbody.first_body().add_freejoint()
    for g in spec.geoms:
        g.contype = g.conaffinity = 0
    return spec


def read_csv(path):
    """hhtools CSV -> (fps, header, rows); '#' lines are metadata (sample_rate)."""
    fps, rows, header = None, [], None
    for line in open(path):
        if line.startswith("#"):
            if "sample_rate" in line:
                fps = float(line.split(":")[1])
            continue
        if header is None:
            header = line.strip().split(",")
            continue
        rows.append([float(x) for x in line.split(",")])
    return fps, header, np.array(rows)


def load_csv(path, spec=None):
    """-> fps, root pos, root quat wxyz, joint pos in model order, compiled model."""
    fps, header, a = read_csv(path)
    col = {n: i for i, n in enumerate(header)}
    pos = a[:, [col["root_x"], col["root_y"], col["root_z"]]]
    q = a[:, [col["root_qw"], col["root_qx"], col["root_qy"], col["root_qz"]]]
    m = (spec or rp1_spec()).compile()
    names = [m.joint(j).name for j in range(1, m.njnt)]
    return fps, pos, q, a[:, [col["dof_" + n] for n in names]], m


def mesh_verts(m, body):
    b = m.body(body).id
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            out.append(v @ R.reshape(3, 3).T + m.geom_pos[g])  # in body frame
    return np.concatenate(out)


def runs(mask, nmin=NMIN):
    out, j = [], 0
    while j < len(mask):
        if mask[j]:
            k = j
            while k < len(mask) and mask[k]:
                k += 1
            if k - j >= nmin:
                out.append((j, k))
            j = k
        else:
            j += 1
    return out


def trajectories(path):
    """-> fps, pos, quat, jp, model, foot (T,2,3) lowest sole point, hand (T,2,3) palm centroid, pelvis (T,3)."""
    fps, pos, quat, jp, m = load_csv(path)
    d = mujoco.MjData(m)
    fv = [mesh_verts(m, b)[::3] for b in FEET]
    hc = [mesh_verts(m, b).mean(0) for b in HANDS]
    fid, hid = [m.body(b).id for b in FEET], [m.body(b).id for b in HANDS]
    T = len(pos)
    foot, hand = np.zeros((T, 2, 3)), np.zeros((T, 2, 3))
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = pos[t], quat[t], jp[t]
        mujoco.mj_kinematics(m, d)
        for k in range(2):
            R = d.xmat[fid[k]].reshape(3, 3)
            w = fv[k] @ R.T + d.xpos[fid[k]]
            low = w[:, 2].min()
            foot[t, k] = np.r_[w[w[:, 2] < low + 0.015, :2].mean(0), low]
            hand[t, k] = d.xmat[hid[k]].reshape(3, 3) @ hc[k] + d.xpos[hid[k]]
    return fps, pos, quat, jp, m, foot, hand


def contacts(fps, foot, hand, vmax=VMAX, nmin=NMIN):
    out = []  # (kind, side, start, end, mean point)
    for arr, kind in ((foot, "foot"), (hand, "hand")):
        for k in range(2):
            v = np.linalg.norm(np.gradient(arr[:, k], 1 / fps, axis=0), axis=1) < vmax
            for a, b in runs(v, nmin):
                out.append((kind, k, a, b, arr[a:b, k].mean(0)))
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        fps, pos, quat, jp, m, foot, hand = trajectories(path)
        cs = contacts(fps, foot, hand)
        # climb direction: hands relative to the pelvis while a hand is static and above the pelvis - 0.3
        dv = np.concatenate([hand[a:b, k, :2] - pos[a:b, :2] for kind, k, a, b, p in cs if kind == "hand"] or [np.zeros((1, 2))]).mean(0)
        dirh = dv / max(np.linalg.norm(dv), 1e-9)
        lat = np.array([-dirh[1], dirh[0]])
        xc = np.median(pos[:, :2] @ lat)
        print(f"== {os.path.basename(path)} T={len(pos)} pelvis z {pos[0, 2]:.2f}->{pos[-1, 2]:.2f} dir {np.degrees(np.arctan2(*dirh[::-1])):.0f}deg"
              f" min sole z {foot[:, :, 2].min():.3f}")
        for kind, k, a, b, p in sorted(cs, key=lambda c: c[2]):
            print(f"  {kind}{'LR'[k]} {a:4d}-{b:4d} z {p[2]:.3f} u {p[:2] @ dirh:+.3f} lat {p[:2] @ lat - xc:+.3f} | pelvis-z {pos[a:b, 2].mean() - p[2]:+.2f}")

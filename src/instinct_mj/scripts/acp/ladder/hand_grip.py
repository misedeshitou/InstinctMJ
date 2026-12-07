"""DH116S hand on the 24-DoF RP1 body for the ladder pipeline (v8): grip point, grip frame and the hand collision geometry.

The 24 body joints of the RP1 + DH116S model are the ones of the 24-DoF model (same origins / axes), so all kinematics stay on the
24-DoF model (``get_acp_rp1_spec``, qpos layout unchanged) and the hand only changes
  * the grip point: the full-hand grip centre in the ``wrist_link`` frame (the rung axis lies on it when the hand holds a rung; v1-v7 used
    [0.10, 0, 0] with the rung axis 6 cm off it, on the wrist capsule),
  * the grip frame: the rung axis direction and the palm normal in the ``wrist_link`` frame,
  * the collision geometry: the wrist capsule is replaced by the hand geoms, open (free hand) or closed (holding).
Numbers come from the grip spec yaml (``GRIP_SPEC`` env or /data/miku/datasets/instinctmj/acp_rp1_work/ladder/grip_spec_dh116s.yaml) and the hand
geoms from the RP1 + DH116S MJCF (``HAND_MJCF`` env or ~/rp1_resources/rp1_dh116s_description/mjcf/robot_24dof_dh116s.xml) when they
exist (the model itself is not loaded: its 24 body joints equal the 24-DoF model, the spec gives the hand geoms in the wrist_link frame); else the prototype values of the design note (videos/grasp_constraint/DESIGN.md): grip centre [0.271, -0.006, -0.006], rung
axis along wrist z, palm towards -y (left hand) / +y (right hand), hand geoms approximated by boxes / capsules.
"""
from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import yaml

SPEC_PATH = Path(os.environ.get("GRIP_SPEC", "/data/miku/datasets/instinctmj/acp_rp1_work/ladder/grip_spec_dh116s.yaml"))
MJCF_PATH = Path(os.environ.get("HAND_MJCF", str(Path.home() / "rp1_resources/rp1_dh116s_description/mjcf/robot_24dof_dh116s.xml")))
OLD_LP = np.array([0.10, 0.0, 0.0])  # the v1-v7 grip point (wrist capsule), kept to find which rung the source hand holds
HANDS = ("left_wrist_link", "right_wrist_link")


def _defaults():
    return dict(source="DESIGN.md prototype", center={"left": [0.271, -0.006, -0.006], "right": [0.271, 0.006, -0.006]},
                axis={"left": [0.0, 0.0, 1.0], "right": [0.0, 0.0, 1.0]}, palm={"left": [0.0, -1.0, 0.0], "right": [0.0, 1.0, 0.0]},
                on_bar_dist=0.02)


def load_grip():
    g = _defaults()
    if SPEC_PATH.exists():
        sp = yaml.safe_load(open(SPEC_PATH)) or {}
        g["source"] = str(SPEC_PATH)
        g["raw"] = sp
        rb = os.environ.get("GRIP_BAR_RADIUS", "0.020")
        if "grip" in sp:
            g["center"] = {s_: sp["grip"][s_]["by_bar_radius"][rb]["grip_center_wrist"] for s_ in ("left", "right")}
            g["axis"] = {s_: sp["grip"][s_]["bar_axis_wrist"] for s_ in ("left", "right")}
            g["palm"] = {s_: sp["grip"][s_]["palm_normal_wrist"] for s_ in ("left", "right")}
        # "hand on the bar" (grip spec README): bar axis <= 1.0 cm from the grip centre to enter, > 2.5 cm to leave, bar within 30 deg
        # of the wrist z axis, grip centre slower than 0.4 m/s
        g["on_bar_dist"], g["off_bar_dist"], g["max_axis_angle"], g["max_speed"] = 0.010, 0.025, 30.0, 0.4
        g["closed_state"] = f"closed_on_r{rb}"
    for key in ("center", "axis", "palm"):
        g[key] = [np.asarray(g[key]["left"], float), np.asarray(g[key]["right"], float)]
    for k in range(2):
        g["axis"][k] /= np.linalg.norm(g["axis"][k])
        g["palm"][k] /= np.linalg.norm(g["palm"][k])
    return g


GRIP = load_grip()
CENTER = GRIP["center"]  # per hand (0 left, 1 right), wrist_link frame


def grip_rotation(R_cur, bar_axis, side, k):
    """target wrist_link rotation of hand k holding a bar: the grip axis along the bar (the sign closest to the current one) and the palm
    facing the bar from ``side`` (unit vector from the bar axis towards where the hand sits, perpendicular to the bar)"""
    a_l, n_l = GRIP["axis"][k], GRIP["palm"][k]
    ax = np.asarray(bar_axis, float) / np.linalg.norm(bar_axis)
    if (R_cur @ a_l) @ ax < 0:
        ax = -ax
    n_w = -np.asarray(side, float)
    n_w = n_w - (n_w @ ax) * ax
    n_w /= max(np.linalg.norm(n_w), 1e-9)
    # rotation taking the local pair (a_l, n_l) onto (ax, n_w)
    b_l = np.cross(a_l, n_l); b_w = np.cross(ax, n_w)
    L = np.stack([a_l, n_l, b_l], 1); Wm = np.stack([ax, n_w, b_w], 1)
    return Wm @ L.T


def grip_rows(R_cur, jr, bar_axis, side, k, w_axis, w_palm):
    """IK rows (J [n x nv], r, w) of a held hand's orientation: the grip axis (wrist z) along the bar (sign free; residual = the small
    rotation taking it onto the bar, its component along the bar dropped) at w_axis, and the palm normal towards -side at w_palm"""
    a_c = R_cur @ GRIP["axis"][k]
    ax = np.asarray(bar_axis, float) / np.linalg.norm(bar_axis)
    if a_c @ ax < 0:
        ax = -ax
    e_ax = np.cross(a_c, ax)  # rotation vector (small-angle) aligning the grip axis with the bar
    rows = [(jr.copy(), e_ax, np.full(3, w_axis))]
    if w_palm > 0:
        n_c = R_cur @ GRIP["palm"][k]
        n_d = -np.asarray(side, float)
        n_d = n_d - (n_d @ ax) * ax
        n_d /= max(np.linalg.norm(n_d), 1e-9)
        e_p = np.cross(n_c, n_d)
        rows.append((jr.copy(), e_p, np.full(3, w_palm)))
    return rows


# ------------------------------------------------------------------ hand collision geometry
def _proto_geoms(k):
    """prototype hand geoms in the wrist_link frame: (name, type, pos, quat, size) for 'open' and 'closed'"""
    sy = -1.0 if k == 0 else 1.0
    c = CENTER[k]
    palm = ("palm", mujoco.mjtGeom.mjGEOM_BOX, [0.225, 0.002 + sy * 0.005, -0.005], [1, 0, 0, 0], [0.045, 0.015, 0.045])
    opened = [palm, ("fingers", mujoco.mjtGeom.mjGEOM_BOX, [0.32, 0.002 + sy * 0.005, -0.005], [1, 0, 0, 0], [0.05, 0.01, 0.04])]
    # closed: the fist round the grip axis (wrist z): a capsule along z at the grip centre, radius = bar 2 cm + finger 2.5 cm
    closed = [palm, ("fist", mujoco.mjtGeom.mjGEOM_CAPSULE, list(c), [1, 0, 0, 0], [0.045, 0.035, 0])]
    return {"open": opened, "closed": closed}


def _mjcf_geoms(k):
    """hand collision geoms of the RP1 + DH116S MJCF expressed in the wrist_link frame, open and closed. The MJCF is expected to have one
    hand actuation joint per side (or the grip spec names it, ``hand_joint`` / ``open_q`` / ``closed_q``)."""
    m = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    d = mujoco.MjData(m)
    side = ("left", "right")[k]
    raw = GRIP.get("raw", {})
    wl = m.body(HANDS[k]).id
    # bodies below the wrist link that belong to the hand (not the wrist link itself)
    sub = [b for b in range(m.nbody) if b != wl and _is_desc(m, b, wl)]
    hj = [j for j in range(m.njnt) if m.jnt_bodyid[j] in sub]
    out = {}
    for state in ("open", "closed"):
        mujoco.mj_resetData(m, d)
        for j in hj:
            lo, hi = m.jnt_range[j]
            key = raw.get(f"{state}_q", None)
            if isinstance(key, dict):
                val = key.get(m.joint(j).name, lo if state == "open" else hi)
            else:
                val = (lo if state == "open" else hi) if m.jnt_limited[j] else 0.0
            d.qpos[m.jnt_qposadr[j]] = val
        mujoco.mj_kinematics(m, d)
        Rw, pw = d.xmat[wl].reshape(3, 3), d.xpos[wl]
        gl = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in sub or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                continue
            pos = Rw.T @ (d.geom_xpos[g] - pw)
            Rg = Rw.T @ d.geom_xmat[g].reshape(3, 3)
            q = np.zeros(4); mujoco.mju_mat2Quat(q, Rg.ravel())
            gl.append((f"g{g}", m.geom_type[g], pos.tolist(), q.tolist(), m.geom_size[g].tolist()))
        out[state] = gl
    return out


def _is_desc(m, b, root):
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def _spec_geoms(k):
    """hand collision geoms of the grip spec (collision_wrist_frame, wrist_link frame): 'open' (u = 0) and 'closed' (closed_on_r<radius>)"""
    cw = GRIP["raw"]["collision_wrist_frame"][("left", "right")[k]]
    T = {"box": mujoco.mjtGeom.mjGEOM_BOX, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
         "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
    out = {}
    for state, key in (("open", "open"), ("closed", GRIP.get("closed_state", "closed_on_r0.020"))):
        out[state] = [(g_["name"], T[g_["type"]], list(g_["pos"]), list(g_["quat"]), list(g_["size"])) for g_ in cw[key]["geoms"]]
    return out


def hand_geoms(k):
    if "raw" in GRIP and "collision_wrist_frame" in GRIP["raw"]:
        return _spec_geoms(k), f"{SPEC_PATH} collision_wrist_frame"
    return _proto_geoms(k), "prototype"


def add_hands(spec, contype=2, conaffinity=1):
    """add the hand geoms to the wrist links of a 24-DoF RP1 spec (the wrist capsule stays) (named hand<k>_<state>_<i>, both states present; the caller
    evaluates the state that applies at a frame). Returns the source of the geometry."""
    src = None
    for k, wb in enumerate(HANDS):
        body = spec.body(wb)
        # the RP1 + DH116S model keeps the wrist capsule (grip spec README), only the hand geoms are added
        gs, src = hand_geoms(k)
        for state in ("open", "closed"):
            for i, (_, typ, pos, quat, size) in enumerate(gs[state]):
                body.add_geom(name=f"hand{k}_{state}_{i}", type=typ, pos=pos, quat=quat, size=list(size) + [0] * (3 - len(size)),
                              contype=contype, conaffinity=conaffinity, rgba=[0.9, 0.75, 0.6, 1] if state == "closed" else [0.8, 0.8, 0.85, 1],
                              group=2)  # drawn by default; the caller hides the state that does not apply (alpha 0)
    return src


def hand_geom_ids(m):
    """{(k, 'open'|'closed'): [geom ids]}"""
    out = {}
    for g in range(m.ngeom):
        n = m.geom(g).name
        if n.startswith("hand") and "_" in n:
            k = int(n[4]); state = n.split("_")[1]
            out.setdefault((k, state), []).append(g)
    return out


def inactive_hand_geoms(ids, closed):
    """geom ids to skip at a frame: the closed set of an open hand and the open set of a closed hand"""
    skip = set()
    for k in range(2):
        skip.update(ids.get((k, "open" if closed[k] else "closed"), []))
    return skip


def hand_closed_from(root, motion_file, T):
    """(T, 2) bool: hand holding (closed) per frame - from the .targets.npz pins if present, else the contacts sidecar hand flags"""
    root = Path(root)
    tf = root / motion_file.replace(".npz", ".targets.npz")
    if tf.exists():
        p = np.load(tf)["pin"]
        if len(p) == T:
            return ~np.isnan(p[:, 2:, 0])
    cf = root / motion_file.replace(".npz", ".contacts.npz")
    if cf.exists():
        c = np.load(cf)
        ln = list(c["link_names"])
        idx = [next(i for i, n in enumerate(ln) if s in n) for s in ("left_wrist", "right_wrist")]
        return c["contact_flag"][:, idx].astype(bool)
    return np.zeros((T, 2), bool)

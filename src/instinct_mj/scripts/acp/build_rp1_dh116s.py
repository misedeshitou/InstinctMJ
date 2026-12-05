"""Build ``robot_24dof_dh116s.xml``: the RP1 24-DoF model with the DH116S hands of ``rp1_dh116s.urdf`` on the wrist links, one open / close DoF per
hand, and the grip specification of the ladder grasp (``grip_spec_dh116s.yaml``).

    python -m instinct_mj.scripts.acp.build_rp1_dh116s --urdf ~/rp1_resources/rp1_dh116s_description/urdf/rp1_dh116s.urdf \
        [--copy-dir ~/rp1_resources/rp1_dh116s_description/mjcf] [--spec grip_spec_dh116s.yaml]

Output: ``--out-dir``, by default ``ACP_RP1_MODEL_DIR`` (``assets/acp_rp1.py``: the machine's shared copy of the model, where the hand meshes must
be next to the robot's); the hand files ``dh116s_<side>.xml`` (in the repository) are also written to ``assets/resources/acp_rp1``.

Model (the 24-DoF body is unchanged: joints, ranges, inertias, collision capsules, incl. the wrist capsule):
* hand mount: the 24-DoF ``*_wrist_link`` is the URDF ``*_wrist_roll_link`` frame (same origin / axis); its mesh already spans the wrist yaw / pitch
  housing (x up to 0.20 m). The URDF chain wrist_yaw (0) -> wrist_pitch (0) -> ``*_hand_attach_joint`` puts the DH116S base at
  [0.181, +-0.002, -0.005] in the wrist_link frame, fingers along the forearm (wrist x). The wrist yaw / pitch DoFs of the 28-DoF arm are locked at 0
  (the 24-DoF model has none); their 1.1 kg of housing mass is not added (the 24-DoF wrist link keeps its own 0.46 kg).
* fingers: the URDF links / joints (11 hinge joints per hand) with their inertias and STL visuals (group 2). One open / close command per hand
  u in [0, 1]: the five flexion joints (index / middle / ring / little proximal ``*_finger21..51`` and the thumb flexion ``*_finger12``) each have a
  position actuator ``<side>_grip_<joint>`` with target 1.40 u (0 = open, 1.40 rad = closed) and torque limit ``--grip-torque`` (one motor per finger as the
  DH116S: a finger stopped by the bar does not stop the others); the distal joints follow their proximal joint with the URDF mimic coefficients
  (q = m q_parent + o) and the thumb rotation ``*_finger11`` is locked at ``--thumb-rot``, through joint equality constraints (``<equality><joint>``,
  6 per hand). The loader of the task strips the actuators (mjlab adds its own).
* collision: palm = one box on the hand base, every phalanx one capsule (STL extent along the link z), contype 2 / conaffinity 1 as the rest of the
  robot (no self-collision, the terrain collides). No mesh collision.
The spec file gives the grip centre (where the bar axis must be in a whole-hand grasp) for bar radii 0.015 .. 0.025 m, measured on this model: the
bar lies on the palm (axis along the knuckle row, palm normal side), the fingers are closed until each finger touches it.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import ACP_RP1_DIR, ACP_RP1_MODEL_DIR, ACP_RP1_XML

FINGERS = {"thumb": ("finger11", "finger12", "finger13"), "index": ("finger21", "finger22"), "middle": ("finger31", "finger32"),
           "ring": ("finger41", "finger42"), "little": ("finger51", "finger52")}
MASTER = "finger31"
FOLLOW_MASTER = ("finger21", "finger41", "finger51", "finger12")
TIP_CHILD = {"finger13": "finger14", "finger22": "finger23", "finger32": "finger33", "finger42": "finger43", "finger52": "finger53"}


def rpy_quat(r, p, y) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([r, p, y]), "XYZ")  # URDF rpy: R = Rz(y) Ry(p) Rx(r) = intrinsic x, y, z
    return q


def mat_of(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def parse_urdf(path: str) -> tuple[dict, dict]:
    root = ET.parse(path).getroot()
    links, joints = {}, {}
    for link in root.findall("link"):
        inert = link.find("inertial")
        d = {"mesh": None}
        if inert is not None:
            o = inert.find("origin")
            I = inert.find("inertia").attrib
            d.update(mass=float(inert.find("mass").get("value")), com=[float(v) for v in o.get("xyz").split()],
                     inertia=[float(I[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])
        vis = link.find("visual/geometry/mesh")
        if vis is not None:
            d["mesh"] = vis.get("filename")
        links[link.get("name")] = d
    for j in root.findall("joint"):
        o = j.find("origin")
        lim, mim, ax = j.find("limit"), j.find("mimic"), j.find("axis")
        joints[j.get("name")] = dict(type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                                     xyz=np.array([float(v) for v in o.get("xyz").split()]), rpy=np.array([float(v) for v in (o.get("rpy") or "0 0 0").split()]),
                                     axis=None if ax is None else np.array([float(v) for v in ax.get("xyz").split()]),
                                     range=None if lim is None else (float(lim.get("lower")), float(lim.get("upper"))),
                                     mimic=None if mim is None else (mim.get("joint"), float(mim.get("multiplier")), float(mim.get("offset") or 0.0)))
    return links, joints


def mount_transform(joints: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(pos, quat) of the hand base in the wrist roll (= 24-DoF wrist_link) frame, wrist yaw = pitch = 0."""
    T = np.eye(4)
    for n in (f"{side}_wrist_yaw_joint", f"{side}_wrist_pitch_joint", f"{side}_hand_attach_joint"):
        j = joints[n]
        A = np.eye(4)
        A[:3, :3], A[:3, 3] = mat_of(rpy_quat(*j["rpy"])), j["xyz"]
        T = T @ A
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, T[:3, :3].ravel())
    return T[:3, 3], q


def stl_extent(path: str) -> np.ndarray:
    import trimesh

    return trimesh.load(path).bounds


def build(args, only: str | None = None) -> tuple[mujoco.MjSpec, dict]:
    """The 24-DoF model with both hands (``only`` None), or the hand of side ``only`` alone with a free joint on its base (the simulation attaches it to the
    wrist with a weld: ``tasks/acp/grasp.py``)."""
    links, joints = parse_urdf(args.urdf)
    mesh_root = Path(args.urdf).resolve().parent.parent / "meshes"
    spec = mujoco.MjSpec.from_file(str(ACP_RP1_XML)) if only is None else mujoco.MjSpec()
    if only is not None:
        spec.modelname = f"dh116s_{only}"
        spec.compiler.degree = False
    info = {"sides": {}}
    collision_tpl = mujoco.MjSpec.from_file(str(ACP_RP1_XML)).geom("left_wrist_collision")
    for side, P, hand_dir in (("left", "L", "dh116s_left"), ("right", "R", "dh116s_right")):
        if only is not None and side != only:
            continue
        wrist = spec.body(f"{side}_wrist_link") if only is None else spec.worldbody
        pos, quat = mount_transform(joints, side)
        mount = (pos, quat)
        if only is not None:
            pos, quat = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        hand_mesh_dir = f"meshes/{hand_dir}"
        made: dict[str, mujoco.MjsBody] = {}

        def add_link(parent_body, link: str, pos_, quat_, joint=None):
            b = parent_body.add_body(name=link, pos=list(pos_), quat=list(quat_))
            L = links[link]
            if "mass" in L:
                b.mass, b.ipos = L["mass"], L["com"]
                b.fullinertia = L["inertia"]
                b.explicitinertial = True
            if L["mesh"]:
                mname = f"{P}_{os.path.splitext(os.path.basename(L['mesh']))[0]}"
                if spec.mesh(mname) is None:
                    spec.add_mesh(name=mname, file=f"{hand_mesh_dir}/{os.path.basename(L['mesh'])}")
                g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, contype=0, conaffinity=0, group=2, density=0)
                g.rgba = [0.75, 0.75, 0.78, 1]
            if joint is not None:
                j = joints[joint]
                # the thumb rotation (finger11) has no flexion actuator: it is held at --thumb-rot by a fixed-value equality (below) only once the
                # solver runs, so qpos0 must start there too (ref) -- left at 0 it begins deep inside a bar at the grip centre and the first physics
                # step explodes trying to satisfy the equality and the contact at once.
                ref = args.thumb_rot if joint == f"{P}_finger11" else 0.0
                b.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(j["axis"]), range=list(j["range"]), ref=ref, armature=args.finger_armature,
                            damping=args.finger_damping, frictionloss=0.0)
            made[link] = b
            return b

        base = add_link(wrist, f"{P}_base_link", pos, quat)
        if only is not None:
            base.add_freejoint(name=f"{P}_hand_freejoint")
        # the URDF tree below the base, in order
        pending = [f"{P}_base_link"]
        while pending:
            parent = pending.pop(0)
            for n, j in joints.items():
                if j["parent"] != parent:
                    continue
                add_link(made[parent], j["child"], j["xyz"], rpy_quat(*j["rpy"]), n if j["type"] == "revolute" else None)
                pending.append(j["child"])
        # collision: palm box + phalanx capsules (extent of the link STL + its fixed tip child along z)
        def coll(b, **kw):
            g = b.add_geom(**kw)
            g.contype, g.conaffinity, g.group, g.density = 2, 1, 3, 0.0
            g.condim, g.friction, g.solref, g.solimp = collision_tpl.condim, list(collision_tpl.friction), list(collision_tpl.solref), list(collision_tpl.solimp)
            g.margin, g.gap = collision_tpl.margin, collision_tpl.gap
            return g

        ext = stl_extent(str(mesh_root / hand_dir / "base_link.STL"))
        knuckle_z = min(joints[f"{P}_{f}1"]["xyz"][2] for f in ("finger2", "finger3", "finger4", "finger5"))
        lo, hi = ext[0].copy(), ext[1].copy()
        hi[2] = knuckle_z  # the palm ends at the knuckle row (the finger capsules start there)
        lo[0], hi[0] = lo[0] + 0.002, hi[0] - 0.002
        # palm face (+y, the side the fingers curl to) flush with the front of the proximal phalanges at the knuckle row: the base STL's +y extent
        # (0.023 m) is the thumb mount, 2 cm in front of the finger roots
        roots = [joints[f"{P}_{f}1"]["xyz"][1] for f in ("finger2", "finger3", "finger4", "finger5")]
        curl = float(np.sign(np.cross(joints[f"{P}_finger31"]["axis"], [0.0, 0.0, 1.0])[1]))  # +1: the fingers curl to +y of the hand base (left), -1 (right)
        if curl > 0:
            hi[1] = float(np.mean(roots)) + args.palm_front
        else:
            lo[1] = float(np.mean(roots)) - args.palm_front
        palm_c, palm_h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        coll(base, name=f"{P}_palm_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(palm_h), pos=list(palm_c))
        caps = {}
        for f in ("finger12", "finger13", "finger21", "finger22", "finger31", "finger32", "finger41", "finger42", "finger51", "finger52"):
            e = stl_extent(str(mesh_root / hand_dir / f"{f}_link.STL"))
            if f in TIP_CHILD:
                e2 = stl_extent(str(mesh_root / hand_dir / f"{TIP_CHILD[f]}_link.STL"))
                e = np.array([np.minimum(e[0], e2[0]), np.maximum(e[1], e2[1])])
            r = float(min(0.5 * (e[1][0] - e[0][0]), 0.5 * (e[1][1] - e[0][1])))
            cx, cy = 0.5 * (e[0][0] + e[1][0]), 0.5 * (e[0][1] + e[1][1])
            z0, z1 = max(0.0, e[0][2]) + r, e[1][2] - r
            caps[f] = dict(r=r, a=[cx, cy, z0], b=[cx, cy, max(z1, z0 + 1e-3)])
            coll(made[f"{P}_{f}_link"], name=f"{P}_{f}_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0], fromto=caps[f]["a"] + caps[f]["b"])
        # one command DoF: equality couplings + the grip actuator
        def eq(n1, n2, c0, c1):
            e = spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=n1, name2=n2 or "")
            e.data[:5] = [c0, c1, 0, 0, 0]
            e.solref = [args.eq_timeconst, 1.0]
            e.name = f"{n1}_coupling"
        for n, j in joints.items():
            if n.startswith(P + "_") and j["mimic"] is not None:
                eq(n, j["mimic"][0], j["mimic"][2], j["mimic"][1])
        eq(f"{P}_finger11", None, args.thumb_rot, 0.0)
        for f in (MASTER, *FOLLOW_MASTER):  # one position actuator per finger (DH116S: one motor per finger + the thumb rotation), all on the same command
            a = spec.add_actuator(name=f"{side}_grip_{f}", target=f"{P}_{f}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=args.grip_kp, kv=args.grip_kv)
            a.ctrlrange = [0.0, 1.40]
            a.forcerange = [-args.grip_torque, args.grip_torque]
            a.forcelimited = True
        info["sides"][side] = dict(prefix=P, mount_pos=mount[0].tolist(), mount_quat=mount[1].tolist(), palm=dict(center=palm_c.tolist(), half=palm_h.tolist()), capsules=caps, curl=curl)
    spec.meshdir = "."
    return spec, info


def master_close(model, data, P: str, u: float) -> None:
    """Set the hand ``P`` to the kinematic coupling of master angle u (the equality targets solved exactly)."""
    m = model
    if isinstance(u, dict):  # per flexion joint (finger name of FINGERS -> angle)
        prox = {"thumb": "finger12", "index": "finger21", "middle": "finger31", "ring": "finger41", "little": "finger51"}
        q = {f"{P}_{prox[k]}": float(v if v is not None else 1.40) for k, v in u.items()}
    else:
        q = {f"{P}_{f}": u for f in (MASTER, *FOLLOW_MASTER)}
    for e in range(m.neq):
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.eq_obj1id[e])
        if not n1.startswith(P + "_"):
            continue
        if m.eq_obj2id[e] < 0:
            q[n1] = m.eq_data[e, 0]
    for e in range(m.neq):
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.eq_obj1id[e])
        if n1.startswith(P + "_") and m.eq_obj2id[e] >= 0:
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.eq_obj2id[e])
            if n2 in q:
                q[n1] = m.eq_data[e, 0] + m.eq_data[e, 1] * q[n2]
    for n, v in q.items():
        j = m.joint(n)
        data.qpos[m.jnt_qposadr[j.id]] = np.clip(v, *m.jnt_range[j.id])


def _bar_distance(model, data, P: str, base: int, u: float, yc: float, zc: float, r: float, geoms) -> float:
    """Smallest signed distance of the capsules ``geoms`` of hand ``P`` (master angle u) to a bar of radius r along the hand-base x axis through (yc, zc)."""
    mujoco.mj_resetData(model, data)
    master_close(model, data, P, u)
    mujoco.mj_kinematics(model, data)
    Rb, pb = data.xmat[base].reshape(3, 3), data.xpos[base]
    best = 9.0
    for g in geoms:
        gp, gR, (rad, half) = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3), model.geom_size[g][:2]
        for s in np.linspace(-1, 1, 9):
            p = Rb.T @ (gp + gR[:, 2] * s * half - pb)
            best = min(best, math.hypot(p[1] - yc, p[2] - zc) - rad - r)
    return best


def grip_spec(model: mujoco.MjModel, info: dict, args) -> dict:
    """Grip centre per bar radius, measured on the compiled model: a bar along the knuckle row (hand-base x) touching the palm face, the open hand clear
    of it (thumb included), every finger closing onto it; of these the bar position with the deepest wrap (latest mean contact angle <= --max-close)."""
    out = {}
    d = mujoco.MjData(model)
    for side, P in (("left", "L"), ("right", "R")):
        palm = info["sides"][side]["palm"]
        base = model.body(f"{P}_base_link").id
        gid = {k: [model.geom(f"{P}_{f}_collision").id for f in v if f != "finger11"] for k, v in FINGERS.items()}
        all_g = [g for v in gid.values() for g in v]
        curl = info["sides"][side]["curl"]
        face = palm["center"][1] + curl * palm["half"][1]
        per_r = {}
        for r in args.radii:
            yc = face + curl * (r + args.palm_gap)
            best = None
            for zc in np.arange(0.04, 0.10, 0.0025):
                clear = _bar_distance(model, d, P, base, 0.0, yc, zc, r, all_g)
                if clear < 0.0:
                    continue
                close = {}
                for k, gs in gid.items():
                    close[k] = next((float(u) for u in np.linspace(0.0, 1.40, 141) if _bar_distance(model, d, P, base, u, yc, zc, r, gs) <= 0.0), None)
                four = [close[k] for k in ("index", "middle", "ring", "little")]
                if any(v is None for v in four) or np.mean(four) > args.max_close:
                    continue
                if best is None or np.mean(four) > best["mean"]:
                    best = dict(zc=float(zc), close=close, mean=float(np.mean(four)), clear=float(clear))
            if best is None:
                raise SystemExit(f"no grip centre for r = {r} ({side})")
            Tb = np.eye(4)
            Tb[:3, :3], Tb[:3, 3] = mat_of(info["sides"][side]["mount_quat"]), info["sides"][side]["mount_pos"]
            c_w = (Tb @ np.array([0.0, yc, best["zc"], 1.0]))[:3]
            per_r[f"{r:.3f}"] = dict(grip_center_hand_base=[0.0, round(yc, 5), round(best["zc"], 5)], grip_center_wrist=[round(float(v), 5) for v in c_w],
                                     master_angle_at_contact={k: (None if v is None else round(v, 3)) for k, v in best["close"].items()},
                                     open_hand_clearance_m=round(best["clear"], 4))
        Rm = mat_of(info["sides"][side]["mount_quat"])
        out[side] = dict(mount_pos_wrist=[round(v, 5) for v in info["sides"][side]["mount_pos"]], mount_quat_wrist=[round(v, 6) for v in info["sides"][side]["mount_quat"]],
                         bar_axis_wrist=[round(float(v), 4) for v in Rm[:, 0]], palm_normal_wrist=[round(float(v), 4) for v in curl * Rm[:, 1]],
                         finger_direction_wrist=[round(float(v), 4) for v in Rm[:, 2]], palm_face_hand_base_y=round(face, 5), by_bar_radius=per_r)
    return out


def collision_table(model: mujoco.MjModel, us) -> dict:
    """Hand collision geoms in the wrist_link frame for master angles ``us`` (open / closed): type, size, pos, quat."""
    d = mujoco.MjData(model)
    out = {}
    for side, P in (("left", "L"), ("right", "R")):
        wrist = model.body(f"{side}_wrist_link").id
        per = {}
        for tag, u in us.items():
            mujoco.mj_resetData(model, d)
            master_close(model, d, P, u)
            mujoco.mj_kinematics(model, d)
            Rw, pw = d.xmat[wrist].reshape(3, 3), d.xpos[wrist]
            rows = []
            for g in range(model.ngeom):
                n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if not (n.startswith(P + "_") and n.endswith("_collision")):
                    continue
                R = Rw.T @ d.geom_xmat[g].reshape(3, 3)
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, R.ravel())
                typ = "box" if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else "capsule"
                size = model.geom_size[g][:3] if typ == "box" else model.geom_size[g][:2]
                rows.append(dict(name=n, type=typ, size=[round(float(v), 5) for v in size], pos=[round(float(v), 5) for v in Rw.T @ (d.geom_xpos[g] - pw)],
                                 quat=[round(float(v), 6) for v in q]))
            per[tag] = dict(flexion_angles=u if isinstance(u, dict) else {k: float(u) for k in FINGERS}, geoms=rows)
        out[side] = per
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--out-dir", default=str(ACP_RP1_MODEL_DIR))
    ap.add_argument("--copy-dir", default=None, help="also write a self-contained copy (xml + every mesh) here")
    ap.add_argument("--spec", default=None, help="grip spec yaml path")
    ap.add_argument("--thumb-rot", type=float, default=1.2, help="locked thumb rotation finger11 [rad] (0 .. 1.75)")
    ap.add_argument("--grip-torque", type=float, default=0.6, help="torque limit of each finger flexion actuator [N m] (DH116S unspecified; see the README)")
    ap.add_argument("--grip-kp", type=float, default=5.0)
    ap.add_argument("--grip-kv", type=float, default=0.1)
    ap.add_argument("--finger-armature", type=float, default=0.001)
    ap.add_argument("--finger-damping", type=float, default=0.02)
    ap.add_argument("--eq-timeconst", type=float, default=0.01, help="solref time constant of the finger couplings [s] (>= 2 timesteps)")
    ap.add_argument("--radii", type=float, nargs="+", default=[0.015, 0.02, 0.025])
    ap.add_argument("--palm-gap", type=float, default=0.0)
    ap.add_argument("--palm-front", type=float, default=0.0075, help="palm face in front of the mean finger-root y of the hand base [m] (proximal phalanx half-thickness)")
    ap.add_argument("--max-close", type=float, default=1.30, help="largest mean master angle at contact accepted for the grip centre search [rad]")
    args = ap.parse_args()
    spec, info = build(args)
    out = Path(os.path.expanduser(args.out_dir)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mesh_root = Path(args.urdf).resolve().parent.parent / "meshes"
    for hd in ("dh116s_left", "dh116s_right"):
        (out / "meshes" / hd).mkdir(parents=True, exist_ok=True)
        for f in (mesh_root / hd).glob("*.STL"):
            if not (out / "meshes" / hd / f.name).exists():
                shutil.copy(f, out / "meshes" / hd / f.name)
    for f in (ACP_RP1_MODEL_DIR / "meshes").glob("*.STL"):  # the 24-DoF meshes next to the file (resources layout: <dir>/meshes/*.STL)
        if not (out / "meshes" / f.name).exists():
            shutil.copy(f, out / "meshes" / f.name)
    spec.meshdir = str(out)  # (to_xml compiles: absolute while writing, then relative to the file)
    xml = spec.to_xml().replace(f'meshdir="{out}/"', 'meshdir="."').replace(f'meshdir="{out}"', 'meshdir="."')
    assert 'meshdir="."' in xml
    (out / "robot_24dof_dh116s.xml").write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(out / "robot_24dof_dh116s.xml"))
    print(f"{out / 'robot_24dof_dh116s.xml'}: nq {model.nq} nv {model.nv} njnt {model.njnt} neq {model.neq} nu {model.nu} ngeom {model.ngeom} mass {model.body_subtreemass[1]:.3f} kg")
    if args.copy_dir:
        cd = Path(os.path.expanduser(args.copy_dir))
        (cd / "meshes").mkdir(parents=True, exist_ok=True)
        shutil.copytree(out / "meshes", cd / "meshes", dirs_exist_ok=True)
        (cd / "robot_24dof_dh116s.xml").write_text(xml)
        mujoco.MjModel.from_xml_path(str(cd / "robot_24dof_dh116s.xml"))
        print(f"copy: {cd}")
    for side in ("left", "right"):  # the hands alone (free base), for the simulation (welded to the wrist links)
        hspec, _ = build(args, only=side)
        hspec.meshdir = str(out)
        hxml = hspec.to_xml().replace(f'meshdir="{out}/"', 'meshdir="."').replace(f'meshdir="{out}"', 'meshdir="."')
        for d_ in [out] + ([Path(os.path.expanduser(args.copy_dir))] if args.copy_dir else []) + ([ACP_RP1_DIR] if out != ACP_RP1_DIR.resolve() else []):
            (d_ / f"dh116s_{side}.xml").write_text(hxml)
        hm = mujoco.MjModel.from_xml_path(str(out / f"dh116s_{side}.xml"))
        print(f"dh116s_{side}.xml: nq {hm.nq} nv {hm.nv} neq {hm.neq} nu {hm.nu} mass {hm.body_subtreemass[1]:.3f} kg")
    gs = grip_spec(model, info, args)
    if args.spec:
        closed_on = {f"closed_on_r{k}": vals["master_angle_at_contact"] for k, vals in gs["left"]["by_bar_radius"].items()}
        spec_doc = dict(
            model=dict(file="robot_24dof_dh116s.xml", body_dof=24, extra_joints_per_hand=11, command_dof_per_hand=1, master_joint={"left": f"L_{MASTER}", "right": f"R_{MASTER}"},
                       flexion_joints=[f"<L|R>_{f}" for f in (MASTER, *FOLLOW_MASTER)], flexion_range=[0.0, 1.40],
                       command="u in [0, 1] -> every flexion joint target 1.40 u (0 = open, 1 = fully closed); distal joints q = m q_proximal + o (URDF mimic)",
                       thumb_rotation_locked=args.thumb_rot,
                       grip_actuators=dict(per_finger=True, kp=args.grip_kp, kv=args.grip_kv, torque_limit_Nm=args.grip_torque),
                       hand_mass_kg=round(float(model.body_subtreemass[model.body("L_base_link").id]), 4), total_mass_kg=round(float(model.body_subtreemass[1]), 3)),
            grip=gs,
            collision_wrist_frame=collision_table(model, {"open": 0.0, **closed_on, "closed": 1.40}),
            bar_radius_range=[min(args.radii), max(args.radii)],
        )
        Path(os.path.expanduser(args.spec)).parent.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(spec_doc, open(os.path.expanduser(args.spec), "w"), sort_keys=False, default_flow_style=None, width=180)
        print(f"spec: {args.spec}")
    print(yaml.safe_dump({k: {r: v2["grip_center_wrist"] for r, v2 in v["by_bar_radius"].items()} for k, v in gs.items()}, default_flow_style=None))
    print(yaml.safe_dump({k: {r: v2["master_angle_at_contact"] for r, v2 in v["by_bar_radius"].items()} for k, v in gs.items()}, default_flow_style=None))


if __name__ == "__main__":
    main()

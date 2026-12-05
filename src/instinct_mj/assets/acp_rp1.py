"""RoboParty RP1, 24-DoF configuration (``rp1_description`` ``mjcf/robot_24dof.xml``): base_link-rooted free joint, 24 actuated joints (legs 12,
waist roll / yaw, arms 5 x 2 whose single wrist joint is the wrist roll of the 28-DoF model). Every collision geom of the file is a capsule (7 per
foot on ``*_ankle_roll_link``), so the robot needs none of the G1's simplified-collision pass (``acp_g1``).

The file and its meshes are not part of the repository (``rp1_description`` gives no license): they are read from ``ACP_RP1_MODEL_DIR``, one
copy per machine shared by every worktree (``~/rp1_resources/acp_rp1``; see ``resources/acp_rp1/README.md``,
``python -m instinct_mj.scripts.acp.fetch_rp1_description``).
What the task does not use is stripped when the spec is loaded: the sensors and the motor actuators (mjlab adds its own position actuators).
The root ``base_link`` has no collision geom in the file; ``PELVIS_CAPSULE`` adds one, so the ``pelvis`` contact body exists (sitting, crawling).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import mujoco

ACP_RP1_DIR = Path(__file__).resolve().parent / "resources" / "acp_rp1"
"""The files of the repository: the README and the generated DH116S hands (``dh116s_<side>.xml``)."""
ACP_RP1_SHARED_DIR = Path.home() / "rp1_resources" / "acp_rp1"
"""Machine-wide copy of the files that are not in the repository (``robot_24dof.xml``, ``meshes/``), shared by every worktree."""


def _model_dir() -> Path:
    """Where ``robot_24dof.xml`` and ``meshes/`` are read from: ``$ACP_RP1_MODEL_DIR`` when set, else the worktree's own copy in
    ``ACP_RP1_DIR`` when it has one (old layout), else ``ACP_RP1_SHARED_DIR`` (2026-12-05: a new worktree needs no copy of the model)."""
    override = os.environ.get("ACP_RP1_MODEL_DIR")
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return ACP_RP1_DIR if (ACP_RP1_DIR / "robot_24dof.xml").is_file() else ACP_RP1_SHARED_DIR


ACP_RP1_MODEL_DIR = _model_dir()
ACP_RP1_XML = ACP_RP1_MODEL_DIR / "robot_24dof.xml"

# Collision capsule of the pelvis (``base_link``), a y-axis capsule in the base_link frame: (radius, half length), pos, quat. # ACP-unspecified
# (the file has none). Fitted inside the base_link mesh (x [-0.101, 0.025], y [-0.074, 0.074], bottom z -0.113 m in the base_link frame,
# hip flanges included): centred on the shell in x, 8 mm inside its front / back faces, flush with its bottom and its sides. The hip pitch
# capsules cover the sides of the pelvis above it; density 0 keeps the mass properties of the file.
PELVIS_CAPSULE = ((0.055, 0.019), (-0.038, 0.0, -0.058), (0.707105, 0.707108, 0.0, 0.0))
# contact parameters of the capsule: those of a collision capsule of the file
_PELVIS_CAPSULE_TEMPLATE = "left_hip_pitch_collision"
# ``ACP_NO_LEG_RUNG=1`` (diagnostic): the collision geoms (name substrings) that the ladder rungs pass through: thighs and shanks
LEG_RUNG_FREE = ("hip_yaw_collision", "knee_upper_collision", "knee_lower_collision")


def get_acp_rp1_spec(simplified_collision: bool = False) -> mujoco.MjSpec:
    """The RP1 24-DoF model without sensors and motors, plus the pelvis capsule; the base_link at a standing pose with identity orientation.

    ``simplified_collision`` is accepted for the interface of the robot profiles (``rl.acp.robot_profile``) and has no effect: the collision
    geometry of the file is all capsules already."""
    del simplified_collision
    if not ACP_RP1_XML.is_file():
        raise FileNotFoundError(f"{ACP_RP1_XML} is missing: run `python -m instinct_mj.scripts.acp.fetch_rp1_description` (once per machine).")
    spec = mujoco.MjSpec.from_file(str(ACP_RP1_XML))
    spec.meshdir = str(ACP_RP1_MODEL_DIR)  # the file's meshdir is relative to rp1_description/mjcf
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for geom in spec.geoms:
        if geom.group == 0:
            geom.group = 3  # group 0 is the terrain's: the height scanner casts against it only
    base = spec.body("base_link")
    base.pos = [0.0, 0.0, 0.78]
    base.quat = [1.0, 0.0, 0.0, 0.0]
    template = spec.geom(_PELVIS_CAPSULE_TEMPLATE)
    (radius, half_length), pos, quat = PELVIS_CAPSULE
    geom = base.add_geom()
    geom.name = "pelvis_collision"
    geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    geom.size[:] = (radius, half_length, 0.0)
    geom.pos[:] = pos
    geom.quat[:] = quat
    geom.group = template.group
    geom.density = 0.0  # every body has an explicit <inertial>
    geom.friction[:] = template.friction
    geom.condim = template.condim
    geom.solref[:] = template.solref
    geom.solimp[:] = template.solimp
    geom.margin = template.margin
    geom.gap = template.gap
    geom.rgba[:] = template.rgba
    # No self-collision (as the ACP G1, ``acp_g1.get_acp_g1_spec``): contype 2 / conaffinity 1 never matches between two robot geoms, while
    # the terrain (contype 1) still collides with every robot collision geom.
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = 2, 1
    if os.environ.get("ACP_NO_LEG_RUNG", "0") == "1":
        # Diagnostic (2026-12-03): the ladder rungs (terrain contype 4 / conaffinity 0, ``mesh_terrains._add_primitive_terrain_geoms``) collide with
        # every robot collision geom except the thighs / shanks (hip_yaw, knee upper / lower capsules); everything else unchanged.
        legs = [g for g in spec.geoms if (g.contype or g.conaffinity) and any(k in g.name for k in LEG_RUNG_FREE)]
        for g in spec.geoms:
            if (g.contype or g.conaffinity) and g not in legs:
                g.conaffinity = 1 | 4
        print(f"[ACP_NO_LEG_RUNG] the ladder rungs do not collide with {[g.name for g in legs]}", flush=True)
    return spec


def get_dh116s_hand_spec(side: str) -> mujoco.MjSpec:
    """The DH116S hand of ``side`` alone (``dh116s_<side>.xml`` of ``scripts/acp/build_rp1_dh116s.py``, generated next to ``robot_24dof.xml``): free base
    ``<L|R>_base_link``, 11 finger joints (distal / thumb rotation through joint equalities), palm box + phalanx capsules. The actuators are stripped
    (mjlab adds the flexion actuators of the task); collision as the robot (contype 2 / conaffinity 1: no self-collision, the terrain collides)."""
    path = ACP_RP1_DIR / f"dh116s_{side}.xml"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `python -m instinct_mj.scripts.acp.build_rp1_dh116s --urdf <rp1_dh116s.urdf>`.")
    spec = mujoco.MjSpec.from_file(str(path))
    spec.meshdir = str(ACP_RP1_MODEL_DIR)  # (the hand meshes are next to the robot's: ``meshes/dh116s_<side>/``)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = 2, 1
    return spec


def write_acp_rp1_mjcf(simplified_collision: bool = False) -> str:
    """The stripped model as a flat MJCF file (``~/.cache/instinct_mj``, content-addressed) for the kinematics of the motion reference
    (``robot_model_path``: absolute mesh directory)."""
    xml = get_acp_rp1_spec(simplified_collision=simplified_collision).to_xml()
    cache = os.path.expanduser("~/.cache/instinct_mj")
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, f"acp_rp1_{hashlib.sha1(xml.encode()).hexdigest()[:12]}.xml")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(xml)
    return path

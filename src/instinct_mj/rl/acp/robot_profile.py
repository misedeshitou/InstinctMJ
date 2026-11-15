"""The robot-specific link names of the ACP tasks, one profile per robot (``G1``: the ACP playground G1, ``RP1``: RoboParty RP1 24 DoF).

The env picks its profile by name (``AcpTrackEnvCfg.robot_profile``, default "g1"); ``env_profile(env)`` resolves it for the terms. The semantic
order of the nine contact bodies (``CONTACT_BODIES``) is the same for every robot: it is the order of the planner outputs and of the contact
sidecars of the datasets (their ``body_names``).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import mujoco

# order of the authors' exported planner (inferred by probing policy.onnx of the ACP playground)
CONTACT_BODIES = ("left_knee", "right_knee", "pelvis", "left_foot", "right_foot", "left_elbow", "right_elbow", "left_hand", "right_hand")
FEET = (CONTACT_BODIES.index("left_foot"), CONTACT_BODIES.index("right_foot"))
"""Indices of the feet in the contact bodies."""
PELVIS = CONTACT_BODIES.index("pelvis")


@dataclass(frozen=True)
class AcpRobotProfile:
    name: str
    base_link: str
    """The pelvis: the free-joint root, the IMU, the frame of the scans, the goal and the contact targets."""
    contact_links: tuple[str, ...]
    """The link of each contact body, in the order of ``CONTACT_BODIES``."""
    track_extra_links: tuple[str, ...]
    """SuperMimic's tracked bodies besides the contact links (appended after them, so the contact-link order is unchanged)."""
    torso_link: str
    """The torso, which carries the head: added mass / CoM randomization and the ``contact_violation`` termination."""
    spec_fn: str
    """``module:function`` returning the robot's ``MjSpec`` (argument ``simplified_collision``); imported on use."""

    @property
    def tracked_links(self) -> tuple[str, ...]:
        return self.contact_links + self.track_extra_links

    @property
    def violation_links(self) -> tuple[str, ...]:
        """Bodies that must never touch the terrain (``contact_violation``)."""
        return (self.torso_link,)

    def get_spec(self, simplified_collision: bool = False) -> mujoco.MjSpec:
        module, function = self.spec_fn.split(":")
        return getattr(importlib.import_module(module), function)(simplified_collision=simplified_collision)


G1 = AcpRobotProfile(
    name="g1",
    base_link="pelvis",
    contact_links=(
        "left_knee_link", "right_knee_link", "pelvis", "left_ankle_roll_link", "right_ankle_roll_link",
        "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
    ),  # fmt: skip
    # SuperMimic's tracked bodies of the G1 (BeyondMimic set, 14 bodies) = the 9 contact links + these 5
    track_extra_links=("torso_link", "left_hip_roll_link", "right_hip_roll_link", "left_shoulder_roll_link", "right_shoulder_roll_link"),
    # the G1 has no head link
    torso_link="torso_link",
    spec_fn="instinct_mj.assets.acp_g1:get_acp_g1_spec",
)

# RP1: the hand is the (single) wrist link; the torso is ``waist_yaw_link`` (RP1 has no torso link, and PartyMimic tracks it in its place).
RP1 = AcpRobotProfile(
    name="rp1",
    base_link="base_link",
    contact_links=(
        "left_knee_link", "right_knee_link", "base_link", "left_ankle_roll_link", "right_ankle_roll_link",
        "left_elbow_link", "right_elbow_link", "left_wrist_link", "right_wrist_link",
    ),  # fmt: skip
    track_extra_links=("waist_yaw_link", "left_hip_roll_link", "right_hip_roll_link", "left_shoulder_roll_link", "right_shoulder_roll_link"),
    torso_link="waist_yaw_link",
    spec_fn="instinct_mj.assets.acp_rp1:get_acp_rp1_spec",
)

PROFILES: dict[str, AcpRobotProfile] = {p.name: p for p in (G1, RP1)}


def get_profile(name: str) -> AcpRobotProfile:
    if name not in PROFILES:
        raise KeyError(f"unknown ACP robot profile '{name}', expected one of {list(PROFILES)}")
    return PROFILES[name]


def env_profile(env) -> AcpRobotProfile:
    """The profile of a live env (``env.cfg.robot_profile``, "g1" for cfgs without the field)."""
    return get_profile(getattr(env.unwrapped.cfg, "robot_profile", "g1"))

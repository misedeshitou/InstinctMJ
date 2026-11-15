"""Joint velocity limits [rad/s] of the ACP G1 (authors' playground model, 23 controlled joints; the wrists are welded).

The authors' MJCF (``assets/resources/acp_g1/g1_29dof.xml``) gives joint ranges and ``actuatorfrcrange`` but NO velocity limit, so the values are defined here explicitly: the
Unitree G1 motor datasheet maxima per joint group (32 rad/s for the 7520-14 hip pitch / yaw and waist yaw, 20 for the 7520-22 hip roll / knee, 37 for the 5020 / 4010 ankle,
waist pitch / roll, shoulders and elbows). They are numerically identical to the ones the task used before (it read the Unitree G1 datasheet table of the shared G1 asset, minus the wrist entries
that match no joint of the welded model), so ``dof_vel_limits`` and its imagined counterpart are unchanged."""

ACP_G1_JOINT_VELOCITY_LIMITS: dict[str, float] = {
    ".*_hip_pitch_joint": 32.0,
    ".*_hip_roll_joint": 20.0,
    ".*_hip_yaw_joint": 32.0,
    ".*_knee_joint": 20.0,
    ".*_ankle_.*_joint": 37.0,
    "waist_pitch_joint": 37.0,
    "waist_roll_joint": 37.0,
    "waist_yaw_joint": 32.0,
    ".*_shoulder_.*_joint": 37.0,
    ".*_elbow_joint": 37.0,
}

# Joint velocity limits [rad/s] of the RP1 24 DoF: the ``<limit velocity>`` of rp1_description's ``urdf/rp1_24dof.urdf`` (8c12d13; the MJCF has none),
# per motor: 130 rpm for the 140 N m joints (hip pitch / roll, knee, waist), 155 rpm for the 55 N m ones (hip yaw, shoulder pitch), 150 rpm for the
# 64 N m ankles and the 32 N m arm joints. Well below the G1's.
ACP_RP1_JOINT_VELOCITY_LIMITS: dict[str, float] = {
    ".*_hip_pitch_joint": 13.61356817,
    ".*_hip_roll_joint": 13.61356817,
    ".*_knee_joint": 13.61356817,
    "waist_.*_joint": 13.61356817,
    ".*_hip_yaw_joint": 16.23156204,
    ".*_shoulder_pitch_joint": 16.23156204,
    ".*_ankle_.*_joint": 15.70796327,
    ".*_shoulder_(roll|yaw)_joint": 15.70796327,
    ".*_elbow_joint": 15.70796327,
    ".*_wrist_joint": 15.70796327,
}

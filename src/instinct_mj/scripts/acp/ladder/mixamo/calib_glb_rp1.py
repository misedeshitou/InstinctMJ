"""Propose (and with --save write) the hhtools GLB (Mixamo) -> RP1 calibration from a Mixamo clip NPZ (hhtools convert of the GLB).

    HHTOOLS_ROBOT_PATH=~/rp1_resources/hhtools_robots python calib_glb_rp1.py <clip.npz> <out png> [--save]
"""

import json
import sys
from pathlib import Path

from hhtools.cli.retarget import _load_input_motion
from hhtools.retarget.calibration import RobotRetargetCalibration, derive_calibration_params, save_calibration_for_preset
from hhtools.retarget.calibration.assistant import (
    assess_calibration_pose,
    propose_calibration_pose,
    render_calibration_preview_png,
)
from hhtools.robot.loader import load_robot
from hhtools.robot.registry import get as get_preset
from hhtools.robot.registry import refresh

src, png = Path(sys.argv[1]), Path(sys.argv[2])
refresh()
preset = get_preset("rp1")
model = load_robot(preset)
motion = _load_input_motion(src)
print("motion", motion.num_frames, "frames", motion.hierarchy.bone_names[:3])

joint_q, assessment = propose_calibration_pose(model, "glb", {}, reference_motion=motion)
assessment = assess_calibration_pose(model, "glb", joint_q, reference_motion=motion)
print("joint_q", json.dumps({k: round(v, 4) for k, v in sorted(joint_q.items()) if abs(v) > 1e-6}, indent=1))
print("assessment", assessment)
png.write_bytes(render_calibration_preview_png(model, "glb", joint_q, assessment, reference_motion=motion))

if "--save" in sys.argv:
    calibration = RobotRetargetCalibration(robot=preset.name, reference="glb", calibrated_joint_q=dict(joint_q),
                                           notes=f"propose_calibration_pose on Mixamo {src.name} (acp-rp1 ladder)")
    derived = derive_calibration_params(calibration, model, reference_motion=motion)
    print("derived scales", {k: round(v, 3) for k, v in derived.scales.items()} if hasattr(derived, "scales") else derived)
    print("saved", save_calibration_for_preset(calibration, preset, derived=derived))

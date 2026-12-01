"""Propose (and with --save write) the hhtools soma_bvh -> RP1 calibration (bundled SOMA rest pose, no clip needed).

    HHTOOLS_ROBOT_PATH=~/rp1_resources/hhtools_robots_soma python calib_soma_rp1.py <out png> [--save]
"""
import json
import sys
from pathlib import Path

from hhtools.retarget.calibration import RobotRetargetCalibration, derive_calibration_params, save_calibration_for_preset
from hhtools.retarget.calibration.assistant import assess_calibration_pose, propose_calibration_pose, render_calibration_preview_png
from hhtools.robot.loader import load_robot
from hhtools.robot.registry import get as get_preset
from hhtools.robot.registry import refresh

png = Path(sys.argv[1])
refresh()
preset = get_preset("rp1")
print("preset dir", preset.urdf_path.parent)
model = load_robot(preset)
joint_q, assessment = propose_calibration_pose(model, "soma_bvh", {})
assessment = assess_calibration_pose(model, "soma_bvh", joint_q)
print("joint_q", json.dumps({k: round(v, 4) for k, v in sorted(joint_q.items()) if abs(v) > 1e-6}, indent=1))
print("assessment", assessment)
png.write_bytes(render_calibration_preview_png(model, "soma_bvh", joint_q, assessment))
if "--save" in sys.argv:
    cal = RobotRetargetCalibration(robot=preset.name, reference="soma_bvh", calibrated_joint_q=dict(joint_q),
                                   notes="propose_calibration_pose on the bundled soma_zero_frame0 rest (BONES-SEED ladder, acp-rp1)")
    derived = derive_calibration_params(cal, model)
    saved = Path(save_calibration_for_preset(cal, preset, derived=derived))
    # hhtools writes a per-user overlay (~/.config/hhtools/robots/.calibration-overlays/rp1/), which would apply to every rp1 preset:
    # keep it beside this preset's URDF instead
    dst = preset.urdf_path.parent / saved.name
    if saved != dst:
        saved.replace(dst)
    print("saved", dst)

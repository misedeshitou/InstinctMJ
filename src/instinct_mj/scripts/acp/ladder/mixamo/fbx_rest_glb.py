"""Mixamo FBX -> 2-frame GLB of the armature rest (bind) pose, as an hhtools calibration reference. python fbx_rest_glb.py <in.fbx> <out.glb>"""
import sys

import bpy

src, dst = sys.argv[1:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src, automatic_bone_orientation=False)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
for a in list(bpy.data.actions):
    bpy.data.actions.remove(a)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.location, pb.rotation_quaternion, pb.rotation_euler, pb.scale = (0, 0, 0), (1, 0, 0, 0), (0, 0, 0), (1, 1, 1)
    for f in (1, 2):
        pb.keyframe_insert("location", frame=f)
        pb.keyframe_insert("rotation_quaternion", frame=f)
bpy.ops.object.mode_set(mode="OBJECT")
bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, 2
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_animations=True, export_force_sampling=True, export_skins=True)
print("[ok] rest pose", dst)

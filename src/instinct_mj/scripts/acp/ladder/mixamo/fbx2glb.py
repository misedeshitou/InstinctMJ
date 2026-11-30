"""Mixamo FBX -> GLB (bpy, CPU). Usage: python fbx2glb.py <in_dir> <out_dir>"""
import sys, pathlib, bpy

src, dst = map(pathlib.Path, sys.argv[1:3])
dst.mkdir(parents=True, exist_ok=True)
for fbx in sorted(src.glob("*.fbx")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx), automatic_bone_orientation=False)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    acts = list(bpy.data.actions)
    sc = bpy.context.scene
    fr = acts[0].frame_range if acts else (0, 0)
    out = dst / (fbx.stem.replace(" ", "_") + ".glb")
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", export_animations=True,
                              export_force_sampling=True, export_frame_range=False, export_skins=True)
    a = arms[0] if arms else None
    print(f"[ok] {fbx.name} -> {out.name}: armatures={len(arms)} meshes={len(meshes)} bones={len(a.data.bones) if a else 0} "
          f"actions={len(acts)} frames={fr[0]:.0f}-{fr[1]:.0f} fps={sc.render.fps} arm_scale={tuple(round(s,4) for s in a.scale) if a else None} "
          f"bone0={a.data.bones[0].name if a else None}", flush=True)

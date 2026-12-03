# Mixamo ladder FBX -> RP1

Raw clips: `4090-9:/data/miku/datasets/raw/mixamo_ladder_fbx_20261130/*.fbx` (Mixamo, 30 fps, `mixamorig:*` rig, armature scale 0.01).

```bash
W=/data/miku/datasets/acp_rp1_work/ladder_mixamo; S=src/instinct_mj/scripts/acp/ladder/mixamo
# 1. FBX -> GLB (bpy 4.2 in its own env: /data/miku/envs/bpy, python 3.11)
CUDA_VISIBLE_DEVICES="" /data/miku/envs/bpy/bin/python -I $S/fbx2glb.py /data/miku/datasets/raw/mixamo_ladder_fbx_20261130 $W/glb
# 2. GLB -> hhtools NPZ at 50 Hz
hhtools convert run $W/glb -o $W/npz50 --fps 50 --overwrite
# 3. Start_Climbing_Ladder + 3 x Climbing_Ladder (the Mixamo loop starts where Start ends; alone it is 0.78 s, too short to fit a ladder)
python $S/concat_loop.py $W/npz50 Start_Climbing_Ladder Climbing_Ladder 3 Start_Climbing_Ladder_loop3
# 4. calibration with the upper-arm rotation fixed (hhtools env): RP1 arms = Mixamo rest T-pose, RP1 elbow axis = the human elbow
#    hinge axis estimated from the clips (a straight-arm T-pose alone leaves shoulder_yaw arbitrary: the old calibration had the
#    elbow axis ~55 deg off). Written into a copy of the preset, the original rp1 preset is not touched.
python $S/calib_glb_hinge.py --rest $W/rest/mixamo_rest.npz --clips $W/npz50/Climbing.npz $W/npz50/Climbing2.npz \
    $W/npz50/Start_Climbing_Ladder_loop3.npz --src ~/rp1_resources/hhtools_robots/rp1 --dst ~/rp1_resources/hhtools_robots_ladder/rp1
# 4b. bend with the hips: RP1 has no waist pitch, so let the pelvis follow the human upper chest (Spine2) instead of the human pelvis
#    (r_weight hips 2.0 -> 0.2, chest 0.5 -> 3.0) and pull the shoulder joints harder (t_weight 0.5 -> 2.0); the hip pitch joints
#    flex ~15-18 deg more and the torso matches the human hips->shoulders lean.
python $S/hip_bend_preset.py --src ~/rp1_resources/hhtools_robots_ladder/rp1 --dst ~/rp1_resources/hhtools_robots_hb2/rp1 \
    --hips-r 0.2 --chest-r 3.0 --shoulder-t 2.0
# 5. retarget with the real rest pose: hhtools takes a GLB clip's *frame 0* as the source rest matched to the calibration pose, and
#    these clips open mid-climb, so prepend the (heading-aligned) Mixamo rest + a 40-frame blend, retarget, cut the 50 frames off.
CLIPS="Climbing Climbing2 Climbing_Ladder Start_Climbing_Ladder Start_Climbing_Ladder_loop3"
python $S/rest_prepend.py prepend --rest $W/rest/mixamo_rest.npz --in $W/npz50 --out $W/npz50_rest $CLIPS
(cd /data/miku/code/hhtools && HHTOOLS_ROBOT_PATH=~/rp1_resources/hhtools_robots_hb2 hhtools retarget run $W/npz50_rest --robot rp1 \
    -o $W/rp1_csv_rest_hb2_raw --calibration-reference glb --human-height 1.75)
python $S/rest_prepend.py cut --in $W/rp1_csv_rest_hb2_raw --out $W/rp1_csv_rest_hb2 $CLIPS
# 6. fit the ladder from the static toe contacts -> ACP TerrainMotion dataset (instinct_mj env)
python $S/ladder_to_acp.py --human $W/npz50 --csv $W/rp1_csv_rest_hb2 --out $W/rp1_raw_rest_hb2 --clips Start_Climbing_Ladder_loop3 Climbing Climbing2
# 7. render (RP1 vs source, foot slide marked) and penetration check
CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<gpu> python $S/render_ladder.py $W/rp1_raw_rest_hb2 $W/npz50 $W/render_rest_hb2
python src/instinct_mj/scripts/acp/ladder/check_pen.py $W/rp1_raw_rest_hb2
```

Effect (median |RP1 - human| over Climbing / Climbing2 / Start_Climbing_Ladder_loop3, 2026-11-30):
| | stock (frame-0 rest) | 4 + 5 (hinge calib + rest) | 4 + 4b + 5 (+ hip bend) |
|---|---|---|---|
| upper-arm elevation | 15-49 deg | 4-11 deg | 3-6 deg |
| elbow flexion | 39-72 deg | 9-29 deg | 3-8 deg |
| elbow-plane twist | 65-88 deg | 4-15 deg | 8-16 deg |
| hips->shoulders lean, RP1 - human | +18 / +30 / -5 deg | +16 / +24 / -8 deg | -1.4 / -1.1 / +1.1 deg |
| hands to rung line (human 0.13-0.14 m) | 0.40 / 0.40 / 0.22 m | 0.14 / 0.17 / 0.19 m | 0.10 / 0.07 / 0.15 m |
Not fixed: knees touch the ladder (up to 7 cm, Climbing / Climbing2) in all versions; with the hip bend the elbows graze it
(up to 2.6 cm, Climbing2).

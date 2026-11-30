# Mixamo ladder FBX -> RP1

Raw clips: `ladder_dataset/*.fbx` (Mixamo, 30 fps, `mixamorig:*` rig, armature scale 0.01).

```bash
W=/data/miku/datasets/acp_rp1_work/ladder_mixamo; S=src/instinct_mj/scripts/acp/ladder/mixamo
# 1. FBX -> GLB (bpy 4.2 in its own env: /data/miku/envs/bpy, python 3.11)
CUDA_VISIBLE_DEVICES="" /data/miku/envs/bpy/bin/python -I $S/fbx2glb.py ladder_dataset $W/glb
# 2. GLB -> hhtools NPZ at 50 Hz
hhtools convert run $W/glb -o $W/npz50 --fps 50 --overwrite
# 3. Start_Climbing_Ladder + 3 x Climbing_Ladder (the Mixamo loop starts where Start ends; alone it is 0.78 s, too short to fit a ladder)
python $S/concat_loop.py $W/npz50 Start_Climbing_Ladder Climbing_Ladder 3 Start_Climbing_Ladder_loop3
# 4. retarget (cwd = hhtools checkout; rp1 preset with retarget_calibration_glb.yaml from calib_glb_rp1.py on the rest pose of fbx_rest_glb.py)
HHTOOLS_ROBOT_PATH=~/rp1_resources/hhtools_robots hhtools retarget run $W/npz50 --robot rp1 -o $W/rp1_csv_glb \
    --calibration-reference glb --human-height 1.75
# 5. fit the ladder from the static toe contacts -> ACP TerrainMotion dataset (instinct_mj env)
python $S/ladder_to_acp.py --human $W/npz50 --csv $W/rp1_csv_glb --out $W/rp1_raw_glb --clips Start_Climbing_Ladder_loop3 Climbing Climbing2
# 6. render (RP1 vs source, foot slide marked) and penetration check
CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<gpu> python $S/render_ladder.py $W/rp1_raw_glb $W/npz50 $W/render
python src/instinct_mj/scripts/acp/ladder/check_pen.py $W/rp1_raw_glb
```

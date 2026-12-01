# BONES-SEED ladder clips -> RP1 (hhtools) + ladder fitted from the motion

Retarget + ladder fit only: no IK repair, no pinning, no smoothing. The motion is the hhtools output with one constant
root-z shift per clip (undoes hhtools' frame-0 height anchor, see `fit_ladder.py`).

Source: BONES-SEED `soma/uniform/bvh/230323/ladder_*.bvh` (luohy, `H20-96-2:/mnt/INTACT-WAM-NAS/luohy/10_datasets/BONES-SEED/extracted/`),
no mirror (`_M`) clips, 10 categories: climbing_up_start, climbing_down_start, climbing_down_start_over, climbing_down_start_through,
climbing_down_loop, climbing_down_stop, climbing_jumpdown, climbing_stepdown, jump_on, climbing_idle (50 clips; slide_down / slip not used).
Copy on 5090D-3: `/data/miku/datasets/raw/boneseed_ladder_bvh_20261202` (+ SHA256SUMS, SOURCE.txt).

```bash
W=/data/miku/datasets/acp_rp1_work/ladder_boneseed; S=src/instinct_mj/scripts/acp/ladder/boneseed
# 1. BVH (120 fps, cm) -> hhtools NPZ at 50 Hz (hhtools env)
hhtools convert run /data/miku/datasets/raw/boneseed_ladder_bvh_20261202/230323 -o $W/npz50 --unit cm --fps 50
# 2. preset copy for the soma_bvh reference: ~/rp1_resources/hhtools_robots_soma/rp1 = hhtools_robots/rp1 (same URDF, ik_map, weights) +
#    retarget_calibration_soma_bvh.yaml (calib_soma_rp1.py: propose_calibration_pose on the bundled SOMA rest, score 0.887) and in
#    robot.yaml `retarget:` apply_feet_stabilizer false, foot_clamp_anti_float false, clip_floor_snap false: the stock settings plant
#    the feet on z = 0 and snap each clip's lowest foot to the floor, which pulls a climber standing on a rung (or a clip that never
#    touches the floor) down to the ground.
HHTOOLS_ROBOT_PATH=~/rp1_resources/hhtools_robots_soma python $S/calib_soma_rp1.py /tmp/calib.png --save
# 3. retarget (newton IK, CPU, 8 clips in parallel, ~1 min per clip)
bash $S/retarget_all.sh
# 4. undo the frame-0 height anchor + fit the ladder (instinct_mj env)
python $S/fit_ladder.py $W
# 5. render (RP1 on the fitted ladder | source skeleton)
CUDA_VISIBLE_DEVICES=<gpu> python $S/render_fit.py $W $W/render --gpu <gpu>
```

Diagnostics: `zmap.py $W` (root z vs source Hips z per clip: k ~ 0.768, residual ~1 mm), `contacts.py <csv>` (RP1 static contacts),
`human_contacts.py $W [glob]` (source static toe / hand contacts in the BVH world).
Removing the IK ground-collision term (ground_collision_weight 0) gave bit-identical joint angles on down_loop_R_003, so the frames that
hhtools' anchor puts under the floor were not bent by it and the constant shift restores them exactly.

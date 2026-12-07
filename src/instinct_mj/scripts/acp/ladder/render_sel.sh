#!/bin/bash
# Render selected v5 clips: side (az 60) + back-side (az 160) views, full clip. usage: GPU=0 bash render_sel.sh <group:clip> ...
source ~/envs/instinct_mj/bin/activate
cd ~/InstinctMJ
export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl
L=/data/miku/datasets/instinctmj/acp_rp1_work/ladder
OUT=${OUT:-$L/render_v5}
mkdir -p $OUT
for gc in "$@"; do
  G=${gc%%:*}; C=${gc##*:}
  s=ladder_climbing_up_start_$C
  for az in 60 160; do
    python ~/acp_rp1_scratch/ladder/render_robot.py $L/ladder_${G}_v5/motions/$s.npz $L/ladder_${G}_v5/terrains/$s.geoms.yaml \
      $OUT/${G}_${C}_az$az.mp4 --robot rp1 --azimuth $az > /dev/null 2>&1 && echo "ok ${G}_${C}_az$az" || echo "FAIL ${G}_${C}_az$az"
  done
done
echo RENDER_DONE

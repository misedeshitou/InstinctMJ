#!/bin/bash
# Before (A_VER, default v6 = ladder_v3) / after (B_VER, default v7 = ladder_v4) comparison videos of selected clips: full clip (side + back-oblique, 2x2) and a slowed close-up of
# the mount (0.5x, from 1.5 s before to 3 s after the first foot on a rung). GPU and parallelism: GPU=0 PAR=3 bash render_v6.sh
WORK=${WORK:-/data/miku/datasets/instinctmj/acp_rp1_work/ladder}
OUT=${OUT:-$WORK/render_fix_v7}
S=$(cd "$(dirname "$0")" && pwd)
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl OMP_NUM_THREADS=2
mkdir -p $OUT
SEL=${SEL:-"lean20:R_007_ns lean20:R_101 lean25:R_001 lean30:R_004 lean35:R_006_ns lean40:R_001 lean25_s08:R_005_ns lean35_s08:R_103"}
Q=${Q:-$WORK/qa_v7}
LA=${LA:-v3 (ladder_v3)}; LB=${LB:-v4 (ladder_v4)}
job() {
  G=${1%%:*}; C=${1##*:}
  A="--before $WORK/ladder_${G}_${A_VER:-v6} --after $WORK/ladder_${G}_${B_VER:-v7} --qa-before $Q/frames_${A_VER:-v6}/$G --qa-after $Q/frames_${B_VER:-v7}/$G --clip up_start_${C}_"
  python $S/render_compare.py --gpu ${GPU:-0} $A --label-before "$LA" --label-after "$LB" --out $OUT/${G}_${C}_full.mp4 > $OUT/${G}_${C}_full.log 2>&1 && echo "ok ${G}_${C}_full" || echo "FAIL ${G}_${C}_full"
  python $S/render_compare.py --gpu ${GPU:-0} $A --label-before "$LA" --label-after "$LB" --out $OUT/${G}_${C}_mount.mp4 --t-from -1.5 --t-to 3.0 --fps-out 25 --dist 2.0 --look-dz -0.3 \
    > $OUT/${G}_${C}_mount.log 2>&1 && echo "ok ${G}_${C}_mount" || echo "FAIL ${G}_${C}_mount"
}
n=0
for gc in $SEL; do
  job $gc &
  n=$((n + 1))
  if [ $((n % ${PAR:-3})) -eq 0 ]; then wait; fi
done
wait
echo RENDER_DONE

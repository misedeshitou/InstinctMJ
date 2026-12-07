#!/bin/bash
# BONES-SEED ladder NPZ (50 Hz) -> RP1 CSV with hhtools `retarget run` (newton IK, soma_bvh calibration), 8 clips in parallel, CPU only.
# Preset copy ~/rp1_resources/hhtools_robots_soma/rp1: same URDF / ik_map as hhtools_robots/rp1, plus retarget_calibration_soma_bvh.yaml,
# and in robot.yaml: apply_feet_stabilizer false, foot_clamp_anti_float false, clip_floor_snap false (keep the source height on the ladder).
set -u
S=$(cd $(dirname $0) && pwd)
W=/data/miku/datasets/instinctmj/acp_rp1_work/ladder_boneseed
source /data/miku/envs/hhtools/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 HHTOOLS_ROBOT_PATH=$HOME/rp1_resources/hhtools_robots_soma
mkdir -p $W/rp1_csv $W/logs
cd ~/human-humanoid-tools
one() {
  local f=$1 s; s=$(basename $f .npz)
  [ -s $W/rp1_csv/$s.csv ] && return 0
  hhtools retarget run $f --robot rp1 -o $W/rp1_csv/$s.csv --calibration-reference soma_bvh --human-height 1.72 > $W/logs/$s.log 2>&1 \
    && echo "ok $s" || echo "FAIL $s"
}
export -f one; export W
ls $W/npz50/*.npz | xargs -P 8 -I{} bash -c 'one {}'
echo DONE $(ls $W/rp1_csv/*.csv | wc -l)

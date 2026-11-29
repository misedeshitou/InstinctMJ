#!/bin/bash
# RP1 ladder dataset, one group, from the soma up_start clips to the final TerrainMotion dataset:
#   rp1_ladder_fit -> rp1_ladder_pin -> extend_climb -> top_synth -> mount_synth -> prepend_walk -> fix_rails -> depen -> check_pen
#   -> label_contacts -> ladder_qa
# usage: bash build_group.sh <name> <lean deg> [spacing scale]   e.g.  bash build_group.sh lean25 25   /  bash build_group.sh lean25_s08 25 0.8
# writes $WORK/ladder_<name>_$VER (default v6); the fit is shared ($WORK/ladder_<name>/fit, made once), the pinned clips go to
# $WORK/ladder_<name>_pin_$VER and the intermediate stages (ext / top / mount / walk) to $WORK/ladder_<name>_${VER}_stages.
set -e
NAME=$1
LEAN=$2
SCALE=${3:-1.0}
VER=${VER:-v6}
WORK=${WORK:-/data/miku/datasets/acp_rp1_work/ladder}
SRC=${SRC:-/data/miku/datasets/rp1_soma_uniform_seed_nomirror_50hz/230323}
WALK=${WALK:-/data/miku/datasets/rp1_soma_uniform_seed_nomirror_50hz}
S=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
FIT=$WORK/ladder_$NAME/fit
PIN=$WORK/ladder_${NAME}_pin_$VER
OUT=$WORK/ladder_${NAME}_$VER
W=$WORK/ladder_${NAME}_${VER}_stages
CLIPS=$(ls $SRC/ladder_climbing_up_start_*.npz | grep -v R_008)
if [ ! -e $FIT/metadata.yaml ]; then
  echo "== [$NAME] rp1_ladder_fit --lean $LEAN --spacing-scale $SCALE"
  python $S/rp1_ladder_fit.py --out $FIT --lean $LEAN --spacing-scale $SCALE $CLIPS
fi
if [ ! -e $PIN/metadata.yaml ]; then
  echo "== [$NAME] rp1_ladder_pin"
  python $S/rp1_ladder_pin.py --data $FIT --out $PIN
fi
test ! -e $W || mv $W $W.old.$$
mkdir -p $W
echo "== [$NAME] extend_climb (repeat gait cycles: +${RUNGS:-6} rungs)"
python $S/extend_climb.py --data $PIN --out $W/ext --rungs ${RUNGS:-6}
echo "== [$NAME] top_synth (top platform + climbing onto it, reversed soma down_start_over / through)"
python $S/top_synth.py --data $W/ext --out $W/top --ref-dir $SRC
if [ "${MOUNT:-source}" = synth ]; then
  echo "== [$NAME] mount_synth (foot first, then the hands)"
  python $S/mount_synth.py --data $W/top --out $W/mount
else
  echo "== [$NAME] source mount kept (hands grab first, then the lead foot, then the other foot; MOUNT=synth: mount_synth)"
  ln -sfn $W/top $W/mount
fi
echo "== [$NAME] prepend_walk"
python $S/prepend_walk.py --data $W/mount --walk $WALK --walk-clip walk_forward_stop_003__A024 --walk-cut ${WALK_CUT:-92:153} --out $W/walk
echo "== [$NAME] fix_rails"
python $S/fix_rails.py $W/walk
echo "== [$NAME] depen"
test ! -e $OUT || mv $OUT $OUT.old.$$
python $S/depen.py --data $W/walk --out $OUT
echo "== [$NAME] check_pen"
python $S/check_pen.py $OUT
echo "== [$NAME] label_contacts"
python -m instinct_mj.scripts.acp.label_contacts --dataset $OUT --robot rp1 --overwrite 2>&1 | grep -v "Warp CUDA" | tail -14
echo "== [$NAME] ladder_qa"
python $S/ladder_qa.py $OUT --frames --json $OUT/qa.json
echo "== [$NAME] DONE"

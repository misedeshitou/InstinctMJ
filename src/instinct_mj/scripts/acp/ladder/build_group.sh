#!/bin/bash
# RP1 ladder dataset, one group, from the soma up_start clips to the final TerrainMotion dataset:
#   rp1_ladder_fit -> rp1_ladder_pin -> extend_climb -> top_synth -> mount_synth -> prepend_walk -> fix_rails -> depen -> check_pen
#   -> label_contacts
# usage: bash build_group.sh <name> <lean deg> [spacing scale]   e.g.  bash build_group.sh lean25 25   /  bash build_group.sh lean25_s08 25 0.8
# writes $WORK/ladder_<name>_v5 (fit / pin in $WORK/ladder_<name>)
set -e
NAME=$1
LEAN=$2
SCALE=${3:-1.0}
WORK=${WORK:-/data/miku/datasets/acp_rp1_work/ladder}
SRC=${SRC:-/data/miku/datasets/rp1_soma_uniform_seed_nomirror_50hz/230323}
WALK=${WALK:-/data/miku/datasets/rp1_soma_uniform_seed_nomirror_50hz}
S=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
G=$WORK/ladder_$NAME
OUT=$WORK/ladder_${NAME}_v5
W=$(mktemp -d /tmp/build_$NAME.XXXXXX)
CLIPS=$(ls $SRC/ladder_climbing_up_start_*.npz | grep -v R_008)
if [ ! -e $G/fit/metadata.yaml ]; then
  echo "== [$NAME] rp1_ladder_fit --lean $LEAN --spacing-scale $SCALE"
  python $S/rp1_ladder_fit.py --out $G/fit --lean $LEAN --spacing-scale $SCALE $CLIPS
fi
if [ ! -e $G/metadata.yaml ]; then
  echo "== [$NAME] rp1_ladder_pin"
  python $S/rp1_ladder_pin.py --data $G/fit --out $G
fi
echo "== [$NAME] extend_climb (repeat gait cycles: +${RUNGS:-6} rungs)"
python $S/extend_climb.py --data $G --out $W/ext --rungs ${RUNGS:-6}
echo "== [$NAME] top_synth (top platform + climbing onto it, reversed soma down_start_over / through)"
python $S/top_synth.py --data $W/ext --out $W/top --ref-dir $SRC
echo "== [$NAME] mount_synth"
python $S/mount_synth.py --data $W/top --out $W/mount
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
echo "== [$NAME] DONE"

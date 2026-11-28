#!/bin/bash
# RP1 ladder dataset, one lean group, from the pinned clips (rp1_ladder_pin.py output) to the final TerrainMotion dataset:
#   extend_climb -> mount_synth -> prepend_walk -> fix_rails -> depen -> check_pen -> label_contacts
# usage: bash build_group.sh <lean>   (reads $WORK/ladder_lean<lean>, writes $WORK/ladder_lean<lean>_v4)
# The pinned input of a group is made by
#   python rp1_ladder_fit.py --lean <lean> --out $WORK/ladder_lean<lean>/fit <soma ladder_climbing_up_start_*.npz except R_008>
#   python rp1_ladder_pin.py --data $WORK/ladder_lean<lean>/fit --out $WORK/ladder_lean<lean>
set -e
G=$1
WORK=${WORK:-/data/miku/datasets/acp_rp1_work/ladder}
WALK=${WALK:-/data/miku/datasets/rp1_soma_uniform_seed_nomirror_50hz}
S=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
W=$(mktemp -d /tmp/build_lean$G.XXXXXX)
echo "== [lean$G] extend_climb (repeat gait cycles: +${RUNGS:-6} rungs)"
python $S/extend_climb.py --data $WORK/ladder_lean$G --out $W/ext --rungs ${RUNGS:-6}
echo "== [lean$G] mount_synth"
python $S/mount_synth.py --data $W/ext --out $W/mount
echo "== [lean$G] prepend_walk"
python $S/prepend_walk.py --data $W/mount --walk $WALK --walk-clip walk_forward_stop_003__A024 --walk-cut ${WALK_CUT:-92:153} --out $W/walk
echo "== [lean$G] fix_rails"
python $S/fix_rails.py $W/walk
echo "== [lean$G] depen"
test ! -e $WORK/ladder_lean${G}_v4 || mv $WORK/ladder_lean${G}_v4 $WORK/ladder_lean${G}_v4.old.$$
python $S/depen.py --data $W/walk --out $WORK/ladder_lean${G}_v4
echo "== [lean$G] check_pen"
python $S/check_pen.py $WORK/ladder_lean${G}_v4
echo "== [lean$G] label_contacts"
python -m instinct_mj.scripts.acp.label_contacts --dataset $WORK/ladder_lean${G}_v4 --robot rp1 --overwrite 2>&1 | grep -v "Warp CUDA" | tail -14
echo "== [lean$G] DONE"

#!/bin/bash
# Re-run the steps after fix_rails (depen, check_pen, label_contacts, ladder_qa) of a v6 group from its stages (ladder_<group>_v6_stages/walk).
# usage: bash rerun_depen.sh <group>
set -e
NAME=$1
VER=${VER:-v6}
WORK=${WORK:-/data/miku/datasets/acp_rp1_work/ladder}
S=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
OUT=$WORK/ladder_${NAME}_$VER
W=$WORK/ladder_${NAME}_${VER}_stages
test ! -e $OUT || mv $OUT $OUT.old.$$
echo "== [$NAME] depen (parallel per clip)"
bash $S/depen_par.sh $W/walk $OUT
echo "== [$NAME] check_pen"
python $S/check_pen.py $OUT
echo "== [$NAME] label_contacts"
python -m instinct_mj.scripts.acp.label_contacts --dataset $OUT --robot rp1 --overwrite 2>&1 | grep -v "Warp CUDA" | tail -14
echo "== [$NAME] ladder_qa"
python $S/ladder_qa.py $OUT --frames --json $OUT/qa.json
rm -rf $OUT.old.$$
echo "== [$NAME] DONE"

#!/bin/bash
# Evaluate the ladder_v2 clip set of every group in a version (v5 = the ladder_v2 work dirs, v6 = the fix): ladder_qa, check_pen,
# mount_feasibility (+ feas_report with the legal-start rule), per-group summaries in $WORK/qa_v6/<tag>_*.
# usage: [Q=<qa dir>] [QA_ONLY=1] [HANDS=dh116s|capsule (v1-v7 data)] bash eval_set.sh <tag> <version suffix>     e.g.  bash eval_set.sh v6 v6   /   bash eval_set.sh v5 v5
set -e
TAG=$1; VER=$2
WORK=${WORK:-/data/miku/datasets/instinctmj/acp_rp1_work/ladder}
REF=${REF:-/data/miku/datasets/instinctmj/acp/acp_motions_rp1_ladder_v2}
S=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
Q=${Q:-$WORK/qa_v6}
mkdir -p $Q $Q/feas_$TAG
A=""; F=""
for G in lean20 lean25 lean30 lean35 lean40 lean25_s08 lean35_s08; do
  C=$(ls $REF/motions | grep "^ladder_top_${G}_ladder" | grep -v contacts | sed "s/^ladder_top_${G}_//; s/\.npz$//" | tr '\n' ' ')
  D=$WORK/ladder_${G}_$VER
  ( python $S/ladder_qa.py --hands ${HANDS:-dh116s} $D $C --frames --json $Q/${TAG}_$G.json --frames-dir $Q/frames_$TAG/$G > $Q/${TAG}_$G.log 2>&1 ) &
  ( python $S/check_pen.py --hands ${HANDS:-dh116s} $D $C > $Q/${TAG}_pen_$G.log 2>&1 ) &
  [ -n "$QA_ONLY" ] || ( python $S/mount_feasibility.py $D $C --out $Q/feas_$TAG/$G --pad 2.2 > $Q/feas_$TAG/$G.log 2>&1 || true ) &
  A="$A $G=$Q/${TAG}_$G.json,$Q/${TAG}_pen_$G.log"
  F="$F $G=$D:$Q/feas_$TAG/$G"
done
wait
python $S/qa_summary.py "$TAG (ladder_v2 clip set)" $A > $Q/summary_$TAG.md
[ -n "$QA_ONLY" ] && { cat $Q/summary_$TAG.md; exit 0; }
for x in $F; do
  G=${x%%=*}
  ( python $S/feas_report.py --hands ${HANDS:-dh116s} "$TAG $G" $x --json $Q/feas_${TAG}_$G.json > $Q/feas_${TAG}_$G.md 2>&1 ) &
done
wait
{ grep -h -B3 "^|---" $Q/feas_${TAG}_lean20.md | sed "s/### $TAG lean20/### $TAG (ladder_v2 clip set)/"; for G in lean20 lean25 lean30 lean35 lean40 lean25_s08 lean35_s08; do grep -h "^| $G |" $Q/feas_${TAG}_$G.md; done; } > $Q/feas_$TAG.md
cat $Q/summary_$TAG.md $Q/feas_$TAG.md

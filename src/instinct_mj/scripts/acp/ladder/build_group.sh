#!/bin/bash
# RP1 ladder dataset, one group, from the soma up_start clips to the final TerrainMotion dataset:
#   rp1_ladder_fit -> rp1_ladder_pin -> extend_climb -> top_synth -> mount_synth -> prepend_walk -> fix_rails -> depen -> check_pen
#   -> label_contacts -> ladder_qa
# usage: bash build_group.sh <name> <lean deg> [spacing scale]   e.g.  bash build_group.sh lean25 25   /  bash build_group.sh lean25_s08 25 0.8
# EXT_ARGS: extra extend_climb options (v7 lean20: --max-rot 18). EXT_FROM=<dir>: reuse that extend_climb output (e.g. a v7 stages/ext)
# instead of fit / pin / extend. TOP=synth (top_synth, reversed soma descent) | stair (v10, top_stair: synthesised stair-like step-over);
# TOP_ARGS: extra top_synth / top_stair options (v9 top_synth: --edge 0.10 --plat-shift 0.10). MOUNT=source (v6/v7) | synth (mount_synth) |
# stair (v9, mount_stair: stand still, hands, stair step onto the first rung; MOUNT_ARGS). HANDS=capsule (v1-v7, v9: the training robot
# has no hand, the wrist is attached when near a bar) | dh116s (v8): depen / check_pen / ladder_qa hand model. writes $WORK/ladder_<name>_$VER (default v6); the fit is shared ($WORK/ladder_<name>/fit, made once), the pinned clips go to
# $WORK/ladder_<name>_pin_$VER and the intermediate stages (ext / top / mount / walk) to $WORK/ladder_<name>_${VER}_stages.
set -e
NAME=$1
LEAN=$2
SCALE=${3:-1.0}
VER=${VER:-v7}
WORK=${WORK:-/data/miku/datasets/instinctmj/acp_rp1_work/ladder}
SRC=${SRC:-/data/miku/miku_lib/raw_datasets/boneseed_soma_rp1_50hz/rp1_soma_uniform_seed_nomirror_50hz/230323}
WALK=${WALK:-/data/miku/miku_lib/raw_datasets/boneseed_soma_rp1_50hz/rp1_soma_uniform_seed_nomirror_50hz}
S=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
FIT=${FIT:-$WORK/ladder_${NAME}_${VER}_fit}  # v6 used $WORK/ladder_$NAME/fit
PIN=$WORK/ladder_${NAME}_pin_$VER
OUT=$WORK/ladder_${NAME}_$VER
W=$WORK/ladder_${NAME}_${VER}_stages
CLIPS=$(ls $SRC/ladder_climbing_up_start_*.npz | grep -v R_008)
HANDS=${HANDS:-capsule}
if [ -n "$EXT_FROM" ]; then
  test ! -e $W || mv $W $W.old.$$
  mkdir -p $W
  echo "== [$NAME] extend_climb output reused: $EXT_FROM"
  cp -r $EXT_FROM $W/ext
else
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
python $S/extend_climb.py --data $PIN --out $W/ext --rungs ${RUNGS:-6} $EXT_ARGS
# clips without a whole gait cycle under the overlapping hand-offs (--grasp-settle): pinned again with --grasp-settle 0 and extended
MISS=$(python - $PIN $W/ext <<'EOF2'
import sys, yaml
from pathlib import Path
a = {Path(e["motion_file"]).stem for e in yaml.safe_load(open(Path(sys.argv[1]) / "metadata.yaml"))["motion_files"]}
b = {Path(e["motion_file"]).stem for e in yaml.safe_load(open(Path(sys.argv[2]) / "metadata.yaml"))["motion_files"]}
print(" ".join(sorted(a - b)))
EOF2
)
if [ -n "$MISS" ]; then
  echo "== [$NAME] no gait cycle with --grasp-settle 4: $MISS -> rp1_ladder_pin --grasp-settle 0 + extend_climb"
  test -e $PIN.gs0/metadata.yaml || python $S/rp1_ladder_pin.py --data $FIT --out $PIN.gs0 --grasp-settle 0 $MISS
  python $S/extend_climb.py --data $PIN.gs0 --out $W/ext_gs0 --rungs ${RUNGS:-6} $EXT_ARGS
  python - $W/ext $W/ext_gs0 <<'EOF2'
import sys, shutil, yaml
from pathlib import Path
dst, src = Path(sys.argv[1]), Path(sys.argv[2])
md, ms = yaml.safe_load(open(dst / "metadata.yaml")), yaml.safe_load(open(src / "metadata.yaml"))
have = {Path(e["motion_file"]).stem for e in md["motion_files"]}
for e in ms["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if stem in have:
        continue
    ter = ms["terrains"][e["terrain_id"]]
    for sub in ("motions", "terrains"):
        for f in (src / sub).glob(stem + ".*"):
            shutil.copy(f, dst / sub / f.name)
    md["terrains"].append(dict(ter, terrain_id=len(md["terrains"])))
    md["motion_files"].append(dict(e, terrain_id=len(md["terrains"]) - 1))
    print("  added", stem)
yaml.safe_dump(md, open(dst / "metadata.yaml", "w"), sort_keys=False)
EOF2
fi
fi
if [ "${TOP:-synth}" = stair ]; then
  echo "== [$NAME] top_stair (top platform, stepped onto like stairs: hands up the rails, rung K, platform, let go, step in) $TOP_ARGS"
  python $S/top_stair.py --data $W/ext --out $W/top --walk $WALK $TOP_ARGS
else
  echo "== [$NAME] top_synth (top platform + climbing onto it, reversed soma down_start_over / through) $TOP_ARGS"
  python $S/top_synth.py --data $W/ext --out $W/top --ref-dir $SRC $TOP_ARGS
fi
if [ "${MOUNT:-source}" = stair ]; then
  echo "== [$NAME] mount_stair (stand still, hands grab, stair step onto the first rung) $MOUNT_ARGS"
  python $S/mount_stair.py --data $W/top --out $W/mount --walk $WALK --walk-clip walk_forward_stop_003__A024 $MOUNT_ARGS
elif [ "${MOUNT:-source}" = synth ]; then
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
bash $S/depen_par.sh $W/walk $OUT --hands $HANDS $DEPEN_ARGS  # one depen.py process per clip
echo "== [$NAME] check_pen"
python $S/check_pen.py $OUT --hands $HANDS
echo "== [$NAME] label_contacts"
python -m instinct_mj.scripts.acp.label_contacts --dataset $OUT --robot rp1 --overwrite 2>&1 | grep -v "Warp CUDA" | tail -14
echo "== [$NAME] ladder_qa"
python $S/ladder_qa.py $OUT --frames --json $OUT/qa.json --hands $HANDS
echo "== [$NAME] DONE"

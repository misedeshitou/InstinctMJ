#!/bin/bash
# Finalize the v10 ladder groups (stair-like mount + step-over) without the 35 / 40 deg groups: /data/miku/datasets/instinctmj/rp1_ladder_stair_<group>
# (+ README, tar.zst, sha256) and the ACP training form /data/miku/datasets/instinctmj/acp/acp_motions_rp1_ladder_v5 (+ README, tile check, tar.zst, sha256).
# lean35 / lean35_s08 / lean40 stay in $WORK/ladder_<group>_v10 (not deleted, not part of the release). Refuses to overwrite an existing output.
# usage: bash make_ladder_v5.sh
set -e
WORK=${WORK:-/data/miku/datasets/instinctmj/acp_rp1_work/ladder}
D=/data/miku/datasets/instinctmj
S=$(cd "$(dirname "$0")" && pwd)
COMMIT=$(git -C "$S" rev-parse --short HEAD)
export CUDA_VISIBLE_DEVICES=""
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
GROUPS_IN="lean20:20:1.0 lean25:25:1.0 lean30:30:1.0 lean25_s08:25:0.8"
OUT=$D/acp/acp_motions_rp1_ladder_v5

pack() {  # <parent dir> <name>: tar.zst + sha256, verified by unpacking and diffing
  local P=$1 N=$2
  tar -C "$P" -cf - "$N" | zstd -q -f -T0 -19 -o "$P/$N.tar.zst"
  chmod 644 "$P/$N.tar.zst"
  (cd "$P" && sha256sum "$N.tar.zst" > "$N.tar.zst.sha256" && sha256sum -c --quiet "$N.tar.zst.sha256")
  local U=$(mktemp -d /tmp/miku_unpack.XXXXXX)
  zstd -dc "$P/$N.tar.zst" | tar -x -C "$U"
  diff -r "$U/$N" "$P/$N" > /dev/null
  echo "$N: OK $(du -sh $P/$N | cut -f1), tar.zst $(stat -c %s $P/$N.tar.zst) bytes, $(ls $P/$N/motions/*[0-9].npz | wc -l) clips, $(find $P/$N -type f | wc -l) files"
  rm -rf "$U"
}

for spec in $GROUPS_IN; do
  G=${spec%%:*}; rest=${spec#*:}; LEAN=${rest%%:*}; SC=${rest#*:}
  N=rp1_ladder_stair_$G
  test ! -e "$D/$N" || { echo "$D/$N exists"; exit 1; }
done
test ! -e "$OUT" || { echo "$OUT exists"; exit 1; }

SRCS=""
T=$(mktemp -d /tmp/miku_ladv5.XXXXXX)
for spec in $GROUPS_IN; do
  G=${spec%%:*}; rest=${spec#*:}; LEAN=${rest%%:*}; SC=${rest#*:}
  N=rp1_ladder_stair_$G
  mkdir "$D/$N"
  cp -a "$WORK/ladder_${G}_v10/metadata.yaml" "$WORK/ladder_${G}_v10/motions" "$WORK/ladder_${G}_v10/terrains" "$D/$N/"
  python "$S/readme_stair.py" group "$D/$N" "$G" "$LEAN" "$SC" "$COMMIT" --work "$WORK"
  pack "$D" "$N"
  python "$S/ladder_to_train.py" --data "$D/$N" --out "$T/ladder_stair_$G" --name "ladder_stair_$G" | tail -1
  SRCS="$SRCS $T/ladder_stair_$G"
done
python -m instinct_mj.scripts.acp.merge_datasets --out "$OUT" $SRCS
cp "$S/make_ladder_v5.sh" "$OUT/"
python "$S/readme_stair.py" train "$OUT" "$COMMIT" $(for s in $GROUPS_IN; do echo ${s%%:*}; done)
python -m instinct_mj.scripts.acp.check_tile_fit --dataset "$OUT" --out "$OUT/tile_fit.json" 2>&1 | grep -v Warp | tail -3
pack "$D/acp" acp_motions_rp1_ladder_v5
rm -rf "$T"
echo "FINAL_DONE"

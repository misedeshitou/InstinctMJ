#!/bin/bash
# Copy finished ladder + platform groups ($WORK/ladder_<group>_v5, README.md from readme_top.py) to /data/miku/datasets/instinctmj/rp1_ladder_top_<group>
# and pack each as rp1_ladder_top_<group>.tar.zst (+ .sha256, verified by unpacking and diffing). An existing dataset dir is moved aside
# to <name>.old.<pid> first (delete it once the new one is checked). usage: bash pack_top.sh lean20 lean25 ...
set -e
WORK=${WORK:-/data/miku/datasets/instinctmj/acp_rp1_work/ladder}
cd /data/miku/datasets/instinctmj
for G in "$@"; do
  N=rp1_ladder_top_$G
  SRC=$WORK/ladder_${G}_v5
  test -e "$SRC/README.md" || { echo "$SRC/README.md missing"; exit 1; }
  if [ -e "$N" ]; then mv "$N" "$N.old.$$"; fi
  mkdir "$N"
  cp -a "$SRC/metadata.yaml" "$SRC/README.md" "$SRC/motions" "$SRC/terrains" "$N/"
  tar -C /data/miku/datasets/instinctmj -cf - "$N" | zstd -q -f -T0 -19 -o "$N.tar.zst"
  chmod 644 "$N.tar.zst"
  sha256sum "$N.tar.zst" > "$N.tar.zst.sha256"
  sha256sum -c --quiet "$N.tar.zst.sha256"
  U=$(mktemp -d /tmp/unpack.XXXXXX)
  zstd -dc "$N.tar.zst" | tar -x -C "$U"
  diff -r "$U/$N" "$N" > /dev/null && echo "$N: OK $(du -sh $N | cut -f1), tar.zst $(stat -c %s $N.tar.zst) bytes, $(ls $N/motions/*[0-9].npz | wc -l) clips, $(find $N -type f | wc -l) files"
  mv "$U" "$U.checked"
done

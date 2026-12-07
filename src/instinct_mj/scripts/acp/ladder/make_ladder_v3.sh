#!/bin/bash
# Assemble the ACP training form of the v6 ladder groups: acp_motions_rp1_ladder_v3 (same clip set as acp_motions_rp1_ladder_v2), not packed.
# usage: [VER=v7] bash make_ladder_v3.sh [out dir]   (default /data/miku/datasets/instinctmj/acp/acp_motions_rp1_ladder_v3; refuses to overwrite)
set -e
WORK=${WORK:-/data/miku/datasets/instinctmj/acp_rp1_work/ladder}
REF=${REF:-/data/miku/datasets/instinctmj/acp/acp_motions_rp1_ladder_v2}
OUT=${1:-/data/miku/datasets/instinctmj/acp/acp_motions_rp1_ladder_v3}
S=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
source ${ENV:-$HOME/envs/instinct_mj}/bin/activate
test ! -e "$OUT" || { echo "$OUT exists"; exit 1; }
T=$(mktemp -d /tmp/lfix6_ladv3.XXXXXX)
SRCS=""
for G in lean20 lean25 lean30 lean35 lean40 lean25_s08 lean35_s08; do
  mkdir -p $T/sel_$G/motions $T/sel_$G/terrains
  python - "$WORK/ladder_${G}_${VER:-v6}" "$REF" "ladder_top_${G}_" "$T/sel_$G" <<'EOF'
import sys, yaml, os
from pathlib import Path
src, ref, pre, dst = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
want = {Path(e["motion_file"]).stem[len(pre):] for e in yaml.safe_load(open(ref / "metadata.yaml"))["motion_files"] if Path(e["motion_file"]).stem.startswith(pre)}
meta = yaml.safe_load(open(src / "metadata.yaml"))
out = {"terrains": [], "motion_files": []}
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    if stem not in want:
        continue
    ter = meta["terrains"][e["terrain_id"]]
    for f in (e["motion_file"], e["motion_file"].replace(".npz", ".contacts.npz"), e["motion_file"].replace(".npz", ".targets.npz"), ter["terrain_file"], ter["terrain_geoms"]):
        if (src / f).exists() and not (dst / f).exists():
            os.symlink(src / f, dst / f)
    out["terrains"].append(dict(ter, terrain_id=len(out["terrains"])))
    out["motion_files"].append(dict(e, terrain_id=len(out["terrains"]) - 1))
missing = want - {Path(e["motion_file"]).stem for e in out["motion_files"]}
yaml.safe_dump(out, open(dst / "metadata.yaml", "w"), sort_keys=False)
print(f"{pre}: {len(out['motion_files'])} clips (ladder_v2 has {len(want)}){'; MISSING ' + str(sorted(missing)) if missing else ''}")
EOF
  python $S/ladder_to_train.py --data $T/sel_$G --out $T/ladder_top_$G --name ladder_top_$G | tail -1
  SRCS="$SRCS $T/ladder_top_$G"
done
python -m instinct_mj.scripts.acp.merge_datasets --out "$OUT" $SRCS
echo "$OUT: $(ls $OUT/motions/*[0-9].npz | wc -l) clips"

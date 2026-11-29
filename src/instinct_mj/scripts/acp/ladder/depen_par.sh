#!/bin/bash
# depen.py over every clip of a dataset in parallel (one process per clip, then the parts are joined into one dataset).
# usage: bash depen_par.sh <data dir> <out dir> [extra depen.py args]
set -e
DATA=$1; OUT=$2; shift 2
S=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2}
P=$OUT.parts
rm -rf $P && mkdir -p $P
STEMS=$(python -c "import yaml,sys;from pathlib import Path;print(' '.join(Path(e['motion_file']).stem for e in yaml.safe_load(open(sys.argv[1]))['motion_files']))" $DATA/metadata.yaml)
for c in $STEMS; do
  python $S/depen.py --data $DATA --out $P/$c "$@" $c > $P/$c.log 2>&1 &
done
wait
mkdir -p $OUT/motions $OUT/terrains
python - $DATA $P $OUT <<'EOF'
import sys, shutil, yaml
from pathlib import Path
data, parts, out = (Path(x) for x in sys.argv[1:4])
meta = yaml.safe_load(open(data / "metadata.yaml"))
res = {"terrains": [], "motion_files": []}
for e in meta["motion_files"]:
    stem = Path(e["motion_file"]).stem
    p = parts / stem
    if not (p / "motions" / f"{stem}.npz").exists():
        print(f"{stem}: no depen output"); continue
    for sub in ("motions", "terrains"):
        for f in (p / sub).iterdir():
            shutil.copy(f, out / sub / f.name)
    ter = meta["terrains"][e["terrain_id"]]
    res["terrains"].append(dict(ter, terrain_id=len(res["terrains"])))
    res["motion_files"].append(dict(e, terrain_id=len(res["terrains"]) - 1))
yaml.safe_dump(res, open(out / "metadata.yaml", "w"), sort_keys=False)
EOF
for c in $STEMS; do grep -v "Warp" $P/$c.log | tail -1; done
rm -rf $P

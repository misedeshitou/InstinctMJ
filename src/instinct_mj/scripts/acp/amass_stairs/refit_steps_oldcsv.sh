#!/bin/bash
# amass_stairs_oldcsv: step tops -> the old CSV feet (fix_step_heights.py), then rebuild rp1_raw (r2r_to_acp + label_contacts) and re-measure.
# CPU only. Backup of the previous geoms / rp1_raw: <work>/backup_tallsteps_20261128.
set -eo pipefail
W=${1:-/data/miku/datasets/instinctmj/acp_rp1_work/amass_stairs_oldcsv}; IMJ=${IMJ:-$HOME/InstinctMJ-scan-soft}; S=${S:-$(dirname $(readlink -f $0))}
source ~/envs/instinct_mj/bin/activate
export PYTHONPATH=$IMJ/src CUDA_VISIBLE_DEVICES=""
cd $S
rm -rf $W/geoms && cp -a $W/backup_tallsteps_20261128/geoms $W/geoms  # always start from the original boxes
python fix_step_heights.py $W --report $W/reports/step_heights.json 2>&1 | grep -v -i warp > $W/reports/step_heights.txt
cd $IMJ
pairs=(); for d in $W/csv/*/; do n=$(basename $d); pairs+=("$n=$n"); done
rm -rf $W/rp1_raw
python -m instinct_mj.scripts.acp.r2r_to_acp --r2r-out $W/csv --geoms $W/geoms --clip-terrain "${pairs[@]}" --out $W/rp1_raw > $W/reports/r2r_to_acp.txt 2>&1
python -m instinct_mj.scripts.acp.label_contacts --dataset $W/rp1_raw --robot rp1 2>&1 | grep -v Warp | tail -4
cd $S
python measure_gap.py $W/rp1_raw "" --json $W/reports/gap_after.json 2>&1 | grep -v -i warp > $W/reports/gap_after.txt
echo REFIT_DONE

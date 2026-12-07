#!/bin/bash
# amass_stairs_oldcsv -> real staircases (build_staircase.py on the height-corrected boxes), clips rotated so the stairs are axis-aligned.
# Writes <work>/{geoms_stairs,csv_stairs,rp1_stairs}; rp1_stairs = r2r_to_acp + label_contacts (no leg_ik_fix). CPU only.
set -eo pipefail
W=${1:-/data/miku/datasets/instinctmj/acp_rp1_work/amass_stairs_oldcsv}; IMJ=${IMJ:-$HOME/InstinctMJ-scan-soft}; S=${S:-$(dirname $(readlink -f $0))}
B=$W/backup_refit_heights_20261128
source ~/envs/instinct_mj/bin/activate
export PYTHONPATH=$IMJ/src CUDA_VISIBLE_DEVICES=""
rm -rf $W/geoms_stairs $W/csv_stairs $W/rp1_stairs $W/reports/stairs_*
cd $S
python build_staircase.py $W --src-geoms $B/geoms --out-geoms $W/geoms_stairs --out-csv $W/csv_stairs --report $W/reports/stairs_build.json 2>&1 | grep -v -i warp > $W/reports/stairs_build.txt
cd $IMJ
pairs=(); for d in $W/csv_stairs/*/; do n=$(basename $d); [ -f $W/geoms_stairs/$n.geoms.yaml ] && pairs+=("$n=$n"); done
python -m instinct_mj.scripts.acp.r2r_to_acp --r2r-out $W/csv_stairs --geoms $W/geoms_stairs --clip-terrain "${pairs[@]}" --out $W/rp1_stairs > $W/reports/stairs_r2r_to_acp.txt 2>&1
python -m instinct_mj.scripts.acp.label_contacts --dataset $W/rp1_stairs --robot rp1 2>&1 | grep -v Warp | tail -4
cd $S
python measure_gap.py $W/rp1_stairs "" --json $W/reports/stairs_gap.json 2>&1 | grep -v -i warp > $W/reports/stairs_gap.txt
echo STAIRS_DONE

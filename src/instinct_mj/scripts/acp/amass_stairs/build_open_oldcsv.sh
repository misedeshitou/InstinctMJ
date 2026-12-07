#!/bin/bash
# amass_stairs_oldcsv staircase -> open treads (make_open_treads.py, 4 cm slabs, no risers): <work>/{geoms_open,rp1_open}. CPU only.
# Same clips / rotation as rp1_stairs (csv_stairs). r2r_to_acp + label_contacts + measure_gap; no leg_ik_fix.
set -eo pipefail
W=${1:-/data/miku/datasets/instinctmj/acp_rp1_work/amass_stairs_oldcsv}; IMJ=${IMJ:-$HOME/InstinctMJ-scan-soft}; S=${S:-$(dirname $(readlink -f $0))}
source ~/envs/instinct_mj/bin/activate
export PYTHONPATH=$IMJ/src CUDA_VISIBLE_DEVICES=""
rm -rf $W/geoms_open $W/rp1_open $W/reports/open_*
python $S/make_open_treads.py $W/geoms_stairs $W/geoms_open --thick ${THICK:-0.04}
cd $IMJ
pairs=(); for f in $W/geoms_open/*.geoms.yaml; do n=$(basename $f .geoms.yaml); pairs+=("$n=$n"); done
python -m instinct_mj.scripts.acp.r2r_to_acp --r2r-out $W/csv_stairs --geoms $W/geoms_open --clip-terrain "${pairs[@]}" --out $W/rp1_open > $W/reports/open_r2r_to_acp.txt 2>&1
echo R2R_DONE
python -m instinct_mj.scripts.acp.label_contacts --dataset $W/rp1_open --robot rp1 2>&1 | grep -v Warp | tail -4
cd $S
python measure_gap.py $W/rp1_open "" --json $W/reports/open_gap.json 2>&1 | grep -v -i warp > $W/reports/open_gap.txt
echo OPEN_DONE

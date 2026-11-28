# AMASS KIT stairs -> RP1 open-tread staircases (`acp_motions_rp1_amass_stairs_v2`)

Scripts of the dataset `acp_motions_rp1_amass_stairs_v2` (its README has the numbers). Run from this directory (the scripts import
their siblings), env `~/envs/instinct_mj`, `PYTHONPATH=<InstinctMJ>/src`. Everything is CPU except the renders (offline EGL, one GPU).
Work dir: `/data/miku/datasets/acp_rp1_work/amass_stairs_oldcsv` (5090D-3).

| step | script | what |
|---|---|---|
| 1 | `prep_amass_stairs_from_old_csv.py` (+ `stones.py`) | old flat-floor RP1 CSVs + the terrain mesh of the interaction-mesh run -> `csv/`, `geoms/<clip>_raw.stl` (then `stl_to_box_geoms`, `r2r_to_acp`) |
| 2 | `fix_step_heights.py` (`refit_steps_oldcsv.sh`) | step tops -> the heights the stance feet of the old CSV stand at (median per step box; floor = lowest stance cluster) |
| 3 | `build_staircase.py` (`build_stairs_oldcsv.sh`) | per-foothold boxes -> one full-width box per step: climbing direction from a plane fit, clip rotated so it is an axis, risers halfway between tread centres, top landing past the farthest foot, skipped steps filled |
| 4 | `make_open_treads.py` (`build_open_oldcsv.sh`) | every step -> a 4 cm slab under its tread (no risers): toes / shins under the next tread no longer hit a riser |
| 5 | `open_to_train.py` | training layout: floor top at z = 0 (tile floor), base path centred, `group`; clips of the exclude list left out; then `label_contacts --robot rp1` |
| check | `measure_gap.py` | per clip: stance-sole gap to floor / steps, worst body penetration (`mj_geomDistance`, acp_rp1 collision geoms) |
| view | `render_stairs.py`, `render_pen.py` (`render_stairs.sh <GPU> <clips>`; `R=render_pen.py DS=rp1_open`) | oblique side view across the stairs; penetration markers + worst-frame close-up |

`leg_ik_fix` is not run (user decision, 2026-11-28).

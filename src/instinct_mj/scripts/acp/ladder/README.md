# RP1 ladder climbing reference motions

Scripts that build the RP1 ladder datasets (5090D-4 `/data/miku/datasets`, one README per dataset):

- `rp1_ladder_top_<group>` (2026-11-29, current): walk to the ladder, mount, climb, step over onto a platform at the ladder top and stand up.
  Groups `lean20 / lean25 / lean30 / lean35 / lean40` (ladder ~69 / 65 / 60 / 55 / 50 deg) and `lean25_s08 / lean35_s08` (rungs 0.8x as far apart).
- `rp1_ladder_lean{20,25,30,35}` (2026-11-28, older): the same without the platform; their ACP training form is `acp_motions_rp1_ladder_v1`.

Source: the soma_uniform `ladder_climbing_up_start_*` clips retargeted to RP1 (`rp1_soma_uniform_seed_nomirror_50hz/230323`), the reversed
`ladder_climbing_down_start_{over,through}_*` clips of the same set (stepping over onto the platform) and the walk `220713/walk_forward_stop_003__A024`.

| step | script | what |
|---|---|---|
| 1 | `rp1_ladder_fit.py --lean <deg> [--spacing-scale s]` | fit a ladder (rung spacing / phase, rung line, rails) to the clip's static hand / foot contacts; centre it on the pelvis; lean the clip + ladder back (ramped from upright before the climb); `--spacing-scale` compresses the pelvis rise -> denser rungs |
| 2 | `rp1_ladder_pin.py` | contact schedule: >= 1 hand and >= 1 foot on a rung every frame, hands only on the inner side, min-jerk reaches between rungs; whole-body IK |
| 3 | `extend_climb.py --rungs 6` | repeat one whole gait cycle (all four limbs in the same state, k rungs higher) to climb more rungs; seams blended and re-pinned; more rungs added |
| 4 | `top_synth.py` | top platform + stepping over onto it, from a reversed down_start_over / through clip: splice at a frame where all limbs are in the same state, the reference mapped onto the leaned ladder (stretched to its rung spacing) and turned back upright over the step-over; explicit edge-clearing swing of a foot stepping up; the top part (+ 0.4 s before the splice) solved as one trajectory (Gauss-Newton over all frames with an acceleration penalty), soft joint limits, feet on the platform level with a fixed yaw |
| 5 | `mount_synth.py` | re-synthesise the mount: one foot onto the first rung, both hands grab while the body tilts, the other foot leaves the floor |
| 6 | `prepend_walk.py --walk-cut 92:153` | prepend the real walk (shortened at a matching gait phase), foot de-slide |
| 7 | `fix_rails.py` | rebuild the rails parallel to the rungs |
| 8 | `depen.py` | remove body-vs-ladder / platform penetration (legs take the correction, pins kept; hands / feet kept out of the platform); last pass re-solves windows with an acceleration spike as one trajectory |
| 9 | `label_contacts --robot rp1` | ACP contact labels |
| train | `ladder_to_train.py` | rigid transform to the ACP tile layout (walk along +x, centred, tile floor), clip names prefixed with the group; then `merge_datasets` |

`build_group.sh <group> <lean deg> [spacing scale]` runs steps 1-9 for one group (`$WORK/ladder_<group>_v5`); `readme_top.py` writes a
group's README from its data; `pack_top.sh` copies the groups to `/data/miku/datasets/rp1_ladder_top_<group>` and packs them.

Checks: `check_pen.py` (penetration by `mj_geomDistance`, body / hands-feet / platform), `foot_plat_diag.py` (feet vs the platform around the
landing), `pin_frames.py` (frame runs of hold errors), `top_smooth_diag.py` (pelvis speed / acceleration / jerk, joint speed), `spike_dbg.py`
(target steps around pelvis spikes), `group_summary.sh` (one line per clip), `check_inner.py`, `phase_split.py`, `readme_check.py`,
`seam_check.py`; `render_robot.py` / `render_sel.sh` render clips (MuJoCo EGL; pin `CUDA_VISIBLE_DEVICES`).

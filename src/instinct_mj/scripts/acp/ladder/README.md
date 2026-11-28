# RP1 ladder climbing reference motions

Scripts that build the RP1 ladder datasets `rp1_ladder_lean{20,25,30,35}` (5090D-4 `/data/miku/datasets`, one README per dataset) and their ACP
training form `acp_motions_rp1_ladder_v1`. Source: the soma_uniform `ladder_climbing_up_start_*` clips retargeted to RP1
(`rp1_soma_uniform_seed_nomirror_50hz/230323`) and the walk `220713/walk_forward_stop_003__A024`.

| step | script | what |
|---|---|---|
| 1 | `rp1_ladder_fit.py --lean <deg>` | fit a ladder (rung spacing / phase, rung line, rails) to the clip's static hand / foot contacts; centre it on the pelvis; lean the clip + ladder back (ramped from upright before the climb) |
| 2 | `rp1_ladder_pin.py` | contact schedule: >= 1 hand and >= 1 foot on a rung every frame, hands only on the inner side, min-jerk reaches between rungs; whole-body IK |
| 3 | `extend_climb.py --rungs 6` | repeat one whole gait cycle (all four limbs in the same state, k rungs higher) to climb more rungs; seams blended and re-pinned; more rungs added |
| 4 | `mount_synth.py` | re-synthesise the mount: one foot onto the first rung, both hands grab while the body tilts, the other foot leaves the floor |
| 5 | `prepend_walk.py --walk-cut 92:153` | prepend the real walk (shortened at a matching gait phase), foot de-slide |
| 6 | `fix_rails.py` | rebuild the rails parallel to the rungs |
| 7 | `depen.py` | remove body-vs-ladder penetration (legs take the correction, pins kept; IK branch flips and pelvis spikes smoothed) |
| 8 | `label_contacts --robot rp1` | ACP contact labels |
| train | `ladder_to_train.py` | rigid transform to the ACP tile layout (walk along +x, centred, tile floor), clip names prefixed with the group; then `merge_datasets` |

`build_group.sh <lean>` runs steps 3-8 for one group. Checks: `check_pen.py` (penetration by `mj_geomDistance`), `check_inner.py`
(hands on the inner side), `phase_split.py` (walk / mount / climb time), `readme_check.py` (pin error, joint speed, contacts),
`seam_check.py` (root continuity); `render_robot.py` renders a clip (MuJoCo EGL; pin `CUDA_VISIBLE_DEVICES`).

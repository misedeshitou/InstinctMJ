"""ACP tracking task on RoboParty RP1 (24 DoF): the G1 task (``config/g1/acp_tracking_cfg.py``) with the RP1 robot, its link names
(``rl/acp/robot_profile.RP1``) and its limits. The MDP (``acp_env_cfg.make_*``) is unchanged; ``apply_rp1_terms`` only renames the robot-specific
bodies / joints of its terms."""

import os
from copy import deepcopy
from dataclasses import dataclass, field

from mjlab.actuator import ActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.managers import SceneEntityCfg
from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.tasks.acp.acp_env_cfg as acp_cfg
import instinct_mj.tasks.acp.scene_cfg as scene_cfg
from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec, write_acp_rp1_mjcf
from instinct_mj.motion_reference.motion_reference_cfg import MotionReferenceManagerCfg
from instinct_mj.rl.acp.robot_profile import RP1
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import TerrainMotionCfg as _G1TerrainMotionCfg
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import _pd, _set_motion_terrain
from instinct_mj.tasks.acp.grasp import FingerGraspCfg, GraspCfg, PolicyGraspCfg, apply_finger_grasp, apply_policy_grasp
from instinct_mj.tasks.acp.robot_limits import ACP_RP1_JOINT_VELOCITY_LIMITS

# NOTE: Change this if your local RP1 ACP motion dataset lives elsewhere. Same layout as the G1 dataset (``metadata.yaml``, the motion npz files in
# the RP1 joint names and their ``<stem>.contacts.npz`` sidecars labelled on the RP1 collision geometry, the terrains).
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v4 (scripts/acp/merge_datasets.py --weights, 1318 clips): the sources of ..._v3
# below with ladder_v1 replaced by ladder_v2 (43 clips: the climb ends stepping over onto a platform at the ladder top and standing up;
# ladders leaned to ~69 / 65 / 60 / 55 / 50 deg, two groups with 0.8x rung spacing; groups ladder_top_lean20 / 25 / 30 / 35 / 40 /
# lean25_s08 / lean35_s08; scripts/acp/ladder, README.md there and of the folder). Same ratios and shares as v3 (ladder 15.2 %), clip weights
# ratio / 6.6 * 1318 / (clips of the source): amass_stairs 0.776599, LAFAN 0.337706, box50 1.051037, stepstones 4.992424, stairs 1.762032,
# beam 4.111408, ladder 4.644116, parkour 8.320707.
# The previous set parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v3 (scripts/acp/merge_datasets.py --weights, 1307 clips, 247 min, longest clip
# 26.7 s: the clips and terrains of ..._amassstairs_v2 with lafan_v2 replaced by its split lafan_v3, so that Stage 3, whose 120 s episode must
# hold the whole clip (``require_full_clip``), can be built). Sampling share from the ratio amass_stairs : LAFAN : box50 : stepstones : stairs :
# beam : ladder : parkour = 0.7 : 1.5 : 0.4 : 1 : 0.3 : 0.7 : 1 : 1 (sum 6.6): amass_stairs 10.6 %, LAFAN 22.7 %, box50 6.1 %,
# stepstones 15.2 %, stairs 4.5 %, beam 10.6 %, ladder 15.2 %, parkour 15.2 %. Every clip of a source has the weight
# ratio / 6.6 * 1307 / (clips of the source), i.e. the mean clip weight is 1: amass_stairs 0.770118 (180 clips), LAFAN 0.334888 (887),
# box50 1.042265 (76), stepstones 4.950758 (40), stairs 1.747326 (34), beam 4.077094 (34), ladder 6.188447 (32), parkour 8.251263 (24):
# 24 clips of parkour_v1, the box vaults low / mid (PKO001 / PKO002) of hhtools_parkour_mocap retargeted human -> RP1 with hhtools meshmimic
# (interaction mesh) and leg / arm IK repaired, 76 clips of box50_v1, the BONES-SEED step up / down a ~50 cm box clips of the PartyMimic RP1
# library with the box recovered from the motion (scripts/acp/partymimic_to_acp.py; README.md of the folder), 34 clips of stairs_v1, BONES-SEED
# walk / jog up and down a staircase (soma GMR library, staircase fitted to the feet by I-supermimic stairs_terrain.py), 40 clips of
# stepstones_v1, AMASS EKUT / KIT "stepping stones" balance-walking clips, retargeted onto stones rebuilt from the footholds of the human and
# boxed by scripts/acp/stl_to_box_geoms.py (6-13 boxes + floor slab per clip), and 887 clips of lafan_v3, the 52 any4hdmi RP1 24-DoF LAFAN takes
# of lafan_v2 (one flat floor, root z from the stance feet; fallAndGetUp lifted by scripts/acp/lift_core.py and leg / arm IK repaired by
# leg_ik_fix.py; ground / pushAndFall and the takes with > 5 % of the frames 5 cm below the floor left out; README.md of lafan_v2) cut by
# scripts/acp/split_lafan.py into clips of 4.9-26.7 s (median 13.6 s; 8-15 s preferred, at most 20 s; cut at still double-stance frames where a
# window has one, else at the slowest pelvis; the fallAndGetUp takes only inside upright double-stance stances, so every fall -> get-up stays in
# one clip, the two clips > 20 s are of them), the clips tile the takes (nothing dropped), each moved in xy to the tile centre (SEGMENTS.tsv of
# the folder: take, frame range, shift), and 32
# clips of ladder_v1, soma_uniform ladder climbing retargeted to RP1 on ladders leaned back to ~69 / 65 / 60 / 55 deg (groups ladder_lean20 /
# 25 / 30 / 35): walk ~1.5 m to the ladder, one foot onto the first rung, both hands grab, the other foot leaves the floor, climb ~10 rungs
# (scripts/acp/ladder, README.md there and of the folder), and 34 clips of beam_v2, AMASS KIT straight walks over a 0.10 m balance beam
# (G1 batch acp_beam_batch_v1 -> RP1 by hhtools R2R; the user-approved acp_beam_rp1_batch_v1) with the walk onto and off the beam added by
# scripts/acp/beam_onoff.py: an RP1 soma floor walk up to the beam (motion-matched seam), the KIT clip from its first step on the beam to its
# last step onto the floor, a soma walk away; per-clip terrain of floor / beam over a 1.5 m pit / floor, flush; both ankles pulled onto the
# beam centreline on the beam by narrow_stance.py (README.md of the folder), and 180 clips of amass_stairs_v2, AMASS KIT
# up / down stair takes (the old flat-floor hhtools RP1 retarget, unchanged) on rebuilt open staircases: step heights fitted to the stance
# feet, full-width 4 cm treads without risers, clip rotated so the stairs climb along an axis; 15 of the 195 takes left out (knee / shin > 5 cm
# into a tread, or no step found) (scripts/acp/amass_stairs, README.md and EXCLUDED.txt of the folder).
# getup_v1 (BONES-SEED getting up from lying, 8 clips) and amass_stairs_v1 (the shelved interaction-mesh version of the AMASS stairs)
# are kept as their own folders but not trained on. The earlier sets
# ``acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v2`` (the same shares with the whole takes of lafan_v2, 472 clips,
# up to 306 s, which Stage 3 rejects),
# ``acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v1`` (the clips of ..._v2; every non-LAFAN clip weight 1, LAFAN
# 3.461538: amass_stairs 30.0 %, LAFAN 30 %, box50 12.7 %, stepstones 6.7 %, stairs 5.7 %, beam 5.7 %, ladder 5.3 %, parkour 4.0 %),
# ``acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_v2`` (without amass_stairs_v2),
# ``acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_v1`` (beam_v1: the beam clips alone, starting / ending on the beam),
# ``acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_v1``, ``acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_v1``,
# ``acp_motions_rp1_parkour_box50_stairs_stepstones_getup_v1``,
# ``acp_motions_rp1_parkour_box50_v1``, ``acp_motions_rp1_parkour_box50_stairs_v1``,
# ``acp_motions_rp1_parkour_box50_stairs_stepstones_v1`` and ``acp_motions_rp1_50hz`` are kept but not trained on.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v8 (finalized 2026-11-30, trained on until v10; README.md of the folder): the sources of
# ..._v4 above with every source that had start-glitch / velocity-spike frames replaced by its repaired version (stepstones_v1 -> v4, parkour_v1
# -> v3, box50_v1 -> v2, beam_v2 -> v3, amass_stairs_v2 -> v3; ladder_v2 unchanged throughout), and the LAFAN takes ``obstacles*`` / ``dance1*`` /
# ``dance2*`` / ``fight1*`` / ``fightAndSports1*`` dropped (user decision 2026-11-30: no added obstacles for LAFAN, and no dance / fight motions;
# 361 of the 887 LAFAN clips removed, 526 left, EXCLUDED.txt of the folder). ``merge_datasets --exclude`` keeps the LAFAN source's total weight
# (remaining clip weights x 1.686312), so every source keeps its v4 share. 957 clips, 521410 frames at 50 Hz (173.8 min), longest clip 26.7 s.
# The ladder reference motion's hand IK is still pinned to the 24-DoF wrist capsule, not the DH116S grip centre (``tasks/acp/grasp.py``
# ``FingerGraspCfg.trigger_dist``): not something this dataset version fixes.
# The previous set ``acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v4`` (1318 clips, with the v1/v2/v3-vintage
# unrepaired stepstones / parkour / box50 / beam / amass_stairs and the full 887-clip LAFAN including dance / fight / obstacles) is kept but not
# trained on; v5 / v6 / v7 were its intermediate, unfinalized repair steps (FIX_NOTES.md of each), not trained on either.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v10 (finalized 2026-12-01, trained on until v11; README.md of the folder): v8 with (v9, user
# decision 2026-11-30) LAFAN cut down to walk1-4 (also ``aiming*`` / ``run*`` / ``fallAndGetUp*`` / ``sprint*`` / ``jumps*`` / ``pushAndStumble*`` /
# ``multipleActions*`` dropped: 180 of the 887 LAFAN clips left, EXCLUDED.txt; LAFAN keeps its 22.7 % share) and (v10, user decision 2026-11-30 /
# 12-01) the beam source beam_v3 (KIT flat straight walks narrowed onto a 0.10 m beam) replaced by beam_mocap_v1: 41 clips (5.0 min) of real
# balance-beam mocap (AMASS KIT ``balance_on_beam`` / ``go_over_beam``), the raw hhtools Newton-IK RP1 retarget without IK repair, on a beam
# rebuilt from the RP1 footholds (scripts/acp/beam_mocap.py --width 0.25): 0.25 m wide (hhtools keeps the RP1 feet ~10-12 cm apart where the
# human walks heel-to-toe; the 53 other clips need up to 0.30 m and are kept in beam_mocap_wide_v1, not trained on), top 4-8 cm above the
# floor, floor before / after, a 1.5 m pit along it. Per-clip beam weight 3.409460, so the beam keeps its 10.6 % share; every other source as
# v8. 618 clips. v9 was the unfinalized intermediate step, not trained on.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v11 (finalized 2026-12-01, trained on until v13; README.md of the folder): v10 with the
# stepping-stone source stepstones_v4 (v1 = leg_ik_fix, then start fix and IK glitch repair) replaced by stepstones_v7 (user decision
# 2026-12-01): the raw hhtools interaction-mesh retarget with NO IK repair at all, only the frame jumps interpolated (100 Hz despike, then
# ``repair_glitch_frames --no-ik`` at 50 Hz), on the unchanged terrains of v4 (scripts/acp/stepstones_raw_to_acp.py); 37 clips (11 of the 48
# retargeted clips left out by the user after the video check: joint steps of 6-16 deg per frame, and the 5 that v1 left out too). Per-clip
# weight 40 * 4.992424 / 37 = 5.397215, so the stepping stones keep their 15.2 % share; every other source, weight, LAFAN exclusion and
# held-out take as v10. 615 clips.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v13 (finalized 2026-12-01, trained on until v14, README.md of the folder): v11 with the
# stepping-stone terrains rebuilt (user decision 2026-12-01), the motions unchanged: stepstones_v7 -> stepstones_v10 = a pit between the stones
# like the beam (start / end platform at the old ground height, a 1.5 m pit, every stone a column from the pit floor to its old top;
# scripts/acp/stepstones_pit.py, = stepstones_v8) and every stone grown to at least two RP1 feet (target 0.25 x 0.18 m, area >= 0.0368 m2)
# with >= 0.20 m between stones, cut back wherever the reference would enter it (scripts/acp/stepstones_grow.py). Same 37 clips and weights,
# every other source, weight, LAFAN exclusion and held-out take as v11. 615 clips. v12 (pit, stones not grown) was not trained on.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v14 (finalized 2026-12-02, trained on until v15, README.md of the folder): v13 with the
# ladder source ladder_v2 replaced by ladder_v5 (v10 pipeline: stair-like mount and step-over, lean 20 / 25 / 30 deg, 28 clips; same 15.2 % share). 600 clips.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v15 (finalized 2026-12-02, trained on until v16, README.md of the folder): v14 without 5 LAFAN clips
# (user decision 2026-12-02 after the penetration videos): the kneeling / crawling and deep-crouch walking segments walk2_subject3_seg14 / seg15 and
# walk3_subject3_seg15 / 16 / 17, whose knees / shins sit 5 - 13 cm inside the floor in 66 - 100 % of their frames. LAFAN keeps its 22.7 % share
# (merge_datasets --exclude). 595 clips.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v16 (finalized 2026-12-02, trained on until v18, README.md of the folder): v15 with the stairs_v1
# per-clip weight halved, 1.762032 -> 0.881016 (share 4.5 % -> 2.3 %; user decision 2026-12-02): its regular staircases have 17.4 / 18.8 cm treads
# under the 23 cm RP1 sole, a median 72 % of the sole on the step in the reference (heel off on every up-stairs stance, toe off on every
# down-stairs one; amass_stairs_v3: 92 %). Same clips, terrains, other weights, LAFAN exclusion and held-out takes as v15. 595 clips.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v18 (2026-12-03, trained on until v19, build_v18.sh of the folder): v16 with the stepping
# stones over a shallow pit (user request 2026-12-03): stepstones_v10 -> stepstones_v13 = the pit floor 0.15 m below the platform top instead
# of 1.5 m, the platforms and stone columns standing on it, every footprint and top unchanged (scripts/acp/stepstones_shallow_pit.py; the
# reference stays >= 0.134 m above the new floor). A foot that misses a stone lands 0.17 - 0.28 m below the stone tops (stones 0.02 - 0.13 m
# above the platforms) instead of falling 1.5 m. Same clips, motions, weights, LAFAN exclusion and held-out takes as v16, only the 37
# stepping-stone terrains differ. 595 clips. v17 (Mixamo ladder) was not trained on.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v19 (2026-12-03, trained on until v20, build_v19.sh of the folder): v18 with the vault source
# vault_yzq_full_v1 added (user request 2026-12-03): 41 whole clips of yzq's PartyMimic RP1 retarget of the hhtools parkour mocap over a
# rectangular box, PKO002 / PKO003 / PKO014 = 0.49 / 0.64 / 0.77 m (12 / 17 / 12 clips): 7 two-hand vaults with no foot on the box, 6 one-hand,
# 14 hand + foot on the box, 7 step-on-step-off, 7 dive vaults (scripts/acp/parkour_lib_to_pm.py --fit-boxes, e32fef8: one box fitted to the
# height field, 120 -> 50 Hz, travel along +x; README.md of the source). NOT repaired: penetration while over the box (mostly 5 - 30 cm, up to
# 48 cm in pko014_10 / 11) and velocity spikes (fix_start_glitch check: 37 / 41 clips with an ankle / pelvis spike, up to 6.2 / 3.5 m/s).
# The vault source has the total weight of parkour_v3 (per clip 24 x 8.320707 / 41 = 4.870658): every share x 6.6 / 7.6, vault 13.4 %; every v18
# clip, weight, LAFAN exclusion and held-out take unchanged, the vault clips all train. 636 clips.
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v20 (2026-12-03, not trained on, build_v20.sh of the folder): v19 with yzq's groups
# "climb" and "vault" of his PartyMimic Stage 1 library rp1_paper_v1_ladder60x6_stk4 (4090-16; user request 2026-12-03), converted by
# scripts/acp/partymimic_to_acp.py --terrain-json --centre path (boxes from his terrain.json; boxes not at 0 / 90 deg to the first one keep
# their quat): climb_yzq_v1 = 174 clips (or_climb 53, PHP highclimb 40 / lowclimb 40: both hands on a 0.6 - 0.76 m box, up onto it, along
# and down again; PARC teaser / boxes / climbing_up_down_terrain 37, PKO 3, PHP loco 1), vault_yzq_stk4_v1 = 40 clips (PARC reverse / dash /
# speed vault 27, PKO001 / 002 / 007 / 008 / 014 13). Penetration into the boxes <= 7.8 cm; velocity spikes not repaired (ankle <= 3.8,
# pelvis <= 1.6 m/s). Each new source has one share = the total weight of parkour_v3 (10.6 % each); every v19 clip, weight, LAFAN
# exclusion and held-out take unchanged, the new clips all train. 850 clips (train 766 / holdout 84).
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v21 (2026-12-03, not trained on, build_v21.sh of the folder): v20 without vault_yzq_full_v1,
# the source weights set from target TIME shares of the train split (user request 2026-12-03; time share = total weight x mean train clip
# duration, a sampled clip plays to its end): stepstones 12 %, ladder 10 %, beam 8 %, LAFAN 15 %, vault_yzq_stk4 10 %; climb_yzq / parkour_v3 /
# amass_stairs / box50 / stairs_v1 share the other 45 % in their v20 ratios (18.4 / 14.5 / 7.1 / 4.0 / 0.9 %). Clips, LAFAN exclusion and
# held-out takes as v20. 809 clips (train 725 / holdout 84).
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v22 (2026-12-03, not trained on, build_v22.sh of the folder): the clips of v21, new target
# TIME shares of the train split (user request 2026-12-03): LAFAN 15, stepstones 12, ladder 12, climb_yzq 12, parkour_v3 12, amass_stairs 10,
# vault_yzq_stk4 10, beam 8 %; box50 / stairs_v1 share the other 9 % in their v20 ratio (7.3 / 1.7 %). 809 clips (train 725 / holdout 84).
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v23 (2026-12-03, build_v23.sh of the folder): the clips of v21, target
# TIME shares of the train split (user request 2026-12-03): LAFAN 15, ladder 13.4, amass_stairs 13.1, stepstones 12, climb_yzq 12, parkour_v3 12,
# vault_yzq_stk4 10, beam 8 %; box50 / stairs_v1 share the other 4.5 % in their v20 ratio (3.7 / 0.8 %). 809 clips (train 725 / holdout 84).
#
# parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v24 (current, 2026-12-04, build_v24.sh of the folder, derived from v23 with motions /
# terrains symlinked to it): v23 without the 89 climb_yzq clips php_highclimb / php_lowclimb / climbing_up_down (user request 2026-12-04); their
# time share (6.6 %) goes to ladder (clip weights x1.49), every other clip keeps its v23 weight. Time shares (weight x duration, the sampler prior
# with return_clip_weights_by_time): ladder 20.1, LAFAN 15, amass_stairs 12.9, stepstones 12.2, parkour_v3 11.9, vault 10, beam 7.9, climb_yzq 5.4,
# box50 3.7, stairs_v1 0.8 %. 720 clips, no train / holdout split.
MOTION_FOLDER = "~/Datasets/acp/acp_motions_rp1_parkour_box50_stairs_stepstones_lafan_ladder_beam_amassstairs_v24"


def motion_folder() -> str:
    """The motion dataset of the task: ``ACP_DATASET`` if set (for this process only, e.g. a split of ``scripts/acp/split_holdout.py``),
    else ``MOTION_FOLDER``. Read when the config is built (the module-level ``motion_reference_cfg`` at import)."""
    return os.path.expanduser(os.environ.get("ACP_DATASET") or MOTION_FOLDER)


def rp1_grasp_cfg() -> GraspCfg | None:
    """The hand grasp of the ladder clips, ``ACP_GRASP`` (for this process only; read when the config is built; Stage 1, Stage 2 and Stage 3 all build
    their grasp here). Default ``policy`` (since 2026-12-04): the policy closes / opens each hand itself (``grasp.PolicyGraspCfg``: two more actions, the
    observation ``grip_state``, the reward ``track_grasp``; the hold follows the geometry, not the reference label; a checkpoint of the 24-action
    policy does not load into it);
    ``finger``: the DH116S hands welded to the wrists, closing on the bar on contact, opening with the reference (``grasp.FingerGraspCfg``; adds the hand
    entities and 4 policy observations); ``1`` / ``force``: the external-force grasp timed by the reference label (``grasp.GraspCfg``: a capped spring on
    xfrc_applied, 250 N per hand, no hand model; the default 2026-12-02 .. 12-03); ``0`` / ``off``: the hands push only (the capsule of the 24-DoF wrist).
    ``ACP_GRASP_FORCE`` / ``ACP_GRASP_ENGAGE`` also apply to ``policy``. ``policy`` uses the grip strength by default (since 2026-12-04, the force scaled by
    g = sigmoid(a / tau), reward ``grip_effort``; ``PolicyGraspCfg.soft``): ``ACP_GRASP_SOFT=0`` restores the 0 / 1 close / open, ``ACP_GRIP_TAU`` (tau,
    default 0.5), ``ACP_GRIP_EFFORT`` (weight of ``grip_effort``, default -0.5).
    Experiment switches of the force grasp (unset = the defaults of ``GraspCfg``): ``ACP_GRASP_BAR`` (``near`` default / ``label`` the hold of the labelled bar only, ``GraspCfg.bar_select``),
    ``ACP_GRASP_FORCE`` (grip strength per hand [N], ``max_force``), ``ACP_GRASP_ENGAGE`` (``engage_dist`` [m])."""
    mode = os.environ.get("ACP_GRASP", "policy").strip().lower()
    if mode == "finger":
        return FingerGraspCfg()
    if mode in ("0", "off", "false", "no", "none"):
        return None
    if mode in ("policy", ""):
        cfg = PolicyGraspCfg()
        soft = os.environ.get("ACP_GRASP_SOFT", "").strip().lower()
        if soft:
            cfg.soft = soft not in ("0", "off", "false", "no")
        if os.environ.get("ACP_GRIP_TAU"):
            cfg.grip_tau = float(os.environ["ACP_GRIP_TAU"])
        if os.environ.get("ACP_GRIP_EFFORT"):
            cfg.effort_weight = float(os.environ["ACP_GRIP_EFFORT"])
        if os.environ.get("ACP_GRASP_FORCE"):
            cfg.max_force = float(os.environ["ACP_GRASP_FORCE"])
        if os.environ.get("ACP_GRASP_ENGAGE"):
            cfg.engage_dist = float(os.environ["ACP_GRASP_ENGAGE"])
        return cfg
    if mode in ("1", "on", "true", "yes", "force"):
        cfg = GraspCfg()
        bar = os.environ.get("ACP_GRASP_BAR", "").strip().lower()
        if bar:
            if bar not in ("label", "near"):
                raise ValueError(f"ACP_GRASP_BAR={bar!r}: use label or near")
            cfg.bar_select = bar
        if os.environ.get("ACP_GRASP_FORCE"):
            cfg.max_force = float(os.environ["ACP_GRASP_FORCE"])
        if os.environ.get("ACP_GRASP_ENGAGE"):
            cfg.engage_dist = float(os.environ["ACP_GRASP_ENGAGE"])
        return cfg
    raise ValueError(f"ACP_GRASP={mode!r}: use policy (default), 1 / force, finger or 0 / off")


# All 24 joints are controlled (the G1 task excludes its welded wrists, ``acp_cfg.ACTION_JOINT_NAMES``); the RP1 wrist joint is actuated.
ACTION_JOINT_NAMES = (".*",)

# PD gains / effort limits of RoboParty's RP1_24DOF_CFG (robolab, as PartyMimic's ``rp1_constants.ACTUATORS``); armatures, joint damping and
# friction loss stay those of the MJCF (they equal PartyMimic's).
acp_rp1_actuator_cfgs: tuple[ActuatorCfg, ...] = (
    _pd(("waist_(roll|yaw)_joint", ".*_hip_(pitch|roll)_joint", ".*_knee_joint"), 120.0, 7.5, 140.0),
    _pd((".*_hip_yaw_joint", ".*_shoulder_pitch_joint"), 35.0, 2.5, 55.0),
    _pd((".*_ankle_(pitch|roll)_joint",), 25.0, 1.5, 64.0),
    _pd((".*_shoulder_(roll|yaw)_joint", ".*_elbow_joint", ".*_wrist_joint"), 12.5, 0.75, 32.0),
)

# Default pose of RP1_24DOF_CFG (PartyMimic); the root is the base_link. RP1's left / right pitch-type axes are mirror images, hence the opposite signs.
RP1_CFG = EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            "left_hip_pitch_joint": -0.1,
            "right_hip_pitch_joint": 0.1,
            "left_knee_joint": -0.3,
            "right_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_pitch_joint": -0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "left_elbow_joint": -1.2,
            "right_elbow_joint": 1.2,
        },
        joint_vel={".*": 0.0},
    ),
    spec_fn=get_acp_rp1_spec,
    articulation=EntityArticulationInfoCfg(
        actuators=tuple(deepcopy(act) for act in acp_rp1_actuator_cfgs),
        # ACP-unspecified, as the G1: 0.9 of the joint range
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Kinematics of the motion reference (forward kinematics of the tracked links from the base_link pose).
ACP_RP1_MJCF_PATH = write_acp_rp1_mjcf()


@dataclass(kw_only=True)
class TerrainMotionCfg(_G1TerrainMotionCfg):
    path: object = field(default_factory=lambda: motion_folder())

    metadata_yaml: object = field(default_factory=lambda: os.path.join(motion_folder(), "metadata.yaml"))


motion_reference_cfg = MotionReferenceManagerCfg(
    name="motion_reference",
    entity_name="robot",
    robot_model_path=ACP_RP1_MJCF_PATH,
    # the nine contact links (CONTACT_BODIES order) first, then the other SuperMimic tracked bodies
    link_of_interests=list(RP1.tracked_links),
    symmetric_augmentation_link_mapping=None,
    symmetric_augmentation_joint_mapping=None,
    symmetric_augmentation_joint_reverse_buf=None,
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=1,
    data_start_from="current_time",
    visualizing_robot_offset=(2.0, 0.0, 0.0),
    visualizing_robot_from="reference_frame",
    visualizing_marker_types=["links"],
    motion_buffers={
        "TerrainMotion": TerrainMotionCfg(),
    },
    mp_split_method="None",
)


def make_scene_cfg(scene_class: type, *, num_envs: int, env_spacing: float = 4.0, num_tiles: int = scene_cfg.NUM_TILES_PER_DATASET_TERRAIN):
    """The RP1 scene: the robot, the ACP sensors on the RP1 links with the RP1 motion reference, the terrain of ``scene_cfg.make_acp_terrain``."""
    return scene_class(
        num_envs=num_envs,
        env_spacing=env_spacing,
        entities={"robot": deepcopy(RP1_CFG)},
        sensors=scene_cfg.make_acp_scene_sensors(motion_reference=deepcopy(motion_reference_cfg), profile=RP1),
        terrain=scene_cfg.make_acp_terrain(num_tiles),
    )


def apply_rp1_terms(cfg: acp_cfg.AcpTrackEnvCfg) -> None:
    """Rename the robot-specific bodies / joints of the ``acp_env_cfg.make_*`` terms to RP1's: all 24 joints controlled and observed, the RP1
    velocity limits, the torso (``waist_yaw_link``) for the added mass, the CoM and the contact violation, the RP1 feet / hands for the reset guard."""
    cfg.robot_profile = RP1.name
    cfg.actions["joint_pos"].actuator_names = ACTION_JOINT_NAMES
    groups = [group.terms for group in cfg.observations.values()] + list(cfg.rewards.values())
    for terms in groups:
        for term in terms.values():
            asset_cfg = term.params.get("asset_cfg") if term is not None else None
            # the terms of one group share the SceneEntityCfg of the action joints
            if isinstance(asset_cfg, SceneEntityCfg) and asset_cfg.joint_names == acp_cfg.ACTION_JOINT_NAMES:
                asset_cfg.joint_names = ACTION_JOINT_NAMES
    for rewards in cfg.rewards.values():
        rewards["dof_vel_limits"].params["velocity_limits"] = ACP_RP1_JOINT_VELOCITY_LIMITS
    for name in ("torso_added_mass", "base_com"):
        cfg.events[name].params["asset_cfg"].body_names = RP1.torso_link
    cfg.terminations["contact_violation"].params["asset_cfg"].body_names = list(RP1.violation_links)
    # foot_pos_too_far in the pelvis yaw frame (0.5 m): in the world frame the pelvis lag (0.1-0.3 s) and the heading drift (~54 % of the error) end
    # most LAFAN episodes although the legs track (only 9 % of the triggers exceed 0.5 m relative to the pelvis; scripts/acp/foot_error.py);
    # base_xy_too_far (0.5 m) still ends the episodes that lose the reference globally
    cfg.terminations["foot_pos_too_far"].params["frame"] = "pelvis"
    feet_and_hands = [RP1.contact_links[i] for i in (3, 4, 7, 8)]
    cfg.terminations["illegal_reset_contact"].params["asset_cfg"].body_names = ["^" + "".join(f"(?!{n}$)" for n in feet_and_hands) + ".+$"]


@dataclass(kw_only=True)
class RP1AcpTrackV1EnvCfg(acp_cfg.AcpTrackEnvCfg):
    """Stage 1 on RP1 (``Instinct-ACP-Track-RP1-v1``): ``G1AcpTrackV1EnvCfg`` with the RP1 robot. The RP1 collision geometry is capsules only, so
    there is no simplified-collision switch. ``grasp``: the external-force hand grasp, on unless ``ACP_GRASP=0`` (``rp1_grasp_cfg``; Stage 2 and the play cfg inherit it)."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=4096))
    robot_profile: str = RP1.name
    episode_length_s: float = 26.0
    """26 s (10 s until 2026-12-02), as Stage 2: the episodes start at a 1 s reset bin anywhere in the clip (``ReturnBins``), so 10 s covered
    every part of a clip but never tracked more than 10 s in one go; with 26 s an episode can run on to the clip end of the longest clips
    (ladder_v5, 19.8-24.5 s: from the walk-up over the rungs to the step-over onto the platform)."""
    commands: dict = field(default_factory=lambda: acp_cfg.make_commands(require_full_clip=False))
    grasp: GraspCfg | None = field(default_factory=rp1_grasp_cfg)
    eval_terminations: bool = field(default_factory=acp_cfg.eval_terminations_from_env)
    """The terminations are the robust evaluation's success test: fall, pelvis xy or height > 1.0 m, xy >= 0.5 m or height >= 0.25 m at the clip end (``ACP_EVAL_TERMS``, on by default; 0 = the tracking terminations; the height
    since 2026-12-02, ``ACP_EVAL_Z=0`` drops it,
    ``acp_cfg.apply_eval_terminations``). Stage 2 inherits it and Stage 3 applies it to its reference envs (2026-12-02: one failure definition in all three stages)."""
    stage1_terms: bool = field(default_factory=acp_cfg.stage1_terminations_from_env)
    """Stage 1 only (2026-12-04, ``ACP_STAGE1_TERMS``, on by default; Stage 2 sets it off, Stage 3 never reads it): with ``eval_terminations`` the terminations are the
    colleague's PartyMimic ones (``acp_cfg.apply_stage1_terminations``: height 0.25 m, tilt 0.8, pelvis xy 0.5 m) instead of the robust evaluation's failure set."""
    run_name: str = "rp1AcpTrackV1"

    def __post_init__(self):
        apply_rp1_terms(self)
        if self.eval_terminations:
            if self.stage1_terms:
                acp_cfg.apply_stage1_terminations(self)
            else:
                acp_cfg.apply_eval_terminations(self)
        _set_motion_terrain(self)
        if isinstance(self.grasp, FingerGraspCfg):
            apply_finger_grasp(self)
        if isinstance(self.grasp, PolicyGraspCfg):
            apply_policy_grasp(self)


@dataclass(kw_only=True)
class RP1AcpStage2V1EnvCfg(RP1AcpTrackV1EnvCfg):
    """Stage 2 (``Instinct-ACP-Stage2-RP1-v1``): Stage 1 with 2048 envs (the same 26 s episode cap). The terminations are Stage 1's
    (``eval_terminations`` from ``ACP_EVAL_TERMS``, inherited; until 2026-12-02 Stage 2 forced the tracking terminations)."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=2048))
    stage1_terms: bool = False
    """Stage 2 fails as Stage 3 and the robust evaluation (``apply_eval_terminations``), not as Stage 1 (``ACP_STAGE1_TERMS`` is not read)."""
    episode_length_s: float = 26.0
    """26 s (20 s until 2026-12-02): the planner learns from episodes that start in the first 10 % of a clip and reach 90 % of it
    (``hindsight.episode_success_reference``); the longest v14 clips (ladder, up to 24.5 s; 25 clips > 20 s) need 22.1 s for that. The planner
    record follows the cap (``ACPRunner.planner_record_steps``: min(cap, longest clip + 1) steps)."""
    run_name: str = "rp1AcpStage2V1"


@dataclass(kw_only=True)
class RP1AcpTrackV1EnvCfg_PLAY(RP1AcpTrackV1EnvCfg):
    """Evaluation, as ``G1AcpTrackV1EnvCfg_PLAY``."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=1, env_spacing=2.5))

    # the camera follows the torso (the G1 play cfg looks at the world origin, away from the robot on the motion tile); side view
    viewer: ViewerConfig = field(
        default_factory=lambda: ViewerConfig(
            lookat=(0.0, 0.0, 0.0),
            distance=3.0,
            elevation=-15.0,
            azimuth=90.0,
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=RP1.torso_link,
        )
    )

    episode_length_s: float = 120.0
    run_name: str = "rp1AcpTrackV1_play"

    def __post_init__(self):
        super().__post_init__()
        self.disable_randomization()
        self.curriculum["episode_start"].params["mode"] = "start"
        for actuator in self.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0
        self.events["reset_robot"].params["randomize_velocity_range"] = {}

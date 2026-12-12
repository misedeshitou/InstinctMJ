"""Switches of the contact fix "plan B" (``docs/plans/stage2_fix_12_9_plan.md``), read from the environment of this process.

``ACP_PLANB`` turns every part on; each part has its own variable that overrides it (``0`` / ``1`` or a value). ``ACP_PLANB`` defaults ON since
2026-12-12 (user: every switch of the EO75 runs is a default; they all ran with ``ACP_PLANB=1``): ``ACP_PLANB=0`` reproduces the runs started without
it (before 2026-12-09 and the other non-plan-B runs). The env parts (command, labels, scans, env reward terms) are read when the env config is built and are
recorded in ``params/env.yaml``; the runner parts (hysteresis, memory) are read when the runner is built and printed once."""

from __future__ import annotations

import os

_OFF = ("0", "off", "false", "no", "")


def _on(name: str) -> bool:
    v = os.environ.get(name)
    if v is None:
        return os.environ.get("ACP_PLANB", "1").strip().lower() not in _OFF
    return v.strip().lower() not in _OFF


def contact_hold() -> bool:
    """``ACP_CONTACT_HOLD``: persistent-contact fallback of the contact targets (command tables and hindsight labels): a body with no next onset in the
    window that is in a contact segment targets the onset point of that segment."""
    return _on("ACP_CONTACT_HOLD")


FOOTPRINT_WIDE = ((-0.4, 1.2), (-0.5, 0.5))
FOOTPRINT_PAPER = ((-0.8, 0.8), (-0.5, 0.5))


def footprint() -> tuple[tuple[float, float], tuple[float, float]]:
    """``ACP_FOOTPRINT`` = "wide" (x in [-0.4, 1.2], y in [-0.5, 0.5]: the wide tracker scan) or "paper" (|x| <= 0.8, |y| <= 0.5)."""
    v = os.environ.get("ACP_FOOTPRINT")
    if v is None:
        return FOOTPRINT_WIDE if _on("ACP_PLANB") else FOOTPRINT_PAPER
    v = v.strip().lower()
    if v not in ("wide", "paper"):
        raise ValueError(f"ACP_FOOTPRINT={v!r}: expected wide / paper")
    return FOOTPRINT_WIDE if v == "wide" else FOOTPRINT_PAPER


def planner_scan_wide() -> bool:
    """``ACP_PLANNER_SCAN=wide``: the planner reads the wide tracker scan (``PI_SCANNER``, x in [-0.4, 1.2]) instead of the centred 17 x 11 scan."""
    v = os.environ.get("ACP_PLANNER_SCAN")
    if v is None:
        return _on("ACP_PLANB")
    v = v.strip().lower()
    if v not in ("wide", "paper"):
        raise ValueError(f"ACP_PLANNER_SCAN={v!r}: expected wide / paper")
    return v == "wide"


def cmd_perturb() -> dict | None:
    """``ACP_CMD_PERTURB``: perturbation of the contact targets of the policy observation (not of the rewards). None = off; else per body and step the
    probability of a dropout (``p_drop``) and of a fake target (``p_fake``), each lasting ``min_steps`` .. ``max_steps`` steps."""
    if not _on("ACP_CMD_PERTURB"):
        return None
    return {
        "p_drop": float(os.environ.get("ACP_CMD_PERTURB_DROP", "0.01")),
        "p_fake": float(os.environ.get("ACP_CMD_PERTURB_FAKE", "0.005")),
        "min_steps": 1,
        "max_steps": 3,
        "fake_max_age": 50,
    }


def contact_terms() -> str:
    """``ACP_CONTACT_TERMS`` = "commanded" (the three commanded-contact terms replace ``track_contact_target`` / ``contact_target_dist`` /
    ``track_planned_contact``) or "legacy"."""
    v = os.environ.get("ACP_CONTACT_TERMS")
    if v is None:
        return "commanded" if _on("ACP_PLANB") else "legacy"
    v = v.strip().lower()
    if v not in ("commanded", "legacy"):
        raise ValueError(f"ACP_CONTACT_TERMS={v!r}: expected commanded / legacy")
    return v


COMMANDED_WEIGHTS = {"commanded_contact_label": 2.5, "track_commanded_contact": 1.5, "commanded_contact_dist": -2.0}
COMMANDED_PARAMS = {"sigma": 0.2, "radius": 0.1, "clip": 0.5}


S3_DEFAULTS = {"ACP_S3_ARM_CMD": "3,0.5,1.0", "ACP_S3_LABEL_NONEG": "1", "ACP_S3_MISS": "5", "ACP_S3_FOOT_MISS": "1"}
"""Stage 3 defaults of the commanded-contact options (2026-12-12, user: the S3ARM-EO75 settings are the default) when the variable is unset and the
plan-B commanded-contact terms are on (``contact_terms() == "commanded"``); without them the options default off. "off" disables one."""


def _s3_env(name: str) -> str:
    v = os.environ.get(name)
    if v is None:
        v = S3_DEFAULTS[name] if contact_terms() == "commanded" else ""
    return v.strip().lower()


def s3_arm_cmd() -> dict | None:
    """``ACP_S3_ARM_CMD=<body weight>,<sigma>,<clip>`` (2026-12-12, user; default ``3,0.5,1.0`` with the commanded-contact terms, ``S3_DEFAULTS``): Stage 3
    commanded-contact terms with these values for the elbows and hands (the other bodies keep weight 1, sigma 0.2, clip 0.5)."""
    v = _s3_env("ACP_S3_ARM_CMD")
    if v in ("", "0", "off", "false", "no"):
        return None
    w, s, c = (float(x) for x in v.split(","))
    if w <= 0 or s <= 0 or c <= 0:
        raise ValueError(f"ACP_S3_ARM_CMD={v!r}: weight, sigma and clip must be > 0")
    return {"arm_w": w, "arm_sigma": s, "arm_clip": c}


def s3_label_noneg() -> bool:
    """``ACP_S3_LABEL_NONEG=1`` (2026-12-12, user; default on with the commanded-contact terms, ``S3_DEFAULTS``): the Stage 3 ``commanded_contact_label``
    gives 0 instead of -1 to an off-target contact of an elbow / hand (until 2026-12-12 evening: of every body, the feet too; user: the feet keep -1)."""
    return _s3_env("ACP_S3_LABEL_NONEG") not in _OFF


def s3_foot_miss() -> bool:
    """``ACP_S3_FOOT_MISS=1`` (2026-12-12, user; default on with the commanded-contact terms, ``S3_DEFAULTS``): ``commanded_contact_miss`` also counts every
    foot landing (contact onset) farther than the commanded-contact radius (0.1 m, surface distance) from the foot's frozen planner target, on the goal tiles
    with ``GoalTile.foot_miss`` (gap, beam, stepping_stones, stairs up / down); same penalty as an arm miss (``ACP_S3_MISS``, which it needs)."""
    return _s3_env("ACP_S3_FOOT_MISS") not in _OFF


def s3_miss() -> tuple[float, float | None] | None:
    """``ACP_S3_MISS=<penalty per missed contact>[,<move m>]`` (2026-12-12, user; default ``5`` with the commanded-contact terms, ``S3_DEFAULTS``): the Stage 3 term ``commanded_contact_miss``, the reward
    loses <penalty> (after dt) for every commanded elbow / hand contact the body did not make (``rl/acp/mdp.advance_miss``): a target that vanishes (beyond the
    frozen-target memory) without a contact of the body since it appeared; ``move`` (optional, default off): a pending target that jumps further than this
    in one step has ended as well (off by default: the planner decode hops between scan points, the 12-12 smoke counted ~100x spurious misses with 0.25). E.g. ``5``."""
    v = _s3_env("ACP_S3_MISS")
    if v in ("", "0", "off", "false", "no"):
        return None
    parts = [float(x) for x in v.split(",")]
    pen, move = parts[0], (parts[1] if len(parts) > 1 else None)
    if pen <= 0 or (move is not None and move <= 0):
        raise ValueError(f"ACP_S3_MISS={v!r}: penalty and move must be > 0")
    return pen, move


def planner_hysteresis() -> dict | None:
    """``ACP_PLANNER_HYST``: occupancy hysteresis of the planner decode: on above ``on``; an open body closes below ``off`` or after ``k`` steps below ``on``."""
    if not _on("ACP_PLANNER_HYST"):
        return None
    return {"on": 0.5, "off": float(os.environ.get("ACP_PLANNER_HYST_OFF", "0.4")), "k": int(os.environ.get("ACP_PLANNER_HYST_K", "3"))}


def frozen_memory() -> int:
    """``ACP_FROZEN_MEMORY``: a free body without a target this step freezes its last valid target if it is at most this many steps old (0 = off)."""
    v = os.environ.get("ACP_FROZEN_MEMORY")
    if v is None:
        return 10 if _on("ACP_PLANB") else 0
    return int(v)


def hs_foot_min() -> int:
    """``ACP_HS_FOOT_MIN``: shortest contact segment [steps] of the FEET that counts in the hindsight labels (``rl/acp/hindsight.py``); the knees,
    pelvis, elbows and hands keep ``LABEL_MIN_SEGMENT`` = 10 (paper Table S5). Default 4: the foot minimum of the dataset labels
    (``label_contacts.MIN_DURATION_FOOT`` = 0.08 s), so that the short stair footfalls of the S1 targets are not dropped; 10 = the paper.
    Independent of ``ACP_PLANB``."""
    v = os.environ.get("ACP_HS_FOOT_MIN")
    return 4 if v is None or not v.strip() else int(v)


def config() -> dict:
    """The switches of this process as a plain dict (lists, numbers, None): recorded in the runner checkpoints and the planner pretraining outputs.
    ``scan``: the scan switches (``scan_cfg.config()``), present only when one is on (the recordings before 2026-12-12 compare equal when all are off)."""
    from instinct_mj.tasks.acp import scan_cfg

    cfg = {"contact_hold": contact_hold(), "footprint": [list(b) for b in footprint()], "planner_scan_wide": planner_scan_wide(),
           "cmd_perturb": cmd_perturb(), "contact_terms": contact_terms(), "hysteresis": planner_hysteresis(), "frozen_memory": frozen_memory(),
           "hs_foot_min": hs_foot_min()}
    if scan_cfg.config() != scan_cfg.OFF_CONFIG:
        cfg["scan"] = scan_cfg.config()
    return cfg


PLANNER_KEYS = ("planner_scan_wide", "footprint", "contact_hold")
"""The switches a trained planner depends on: its input scan and the footprint / fallback of the hindsight labels it was trained on."""
LABEL_KEYS = ("hs_foot_min",)
"""Switches that only shape the hindsight labels of new data: a planner loaded under another value works as it is and is trained further on
the new labels, so ``check_planner`` only warns. Data labelled under another value must not be mixed in: ``check_labels`` (pretraining replay)."""
RECORDED_DEFAULTS = {"hs_foot_min": 10}
"""The value of a switch that a recording made before the switch existed does not hold."""


def check_planner(recorded: dict | None, what: str) -> None:
    """Raise if the planner ``what`` was trained under other ``PLANNER_KEYS`` than this process uses (same tensor shapes: it would load silently);
    ``recorded`` None (trained before 2026-12-10): a notice only."""
    if recorded is None:
        print(f"[planb] {what}: no recorded plan-B switches (trained before 2026-12-10); assuming they match {summary()}", flush=True)
        from instinct_mj.tasks.acp import scan_cfg

        scan_cfg.check(None, what)  # (trained on the single-ray scan)
        return
    cur = config()
    rec = {k: recorded.get(k, RECORDED_DEFAULTS.get(k)) for k in PLANNER_KEYS + LABEL_KEYS}
    diff = {k: (rec[k], cur[k]) for k in PLANNER_KEYS if rec[k] != cur[k]}
    if diff:
        raise ValueError(f"{what}: trained with other plan-B switches than this process, (recorded, now): {diff}. Set ACP_PLANB / ACP_PLANNER_SCAN / "
                         "ACP_FOOTPRINT / ACP_CONTACT_HOLD as for its training, or retrain the planner.")
    ldiff = {k: (rec[k], cur[k]) for k in LABEL_KEYS if rec[k] != cur[k]}
    if ldiff:
        print(f"[planb] {what}: trained on labels of other switches, (recorded, now): {ldiff}; its new labels follow this process", flush=True)
    from instinct_mj.tasks.acp import scan_cfg

    scan_cfg.check(recorded.get("scan"), what)  # (a planner of another scan model works but sees other inputs: a warning)


def check_labels(recorded: dict | None, what: str) -> None:
    """Raise unless the data ``what`` (a pretraining replay) was labelled under the same label switches as this process (``PLANNER_KEYS`` +
    ``LABEL_KEYS``): mixed into the replay, data of other switches would teach other labels. ``recorded`` None: raise (unknown)."""
    if recorded is None:
        raise ValueError(f"{what}: no recorded plan-B switches (collected before 2026-12-11): cannot check its labels, collect it again")
    cur = config()
    keys = PLANNER_KEYS + LABEL_KEYS
    rec = {k: recorded.get(k, RECORDED_DEFAULTS.get(k)) for k in keys}
    diff = {k: (rec[k], cur[k]) for k in keys if rec[k] != cur[k]}
    from instinct_mj.tasks.acp import scan_cfg

    if recorded.get("scan", scan_cfg.OFF_CONFIG) != scan_cfg.config():  # the stored planner points are scans of the recorded model
        diff["scan"] = (recorded.get("scan", scan_cfg.OFF_CONFIG), scan_cfg.config())
    if diff:
        raise ValueError(f"{what}: labelled under other plan-B switches than this process, (recorded, now): {diff}")


def summary() -> str:
    from instinct_mj.tasks.acp import scan_cfg

    return (f"[planb] contact_hold={contact_hold()} footprint={footprint()} planner_scan_wide={planner_scan_wide()} cmd_perturb={cmd_perturb()} "
            f"contact_terms={contact_terms()} hysteresis={planner_hysteresis()} frozen_memory={frozen_memory()} hs_foot_min={hs_foot_min()}\n"
            + scan_cfg.summary())


def label_keep(default: bool = True) -> bool:
    """``ACP_LABEL_KEEP`` (2026-12-12, yzq's PartyMimic ``--label_keep``; default ON in Stages 2 and 3 since 2026-12-12 (user: the EO75 switches are the
    defaults), ``ACP_LABEL_KEEP=0`` turns it off; not tied to ``ACP_PLANB``): ``track_contact_label`` (the
    reference contact labels) keeps its full weight through the Stage 2 reward hand-over and on the Stage 3 reference envs instead of fading with
    ``1 - eta_rew``; the other reference-only terms (contact positions, ``track_body_pos_anchor``) still fade. Read when the env config and the
    runner's MDP are built (Stage 3: the env weight of ``track_contact_label`` is kept, recorded in ``params/env.yaml``). ``default``: the value when the
    variable is unset (True)."""
    v = os.environ.get("ACP_LABEL_KEEP")
    return default if v is None else v.strip().lower() not in _OFF

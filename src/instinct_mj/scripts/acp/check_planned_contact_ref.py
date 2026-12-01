"""Kinematic replay (scripts/acp/ladder/PLANNED_CONTACT_SURFACE.md section 10) of the reference ("the robot does exactly the reference"): the link poses of the reference frames, contact = the reference contact flags,
the targets = the reference next onsets (what a perfect planner predicts), one frame per step. The value of track_planned_contact in the three forms on
the same data: legacy (sigma 1), surface without frozen targets (first version, no contact switch), surface with frozen landing targets (this version).
Starts: the reset frames of 2048 envs (reference-state initialization over all clips); 150 steps, statistics after a 30-step warm-up."""
import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl.acp.mdp import freeze_targets, planned_contact_reward
from instinct_mj.rl.acp.runner import advance_reference_frame
from instinct_mj.rl.acp.sim import build_mdp
from instinct_mj.rl.supermimic.rotations import mv
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls

TASK, device, T, WARM = "Instinct-ACP-Track-RP1-v1", "cuda:0", 150, 30
cfg = load_env_cfg(TASK)
cfg.scene.num_envs = 2048
cfg.disable_randomization()
env = load_env_cls(TASK)(cfg=cfg, device=device)
env.reset()
motion, kin, scanner, mdp = build_mdp(env, 0.05, "/tmp/acp_geoms_heightmaps", device)
surf = mdp.link_surface
f, phase, origin = motion.current_frame()
clip_end = motion.clip_end[motion.clip_id[f]]
groups = {"foot": [3, 4], "knee": [0, 1], "hand": [7, 8], "elbow": [5, 6]}
ds_names = sorted({str(n) for n in getattr(motion, "clip_source", [])}) if hasattr(motion, "clip_source") else None
vals = {"legacy": [], "surface (first version)": [], "surface + frozen": []}
per = {k: {"contact": [], "free": []} for k in groups}
frz = None
for t in range(T):
    S = mdp.reference_state(f, origin)
    full = kin.forward_all(*S)
    bp, bR, bv, bw = (x[:, :9] for x in full)
    pel_p, pel_R, _, _ = mdp.base_of((bp, bR, bv, bw))
    _, mask = mdp.targets(pel_p, pel_R, f, phase, origin)
    tgt = motion.next_pos(f, phase) + origin.unsqueeze(1)
    kappa = motion.flag(f, phase).float()
    frz = freeze_targets(frz, tgt, mask, kappa)
    if t >= WARM:
        vals["legacy"].append(planned_contact_reward(bp, bR, pel_R, tgt, mask, 1.0, "legacy"))
        vals["surface (first version)"].append(planned_contact_reward(bp, bR, pel_R, tgt, mask, 0.2, "surface", surf))
        vals["surface + frozen"].append(planned_contact_reward(bp, bR, pel_R, tgt, mask, 0.2, "surface", surf, frz, kappa))
        R_T = bR.transpose(-1, -2)
        d = surf.distance_local(mv(R_T, tgt - bp))
        dbar = surf.distance_local(mv(R_T, frz[0] - bp))
        inc = kappa > 0.5
        for k, ids in groups.items():
            per[k]["contact"].append(dbar[:, ids][inc[:, ids] & frz[1][:, ids]])
            per[k]["free"].append(d[:, ids][~inc[:, ids] & mask[:, ids]])
    f = advance_reference_frame(f, clip_end)
print(f"{2048} reference starts x {T - WARM} steps (after {WARM} warm-up steps), robot = reference, contact = reference flags, targets = reference next onsets")
print(f"{'form':26s} {'mean':>6s} {'p10':>6s} {'p50':>6s}")
for k, v in vals.items():
    x = torch.cat(v)
    q = torch.quantile(x, torch.tensor([0.1, 0.5], device=x.device))
    print(f"{k:26s} {x.mean():6.3f} {q[0]:6.3f} {q[1]:6.3f}")
print("\nsurface + frozen, per body: in contact -> distance of the FROZEN target to the link surface; out of contact -> distance of the current target [cm]")
print(f"{'body':6s} {'state':8s} {'n':>8s} {'med':>6s} {'p90':>6s} {'<2cm':>6s} {'<5cm':>6s}  mean penalty 1-exp(-d^2/s^2)")
for k in groups:
    for s in ("contact", "free"):
        x = torch.cat(per[k][s])
        if x.numel() == 0:
            continue
        q = torch.quantile(x[:500000], torch.tensor([0.5, 0.9], device=x.device)) * 100
        pen = (1 - torch.exp(-x**2 / 0.04)).mean()
        print(f"{k:6s} {s:8s} {x.numel():8d} {q[0]:6.1f} {q[1]:6.1f} {(x < 0.02).float().mean():6.2f} {(x < 0.05).float().mean():6.2f}  {pen:.3f}")
print("OK")

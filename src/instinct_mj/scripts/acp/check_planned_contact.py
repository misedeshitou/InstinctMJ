"""Smoke check (scripts/acp/ladder/PLANNED_CONTACT_SURFACE.md section 10) of track_planned_contact "surface" with frozen landing targets (ACP_PLANNED_CONTACT=surface).
1. unit test of the freeze semantics (CPU);
2. env term (stateful, frozen targets on the command term) vs an independent replica of the frozen targets + the shared formula, at the same state;
3. the value when the robot follows the reference (reset to reference states, zero action), the error to the frozen target of the bodies in contact."""
import os
import types

import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.mdp import ACPMDP, freeze_targets, planned_contact_reward
from instinct_mj.rl.acp.sim import ACPSimReader, build_mdp
from instinct_mj.rl.supermimic.rotations import mv
from instinct_mj.tasks.acp.mdp import rewards as R
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls

# ---------------- 1. freeze semantics ----------------
p = [torch.tensor([[[float(i), 0.0, 0.0]] * 9]) for i in range(1, 6)]  # target of step t = (t, 0, 0) for every body
v = [torch.ones(1, 9, dtype=torch.bool)] * 5
c = torch.tensor([0.0, 0.9, 0.8, 0.2, 0.7]).view(5, 1, 1).expand(5, 1, 9)  # free, contact, contact, free, contact
dummy = types.SimpleNamespace(planned_form="surface")
tw, tv, fw, fm = ACPMDP.planned_targets(dummy, list(zip(p, v)), c, None)
got = fw.view(5, 9, 3)[:, 0, 0].tolist()
assert got == [1.0, 1.0, 1.0, 4.0, 4.0], got  # frozen at the target of the last step out of contact
_, _, fw2, fm2 = ACPMDP.planned_targets(dummy, list(zip(p, v)), torch.ones(5, 1, 9), None)  # in contact from the start, no initial frozen target
assert not fm2.any()
_, _, fw3, fm3 = ACPMDP.planned_targets(dummy, list(zip(p, v)), torch.ones(5, 1, 9), (torch.full((1, 9, 3), 7.0), torch.ones(1, 9, dtype=torch.bool)))
assert fm3.all() and (fw3 == 7.0).all()  # the start state's frozen target is kept
print("1. freeze semantics OK:", got)

# ---------------- 2. / 3. env ----------------
TASK, CMD, device = "Instinct-ACP-Track-RP1-v1", "acp_reference_contacts", "cuda:0"
cfg = load_env_cfg(TASK)
cfg.scene.num_envs = 512
cfg.disable_randomization()
env = load_env_cls(TASK)(cfg=cfg, device=device)
vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
vec.reset()
cmd = env.command_manager.get_term(CMD)
rcfg = env.reward_manager.get_term_cfg("track_planned_contact")
form, sigma = rcfg.params["form"], rcfg.params["sigma"]
print(f"FORM {form}: env weight {rcfg.weight}, sigma {sigma}, dataset {os.environ.get('ACP_DATASET', '')[-30:]}")
motion, kin, scanner, mdp = build_mdp(env, 0.05, "/tmp/acp_geoms_heightmaps", device)
reader = ACPSimReader(env)
groups = {"foot": [3, 4], "knee": [0, 1], "hand": [7, 8], "elbow": [5, 6]}
frz, last_len = None, None
stats = {k: [] for k in groups}
for step in range(40):
    S = reader.state()
    full = kin.forward_all(*S)
    bp, bR, bv, bw = (x[:, :9] for x in full)
    pel_p, pel_R, _, _ = mdp.base_of((bp, bR, bv, bw))
    f, phase, origin = motion.current_frame()
    _, mask = mdp.targets(pel_p, pel_R, f, phase, origin)
    tgt_w = motion.next_pos(f, phase) + origin.unsqueeze(1)
    kappa = reader.contact()
    length = env.episode_length_buf.clone()
    if frz is not None:
        frz = (frz[0], frz[1] & (length > last_len).unsqueeze(-1))
    frz, last_len = freeze_targets(frz, tgt_w, mask, kappa), length
    r_env = R.track_planned_contact(env, CMD, sigma, form)  # stateful: advances the env's own frozen targets once
    r_img = planned_contact_reward(bp, bR, pel_R, tgt_w, mask, sigma, form, mdp.link_surface, frz, kappa)
    env_frz = cmd._ptc_frozen
    d_frz = (env_frz[0] - frz[0]).abs().max().item()
    dbar = mdp.link_surface.distance_local(mv(bR.transpose(-1, -2), frz[0] - bp))
    inc = kappa > 0.5
    for k, ids in groups.items():
        sel = inc[:, ids] & frz[1][:, ids]
        stats[k].append((dbar[:, ids][sel], (inc[:, ids]).sum().item(), sel.sum().item()))
    if step % 5 == 0 or step == 39:
        print(f"step {step:2d}: env vs replica |r| max {(r_env - r_img).abs().max():.1e}, frozen targets max|d| {d_frz:.1e}, masks equal {bool((env_frz[1] == frz[1]).all())}; "
              f"value mean {r_env.mean():.3f} (p10 {r_env.quantile(0.1):.3f}); bodies in contact {inc.float().sum(-1).mean():.2f}/env, with a frozen target {(inc & frz[1]).float().sum(-1).mean():.2f}/env")
    vec.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=device))
print("\nbodies in measured contact WITH a frozen target: distance of the frozen target to the link surface [cm] (steps 0-39)")
print(f"{'body':6s} {'in contact':>10s} {'w/ frozen':>9s} {'med':>6s} {'p90':>6s} {'<5cm':>6s} {'<10cm':>6s}")
for k in groups:
    x = torch.cat([s[0] for s in stats[k]])
    n_in, n_f = sum(s[1] for s in stats[k]), sum(s[2] for s in stats[k])
    if x.numel():
        q = torch.quantile(x[:200000], torch.tensor([0.5, 0.9], device=x.device)) * 100
        print(f"{k:6s} {n_in:10d} {n_f:9d} {q[0]:6.1f} {q[1]:6.1f} {(x < 0.05).float().mean():6.2f} {(x < 0.1).float().mean():6.2f}")
print("OK")

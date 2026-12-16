"""Teacher-anchor probe (``docs/plans/kl_teacher_anchor_g1.md`` 4 / step 1): the action distance D of a checkpoint to the teacher on the checkpoint's own
imagined states, per clip family (reference starts: D(o_ref) and D(o_plan)) and per arena type (Stage 3 goal starts: D(o_plan)), plus the gradient norms
that set lambda0.

The runner of ``--task`` is built as in training (robust env, the run's ``params/agent.yaml``, the sidecar: world model, critic, bins), collects
``--collect`` steps with the checkpoint's policy and then imagines ``--batches`` batches of ``pi_batch`` starts WITHOUT updates. ``--eta-obs`` is the share
of the reference starts that observe the planner targets (1: every o_plan carries the planner's command). The student's input normalizer is restored after
the collection (the probe measures the checkpoint as saved; training keeps updating it). ``--grad-updates N``: afterwards N policy updates with the
anchor in log-only mode (lambda 0; the weights move a little, nothing is saved) give the gradient norms of the return and of D at lambda 1:
lambda0 = share * |g_return| / |g_D| (``--share``, default 0.1) is printed per term.

Command deviation (the reference rows that observe the planner command): how far the planner's command is from the reference command of the same
state (per body group: dropped / added targets, the distance of the targets both give) and, per bin of that deviation, how far the command moves the
teacher's action (T_cmd, against T_noise: the effect of the +-noise the teacher was trained with) next to D(o_ref) / D(o_plan). T_cmd says how different
the teacher's answer is, not whether it is a good one (that needs a closed-loop run, ``eval_tracker_targets.py``).

Checks printed: the share of the anchored rows whose o_ref differs from o_plan (0 with --eta-obs 0); with the teacher's own checkpoint (Stage 1 into the
Stage 2 task) D is 0 up to float noise.

    ACP_DATASET=... ACP_KL_TEACHER=<S1>/model_50000.pt [ACP_KL_CLIP_W=<tsv>] python src/instinct_mj/scripts/acp/kl_probe.py <checkpoint> \\
        [--task Instinct-ACP-Stage2-RP1-v1] [--num-envs 1024] [--collect 400] [--batches 8] [--eta-obs 1] [--grad-updates 20] [--out probe.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os

import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls


HAND_FAMILIES = ("ladder_climbing", "climbing", "ground_recovery")
"""The families whose hand contacts degrade most after Stage 1 (plan 7 / step 1: delta_a = 0.5 x the median D(o_ref) of a degraded checkpoint over them)."""
BODY_GROUPS = {"feet": ("left_foot", "right_foot"), "hands": ("left_hand", "right_hand"), "other": ("left_knee", "right_knee", "pelvis", "left_elbow", "right_elbow")}
DEV_EDGES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
"""Bin edges [m] of the largest distance between a planner target and the reference target of the same body in a row."""


def quantiles(x: torch.Tensor) -> dict:
    if x.numel() == 0:
        return {}
    q = torch.quantile(x.float()[: 1 << 24], torch.tensor([0.5, 0.9], device=x.device)).tolist()
    return {"n": int(x.numel()), "mean": float(x.mean()), "median": q[0], "p90": q[1]}


def command_rows(runner, kl, im: dict) -> dict:
    """Per anchored row of an imagination: the planner command against the reference command of the same state (targets (R, 9, 3) without the
    observation noise, validity (R, 9)) and how far the command moves the actions. T_cmd / S_cmd: the teacher's / the student's action distance
    between the planner command and the noise-free reference command; T_noise: the teacher's between the reference command with and without its
    observation noise (what the teacher was trained to absorb)."""
    o_ref, o_plan = torch.cat(im["Oref"]), torch.cat(im["Oplan"])
    tgt, valid, ptgt, pvalid, use = (torch.cat(x) for x in zip(*im["Kcmd"]))
    o_clean = kl.reference_obs(o_plan, use, tgt.flatten(1), runner.targets_slice)

    def teacher(o):
        return kl.teacher(kl.teacher_norm(o))

    def student(o):
        return runner.ac.actor(runner.pol_norm(o))

    def dist(x, y):
        return ((x - y) ** 2).mean(-1)

    t_clean = teacher(o_clean)
    return dict(T_cmd=dist(teacher(o_plan), t_clean), T_noise=dist(teacher(o_ref), t_clean), S_cmd=dist(student(o_plan), student(o_clean)),
                d=(ptgt - tgt).norm(dim=-1), valid=valid, pvalid=pvalid, use=use, stray=(tgt.abs().amax(-1) > 0) & ~valid)


def command_report(c: dict, D_ref: torch.Tensor, D_plan: torch.Tensor, fam: torch.Tensor, family_names: list[str]) -> dict:
    """The deviation of the planner command from the reference command over the rows that observe the planner command: per deviation bin, per body
    group and per clip family."""
    from instinct_mj.rl.acp.robot_profile import CONTACT_BODIES

    use = c["use"]
    valid, pvalid, d, fam = c["valid"][use], c["pvalid"][use], c["d"][use], fam[use]
    vals = {"D_ref": D_ref[use], "D_plan": D_plan[use], "T_cmd": c["T_cmd"][use], "T_noise": c["T_noise"][use], "S_cmd": c["S_cmd"][use]}
    both, miss, extra = valid & pvalid, valid & ~pvalid, ~valid & pvalid
    dev = torch.where(both, d, torch.zeros_like(d)).amax(-1)
    n = max(int(use.sum()), 1)
    groups = {g: torch.tensor([CONTACT_BODIES.index(x) for x in names], device=d.device) for g, names in BODY_GROUPS.items()}

    def cell(m: torch.Tensor) -> dict:
        k = int(m.sum())
        return {"n": k, "share": k / n, **({x: {"median": float(v[m].median()), "mean": float(v[m].mean())} for x, v in vals.items()} if k else {})}

    def bodies(m: torch.Tensor) -> dict:
        out = {}
        for g, idx in groups.items():
            v, pv = valid[m][:, idx], pvalid[m][:, idx]
            out[g] = {"ref_valid": float(v.float().mean()), "planner_valid": float(pv.float().mean()),
                      "dropped": float((v & ~pv).sum() / v.sum().clamp(min=1)), "added": float((~v & pv).sum() / (~v).sum().clamp(min=1)),
                      "dev": quantiles(d[m][:, idx][v & pv])}
        return out

    same, has = ~miss.any(-1) & ~extra.any(-1), valid.any(-1)
    edges = (0.0, *DEV_EDGES, float("inf"))
    rows = {"no targets in either": cell(same & ~has)}
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows[f"same bodies, dev {lo:.2f}-{hi:.2f} m"] = cell(same & has & (dev >= lo) & (dev < hi))
    rows["planner drops a body"] = cell(miss.any(-1) & ~extra.any(-1))
    rows["planner adds a body"] = cell(extra.any(-1) & ~miss.any(-1))
    rows["drops and adds"] = cell(miss.any(-1) & extra.any(-1))
    rows["(planner drops a hand)"] = cell(miss[:, groups["hands"]].any(-1))
    rows["(planner drops a foot)"] = cell(miss[:, groups["feet"]].any(-1))
    everything = torch.ones_like(same)
    out = {"rows": n, "stray_reference_targets": float(c["stray"][use].float().mean()), "edges": list(DEV_EDGES), "bins": rows, "all": cell(everything),
           "bodies": bodies(everything), "families": {}}
    for i, name in enumerate(family_names):
        m = fam == i
        if m.any():
            out["families"][name] = {**cell(m), "same_bodies": float(same[m].float().mean()), "bodies": bodies(m)}
    return out


def print_command(r: dict) -> None:
    def line(name: str, v: dict) -> str:
        if not v["n"]:
            return f"  {name:32s} {0.0:5.1f} %"
        return (f"  {name:32s} {100 * v['share']:5.1f} % | T_cmd med {v['T_cmd']['median']:.4g} mean {v['T_cmd']['mean']:.4g} | T_noise med {v['T_noise']['median']:.4g} "
                f"| S_cmd med {v['S_cmd']['median']:.4g} | D_ref med {v['D_ref']['median']:.4g} | D_plan med {v['D_plan']['median']:.4g}")

    print(f"[probe] command deviation over {r['rows']} rows with the planner command (T_cmd / S_cmd: action change of the teacher / student from the noise-free "
          f"reference command to the planner command; T_noise: of the teacher under the observation noise of the reference command); "
          f"reference targets outside their validity mask: {100 * r['stray_reference_targets']:.2f} %")
    for name, v in r["bins"].items():
        print(line(name, v))
    print(line("all rows", r["all"]))
    for scope, b in [("all", r["bodies"])] + [(k, v["bodies"]) for k, v in r["families"].items()]:
        print(f"  {scope:20s} " + " | ".join(
            f"{g}: ref {100 * x['ref_valid']:.0f} % plan {100 * x['planner_valid']:.0f} % dropped {100 * x['dropped']:.0f} % added {100 * x['added']:.0f} % "
            f"dev med {x['dev'].get('median', math.nan):.3f} p90 {x['dev'].get('p90', math.nan):.3f} m" for g, x in b.items()))
    for k, v in r["families"].items():
        print(line(k, v) + f" | same bodies {100 * v['same_bodies']:.0f} %")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--task", default="Instinct-ACP-Stage2-RP1-v1")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--collect", type=int, default=400, help="real steps collected with the checkpoint's policy before probing")
    ap.add_argument("--batches", type=int, default=8, help="imagination batches (pi_batch starts each) per probe")
    ap.add_argument("--eta-obs", type=float, default=1.0, help="share of the reference starts / envs observing the planner targets")
    ap.add_argument("--grad-updates", type=int, default=0, help="policy updates with the log-only anchor for the gradient norms (lambda0)")
    ap.add_argument("--share", type=float, default=0.1, help="target share of the anchor gradient for the printed lambda0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not os.environ.get("ACP_KL_TEACHER"):
        ap.error("set ACP_KL_TEACHER=<teacher model_<it>.pt>")
    for k in ("ACP_KL_REF", "ACP_KL_PLAN", "ACP_KL_PROBE"):  # log-only anchor, every env follows --eta-obs
        os.environ.pop(k, None)
    device = "cuda:0"
    cfg = load_env_cfg(a.task)
    cfg.scene.num_envs = a.num_envs
    env = load_env_cls(a.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(a.task).to_dict()
    saved = os.path.join(os.path.dirname(os.path.abspath(a.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(saved):  # the runner options of the run the checkpoint comes from, except the stage's own (a Stage 1 checkpoint into the Stage 2 task)
        import yaml

        stage_keys = ("contact_source", "train_planner", "planner_", "eta_", "restart_iteration", "vfs_", "pi_goal_fraction")
        agent.update({k: v for k, v in yaml.safe_load(open(saved)).items() if not isinstance(v, dict) and k in agent and not k.startswith(stage_keys)})
    agent.update(compile=False, compile_policy=False, cuda_graph_policy=False, save_replays_on_finish=False, planner_replay_init="", transition_replay_init="",
                 planner_update_start_iter=10**9, eta_obs_start_iter=0, eta_rew_start_iter=1, eta_ann_iters=1, eta_obs_max=max(a.eta_obs, 1e-6),
                 pi_batch=min(int(agent["pi_batch"]), a.num_envs * 2))  # fmt: skip
    runner = load_runner_cls(a.task)(vec, agent, None, device)
    runner.load(a.checkpoint)
    runner.setup_training()
    runner.it = max(runner.it, 10)  # (eta schedules: past the annealing)
    kl = runner.kl_anchor
    if kl is None:
        raise SystemExit("no teacher anchor: ACP_KL_TEACHER")
    norm0 = copy.deepcopy(runner.pol_norm.state_dict())
    stats = {k: [] for k in ("r", "ep_len", "term", "done", "jl_soft", "rec_episodes", "rec_samples")}
    runner.collect(a.collect, stats)
    runner.pol_norm.load_state_dict(norm0)
    B = int(runner.cfg["pi_batch"])
    goal = hasattr(runner, "goal_term")
    if goal:
        B_g = int(B * runner.cfg["pi_goal_fraction"])
        B = B - B_g
    print(f"[probe] {a.checkpoint}: {a.collect} steps collected, {a.batches} batches of {B} reference starts" + (f" + {B_g} goal starts" if goal else "") + f", eta_obs {a.eta_obs}", flush=True)
    D_ref, D_plan, W, FAM, D_goal, GT, diff, CMD = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for _ in range(a.batches):
            s, h = runner.sample_valid_starts(B)
            im = runner._imagine(s, h, (torch.tensor(a.eta_obs, device=device), torch.tensor(1.0, device=device), 2) if goal else None)
            t = kl.ref_terms(runner, im, grad=False)
            D_ref.append(t["D_ref"]), D_plan.append(t["D_plan"]), W.append(t["w"]), FAM.append(t["fam"])
            ts = runner.targets_slice
            diff.append((torch.cat(im["Oref"])[:, ts] - torch.cat(im["Oplan"])[:, ts]).abs().amax(-1) > 1e-6)
            if im["Kcmd"]:
                CMD.append(command_rows(runner, kl, im))
            if goal:
                sg, hg = runner.sample_goal_starts(B_g)
                img = runner._imagine_goal(sg, hg)
                tg = kl.goal_terms(runner, img, grad=False)
                D_goal.append(tg["D_goal"]), GT.append(tg["gtype"])
    D_ref, D_plan, W, FAM, diff = (torch.cat(x) for x in (D_ref, D_plan, W, FAM, diff))
    out = {"checkpoint": a.checkpoint, "teacher": os.environ["ACP_KL_TEACHER"], "task": a.task, "eta_obs": a.eta_obs, "collect": a.collect,
           "o_ref_differs": float(diff.float().mean()),
           "ref": {"D_ref": quantiles(D_ref), "D_plan": quantiles(D_plan),
                   "D_ref_wmean": float((W * D_ref).sum() / W.sum().clamp(min=1e-6)), "D_plan_wmean": float((W * D_plan).sum() / W.sum().clamp(min=1e-6))},
           "families": {}, "goal_types": {}}  # fmt: skip
    if CMD:
        out["command"] = command_report({k: torch.cat([c[k] for c in CMD]) for k in CMD[0]}, D_ref, D_plan, FAM, runner.family_names)
    for i, name in enumerate(runner.family_names):
        m = FAM == i
        if m.any():
            out["families"][name] = {"D_ref": quantiles(D_ref[m]), "D_plan": quantiles(D_plan[m]), "clip_w_mean": float(W[m].mean())}
    hand = [i for i, name in enumerate(runner.family_names) if name in HAND_FAMILIES]
    if hand:
        m = torch.isin(FAM, torch.tensor(hand, device=FAM.device))
        if m.any():
            out["hand_families"] = {"families": [runner.family_names[i] for i in hand], "D_ref": quantiles(D_ref[m]), "D_plan": quantiles(D_plan[m])}
    if goal:
        D_goal, GT = torch.cat(D_goal), torch.cat(GT)
        for k, name in enumerate(kl.types):
            m = GT == k
            if m.any():
                out["goal_types"][name] = quantiles(D_goal[m])
    print(f"[probe] o_ref differs from o_plan in {100 * out['o_ref_differs']:.1f} % of the rows (eta_obs {a.eta_obs})")
    print(f"[probe] all reference rows: D_ref median {out['ref']['D_ref'].get('median', math.nan):.5g} mean {out['ref']['D_ref'].get('mean', math.nan):.5g} "
          f"(clip-weighted {out['ref']['D_ref_wmean']:.5g}) | D_plan median {out['ref']['D_plan'].get('median', math.nan):.5g} mean {out['ref']['D_plan'].get('mean', math.nan):.5g}")
    for name, v in out["families"].items():
        print(f"  {name:20s} D_ref med {v['D_ref']['median']:.5g} p90 {v['D_ref']['p90']:.5g} | D_plan med {v['D_plan']['median']:.5g} p90 {v['D_plan']['p90']:.5g} | w {v['clip_w_mean']:.2f} | n {v['D_ref']['n']}")
    if "hand_families" in out:
        h = out["hand_families"]
        print(f"[probe] hand-contact families {h['families']}: D_ref median {h['D_ref']['median']:.5g} p90 {h['D_ref']['p90']:.5g} (0.5 x median {0.5 * h['D_ref']['median']:.5g}) | "
              f"D_plan median {h['D_plan']['median']:.5g} | n {h['D_ref']['n']}")
    if "command" in out:
        print_command(out["command"])
    for name, v in out["goal_types"].items():
        print(f"  goal {name:15s} D_plan med {v['median']:.5g} p90 {v['p90']:.5g} | n {v['n']}")
    if a.grad_updates > 0:
        kl.log_row()  # (reset the accumulators)
        runner.it = max(runner.it, int(runner.cfg.get("vfs_warmup_iters", 0)))  # (Stage 3: past the Vfs warmup, the goal starts enter the loss)
        for _ in range(a.grad_updates):
            runner.policy_update()
        row, msg = kl.log_row()
        g = {k: row[k] for k in ("kl/gnorm/return", "kl/gnorm/ref_at_lambda1", "kl/gnorm/plan_at_lambda1")}
        lam_a = a.share * g["kl/gnorm/return"] / max(g["kl/gnorm/ref_at_lambda1"], 1e-12)
        lam_b = a.share * g["kl/gnorm/return"] / max(g["kl/gnorm/plan_at_lambda1"], 1e-12)
        out["grad"] = {**g, "updates": a.grad_updates, "share": a.share, "lambda0_ref": lam_a, "lambda0_plan": lam_b}
        print(f"[probe] {a.grad_updates} updates: |g_return| {g['kl/gnorm/return']:.4g}, |g D_ref| at lambda 1 {g['kl/gnorm/ref_at_lambda1']:.4g}, "
              f"|g D_plan| {g['kl/gnorm/plan_at_lambda1']:.4g} -> lambda0 for a {a.share:.0%} share: ref {lam_a:.3g}, plan {lam_b:.3g}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"[probe] -> {a.out}")


if __name__ == "__main__":
    main()

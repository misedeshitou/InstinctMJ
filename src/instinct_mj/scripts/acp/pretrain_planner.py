"""Pretrain the Stage 2 contact planner on a Stage 1 tracker's successful episodes, labelled in hindsight or (``--labels command``) with
the contact command the env gave the tracker at every step.

Two steps:

``collect``: the Stage 2 task env and runner (``train_planner``) load a Stage 1 checkpoint (``runner.load``: the policy; the iteration
restarts at 0, so ``eta_obs`` = 0 and the tracker follows the reference contacts) and only collect: the runner's own recorder,
success filter (start <= 0.1, end >= 0.9 of the clip), hindsight labels and (group, clip) replay rings, exactly as in Stage 2, without
any world-model / policy / planner update. ``--train-steps`` collection steps fill the training replay, then a fresh replay gets
``--val-steps`` more (later episodes, a held-out set). Both are saved (``replay_train.pt`` / ``replay_val.pt``: the rings per
(group, clip), the group names).

``train``: a planner (random init) is trained on ``replay_train.pt`` with the Stage 2 trainer (``PlannerTrainer``: Adam lr 1e-4, batch
4096, the group-uniform / clip-uniform sampling of ``PartitionedReplay``) and optionally the hands' BCE ``pos_weight`` on some groups.
Every ``--eval-every`` steps the planner is scored on ``replay_val.pt`` per group: per body family the label rate, the mean occupancy
and recall / precision / false-positive rate at the thresholds of ``--thresholds``, the top-1 target error. Saves ``planner_<tag>.pt``
(the ``AttentionContactPlanner`` state dict, for ``--agent.planner-checkpoint``) and ``metrics_<tag>.json``.

    python -m instinct_mj.scripts.acp.pretrain_planner collect <S1 run>/model_30000.pt --out <dir>
    python -m instinct_mj.scripts.acp.pretrain_planner train --out <dir> --tag s30
    instinct-train Instinct-ACP-Stage2-RP1-v1 --agent.load-run <S1 run> --agent.load-checkpoint model_30000.pt --agent.planner-checkpoint <dir>/planner_s30.pt
    instinct-train Instinct-ACP-Stage3-RP1-v1 --agent.load-run <S2 run> --agent.load-checkpoint model_10000.pt

The defaults (since 2026-12-15) are the SCAN-G1-S3D3K settings: collect 6000 + 1500 steps with command labels; Stage 2 finds
``replay_train.pt`` beside the planner checkpoint (25 % of every planner batch) and Stage 3 the replays Stage 2 saved beside its checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1

if os.environ.get("ACP_DATASET"):
    dataset = os.path.expanduser(os.environ["ACP_DATASET"])
    buffer = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buffer.path, buffer.metadata_yaml = dataset, os.path.join(dataset, "metadata.yaml")

from instinct_mj.rl.acp.planner import HANDS, NUM_BODIES, AttentionContactPlanner, points_physical  # noqa: E402
from instinct_mj.rl.acp.robot_profile import CONTACT_BODIES  # noqa: E402
from instinct_mj.rl.acp.stage2 import PartitionedReplay, PlannerTrainer, load_saved_replay  # noqa: E402

FAMILIES = {"knee": (0, 1), "foot": (3, 4), "elbow": (5, 6), "hand": tuple(HANDS)}
assert all(CONTACT_BODIES[i].endswith(f) for f, ids in FAMILIES.items() for i in ids)


# ----------------------------------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------------------------------
def save_replay(replay: PartitionedReplay, group_names: list[str], group_datasets: dict, clip_names: list[str], path: str, meta: dict | None = None) -> dict:
    """``meta``: stored with the rings (``planb``: the label switches, ``labels``: the label source), checked when a run mixes the replay in."""
    rings = []
    for tt, d in replay.ref_tiles.items():
        for tile, r in d.items():
            if len(r) == 0:
                continue
            rings.append(dict(type=int(tt), tile=int(tile), data={k: v[: len(r)].cpu() for k, v in r.data.items()}))
    torch.save(dict(group_names=group_names, group_datasets={g: sorted(v) for g, v in group_datasets.items()}, clip_names=clip_names, rings=rings, **(meta or {})), path)
    per_group = {}
    for ring in rings:
        g = group_names[ring["type"]]
        per_group[g] = per_group.get(g, 0) + ring["data"]["proprio"].shape[0]
    return dict(samples=sum(per_group.values()), clips=len(rings), per_group=per_group)


def collect(args) -> None:
    import yaml

    import instinct_mj.tasks  # noqa: F401  (registers the tasks)
    from instinct_mj.rl import InstinctRlVecEnvWrapper
    from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls

    device = "cuda:0"
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cfg = load_env_cfg(args.task)
    if args.num_envs:
        cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(args.task).to_dict()
    agent.update(train_planner=True, planner_checkpoint="", planner_ref_tile_capacity=args.tile_capacity, planner_ref_budget_gb=args.budget_gb,
                 compile=False, compile_policy=False, planner_label_source=args.labels, planner_strict_success=False, planner_pretrain_replay="",
                 planner_update_start_iter=0)  # (no update happens; 0: no frozen-random-planner warning)
    runner = load_runner_cls(args.task)(vec, agent, None, device)
    runner.load(args.checkpoint)
    assert runner.it == 0, f"the runner continues at iteration {runner.it}: not a Stage 1 checkpoint into a restarting stage"
    runner.resume_path = None  # the policy only: no sidecar (no update happens)
    runner.setup_training()
    eta_obs, eta_rew = runner.eta()
    assert eta_obs == 0.0, f"eta_obs {eta_obs} at iteration 0: the collection must follow the reference contacts"
    motion_files = next(iter(runner.unwrapped.scene["motion_reference"].motion_buffers.values())).yaml_data["motion_files"]
    clip_names = [os.path.splitext(os.path.basename(e.get("motion_file", e.get("file", str(i)))))[0] for i, e in enumerate(motion_files)]
    print(f"[collect] {args.task} from {args.checkpoint}: {runner.N} envs, eta_obs {eta_obs} eta_rew {eta_rew}, groups {runner.group_names}, "
          f"ring capacity {runner.replay.ref_tile_capacity}", flush=True)
    from instinct_mj.tasks.acp import planb

    # planb: the switches of the labels (footprint, persistent-contact fallback) and of the stored planner scan (``train`` copies them next to the planner)
    summary = dict(checkpoint=args.checkpoint, task=args.task, num_envs=runner.N, ring_capacity=runner.replay.ref_tile_capacity, dataset=os.environ.get("ACP_DATASET", ""),
                   planb=planb.config(), labels=args.labels)
    for split, steps in (("train", args.train_steps), ("val", args.val_steps)):
        if split == "val":  # a fresh replay: the held-out episodes end after the training ones (the recorder keeps the running episodes)
            runner.replay = runner.make_replay()
            runner.replay.limit_reference_memory(int(args.budget_gb * 2**30), len(runner.clip_group))
        stats = {"ep_len": [], "term": [], "done": [], "jl_soft": [], "rec_episodes": [], "rec_samples": []}
        t0, done = time.time(), 0
        while done < steps:
            n = min(args.chunk, steps - done)
            runner.collect(n, stats)
            done += n
            print(f"[collect {split}] {done}/{steps} steps {time.time() - t0:.0f} s | successful episodes {int(sum(stats['rec_episodes']))} "
                  f"samples {int(sum(stats['rec_samples']))} replay {len(runner.replay)}", flush=True)
        info = save_replay(runner.replay, runner.group_names, runner.group_datasets, clip_names, os.path.join(args.out, f"replay_{split}.pt"),
                           meta=dict(planb=summary["planb"], labels=args.labels, checkpoint=args.checkpoint))
        info.update(steps=steps, episodes=int(sum(stats["rec_episodes"])), recorded_samples=int(sum(stats["rec_samples"])))
        summary[split] = info
        print(f"[collect {split}] saved {info}", flush=True)
    with open(os.path.join(args.out, "collect.json"), "w") as f:
        json.dump(summary, f, indent=1)


# ----------------------------------------------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------------------------------------------
def load_replay(path: str, device: str) -> tuple[PartitionedReplay, dict]:
    return load_saved_replay(path, device)


@torch.no_grad()
def evaluate(planner: AttentionContactPlanner, saved: dict, device: str, thresholds: list[float], batch: int = 8192) -> dict:
    """Every stored validation sample, per group (and "all" = group-uniform mean)."""
    planner.eval()
    out: dict[str, dict] = {}
    by_group: dict[str, list] = {}
    for r in saved["rings"]:
        g = saved["group_names"][r["type"]]
        by_group.setdefault("/".join(saved.get("group_datasets", {}).get(g, [])) + f" {g}", []).append(r["data"])
    for g, rings in sorted(by_group.items()):
        data = {k: torch.cat([d[k] for d in rings]) for k in rings[0]}
        P, L, E, F = [], [], [], []
        for i in range(0, data["proprio"].shape[0], batch):
            x = {k: v[i : i + batch].to(device, torch.float32 if k != "target_flag" else torch.bool) for k, v in data.items()}
            o = planner(x["proprio"], x["goal"], x["points"])
            P.append(torch.sigmoid(o["occ_logit"]))
            L.append(x["target_flag"])
            pts = points_physical(x["points"])
            top = torch.gather(pts[:, None].expand(-1, NUM_BODIES, -1, -1), 2, o["alpha"].argmax(-1)[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
            E.append((top - x["target_pos"]).norm(dim=-1))
            F.append(F_bce(o["occ_logit"], x["target_flag"]))
        p, lab, err, bce = torch.cat(P), torch.cat(L), torch.cat(E), torch.cat(F)
        res = dict(samples=int(p.shape[0]), occ_bce=float(bce.mean()))
        for fam, ids in FAMILIES.items():
            ids = list(ids)
            pf, lf, ef = p[:, ids], lab[:, ids], err[:, ids]
            fr = dict(label_rate=float(lf.float().mean()), label_rate_either=float(lf.any(-1).float().mean()), occ_mean=float(pf.mean()),
                      occ_mean_pos=float(pf[lf].mean()) if lf.any() else float("nan"), top1_err=float(ef[lf].mean()) if lf.any() else float("nan"))
            for th in thresholds:
                pred = pf > th
                tp, fp, fn = (pred & lf).sum(), (pred & ~lf).sum(), (~pred & lf).sum()
                fr[f"th{th:g}"] = dict(recall=float(tp / (tp + fn).clamp_min(1)), precision=float(tp / (tp + fp).clamp_min(1)),
                                       false_pos=float(fp / (~lf).sum().clamp_min(1)), pred_rate=float(pred.float().mean()))
            res[fam] = fr
        out[g] = res
    return out


def F_bce(logit: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.binary_cross_entropy_with_logits(logit, flag.float(), reduction="none").mean(-1)


def summary_line(m: dict, th: float) -> str:
    parts = []
    for g, r in m.items():
        h = r["hand"]
        parts.append(f"{g[:12]}: hand lab {h['label_rate']:.2f} occ {h['occ_mean']:.2f} R {h[f'th{th:g}']['recall']:.2f} P {h[f'th{th:g}']['precision']:.2f} "
                     f"FP {h[f'th{th:g}']['false_pos']:.3f}")
    return " | ".join(parts)


def train(args) -> None:
    device = "cuda:0"
    torch.manual_seed(args.seed)
    replay, saved = load_replay(os.path.join(args.out, "replay_train.pt"), device)
    val = torch.load(os.path.join(args.out, "replay_val.pt"), map_location="cpu", weights_only=False)
    groups = saved["group_names"]
    assert val["group_names"] == groups
    table = None
    if args.hand_pos_weight != 1.0:
        ds = saved["group_datasets"]
        chosen = [g.strip() for g in args.hand_pos_weight_groups.split(",") if g.strip()]
        match = lambda n, g: n == g or n in ds[g]  # noqa: E731  (a metadata group or the dataset of its clips, as ACPRunner.hand_weight_types)
        missing = [n for n in chosen if not any(match(n, g) for g in groups)]
        assert chosen and not missing, f"{missing} match no group {groups} nor dataset"
        table = torch.tensor([args.hand_pos_weight if any(match(n, g) for n in chosen) else 1.0 for g in groups])
        print(f"[train {args.tag}] hand pos_weight groups: {[g for g, w in zip(groups, table.tolist()) if w != 1.0]}", flush=True)
    proprio_dim = saved["rings"][0]["data"]["proprio"].shape[1]
    planner = AttentionContactPlanner(proprio_dim=proprio_dim).to(device)
    trainer = PlannerTrainer(device, lr=args.lr, planner=planner, updates_per_iter=1, batch_size=args.batch, sub_batches=args.sub_batches,
                             min_entries=1, hand_pos_weight=table)
    thresholds = [float(x) for x in args.thresholds.split(",")]
    print(f"[train {args.tag}] {len(replay)} samples, groups {groups}, hand pos_weight {args.hand_pos_weight} on {args.hand_pos_weight_groups if table is not None else '-'}", flush=True)
    history = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        losses = trainer.update(replay)
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(planner, val, device, thresholds)
            history.append(dict(step=step, train=losses, val=m))
            print(f"[train {args.tag}] step {step} {time.time() - t0:.0f} s | train occ {losses['occupancy']:.4f} aff {losses['affordance']:.3f} | "
                  f"{summary_line(m, 0.5)}", flush=True)
    torch.save(planner.state_dict(), os.path.join(args.out, f"planner_{args.tag}.pt"))
    collect_json = os.path.join(args.out, "collect.json")
    recorded = json.load(open(collect_json)).get("planb") if os.path.exists(collect_json) else None
    if recorded is not None:  # the runner checks them when it loads the planner (``planb.check_planner``)
        with open(os.path.join(args.out, f"planner_{args.tag}.planb.json"), "w") as f:
            json.dump(recorded, f, indent=1)
    else:
        print(f"[train {args.tag}] {collect_json} records no plan-B switches (collected before 2026-12-10): no planner_{args.tag}.planb.json", flush=True)
    with open(os.path.join(args.out, f"metrics_{args.tag}.json"), "w") as f:
        json.dump(dict(args=vars(args), groups=groups, history=history), f, indent=1)
    print(f"[train {args.tag}] saved {os.path.join(args.out, f'planner_{args.tag}.pt')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("checkpoint", help="Stage 1 model_<it>.pt")
    c.add_argument("--task", default="Instinct-ACP-Stage2-RP1-v1")
    c.add_argument("--out", required=True)
    c.add_argument("--num-envs", type=int, default=0, help="0: the task's")
    c.add_argument("--train-steps", type=int, default=6000)
    c.add_argument("--val-steps", type=int, default=1500)
    c.add_argument("--chunk", type=int, default=100)
    c.add_argument("--tile-capacity", type=int, default=20000, help="samples per clip ring (Stage 2: 5000)")
    c.add_argument("--budget-gb", type=float, default=8.0)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--labels", choices=("hindsight", "command"), default="command",
                   help="command (default since 2026-12-15, SCAN-G1-S3D3K): the env's contact command of every step (user 2026-12-10); hindsight: the robot's own next contacts (the paper)")
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--tag", required=True)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--sub-batches", type=int, default=1)
    t.add_argument("--hand-pos-weight", type=float, default=1.0)
    t.add_argument("--hand-pos-weight-groups", default="ladder_climbing,climbing")
    t.add_argument("--thresholds", default="0.5,0.35,0.25")
    t.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    (collect if args.cmd == "collect" else train)(args)


if __name__ == "__main__":
    main()

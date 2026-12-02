"""Does the world model of an ACP run see the force grasp of the ladder clips? Its k-step prediction error split by the grasp state.

The force grasp (``tasks/acp/grasp.py``, ``ACP_GRASP=1``) pulls a holding hand onto its bar with an external force (up to 250 N). Neither the hold nor its
anchor is an input of the world model (``ACPRunner._ctx``): from the same state and action the next state differs between a held and a free hand. This
script loads a run's checkpoint (policy, world model, normalizers, bins: as a resume), collects real transitions with the current policy exactly as the
training does (action noise, domain randomization, return-bin starts), records per transition the share of its physics substeps with a held / an
eligible hand and the grasp force, and then rolls the world model out over sampled complete windows (``wm_window`` steps, as ``wm_update``).

Per window category it prints the Bryson-weighted state error of ``wm_update`` (``e1`` first step, ``e8`` last step: the logged ``wm/err_8step``), the
signed pelvis height error (prediction - real) and the hand position error at the last step. A hidden hold shows as (i) a larger error of the ladder
windows with a hold change (engage / release / slip) and (ii) opposite height biases: held windows predicted too low (the model misses the pull),
eligible-but-free windows predicted too high.

    ACP_DATASET=<dir> ACP_GRASP=1 ... CUDA_VISIBLE_DEVICES=<gpu> python -m instinct_mj.scripts.acp.diag_wm_grasp <run>/model_<it>.pt \
        [--task Instinct-ACP-Track-RP1-v1] [--num-envs 2048] [--steps 300] [--windows 262144] [--out diag.json]

Set the same ``ACP_*`` variables as the run (the env and its terminations are built from them).
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import yaml

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.motion import PELVIS
from instinct_mj.rl.acp.runner import wm_loss_blocks, wm_state_error
from instinct_mj.tasks.acp.grasp import bar_closest
from instinct_mj.rl.supermimic.mdp import unflatten_state
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls

HANDS = (7, 8)  # left_hand, right_hand in CONTACT_LINKS order (robot_profile.CONTACT_BODIES)
G_KEYS = ("g_held", "g_elig", "g_nheld", "g_force", "g_switch")
G_HAND_KEYS = {"g_held_h": 2, "g_bar": 2, "g_origin": 3, "g_fvec": 6}  # per hand: held share of the substeps, bar id of the step (-1: none); terrain origin of the bars
BLOCKS = ("root_pos", "root_rot", "joint_pos", "joint_vel")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="Instinct-ACP-Track-RP1-v1")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=300, help="collected control steps (the replay buffer holds exactly these)")
    parser.add_argument("--windows", type=int, default=262144, help="sampled complete world-model windows")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--probe-windows", type=int, default=524288, help="one-step windows sampled for the residual regression probe (0: off)")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda:0"

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(args.task).to_dict()
    saved = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "agent.yaml")
    if os.path.isfile(saved):  # the runner options of the run (world-model inputs, window, nominal scales, ...)
        agent.update({k: v for k, v in yaml.safe_load(open(saved)).items() if not isinstance(v, dict) and k in agent})
    else:
        print(f"[diag] no {saved}: the task's default runner options", flush=True)
    agent.update(compile=False, compile_policy=False, buffer_steps=args.steps, planner_record_steps=1)
    for key in ("cuda_graph_wm", "cuda_graph_policy"):
        if key in agent:
            agent[key] = False
    runner = load_runner_cls(args.task)(vec, agent, None, device)
    runner.load(args.checkpoint)
    runner.setup_training()  # reads the sidecar: world model, critic, xi encoding, return bins
    grasp = env.grasp
    if grasp is None:
        raise SystemExit("the env has no force grasp (ACP_GRASP off, or no ladder clip in the dataset)")
    N = args.num_envs

    # per-transition grasp record: accumulated over the physics substeps of the control step (HandGrasp.apply runs before every substep)
    acc = {k: torch.zeros(N, device=device) for k in ("held", "elig", "nheld", "force", "switch")}
    acc_h = {"fvec": torch.zeros(N, 2, 3, device=device), "held_h": torch.zeros(N, 2, device=device), "bar": torch.full((N, 2), -1.0, device=device), "origin": torch.zeros(N, 3, device=device)}
    nsub = {"n": 0}
    apply0 = grasp.apply

    def apply_and_record() -> None:
        apply0()
        core = grasp.core
        acc["held"] += core.held.any(-1).float()
        acc["elig"] += (grasp.bar_id >= 0).any(-1).float()
        acc["nheld"] += core.held.float().sum(-1)
        acc["force"] += core.force.norm(dim=-1).sum(-1)
        acc["switch"] += (core.engaged | core.broke).any(-1).float()
        acc_h["held_h"] += core.held.float()
        acc_h["fvec"] += core.force
        acc_h["bar"] = grasp.bar_id.float()
        acc_h["origin"] = grasp.origin.clone()
        nsub["n"] += 1

    grasp.apply = apply_and_record
    buf = runner.buffer
    T = buf.data["done"].shape[0]
    for k in G_KEYS:
        buf.data[k] = torch.zeros(T, N, device=device)
    for k, dim in G_HAND_KEYS.items():
        buf.data[k] = torch.zeros(T, N, dim, device=device)
    buf.window_keys = (*type(buf).window_keys, *G_KEYS, *G_HAND_KEYS)
    add0 = buf.add

    def add_with_grasp(tr: dict) -> None:
        n = max(nsub["n"], 1)
        tr = dict(tr)
        tr.update(g_held=acc["held"] / n, g_elig=acc["elig"] / n, g_nheld=acc["nheld"] / n, g_force=acc["force"] / n, g_switch=(acc["switch"] > 0).float(),
                  g_held_h=acc_h["held_h"] / n, g_bar=acc_h["bar"].clone(), g_origin=acc_h["origin"].clone(), g_fvec=(acc_h["fvec"] / n).flatten(1))
        for v in acc.values():
            v.zero_()
        acc_h["held_h"].zero_()
        acc_h["fvec"].zero_()
        nsub["n"] = 0
        add0(tr)

    buf.add = add_with_grasp

    stats = {"ep_len": [], "term": [], "done": [], "jl_soft": [], "rec_episodes": [], "rec_samples": []}
    print(f"[diag] collecting {args.steps} steps x {N} envs with the policy of {args.checkpoint} (iteration {runner.checkpoint_it})", flush=True)
    runner.collect(args.steps, stats)
    assert buf.size == args.steps, (buf.size, args.steps)

    # clip -> source dataset (metadata.yaml of the motion folder)
    folder = os.path.dirname(next(iter(env.scene["motion_reference"].motion_buffers.values()))._all_motion_files[0])
    meta = yaml.safe_load(open(os.path.join(os.path.dirname(folder), "metadata.yaml")))
    src_of = {os.path.splitext(os.path.basename(e["motion_file"]))[0]: e.get("dataset", "?").removeprefix("acp_motions_").removeprefix("rp1_") for e in meta["motion_files"]}
    fams = sorted(set(src_of.values()))
    fam_of_clip = torch.tensor([fams.index(src_of.get(n, "?")) if src_of.get(n, "?") in fams else -1 for n in runner.motion_names], device=device)
    ladder_fam = [i for i, f in enumerate(fams) if f.startswith("ladder")]

    rows_all = buf._row(torch.arange(buf.size, device=device))
    elig_tr = buf.data["g_elig"][rows_all]
    print(f"[diag] transitions with an eligible hand {float((elig_tr > 0).float().mean()):.4f}, with a held hand {float((buf.data['g_held'][rows_all] > 0).float().mean()):.4f}; "
          f"held share of the eligible substeps {float(buf.data['g_held'][rows_all].sum() / elig_tr.sum().clamp(min=1)):.3f}", flush=True)

    k = runner.cfg["wm_window"]
    names = ("ladder/held_all", "ladder/held_all_2hands", "ladder/held_all_1hand", "ladder/eligible_free", "ladder/hold_change", "ladder/no_bar", "ladder/other",
             *[f"non-ladder/{f}" for f in fams if not f.startswith("ladder")], "non-ladder/all")
    agg = {n: {m: [] for m in ("e1", "e8", "emean", "dz1", "dz8", "pel8", "hand8", "hand_dz8", "force", *BLOCKS, "arm_q", "leg_q", "arm_qd", "leg_qd")} for n in names}
    jn = list(env.scene["robot"].joint_names)
    arm = torch.tensor([any(t in n for t in ("shoulder", "elbow", "wrist")) for n in jn], device=device)
    leg = torch.tensor([any(t in n for t in ("hip", "knee", "ankle")) for n in jn], device=device)
    hand_names = ("hand_held", "hand_free_eligible")
    hagg = {n: {m: [] for m in ("dbar_real", "dbar_diff", "toward", "err")} for n in hand_names}
    kin = runner.kin
    with torch.no_grad():
        done_w = 0
        while done_w < args.windows:
            B = min(args.batch, args.windows - done_w)
            w = buf.sample_complete_windows(B, k)
            xi_n = runner.mdp.normalize_xi(runner.xi_of(w["env"], w["xi_dyn"][:, 0]))
            S_hat, _ = runner._rollout_windows(w, xi_n)
            S_real = unflatten_state(w["s1"].flatten(0, 1))
            e = wm_state_error(S_hat, unflatten_state(w["s1"]), runner.wm_nominal)  # (B, k)
            p_hat = kin.forward(*(x.flatten(0, 1) for x in S_hat))[0].view(B, k, -1, 3)
            p_real = kin.forward(*S_real)[0].view(B, k, -1, 3)
            d = p_hat - p_real
            dz = d[:, :, PELVIS, 2]
            pel8 = d[:, -1, PELVIS].norm(dim=-1)
            hand8 = d[:, -1, list(HANDS)].norm(dim=-1).mean(-1)
            hand_dz8 = d[:, -1, list(HANDS), 2].mean(-1)
            clip = runner.motion.clip_id[w["f1"][:, 0]]
            fam = fam_of_clip[clip]
            lad = torch.zeros_like(fam, dtype=torch.bool)
            for i in ladder_fam:
                lad |= fam == i
            gh, ge, gn, gs = w["g_held"], w["g_elig"], w["g_nheld"], w["g_switch"]
            held_all = gh.amin(1) >= 0.999
            change = (gs.amax(1) > 0) | ((gh.amax(1) > 0) & ~held_all)
            free = (gh.amax(1) == 0) & (ge.amin(1) >= 0.999)
            no_bar = (ge.amax(1) == 0) & (gh.amax(1) == 0)
            cats = {
                "ladder/held_all": lad & held_all & ~change,
                "ladder/held_all_2hands": lad & held_all & ~change & (gn.mean(1) >= 1.5),
                "ladder/held_all_1hand": lad & held_all & ~change & (gn.mean(1) < 1.5),
                "ladder/eligible_free": lad & free,
                "ladder/hold_change": lad & change,
                "ladder/no_bar": lad & no_bar,
            }
            cats["ladder/other"] = lad & ~(cats["ladder/held_all"] | free | change | no_bar)
            for i, f in enumerate(fams):
                if not f.startswith("ladder"):
                    cats[f"non-ladder/{f}"] = fam == i
            cats["non-ladder/all"] = ~lad
            pred_b, real_b = wm_loss_blocks(tuple(x[:, -1] for x in S_hat)), wm_loss_blocks(tuple(x.view(B, k, *x.shape[1:])[:, -1] for x in S_real))
            width = sum(x.shape[-1] for x in pred_b)
            blk = {name: ((x - y) ** 2).sum(-1) / nom**2 / width for name, x, y, nom in zip(BLOCKS, pred_b, real_b, runner.wm_nominal)}
            dq, dqd = (pred_b[2] - real_b[2]) ** 2, (pred_b[3] - real_b[3]) ** 2
            if dq.shape[-1] == len(jn):
                blk.update(arm_q=dq[:, arm].mean(-1).sqrt(), leg_q=dq[:, leg].mean(-1).sqrt(), arm_qd=dqd[:, arm].mean(-1).sqrt(), leg_qd=dqd[:, leg].mean(-1).sqrt())
            # per hand: the bar of the last transition, its surface distance from the real / predicted hand link at the last state
            bar, org = w["g_bar"][:, -1].long(), w["g_origin"][:, -1]
            idx = bar.clamp(min=0)
            ph, pr = p_hat[:, -1, list(HANDS)], p_real[:, -1, list(HANDS)]
            geo = (grasp.bar_center[idx] + org.unsqueeze(1), grasp.bar_rot[idx], grasp.bar_half[idx], grasp.bar_kind[idx])
            q_r, _, d_r = bar_closest(pr, *geo)
            _, _, d_h = bar_closest(ph, *geo)
            u = torch.nn.functional.normalize(q_r - pr, dim=-1)
            toward = ((ph - pr) * u).sum(-1)
            hh, hb = w["g_held_h"], w["g_bar"]
            same_bar = (hb == hb[:, -1:]).all(1) & (bar >= 0)
            hcat = {"hand_held": lad.unsqueeze(-1) & same_bar & (hh.amin(1) >= 0.999),
                    "hand_free_eligible": lad.unsqueeze(-1) & same_bar & (hh.amax(1) == 0)}
            for n, m in hcat.items():
                if bool(m.any()):
                    hagg[n]["dbar_real"].append(d_r[m].cpu()), hagg[n]["dbar_diff"].append((d_h - d_r)[m].cpu())
                    hagg[n]["toward"].append(toward[m].cpu()), hagg[n]["err"].append((ph - pr).norm(dim=-1)[m].cpu())
            vals = {**blk, "e1": e[:, 0], "e8": e[:, -1], "emean": e.mean(1), "dz1": dz[:, 0], "dz8": dz[:, -1], "pel8": pel8, "hand8": hand8, "hand_dz8": hand_dz8,
                    "force": w["g_force"].mean(1)}
            for n, m in cats.items():
                if bool(m.any()):
                    for key, v in vals.items():
                        agg[n][key].append(v[m].float().cpu())
            done_w += B

    print(f"\n[diag] {args.windows} sampled complete {k}-step windows; errors at the first (e1) / last (e8) step, e8 = the logged wm/err_8step; "
          f"dz = predicted - real pelvis height [m]; pel8 / hand8 = |position error| at step {k} [m]; hand_dz8 = signed hand height error [m]")
    hdr = f"{'category':34s} {'windows':>8s} {'e1':>8s} {'e8':>8s} {'e8 med':>8s} {'e8 p90':>8s} {'dz1':>8s} {'dz8':>8s} {'|dz8|':>7s} {'pel8':>7s} {'hand8':>7s} {'hand_dz8':>8s} {'force N':>8s}"
    print(hdr)
    out = {}
    for n in names:
        if not agg[n]["e8"]:
            print(f"{n:34s} {0:8d}")
            continue
        v = {key: torch.cat(x) for key, x in agg[n].items()}
        row = {
            "windows": int(v["e8"].numel()), "e1": float(v["e1"].mean()), "e8": float(v["e8"].mean()), "e8_median": float(v["e8"].median()),
            "e8_p90": float(v["e8"].quantile(0.9)) if v["e8"].numel() < 16_000_000 else float("nan"), "dz1": float(v["dz1"].mean()), "dz8": float(v["dz8"].mean()),
            "abs_dz8": float(v["dz8"].abs().mean()), "pel8": float(v["pel8"].mean()), "hand8": float(v["hand8"].mean()), "hand_dz8": float(v["hand_dz8"].mean()),
            "force": float(v["force"].mean()),
        }
        out[n] = row
        print(f"{n:34s} {row['windows']:8d} {row['e1']:8.4f} {row['e8']:8.4f} {row['e8_median']:8.4f} {row['e8_p90']:8.4f} {row['dz1']:+8.4f} {row['dz8']:+8.4f} "
              f"{row['abs_dz8']:7.4f} {row['pel8']:7.4f} {row['hand8']:7.4f} {row['hand_dz8']:+8.4f} {row['force']:8.1f}")
    print(f"\n[diag] e8 by block (sum = e8) and the RMS joint errors at step {k} [rad, rad/s] (arm: shoulder / elbow / wrist, leg: hip / knee / ankle):")
    print(f"{'category':34s} " + " ".join(f"{b:>9s}" for b in BLOCKS) + f" {'arm_q':>7s} {'leg_q':>7s} {'arm_qd':>7s} {'leg_qd':>7s}")
    for n in names:
        if agg[n]["e8"] and agg[n]["arm_q"]:
            v = {key: torch.cat(agg[n][key]).mean() for key in (*BLOCKS, "arm_q", "leg_q", "arm_qd", "leg_qd")}
            out.setdefault(n, {}).update({key: float(x) for key, x in v.items()})
            print(f"{n:34s} " + " ".join(f"{float(v[b]):9.4f}" for b in BLOCKS) + f" {float(v['arm_q']):7.4f} {float(v['leg_q']):7.4f} {float(v['arm_qd']):7.3f} {float(v['leg_qd']):7.3f}")
    print(f"\n[diag] per hand on the ladder clips, same bar over the window, at step {k}: surface distance of the real hand link to its bar, predicted - real distance "
          f"(> 0: the model leaves the hand further from the bar), the predicted displacement toward the bar (> 0: more pull than real) [mm]")
    print(f"{'hand':22s} {'hands':>8s} {'d_real':>8s} {'d_pred-d_real':>14s} {'med':>8s} {'toward':>8s} {'med':>8s} {'|err|':>8s}")
    for n in hand_names:
        if hagg[n]["err"]:
            v = {key: torch.cat(x) * 1000 for key, x in hagg[n].items()}
            out[n] = {key: float(x.mean()) for key, x in v.items()} | {"hands": int(v["err"].numel())}
            print(f"{n:22s} {v['err'].numel():8d} {float(v['dbar_real'].mean()):8.1f} {float(v['dbar_diff'].mean()):+14.1f} {float(v['dbar_diff'].median()):+8.1f} "
                  f"{float(v['toward'].mean()):+8.1f} {float(v['toward'].median()):+8.1f} {float(v['err'].mean()):8.1f}")
    held = agg["ladder/held_all"]
    if held["e8"]:
        f_, e8 = torch.cat(held["force"]), torch.cat(held["e8"])
        print("\n[diag] ladder/held_all by the mean grasp force of the window (sum over the hands):")
        for lo, hi in ((0, 100), (100, 200), (200, 300), (300, 1e9)):
            m = (f_ >= lo) & (f_ < hi)
            if bool(m.any()):
                print(f"   {lo:4.0f}-{hi if hi < 1e9 else 'inf':>4} N: {int(m.sum()):7d} windows, e8 {float(e8[m].mean()):.4f}")
    if args.probe_windows:
        out["probe"] = probe(args, runner, buf, grasp, lad_of_clip=lambda c: torch.isin(fam_of_clip[c], torch.tensor(ladder_fam, device=device)), arm=arm, device=device)
    if args.out:
        json.dump({"checkpoint": args.checkpoint, "iteration": runner.checkpoint_it, "num_envs": N, "steps": args.steps, "window": k, "categories": out}, open(args.out, "w"), indent=1)
        print(f"[diag] wrote {args.out}")


def probe(args, runner, buf, grasp, lad_of_clip, arm, device) -> dict:
    """How much of the world model's ONE-step residual on the ladder steps with an eligible hand does the grasp force explain? Ridge regressions of the
    standardized residual (pelvis-frame root linear / angular velocity, joint velocities: s1 - prediction) on feature sets, test R^2 (20 % held out):
    grasp = the mean grasp force of the step per hand in the pelvis frame of s, its products with the arm joint angles (a crude Jacobian) and the held shares;
    shuffled = the same rows permuted (no information: R^2 ~ 0); contacts = the measured contact flags of the 9 links at s1 (the contact events the model
    must also predict: a reference for "contacts are hard"); both = grasp + contacts."""
    X_g, X_c, Y = [], [], []
    with torch.no_grad():
        done_w = 0
        while done_w < args.probe_windows:
            B = min(args.batch, args.probe_windows - done_w)
            done_w += B
            w = buf.sample_complete_windows(B, 1)
            clip = runner.motion.clip_id[w["f1"][:, 0]]
            m = lad_of_clip(clip) & (w["g_elig"][:, 0] > 0)
            if not bool(m.any()):
                continue
            w = {k_: (v[m] if torch.is_tensor(v) and v.shape[:1] == m.shape else v) for k_, v in w.items()}
            xi_n = runner.mdp.normalize_xi(runner.xi_of(w["env"], w["xi_dyn"][:, 0]))
            S_hat, _ = runner._rollout_windows(w, xi_n)
            S0, S1 = unflatten_state(w["s"][:, 0]), unflatten_state(w["s1"][:, 0])
            R0t = S0[1].transpose(-1, -2)
            res = torch.cat((torch.einsum("bij,bj->bi", R0t, S1[2] - S_hat[2][:, 0]), torch.einsum("bij,bj->bi", R0t, S1[3] - S_hat[3][:, 0]), S1[5] - S_hat[5][:, 0]), -1)
            F = torch.einsum("bij,bhj->bhi", R0t, w["g_fvec"][:, 0].view(-1, 2, 3)).flatten(1) / 100.0  # (B, 6), per 100 N
            qa = S0[4][:, arm] if S0[4].shape[-1] == arm.numel() else S0[4][:, :0]
            X_g.append(torch.cat((F, (F.unsqueeze(-1) * qa.unsqueeze(1)).flatten(1), w["g_held_h"][:, 0]), -1))
            X_c.append(w["contact"][:, 0].float())
            Y.append(res)
    if not Y:
        print("[probe] no ladder step with an eligible hand")
        return {}
    X_g, X_c, Y = torch.cat(X_g).double(), torch.cat(X_c).double(), torch.cat(Y).double()
    M = Y.shape[0]
    perm = torch.randperm(M, device=Y.device)
    test, train = perm[: M // 5], perm[M // 5:]
    Y = (Y - Y[train].mean(0)) / Y[train].std(0).clamp(min=1e-9)
    nj = Y.shape[1] - 6
    groups = {"all": slice(None), "root_lin_vel": slice(0, 3), "root_ang_vel": slice(3, 6), "joint_vel": slice(6, None)}
    arm_cols = (torch.arange(nj, device=Y.device)[arm.to(Y.device)] + 6) if arm.numel() == nj else None

    def r2(X: torch.Tensor) -> dict:
        X = torch.cat((X, torch.ones(M, 1, device=X.device, dtype=X.dtype)), -1)
        mu, sd = X[train].mean(0), X[train].std(0).clamp(min=1e-9)
        sd[-1], mu[-1] = 1.0, 0.0
        Xs = (X - mu) / sd
        A = Xs[train]
        W = torch.linalg.solve(A.T @ A + 1e-3 * len(train) * torch.eye(A.shape[1], device=A.device, dtype=A.dtype), A.T @ Y[train])
        E = Y[test] - Xs[test] @ W
        T_ = Y[test] - Y[test].mean(0)
        out = {g: float(1 - (E[:, sl] ** 2).sum() / (T_[:, sl] ** 2).sum()) for g, sl in groups.items()}
        if arm_cols is not None:
            out["arm_joint_vel"] = float(1 - (E[:, arm_cols] ** 2).sum() / (T_[:, arm_cols] ** 2).sum())
        return out

    sets = {"grasp": X_g, "shuffled grasp": X_g[torch.randperm(M, device=X_g.device)], "contacts": X_c, "grasp + contacts": torch.cat((X_g, X_c), -1)}
    res_all = {name: r2(X) for name, X in sets.items()}
    held_share = float((X_g[:, -2:].amax(-1) > 0).double().mean())
    print(f"\n[probe] one-step residual of the world model on {M} ladder steps with an eligible hand ({held_share:.2f} of them with a held hand), "
          f"{X_g.shape[1]} grasp features; test R^2 of ridge regressions (share of the residual variance the features explain):")
    cols = list(next(iter(res_all.values())).keys())
    print(f"{'features':18s} " + " ".join(f"{c:>14s}" for c in cols))
    for name, r in res_all.items():
        print(f"{name:18s} " + " ".join(f"{r[c]:14.3f}" for c in cols))
    return {"steps": M, "held_share": held_share, "r2": res_all}


if __name__ == "__main__":
    main()

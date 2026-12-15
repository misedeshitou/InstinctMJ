"""Teacher anchor of the tracker (``docs/plans/kl_teacher_anchor_g1.md``, section 4): the action distance to a frozen Stage 1 actor.

    D(o) = || pi(norm(o)) - pi_1(norm_1(o)) ||^2 / A

on DETACHED observations of the imagined states (each actor with its own input normalizer; the gradient reaches only the student's output):

- (a) ``ACP_KL_REF``: the counterfactual observation whose contact targets are the reference ones (only the target slice differs from the executed
  observation, the proprio history carries no targets). Reference starts only (Stage 2, the Stage 3 reference envs).
- (b) ``ACP_KL_PLAN``: the executed observation (the planner's targets where the planner was used); Stage 3 also on the goal-reaching starts, one
  group per arena type with its own target.

Every group g has a target delta_g and an adaptive weight lambda_g: every ``ADAPT_EVERY`` policy updates lambda_g doubles when the (clip-weighted) mean D
of the group is above 1.5 delta_g and halves when it is below delta_g / 1.5, kept in [lambda0 / 10, 100 lambda0]; it is not annealed. lambda0 = 0 only
logs D. Reference rows are weighted per clip (``ACP_KL_CLIP_W``: the clips the teacher itself fails get 0). ``ACP_KL_TEACHER`` alone logs D and the
gradient norms of every group without changing the update. The loss is computed on every ``stride``-th imagined step (about ``ROWS`` rows per update).

Capture-safe (``cuda_graph_policy``): lambda and the clip weights are buffers of this module (updated in place between updates), the module is part of
the runners' ``policy_graph_state``; the statistics leave the update as one vector and are reduced on the host (one sync per log / adaptation).

Switches (all off by default; the run is unchanged without ``ACP_KL_TEACHER``):
  ACP_KL_TEACHER=<model_<it>.pt>                                 the teacher actor and its policy normalizer (a Stage 1 checkpoint)
  ACP_KL_REF=on | <delta>[@<lambda0>]                            (a); 0 = log only
  ACP_KL_PLAN=on | <delta>[@<lambda0>][,<arena type>:<delta>|off...]   (b) of the reference starts (<delta>) and of the Stage 3 goal starts
                                                                 (per arena type: ``GOAL_DELTA`` unless overridden; off: that type is not anchored)
  ACP_KL_CLIP_W=<tsv>                                            clip weights (``scripts/acp/kl_clip_weights.py``); clips not in the table: 1
  ACP_KL_PROBE=<fraction>                                        probe envs that always execute the reference targets (monitor; ``ACPRunner``)
``on`` / a missing ``@<lambda0>`` take the calibrated values of the stage (``DELTA``, ``LAMBDA0``).
"""

from __future__ import annotations

import copy
import math
import os

import torch
import torch.nn as nn

ADAPT_EVERY = 50
"""Policy updates between two adaptations of lambda."""
ROWS = 16384
"""About this many imagined states per anchor term and update (every ``stride``-th step of the horizon)."""

# KLT-G1 step 1 calibration (docs/HISTORY.md, 2026-12-15, teacher S2EXP-G1 S1 m50000, sets/g1_main/v9).
DELTA = 0.20
"""delta of (a) and of (b) on the reference starts: 0.5 x the median D(o_ref) of EO75 S2 m10000 on ladder + climbing + get-up (0.407)."""
LAMBDA0 = {"s2": {"ref": 0.67, "plan": 0.70}, "s3": {"ref": 0.077, "plan": 0.023}}
"""lambda0 per stage: the anchor gradient at about 10 % of the actor gradient (EO75 S2 / S3 m10000). The return gradient of Stage 3 is an order of
magnitude smaller than that of Stage 2, hence a separate Stage 3 value."""
GOAL_DELTA: dict[str, float | None] = {"stairs_up": 0.92, "stairs_down": 1.05, "gap": 0.97, "beam": 1.02, "stepping_stones": 1.01,
                                       "climb_over": 0.97, "ladder": 1.81, "getup": None}
"""delta of (b) on the Stage 3 goal starts per arena type: the median D(o_plan) of EO75 S3 m10000 there, a deviation known to still pass these
terrains (the teacher itself reaches 0.22 overall on the goal arena at level 0). None = not anchored: get-up (median D 5.9, the teacher and EO75
S2 both 0.09 at level 0). Types not in the table take the delta of the reference starts."""


def _parse(name: str, per_type: bool, stage: str) -> tuple[float, float, dict[str, float | None]] | None:
    """``on`` | ``<delta>[@<lambda0>][,<type>:<delta>|off...]`` of the variable ``name`` (unset / "0" / "off": None); ``on`` and a missing
    lambda0 take the calibrated values of ``stage`` ("s2" / "s3")."""
    v = os.environ.get(name, "").strip()
    if not v or v.lower() in ("0", "off", "none"):
        return None
    head, *rest = [x.strip() for x in v.split(",") if x.strip()]
    lam_default = LAMBDA0[stage]["ref" if name == "ACP_KL_REF" else "plan"]
    if head.lower() == "on":
        delta, lam0 = DELTA, lam_default
    else:
        d, lam = head.split("@", 1) if "@" in head else (head, None)
        delta, lam0 = float(d), lam_default if lam is None else float(lam)
    if delta <= 0 or lam0 < 0:
        raise ValueError(f"{name}={v!r}: delta must be > 0 and lambda0 >= 0")
    over: dict[str, float | None] = {}
    for r in rest:
        if not per_type or ":" not in r:
            raise ValueError(f"{name}={v!r}: expected on | <delta>[@<lambda0>]" + ("[,<arena type>:<delta>|off...]" if per_type else ""))
        k, x = (s.strip() for s in r.split(":", 1))
        over[k] = None if x.lower() == "off" else float(x)
        if over[k] is not None and over[k] <= 0:
            raise ValueError(f"{name}={v!r}: delta of {k} must be > 0 (or off)")
    return delta, lam0, over


def probe_fraction() -> float:
    """``ACP_KL_PROBE``: share of the (reference) envs that always observe the reference contact targets (0: off)."""
    v = os.environ.get("ACP_KL_PROBE", "").strip()
    p = float(v) if v and v.lower() not in ("off", "none") else 0.0
    if not 0.0 <= p < 1.0:
        raise ValueError(f"ACP_KL_PROBE={v!r}: a fraction in [0, 1)")
    return p


def grad_norm(grads) -> torch.Tensor:
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))


def from_env(runner) -> "KLAnchor | None":
    """The anchor of the ``ACP_KL_*`` switches for ``runner`` (``ACPRunner`` / ``ACPStage3Runner``, called by ``setup_training``), None when off."""
    path = os.environ.get("ACP_KL_TEACHER", "").strip()
    stage = "s3" if hasattr(runner, "goal_term") else "s2"
    ref, plan = _parse("ACP_KL_REF", False, stage), _parse("ACP_KL_PLAN", True, stage)
    clip_w = os.environ.get("ACP_KL_CLIP_W", "").strip()
    if not path:
        if ref is not None or plan is not None or clip_w:
            raise ValueError("ACP_KL_REF / ACP_KL_PLAN / ACP_KL_CLIP_W need the teacher: ACP_KL_TEACHER=<model_<it>.pt>")
        return None
    if runner.planner is None:
        raise ValueError("ACP_KL_TEACHER: the teacher anchor is a Stage 2 / 3 option (the tracker of Stage 1 is the teacher)")
    return KLAnchor(runner, os.path.expanduser(path), ref, plan, os.path.expanduser(clip_w) if clip_w else "")


class KLAnchor(nn.Module):
    """The frozen teacher (actor + its policy normalizer), lambda per group and the clip weights; see the module docstring."""

    def __init__(self, runner, teacher_path: str, ref, plan, clip_w_path: str):
        super().__init__()
        dev = runner.device
        ck = torch.load(teacher_path, map_location=dev, weights_only=True)
        obs_dim = ck["policy_normalizer_state_dict"]["_mean"].shape[-1]
        if obs_dim != runner.dims.policy_obs_dim:
            raise ValueError(f"ACP_KL_TEACHER {teacher_path}: policy observation {obs_dim}, this task {runner.dims.policy_obs_dim} (another tracker scan, ACP_PI_SCAN?)")
        self.teacher = copy.deepcopy(runner.ac.actor)
        self.teacher.load_state_dict({k[len("actor."):]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")})
        self.teacher_norm = copy.deepcopy(runner.pol_norm)
        self.teacher_norm.load_state_dict(ck["policy_normalizer_state_dict"])
        self.teacher.eval(), self.teacher_norm.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        from instinct_mj.tasks.acp import planb

        if "planb" in ck and ck["planb"] != planb.config():
            cur = planb.config()
            print(f"[kl] WARNING: plan-B switches of the teacher differ from this run's, (teacher, now): "
                  f"{ {k: (ck['planb'].get(k), v) for k, v in cur.items() if ck['planb'].get(k) != v} }", flush=True)
        # groups: 0 (a) the reference starts, 1 (b) the reference starts, 2 + k (b) the goal starts of arena type k (Stage 3)
        self.types = list(runner.unwrapped.cfg.scene.arena.types) if hasattr(runner, "goal_term") else []
        self.group_names = ["ref", "plan"] + [f"plan_goal/{t}" for t in self.types]
        G = self.G = len(self.group_names)
        self.delta, self.lam0 = [math.nan] * G, [0.0] * G
        if ref is not None:
            self.delta[0], self.lam0[0] = ref[0], ref[1]
        if plan is not None:
            d_b, l_b, over = plan
            if over and not self.types:
                print(f"[kl] ACP_KL_PLAN per-type deltas {over} unused: no goal-reaching starts in this stage", flush=True)
            elif unknown := set(over) - set(self.types):
                raise ValueError(f"ACP_KL_PLAN: unknown arena types {sorted(unknown)} (types: {self.types})")
            self.delta[1], self.lam0[1] = d_b, l_b
            for k, t in enumerate(self.types):
                d = over[t] if t in over else GOAL_DELTA.get(t, d_b)
                if d is not None:
                    self.delta[2 + k], self.lam0[2 + k] = d, l_b
        self.on_a, self.on_b = self.lam0[0] > 0, any(x > 0 for x in self.lam0[1:])
        self.register_buffer("lam", torch.tensor(self.lam0, dtype=torch.float32, device=dev))
        # the goal rows of an arena type that is off stay out of L_b and of its gradient diagnostics (their D is still logged); log only: all rows
        self.register_buffer("in_b", torch.tensor([0.0] + [0.0 if plan is not None and math.isnan(d) else 1.0 for d in self.delta[1:]], device=dev))
        names = list(runner.motion_names)
        w = torch.ones(len(names))
        if clip_w_path:
            table = {}
            with open(clip_w_path) as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        parts = line.split("\t")
                        table[parts[0]] = float(parts[1])
            for i, n in enumerate(names):
                if n in table:
                    w[i] = table[n]
            unused = sorted(set(table) - set(names))
            print(f"[kl] clip weights {clip_w_path}: {sum(n in table for n in names)} of {len(names)} clips from the table, "
                  f"{int((w == 0).sum())} at 0, {int(((w > 0) & (w < 1)).sum())} in (0, 1); {len(unused)} table entries not in the dataset {unused[:5]}", flush=True)
        self.register_buffer("clip_w", w.to(dev))
        self.family_names = list(runner.family_names)
        self.F = len(self.family_names)
        self.stat_dim = 2 * G + 3 * self.F + 7
        self.acc_log = torch.zeros(self.stat_dim, dtype=torch.float64, device=dev)
        self.acc_ad = torch.zeros(self.stat_dim, dtype=torch.float64, device=dev)
        self.n_ad = 0
        print(f"[kl] teacher {teacher_path} (obs {obs_dim}); " + ", ".join(
            f"{n}: delta {d:.4g} lambda0 {l:.4g}" for n, d, l in zip(self.group_names, self.delta, self.lam0) if not math.isnan(d))
            + (f"; not anchored: {[n for n, d in zip(self.group_names[2:], self.delta[2:]) if math.isnan(d)]}" if plan is not None and self.types else "")
            + ("" if (self.on_a or self.on_b) else " (log only: no group has lambda0 > 0)") + f"; ~{ROWS} rows per term, lambda adapted every {ADAPT_EVERY} updates", flush=True)

    # ------------------------------------------------------------------------------------------------
    @staticmethod
    def stride(horizon: int, batch: int) -> int:
        """Every ``stride``-th imagined step enters the anchor (about ``ROWS`` rows)."""
        return max(1, math.ceil(horizon * batch / ROWS))

    @staticmethod
    def reference_obs(o_plan: torch.Tensor, use: torch.Tensor, t27_ref: torch.Tensor, ts: slice) -> torch.Tensor:
        """The executed observation ``o_plan`` with the contact targets of the envs that got the planner command (``use``) replaced by the reference
        targets ``t27_ref`` (with the observation noise); the other rows are ``o_plan`` itself."""
        t = torch.where(use.unsqueeze(-1), t27_ref, o_plan[:, ts])
        return torch.cat((o_plan[:, : ts.start], t, o_plan[:, ts.stop :]), -1)

    def distance(self, runner, O: torch.Tensor, grad: bool) -> torch.Tensor:
        """D per row of the detached observations ``O`` (the gradient reaches the student actor when ``grad``)."""
        with torch.no_grad():
            t = self.teacher(self.teacher_norm(O))
        with torch.set_grad_enabled(grad):
            a = runner.ac.actor(runner.pol_norm(O))
        return ((a - t) ** 2).mean(-1)

    def ref_terms(self, runner, im: dict, grad: bool = True) -> dict:
        """D of the reference starts of an imagination (``ACPRunner._imagine``: ``Oref`` / ``Oplan``), their clip weights and families."""
        Hk = len(im["Oref"])
        clip0 = runner.motion.clip_id[im["f0"]]
        return dict(D_ref=self.distance(runner, torch.cat(im["Oref"]), grad), D_plan=self.distance(runner, torch.cat(im["Oplan"]), grad),
                    w=self.clip_w[clip0].repeat(Hk), fam=runner.clip_family[clip0].repeat(Hk))

    def goal_terms(self, runner, im: dict, grad: bool) -> dict:
        """D of the goal-reaching starts (``ACPStage3Runner._imagine_goal``: ``Og``) and their arena types."""
        Hk = len(im["Og"])
        return dict(D_goal=self.distance(runner, torch.cat(im["Og"]), grad), gtype=runner.tables.type_of_tile[im["tile"]].repeat(Hk))

    def losses(self, D_ref, D_plan, w, fam, D_goal=None, gtype=None, goal_in_loss: bool = True):
        """(L_a, L_b, raw_a, raw_b, stats): the weighted losses (lambda inside), the same means at lambda = 1 (the gradient-norm diagnostics) and the
        per-group / per-family sums. L_b weights every row with the lambda of its group and normalizes by the total weight of the (b) rows."""
        dev, G, lam = w.device, self.G, self.lam
        sw = w.sum()
        wDa, wDb = (w * D_ref).sum(), (w * D_plan).sum()
        raw_a = wDa / sw.clamp(min=1e-6)
        num_b, den_b, lnum_b = wDb, sw, lam[1] * wDb
        grp_sum, grp_w = torch.zeros(G, device=dev), torch.zeros(G, device=dev)
        grp_sum[0], grp_sum[1], grp_w[0], grp_w[1] = wDa.detach(), wDb.detach(), sw, sw
        if D_goal is not None:
            gi = gtype + 2
            grp_sum.index_add_(0, gi, D_goal.detach())
            grp_w.index_add_(0, gi, torch.ones_like(D_goal))
            if goal_in_loss:
                wg = self.in_b[gi]
                num_b, den_b, lnum_b = num_b + (wg * D_goal).sum(), den_b + wg.sum(), lnum_b + (wg * lam[gi] * D_goal).sum()
        raw_b, L_b = num_b / den_b.clamp(min=1e-6), lnum_b / den_b.clamp(min=1e-6)
        ones = torch.ones_like(D_ref)
        fam_stats = [torch.zeros(self.F, device=dev).index_add_(0, fam, x) for x in (D_ref.detach(), ones, D_plan.detach())]
        return lam[0] * raw_a, L_b, raw_a, raw_b, torch.cat((grp_sum, grp_w, *fam_stats))

    def add_grads(self, params: list, L_a, L_b, raw_a, raw_b, stats) -> torch.Tensor:
        """After ``loss.backward()`` of the return: add the anchor gradients of the active terms to ``p.grad`` and return the statistics vector of the
        update (``stats`` + the gradient norms of the return, of D at lambda = 1, of the applied terms and of the sum, + 1)."""
        g_ret = grad_norm([p.grad for p in params])
        sep_b = self.on_b and self.G > 2  # (several lambdas in L_b: its own gradient)
        ga = torch.autograd.grad(raw_a, params)
        gb = torch.autograd.grad(raw_b, params, retain_graph=sep_b)
        n_ga, n_gb = grad_norm(ga), grad_norm(gb)
        n_la = n_lb = torch.zeros((), device=raw_a.device)
        if self.on_a:
            la = [self.lam[0] * g for g in ga]
            for p, g in zip(params, la):
                p.grad.add_(g)
            n_la = grad_norm(la)
        if self.on_b:
            lb = torch.autograd.grad(L_b, params) if sep_b else [self.lam[1] * g for g in gb]
            for p, g in zip(params, lb):
                p.grad.add_(g)
            n_lb = grad_norm(lb)
        g_tot = grad_norm([p.grad for p in params])
        return torch.cat((stats, torch.stack((g_ret, n_ga, n_gb, n_la, n_lb, g_tot, torch.ones((), device=raw_a.device)))))

    # ------------------------------------------------------------------------------------------------
    def record(self, st: torch.Tensor) -> None:
        """Accumulate the statistics of one update (device); adapt lambda every ``ADAPT_EVERY`` updates (one host sync)."""
        st = st.detach().double()
        self.acc_log += st
        self.acc_ad += st
        self.n_ad += 1
        if self.n_ad >= ADAPT_EVERY:
            self.adapt()

    def adapt(self) -> None:
        G = self.G
        v, lam = self.acc_ad.tolist(), self.lam.tolist()
        for g in range(G):
            if self.lam0[g] <= 0 or v[G + g] <= 0:
                continue
            d, dl = v[g] / v[G + g], self.delta[g]
            x = lam[g] * 2 if d > 1.5 * dl else lam[g] / 2 if d < dl / 1.5 else lam[g]
            lam[g] = min(max(x, self.lam0[g] / 10), 100 * self.lam0[g])
        self.lam.copy_(torch.tensor(lam, dtype=self.lam.dtype, device=self.lam.device))
        self.acc_ad.zero_()
        self.n_ad = 0

    def log_row(self) -> tuple[dict[str, float], str]:
        """The logged scalars since the last call (``kl/...``) and the summary of the log line."""
        G, F = self.G, self.F
        v = self.acc_log.tolist()
        self.acc_log.zero_()
        n = v[-1]
        if n <= 0:
            return {}, ""
        lam = self.lam.tolist()
        row, D = {}, {}
        for g, name in enumerate(self.group_names):
            if v[G + g] > 0:
                D[name] = row[f"kl/D/{name}"] = v[g] / v[G + g]
            row[f"kl/lambda/{name}"] = lam[g]
            if not math.isnan(self.delta[g]):
                row[f"kl/delta/{name}"] = self.delta[g]
        o = 2 * G
        for i, fam in enumerate(self.family_names):
            if v[o + F + i] > 0:
                row[f"kl/D_ref/{fam}"] = v[o + i] / v[o + F + i]
                row[f"kl/D_plan/{fam}"] = v[o + 2 * F + i] / v[o + F + i]
        g_ret, ga, gb, la, lb, gt = (x / n for x in v[o + 3 * F : o + 3 * F + 6])
        row.update({"kl/gnorm/return": g_ret, "kl/gnorm/ref_at_lambda1": ga, "kl/gnorm/plan_at_lambda1": gb, "kl/gnorm/ref": la, "kl/gnorm/plan": lb,
                    "kl/gnorm/total": gt, "kl/gshare/ref": la / max(gt, 1e-12), "kl/gshare/plan": lb / max(gt, 1e-12)})
        nan = float("nan")
        msg = (f" | ref D {D.get('ref', nan):.4g} lam {lam[0]:.3g} | plan D {D.get('plan', nan):.4g} lam {lam[1]:.3g}"
               + "".join(f" | {t} {D.get(f'plan_goal/{t}', nan):.3g}/{lam[2 + k]:.2g}" for k, t in enumerate(self.types))
               + f" | gnorm return {g_ret:.3g} D_ref {ga:.3g} D_plan {gb:.3g} | share ref {row['kl/gshare/ref']:.2f} plan {row['kl/gshare/plan']:.2f}")
        return row, msg

    def state(self) -> dict:
        return {"lam": self.lam.detach().cpu(), "groups": list(self.group_names)}

    def load_state(self, d: dict) -> None:
        """Resume lambda (same groups only: a Stage 2 sidecar into Stage 3 starts at lambda0)."""
        if list(d.get("groups", [])) == self.group_names:
            self.lam.copy_(d["lam"].to(self.lam.device))
            print(f"[kl] lambda resumed: {dict(zip(self.group_names, self.lam.tolist()))}", flush=True)
        else:
            print(f"[kl] lambda of the sidecar is for the groups {d.get('groups')}: starting at lambda0", flush=True)

"""Stage 3 planner anchor (``ACP_PLANNER_KL``, ``docs/plans/kl_teacher_anchor_g1.md`` section 5): the planner keeps training on its replay in
Stage 3, and on the goal-reaching states nothing ties it to what Stage 2 learned (the reference episodes keep their command labels, the goal
episodes are hindsight-labelled from the planner's own successes). Without a tie the hands' targets on the ladder can fade within a few thousand
iterations (S2EXP-G1-frozen6k: hand recall 1.00 -> 0.19). The anchor adds to every planner optimizer step the KL of the current planner from a
frozen copy of the Stage 2 planner on goal states of the replay:

    KL_aff = sum_b p0_b KL(alpha0_b || alpha_b)                          (alpha: the attention over the 187 scan points of body b)
    KL_occ = sum_b [BCE(logit_b, p0_b) - H(p0_b)]                        (Bernoulli KL of the occupancy; p0 = sigmoid(teacher logit))
    L      = lambda(it) * mean_rows[ w_type (KL_aff + KL_occ) ]

``lambda`` falls linearly from lambda0 at ``planner_update_start_iter`` to lambda_min ``T`` iterations later and stays there. ``w_type`` per arena
type (default 1; ``beam`` and ``stepping_stones`` 0: Stage 2 has no goal envs, its planner is not a teacher there either). The goal states are
drawn type-uniformly among the types with w > 0, then tile-uniformly, then uniformly in the tile (``KL_ROWS`` per step).

The teacher is the planner the run starts from (a Stage 3 started from a Stage 2 checkpoint: the Stage 2 planner); it is saved in the sidecar,
so a resumed run keeps the Stage 2 teacher.

    ACP_PLANNER_KL=on | <lambda0>[,<lambda_min>[,<T>]][,<arena type>:<w>...]     (on: ``DEFAULT``; unset / off: no anchor)
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

DEFAULT = (1.0, 0.1, 5000, {"beam": 0.0, "stepping_stones": 0.0})
"""``on``: lambda0 1, lambda_min 0.1 over 5000 iterations (Stage 3 trains the planner from 3000 to 8000), no anchor on beam / stepping stones."""
KL_ROWS = 1024
"""Goal states per planner optimizer step."""


def _parse(v: str, types: list[str]):
    head = [x.strip() for x in v.split(",") if x.strip()]
    if head and head[0].lower() == "on":
        lam0, lam_min, T, w = DEFAULT[0], DEFAULT[1], DEFAULT[2], dict(DEFAULT[3])
        rest = head[1:]
    else:
        nums = [x for x in head if ":" not in x]
        rest = [x for x in head if ":" in x]
        if not nums or len(nums) > 3:
            raise ValueError(f"ACP_PLANNER_KL={v!r}: expected on | <lambda0>[,<lambda_min>[,<T>]][,<type>:<w>...]")
        lam0 = float(nums[0])
        lam_min = float(nums[1]) if len(nums) > 1 else lam0
        T = int(float(nums[2])) if len(nums) > 2 else 1
        w = dict(DEFAULT[3])
    for r in rest:
        k, x = (s.strip() for s in r.split(":", 1))
        w[k] = float(x)
    if lam0 < 0 or lam_min < 0 or T < 1 or any(x < 0 for x in w.values()):
        raise ValueError(f"ACP_PLANNER_KL={v!r}: lambdas and weights >= 0, T >= 1")
    if unknown := set(w) - set(types):
        raise ValueError(f"ACP_PLANNER_KL: unknown arena types {sorted(unknown)} (types: {types})")
    return lam0, lam_min, T, w


def from_env(runner) -> "PlannerAnchor | None":
    """The anchor of ``ACP_PLANNER_KL`` for ``runner`` (called by ``setup_training`` once the planner trainer exists), None when off."""
    v = os.environ.get("ACP_PLANNER_KL", "").strip()
    if not v or v.lower() in ("0", "off", "none"):
        return None
    if not hasattr(runner, "goal_term") or runner.planner_trainer is None:
        raise ValueError("ACP_PLANNER_KL: a Stage 3 option (goal-reaching envs and a training planner)")
    return PlannerAnchor(runner, *_parse(v, list(runner.unwrapped.cfg.scene.arena.types)))


class PlannerAnchor:
    def __init__(self, runner, lam0: float, lam_min: float, T: int, w: dict[str, float]):
        self.runner = runner
        self.types = list(runner.unwrapped.cfg.scene.arena.types)
        self.lam0, self.lam_min, self.T = lam0, lam_min, T
        self.w = torch.tensor([w.get(t, 1.0) for t in self.types], device=runner.device)
        from .planner import AttentionContactPlanner

        self.teacher = AttentionContactPlanner(proprio_dim=runner.planner_proprio).to(runner.device).eval()  # (eager forward; not a copy of the compiled one)
        self.teacher.load_state_dict(runner.planner.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        print(f"[planner-kl] lambda {lam0} -> {lam_min} over {T} iterations from planner_update_start_iter {runner.cfg['planner_update_start_iter']}, "
              f"{KL_ROWS} goal states per step, type weights {dict(zip(self.types, self.w.tolist()))}; teacher = the planner the run starts from", flush=True)

    def lam(self) -> float:
        u = (self.runner.it - self.runner.cfg["planner_update_start_iter"]) / self.T
        return self.lam0 + (self.lam_min - self.lam0) * min(max(u, 0.0), 1.0)

    def sample_goal(self, n: int) -> dict[str, torch.Tensor] | None:
        """``n`` goal states of the replay with their arena type: type-uniform among the stored types with w > 0, tile-uniform, then uniform."""
        rp, dev = self.runner.replay, self.runner.device
        types = [tt for tt, d in rp.tiles.items() if 0 <= tt < len(self.types) and float(self.w[tt]) > 0 and any(t.total > 0 for t in d.values())]
        if not types:
            return None
        pick = torch.randint(0, len(types), (n,))
        out = []
        for i, tt in enumerate(types):
            m = int((pick == i).sum())
            if m == 0:
                continue
            tiles = [t for t in rp.tiles[tt].values() if t.total > 0]
            counts = torch.bincount(torch.randint(0, len(tiles), (m,)), minlength=len(tiles)).tolist()
            for t, c in zip(tiles, counts):
                if c > 0:
                    idx = torch.randint(0, t.total, (c,), device=dev)
                    out.append({**{k: t.data[k][idx] for k in ("proprio", "goal", "points")}, "gtype": torch.full((c,), tt, dtype=torch.long, device=dev)})
        return {k: torch.cat([o[k] for o in out]) for k in out[0]}

    def loss(self, planner) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | None:
        """The anchor loss of one planner optimizer step (``PlannerTrainer.aux``) and its parts, None without stored goal states."""
        b = self.sample_goal(KL_ROWS)
        if b is None:
            return None
        proprio, goal, points = (b[k].float() for k in ("proprio", "goal", "points"))
        with torch.no_grad():
            t = self.teacher.forward_eager(proprio, goal, points)
            a0 = t["alpha"].clamp_min(1e-8)
            p0 = torch.sigmoid(t["occ_logit"])
            h0 = F.binary_cross_entropy(p0, p0, reduction="none")  # entropy of the teacher's occupancy
        s = planner(proprio, goal, points)
        kl_aff = (p0 * (a0 * (a0.log() - s["alpha"].clamp_min(1e-8).log())).sum(-1)).sum(-1)
        kl_occ = (F.binary_cross_entropy_with_logits(s["occ_logit"], p0, reduction="none") - h0).sum(-1)
        w = self.w[b["gtype"]]
        lam = self.lam()
        loss = lam * (w * (kl_aff + kl_occ)).mean()
        return loss, {"kl_aff": kl_aff.mean().detach(), "kl_occ": kl_occ.mean().detach(), "kl_lambda": torch.tensor(lam)}

    def state(self) -> dict:
        return self.teacher.state_dict()

    def load_state(self, sd: dict) -> None:
        self.teacher.load_state_dict(sd)
        print("[planner-kl] teacher restored from the sidecar", flush=True)

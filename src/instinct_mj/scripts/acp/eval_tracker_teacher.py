"""eval_tracker with the actor and the policy observation normalizer of another checkpoint (the Stage 1 teacher): the evaluated checkpoint only
supplies the planner. With the Stage 2 task this is the teacher executing the planner's commands in closed loop: does the teacher answer the
commands of this planner well (the premise of the teacher anchor on the executed observation, ``ACP_KL_PLAN``)?
    python eval_tracker_teacher.py <teacher model_<it>.pt> <checkpoint with the planner> <eval_tracker args ...>
Check: with ``--task <Track task> --contact-source reference`` the result is the teacher's own evaluation."""
import sys

import torch

TEACHER = sys.argv.pop(1)

import instinct_mj.scripts.acp.eval_tracker as ev  # noqa: E402
from instinct_mj.rl.acp.runner import ACPRunner  # noqa: E402

_orig = ACPRunner.get_inference_policy


def get_inference_policy(self, device=None):
    ck = torch.load(TEACHER, map_location=self.device, weights_only=True)
    obs_dim = ck["policy_normalizer_state_dict"]["_mean"].shape[-1]
    if obs_dim != self.dims.policy_obs_dim:
        raise SystemExit(f"teacher {TEACHER}: policy observation {obs_dim}, this task {self.dims.policy_obs_dim}")
    self.ac.actor.load_state_dict({k[len("actor."):]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")})
    self.normalizers["policy"].load_state_dict(ck["policy_normalizer_state_dict"])
    print(f"[teacher] actor and policy normalizer of {TEACHER}; planner of the evaluated checkpoint: {self.planner is not None}", flush=True)
    return _orig(self, device)


ACPRunner.get_inference_policy = get_inference_policy
ev.main()

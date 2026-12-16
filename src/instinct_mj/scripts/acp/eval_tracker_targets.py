"""eval_tracker with an intervention on the contact targets the policy reads (reference targets of the Track task, planner targets of the Stage2 task):
does the tracker need its contact targets, and how far may they be off?
    python eval_tracker_targets.py <none|feet_none|hands_none|shift_x|shift_xn|shift_y|shift_yn|noise:<a>|bias:<r>> <eval_tracker args ...>
noise:<a>: uniform +-a m on every coordinate of every valid target, a new draw every step (the observation noise of training is noise:0.1);
bias:<r>: every valid target moved r m horizontally in a direction (pelvis yaw frame) fixed per env: a command that is consistently off.
The hook sits on the input of the policy observation normalizer, i.e. after the planner's targets were written into the observation."""
import sys

import torch

KIND = sys.argv.pop(1)
SHIFT = 0.15
FEET = [3, 4]  # left / right ankle link in CONTACT_BODIES order
HANDS = [7, 8]
AMOUNT = float(KIND.split(":", 1)[1]) if ":" in KIND else 0.0

import instinct_mj.scripts.acp.eval_tracker as ev  # noqa: E402
from instinct_mj.rl.acp.runner import ACPRunner  # noqa: E402

_orig = ACPRunner.get_inference_policy


def get_inference_policy(self, device=None):
    policy = _orig(self, device)
    norm, ts = self.normalizers["policy"], self.targets_slice
    forward = norm.forward
    direction = {}

    def hooked(x):
        x = x.clone()
        t = x[:, ts].view(-1, 9, 3)
        if KIND == "none":
            t.zero_()
        elif KIND == "feet_none":
            t[:, FEET] = 0.0
        elif KIND == "hands_none":
            t[:, HANDS] = 0.0
        elif KIND.startswith("noise:"):
            t += AMOUNT * (2 * torch.rand_like(t) - 1) * (t.abs().sum(-1, keepdim=True) > 0)
        elif KIND.startswith("bias:"):
            if len(t) not in direction:
                angle = 2 * torch.pi * torch.rand(len(t), generator=torch.Generator().manual_seed(0)).to(t.device)
                direction[len(t)] = torch.stack((torch.cos(angle), torch.sin(angle)), -1)
            t[..., :2] += AMOUNT * direction[len(t)][:, None] * (t.abs().sum(-1, keepdim=True) > 0)
        elif KIND.startswith("shift_"):
            axis, sign = {"shift_x": (0, 1.0), "shift_xn": (0, -1.0), "shift_y": (1, 1.0), "shift_yn": (1, -1.0)}[KIND]
            valid = (t[:, FEET].abs().sum(-1) > 0).float()
            t[:, FEET, axis] += sign * SHIFT * valid
        else:
            raise SystemExit(f"unknown intervention {KIND}")
        return forward(x)

    norm.forward = hooked
    print(f"[targets] intervention {KIND} on obs {ts.start}:{ts.stop}", flush=True)
    return policy


ACPRunner.get_inference_policy = get_inference_policy
ev.main()

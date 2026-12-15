"""Default output paths in the experiment directories on the data host (fleet AGENTS.md "实验目录", 2026-12-13).

A checkpoint ``.../instinct_rl/<task>_<run>/<time>/model_<N>.pt`` belongs to experiment ``<E>`` when some
``<EXP_ROOT>/<E>/train/<slot>`` links to its run dir (``mexp link``). Its evaluations then go to
``<EXP_ROOT>/<E>/eval/<slot>_m<N>/<type>/`` and videos are named ``<E>__<slot>_m<N>__<type>__<what>.mp4``.
"""

import os
import re

EXP_ROOT = os.environ.get("ACP_EXP_ROOT", "/data/miku/runs/instinctmj/exp")


def find_exp(checkpoint: str):
    """(experiment, slot, iteration) of a checkpoint, or None when no exp/*/train link points at its run dir."""
    run = os.path.realpath(os.path.dirname(os.path.abspath(checkpoint)))
    m = re.search(r"model_(\d+)\.pt$", checkpoint)
    if not m or not os.path.isdir(EXP_ROOT):
        return None
    for exp in sorted(os.listdir(EXP_ROOT)):
        train = os.path.join(EXP_ROOT, exp, "train")
        if not os.path.isdir(train):
            continue
        for slot in sorted(os.listdir(train)):
            if os.path.realpath(os.path.join(train, slot)) == run:
                return exp, slot, int(m.group(1))
    return None


def eval_dir(checkpoint: str, kind: str, out: str | None = None) -> str:
    """``out`` if given, else the experiment's eval dir for this checkpoint and eval kind (created)."""
    if out:
        return out
    found = find_exp(checkpoint)
    if found is None:
        raise SystemExit(f"{checkpoint} is not in any experiment ({EXP_ROOT}/<E>/train/<slot> -> its run dir): "
                         "link it with `mexp link <E> <slot> <run dir>` or pass --out")
    exp, slot, it = found
    d = os.path.join(EXP_ROOT, exp, "eval", f"{slot}_m{it}", kind)
    os.makedirs(d, exist_ok=True)
    return d


def video_prefix(checkpoint: str, kind: str) -> str:
    """``<E>__<slot>_m<N>__<kind>__`` for a checkpoint inside an experiment, else ""."""
    found = find_exp(checkpoint)
    if found is None:
        return ""
    exp, slot, it = found
    return f"{exp}__{slot}_m{it}__{kind}__"

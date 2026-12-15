"""Clip weights of the teacher anchor (``ACP_KL_CLIP_W``, ``docs/plans/kl_teacher_anchor_g1.md`` 4.7) from a phase-0 tracking evaluation of the
teacher (the JSON of ``eval_tracker_phase_cur.py``: one entry per clip with ``success`` / ``strict_success``):

    w = clip((metric - lo) / (hi - lo), 0, 1)        (default: success, lo 0.5, hi 0.8)

so the clips the teacher itself fails are not anchored. Writes ``<clip>\\t<weight>\\t<metric>`` lines (``#`` comments first).

    python src/instinct_mj/scripts/acp/kl_clip_weights.py <eval>/s1_m50000_ref.json --out <exp>/teacher_clip_w.tsv
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_json", help="phase-0 tracking evaluation of the teacher (eval_tracker_phase_cur.py --out)")
    ap.add_argument("--out", required=True, help="the TSV for ACP_KL_CLIP_W")
    ap.add_argument("--metric", default="success", choices=("success", "strict_success"))
    ap.add_argument("--lo", type=float, default=0.5, help="weight 0 at or below this success")
    ap.add_argument("--hi", type=float, default=0.8, help="weight 1 at or above this success")
    a = ap.parse_args()
    if not a.hi > a.lo:
        ap.error("--hi must be > --lo")
    with open(a.eval_json) as fh:
        d = json.load(fh)
    rows = [(c["clip"], min(max((float(c[a.metric]) - a.lo) / (a.hi - a.lo), 0.0), 1.0), float(c[a.metric])) for c in d["clips"]]
    with open(a.out, "w") as fh:
        fh.write(f"# teacher {d.get('checkpoint')}\n# source {a.eval_json}\n# w = clip(({a.metric} - {a.lo}) / ({a.hi} - {a.lo}), 0, 1)\n")
        for name, w, m in rows:
            fh.write(f"{name}\t{w:.4f}\t{m:.4f}\n")
    zero = [n for n, w, _ in rows if w == 0]
    part = [(n, round(w, 2)) for n, w, _ in rows if 0 < w < 1]
    print(f"{len(rows)} clips -> {a.out}: {len(zero)} at 0 {zero}, {len(part)} in (0, 1) {part}, {len(rows) - len(zero) - len(part)} at 1")


if __name__ == "__main__":
    main()

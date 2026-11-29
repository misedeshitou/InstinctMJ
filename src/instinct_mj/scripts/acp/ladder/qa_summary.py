"""Per-group summary of ladder_qa.py json files (+ check_pen logs): one markdown table row per group.
    python qa_summary.py <label> <group>=<qa.json>[,<check_pen log>] ...
Hip yaw / foot angle columns: the rung phase (climb frames before the first foot touches the platform); "all climb" counts include the
step-over onto the platform."""
import json
import re
import sys

import numpy as np

label = sys.argv[1]
print(f"\n### {label}\n")
print("| group | clips | first rung top [m] | climb-proper frames | no hand on ladder / platform: frames (share) | clips with any | longest [s] | (no hand on the ladder itself) | hip yaw rung phase p95 / max [deg] | "
      "frames hip yaw > 25 (rung phase / all climb) | foot-rung on rung p5 / min [deg] | frames foot < 60 deg on rung | spikes > 0.1 rad | "
      "max joint speed [deg/s] | body pen min [cm] (frames) | hands/feet in rung min [cm] |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
tot = dict(c=0, cf=0, off=0, offc=0, yaw=0, yawa=0, ang=0, spk=0)
for arg in sys.argv[2:]:
    g, rest = arg.split("=", 1)
    js, pen = (rest.split(",") + [None])[:2]
    R = json.load(open(js))
    body = hf = ""
    if pen:
        txt = open(pen).read()
        vals = [float(x) for x in re.findall(r"body\s+(-?[0-9.]+) cm", txt)]
        nfr = sum(int(x) for x in re.findall(r"body\s+-?[0-9.]+ cm \(([0-9]+) frames\)", txt))
        body = f"{min(vals, default=0):.1f} ({nfr})"
        hfv = [float(x) for x in re.findall(r"hands/feet\s+(-?[0-9.]+) cm", txt)]
        hf = f"{min(hfv, default=0):.1f}"
    cf = sum(r["climbh_frames"] for r in R)
    off = sum(r["offhn_frames"] for r in R)
    offc = sum(r["offhn_frames"] > 0 for r in R)
    offl = sum(r["offh_frames"] for r in R)
    yaw = sum(r["yaw_rung_over"] for r in R)
    yawa = sum(r["yaw_over"] for r in R)
    ang = sum(r["ang_rung_turned"] for r in R)
    spk = sum(r["spikes"] for r in R)
    print(f"| {g} | {len(R)} | {min(r['first_rung_top'] for r in R):.2f}-{max(r['first_rung_top'] for r in R):.2f} | {cf} | "
          f"{off} ({100 * off / max(cf, 1):.1f}%) | {offc} | {max(r['offhn_max'] for r in R):.2f} | {offl} | "
          f"{np.median([r['yaw_rung_p95'] for r in R]):.0f} / {max(r['yaw_rung_max'] for r in R):.0f} | {yaw} / {yawa} | "
          f"{np.median([r['ang_rung_p5'] for r in R]):.0f} / {min(r['ang_rung_min'] for r in R):.0f} | {ang} | {spk} | "
          f"{max(r['vmax_deg_s'] for r in R):.0f} | {body} | {hf} |")
    for k, v in zip(("c", "cf", "off", "offc", "yaw", "yawa", "ang", "spk"), (len(R), cf, off, offc, yaw, yawa, ang, spk)):
        tot[k] += v
print(f"| **all** | {tot['c']} | | {tot['cf']} | {tot['off']} ({100 * tot['off'] / max(tot['cf'], 1):.1f}%) | {tot['offc']} | | | | "
      f"{tot['yaw']} / {tot['yawa']} | | {tot['ang']} | {tot['spk']} | | | |")

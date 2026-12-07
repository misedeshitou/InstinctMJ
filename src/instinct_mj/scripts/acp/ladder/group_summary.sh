#!/bin/bash
# one line per clip: penetration (body / hands-feet on the ladder / on the platform), pin error, smoothness. usage: bash group_summary.sh <log suffix> <group> ...
source ~/envs/instinct_mj/bin/activate
export CUDA_VISIBLE_DEVICES=""
cd ~/acp_rp1_scratch/ladder
W=/data/miku/datasets/instinctmj/acp_rp1_work/ladder
SUF=$1; shift
for g in "$@"; do
  echo "=== $g"
  python - "$W/ladder_${g}_v5" "/tmp/build_${g}_${SUF}.log" <<'EOF'
import re, subprocess, sys
root, log = sys.argv[1], sys.argv[2]
L = open(log).read()
pen = {}
sec = L.split("check_pen")[-1].split("label_contacts")[0]
for line in sec.splitlines():
    m = re.match(r"(\S+)\s+body\s+(-?[\d.]+) cm.*?hands/feet\s+(-?[\d.]+) cm(?:.*on platform\s+(-?[\d.]+) cm)?", line)
    if m:
        pen[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4) or 0))
pin = {}
for line in L.split("== [")[-4 if "depen" in L else -1].splitlines():
    m = re.match(r"(\S+)\s+body pen.*pin err p95 ([\d.]+) max ([\d.]+) cm", line)
    if m:
        pin[m.group(1)] = (float(m.group(2)), float(m.group(3)))
for line in L.splitlines():
    m = re.match(r"(\S+)\s+body pen.*pin err p95 ([\d.]+) max ([\d.]+) cm", line)
    if m:
        pin[m.group(1)] = (float(m.group(2)), float(m.group(3)))
sm = subprocess.run(["python", "top_smooth_diag.py", root, "--from-frac", "0"], capture_output=True, text=True).stdout
for line in sm.splitlines():
    m = re.match(r"ladder_climbing_up_start_(\S+): .*\| v ([\d.]+)m/s@\d+ a ([\d.]+)m/s2.*mean\|jerk\| ([\d.]+) .*joint v (\d+)deg", line)
    if not m:
        continue
    c = m.group(1)
    p = pen.get(c, (None, None, None)); q = pin.get(c, (None, None))
    print(f"  {c:15s} body {p[0]:5.1f} | ladder hands/feet {p[1]:5.1f} | platform {p[2]:5.1f} cm | pin p95 {q[0]} max {q[1]} cm | "
          f"pelvis v {m.group(2)} a {m.group(3)} | mean jerk {m.group(4)} | joint v {m.group(5)}")
EOF
done

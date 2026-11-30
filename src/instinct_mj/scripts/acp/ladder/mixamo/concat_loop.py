"""Start_Climbing_Ladder + N x Climbing_Ladder (Mixamo loop) -> one hhtools NPZ.
python concat_loop.py <npz dir> <start clip> <loop clip> <n loops> <out clip>
Positions are global: each loop copy is shifted by (loop last - loop first) * k; its first frame (= previous last) is dropped."""
import json, sys
from pathlib import Path
import numpy as np

src, start, loop, n, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
a, b = np.load(src / f"{start}.npz", allow_pickle=True), np.load(src / f"{loop}.npz", allow_pickle=True)
assert float(a["framerate"]) == float(b["framerate"]) and list(a["bone_names"]) == list(b["bone_names"])
seam = np.abs(a["positions"][-1] - b["positions"][0]).max()
step = b["positions"][-1, 0] - b["positions"][0, 0]
loop_err = np.abs(b["positions"][-1] - step - b["positions"][0]).max()
P, Q = [a["positions"]], [a["quaternions"]]
off = a["positions"][-1, 0] - b["positions"][0, 0]  # close the 1-2 mm seam on the root
for k in range(n):
    P.append(b["positions"][1:] + off + k * step)
    Q.append(b["quaternions"][1:])
d = {k: a[k] for k in a.files}
d["positions"], d["quaternions"] = np.concatenate(P).astype(a["positions"].dtype), np.concatenate(Q).astype(a["quaternions"].dtype)
d["name"] = np.array(out)
meta = json.loads(str(a["meta_json"]))
meta["concat"] = {"start": start, "loop": loop, "n_loops": n, "seam_max_m": float(seam), "loop_step_m": step.tolist(), "loop_closure_max_m": float(loop_err)}
d["meta_json"] = np.array(json.dumps(meta))
np.savez(src / f"{out}.npz", **d)
print(f"{out}: {len(d['positions'])} frames ({len(d['positions']) / float(a['framerate']):.2f} s), seam {seam * 100:.2f} cm, "
      f"loop step {np.round(step, 3).tolist()}, loop closure err {loop_err * 100:.2f} cm")

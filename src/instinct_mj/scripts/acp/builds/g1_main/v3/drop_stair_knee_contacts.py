"""sets/g1_main/v3 = v2 with every knee contact label of the ``stairs`` clips removed (user, 2026-12-08).

Why: in v2, 45 of the 60 ``stairs`` clips (BEI_Going_Up_Stairs, DB_Stair_Climbing, BEI_Stair_Step, one stairs__stairs_up) label
a knee contact on 2-21 % of their frames. The contact normal is horizontal (the knee is labelled against the riser of the next step),
so the knee gets a contact target on the step edge and ``track_contact_label`` / ``track_contact_target`` reward pushing it there.
In Stage 1 of g1_acp_v2_s1 the robot knee hits the riser on 17-24 % of the frames of these clips (horizontal force, up to 1.5 kN)
and the foot does not get onto the next step.

What: for the clips with ``category: stairs`` in metadata.yaml, in ``<stem>.contacts.npz`` the rows of ``left_knee`` / ``right_knee``
become "no contact" exactly as the labeller writes them: ``contact_flag`` False, ``contact_segment_id`` -1, ``contact_pos_w`` /
``contact_normal_w`` / ``onset_pos_w`` 0. Every other body, every other clip (``climbing``, ``steps``, ``ladder_climbing``,
``ground_recovery`` keep their knee labels), the motions, terrains and metadata.yaml are unchanged.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v3.drop_stair_knee_contacts
"""

import os
import sys

import numpy as np
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v2", "sets/g1_main/v3"
CATEGORY = "stairs"
BODIES = ("left_knee", "right_knee")


def main() -> None:
    ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    root = os.path.join(ds_guard.ROOT, "instinctmj", "_drafts", TARGET)
    meta = yaml.safe_load(open(os.path.join(root, "metadata.yaml"), encoding="utf-8"))
    log = []
    n_clips = n_frames = 0
    for e in meta["motion_files"]:
        if e.get("category") != CATEGORY:
            continue
        path = os.path.join(root, e["motion_file"][:-4] + ".contacts.npz")
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        names = [str(n) for n in d["body_names"]]
        idx = [names.index(b) for b in BODIES]
        flag = d["contact_flag"]
        dropped = int(flag[:, idx].any(1).sum())
        if dropped == 0:
            continue
        flag[:, idx] = False
        d["contact_segment_id"][:, idx] = -1
        for k in ("contact_pos_w", "contact_normal_w", "onset_pos_w"):
            d[k][:, idx] = 0.0
        os.unlink(path)  # the draft is a full copy, but never write through a possible hard link
        np.savez(path, **d)
        n_clips += 1
        n_frames += dropped
        log.append(f"- `{os.path.basename(path)}`: {dropped} / {len(flag)} frames had a knee contact")
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"# {TARGET}: knee contacts removed from the `{CATEGORY}` clips\n\n{n_clips} clips, {n_frames} frames with a knee contact before.\n\n")
        f.write("\n".join(log) + "\n")
    print(f"{n_clips} clips changed, {n_frames} knee-contact frames removed")
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

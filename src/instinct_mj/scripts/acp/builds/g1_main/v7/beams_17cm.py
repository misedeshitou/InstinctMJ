"""sets/g1_main/v7 = v6 with balance_beams = beam_01/02/03/06, every beam 0.17 m wide (user, 2026-12-08).

Why: in g1_acp_v2_s1 Stage 1 (model_30000, robust, 8 episodes each, eval/g1v2_s1_m30000_beam_strict) the D0429 beams 0.11 - 0.15 m wide
(beam_01/02/03) were never tracked to the end; the robot falls off sideways while its feet are within 4 - 11 cm of the reference. beam_06
(0.166 m) had a strict success. The user widens the kept beams to 0.17 m; Stage 3's hardest beam level is 0.17 m as well.

What:
- balance_beams = BEAMS (beam_06 is copied back from PARENT_OF_BEAM_06 = sets/g1_main/v2: motion, contacts, terrain .obj / .geoms.yaml,
  its metadata entries; terrain_id unchanged).
- In each kept beam terrain's ``.geoms.yaml`` the beam box (the box longer than 1 m with a half width under 0.15 m) gets half width
  BEAM_WIDTH / 2; its centre, length, height and rotation are unchanged (the reference feet stay on its top face). The ``.obj`` (viewing and
  labelling only; collision uses the geoms) is rewritten as the union of the boxes of the new geoms.
- The beam clip weights become (v2 clip weight) x (v2 beam seconds) / (kept beam seconds), so the category keeps its v2 time share, as in v5.
  Everything else is unchanged.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v7.beams_17cm
"""

import os
import shutil
import sys

import numpy as np
import trimesh
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v6", "sets/g1_main/v7"
PARENT_OF_BEAM_06 = "sets/g1_main/v2"
DATASET = "balance_beams"
BEAMS = ("D0429_PKO013_balance_beam_01_Sk00_112", "D0429_PKO013_balance_beam_02_Sk00_113", "D0429_PKO013_balance_beam_03_Sk00_114",
         "D0429_PKO013_balance_beam_06_Sk00_152")
BEAM_WIDTH = 0.17


def _stem(e) -> str:
    return os.path.basename(e["motion_file"])[:-4]


def _seconds(path: str) -> float:
    with np.load(path, allow_pickle=False) as z:
        return len(z["joint_pos"]) / float(z["framerate"])


def _box_mesh(g) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=2 * np.asarray(g["size"], float))
    T = trimesh.transformations.quaternion_matrix(np.asarray(g["quat"], float))  # wxyz
    T[:3, 3] = g["pos"]
    m.apply_transform(T)
    return m


def main() -> None:
    root = ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    src = os.path.join(ds_guard.ROOT, "instinctmj", PARENT_OF_BEAM_06)
    mpath = os.path.join(root, "metadata.yaml")
    meta = yaml.safe_load(open(mpath, encoding="utf-8"))
    smeta = yaml.safe_load(open(os.path.join(src, "metadata.yaml"), encoding="utf-8"))
    log = []
    # 1) the beam set: drop beams not in BEAMS, copy the missing ones from v2
    have = {_stem(e) for e in meta["motion_files"]}
    meta["motion_files"] = [e for e in meta["motion_files"] if e["dataset"] != DATASET or _stem(e) in BEAMS]
    sterr = {int(t["terrain_id"]): t for t in smeta["terrains"]}
    tids = {int(t["terrain_id"]) for t in meta["terrains"]}
    for e in smeta["motion_files"]:
        n = _stem(e)
        if n not in BEAMS or n in have:
            continue
        for suf in (".npz", ".contacts.npz"):
            shutil.copy2(os.path.join(src, e["motion_file"][:-4] + suf), os.path.join(root, e["motion_file"][:-4] + suf))
        t = sterr[int(e["terrain_id"])]
        if int(t["terrain_id"]) not in tids:
            for k in ("terrain_file", "terrain_geoms"):
                shutil.copy2(os.path.join(src, t[k]), os.path.join(root, t[k]))
            meta["terrains"].append(dict(t))
            tids.add(int(t["terrain_id"]))
        meta["motion_files"].append(dict(e))
        log.append(f"- copied `{n}` (terrain {t['terrain_id']}) from {PARENT_OF_BEAM_06}")
    beams = [e for e in meta["motion_files"] if e["dataset"] == DATASET]
    if sorted(_stem(e) for e in beams) != sorted(BEAMS):
        raise SystemExit(f"beam set is {[_stem(e) for e in beams]}, expected {BEAMS}")
    # 2) widen the beams
    terr = {int(t["terrain_id"]): t for t in meta["terrains"]}
    for e in beams:
        t = terr[int(e["terrain_id"])]
        gpath = os.path.join(root, t["terrain_geoms"])
        geoms = yaml.safe_load(open(gpath, encoding="utf-8"))
        hits = [g for g in geoms if g["type"] == "box" and g["size"][0] > 0.5 and g["size"][1] < 0.075 + 0.075 and g["size"][0] < 5.0]
        if len(hits) != 1:
            raise SystemExit(f"{t['terrain_geoms']}: expected one beam box, found {len(hits)}")
        old = 2 * hits[0]["size"][1]
        hits[0]["size"][1] = BEAM_WIDTH / 2
        os.unlink(gpath)  # never write through a hard link shared with the parent
        with open(gpath, "w", encoding="utf-8") as f:
            yaml.safe_dump(geoms, f, sort_keys=False)
        opath = os.path.join(root, t["terrain_file"])
        mesh = trimesh.util.concatenate([_box_mesh(g) for g in geoms if g["type"] == "box"])
        os.unlink(opath)
        mesh.export(opath)
        log.append(f"- `{_stem(e)}` terrain {t['terrain_id']}: beam width {old:.3f} -> {BEAM_WIDTH:.3f} m (top z {hits[0]['pos'][2] + hits[0]['size'][2]:.3f})")
    # 3) weights: v2 clip weight x v2 beam seconds / kept beam seconds
    s2 = [e for e in smeta["motion_files"] if e["dataset"] == DATASET]
    sec2 = sum(_seconds(os.path.join(src, e["motion_file"])) for e in s2)
    secb = sum(_seconds(os.path.join(root, e["motion_file"])) for e in beams)
    w = float(s2[0]["weight"]) * sec2 / secb
    for e in beams:
        e["weight"] = w
    log.append(f"- beam clip weight {w:.6f} (v2 {float(s2[0]['weight']):.6f} x {sec2:.1f} s / {secb:.1f} s)")
    # 4) terrains nobody uses (none expected: the kept beams were in v6 or were added with their terrain)
    used = {int(e["terrain_id"]) for e in meta["motion_files"]}
    if any(int(t["terrain_id"]) not in used for t in meta["terrains"]):
        raise SystemExit("unexpected unused terrain")
    os.unlink(mpath)
    with open(mpath, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"# {TARGET}: balance_beams = beam_01/02/03/06, all {BEAM_WIDTH:.2f} m wide\n\n" + "\n".join(log) + "\n")
        f.write(f"- motions {len(meta['motion_files'])}, terrains {len(meta['terrains'])}\n")
    print("\n".join(log))
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

"""sets/g1_main/v10 = v9 + every stepping-stone clip again over pits of three other depths, 0.5 - 1.5 m (user, 2026-12-14).

Why: the 9 stepping-stone clips of v9 (dataset ``stepping_stones``) stand over pits 0.48 - 0.64 m deep, while the Stage 3 stepping-stone tiles
have 1.5 m pits (``goal_terrains.PIT_DEPTH``). The same motion over pits of several depths gives the tracker (and the planner's scans) more
terrain variety for the same footholds.

What: for each stepping-stone clip and each of its three depths (``depth_table``: one in each of BANDS) a new terrain = its terrain with the pit floor moved so that its top is ``depth``
below the stone tops (z = 0) and every geom that stood on the old pit floor (stones, start / end platforms) extended down to it; the tops are
untouched; the mesh is the parent's with the pit-floor vertices moved (same tessellation). The clip is added again as ``<stem>__pit<cm>`` on that terrain: motion and contact sidecar are hard links of the v9 files (every
contact of these clips is on a top, z = 0, so the labels do not depend on the depth). The original clip stays as it is. The weights of the
``stepping_stones`` clips are divided by the number of variants (1 + len(BANDS)), so the category keeps its time share; every other clip is
unchanged.

    bash: python -m instinct_mj.scripts.acp.builds.g1_main.v10.pit_depths
"""

import os
import sys

import numpy as np
import trimesh
import yaml

from instinct_mj.scripts.acp.builds import ds_guard

PARENT, TARGET = "sets/g1_main/v9", "sets/g1_main/v10"
DATASET = "stepping_stones"
BANDS = ((0.50, 0.80), (0.80, 1.20), (1.20, 1.50))
"""Depth bands [m] of the three new pits of a clip (pit floor top below the stone tops; user 2026-12-14): one pit per band. Each band is cut into
as many equal cells as there are clips and every clip gets the centre of a different cell (cm, a seeded permutation per band), so the 27 depths
are all different and cover the three bands. The v9 clips keep their own pits (0.48 - 0.64 m)."""
SEED = 0


def depth_table(n: int) -> list[tuple[float, ...]]:
    """(n clips) x (one depth per band)."""
    rng = np.random.default_rng(SEED)
    cols = []
    for lo, hi in BANDS:
        cells = [round(lo + (k + 0.5) * (hi - lo) / n, 2) for k in range(n)]
        cols.append([cells[k] for k in rng.permutation(n)])
    table = list(zip(*cols))
    flat = [d for row in table for d in row]
    if len(set(flat)) != len(flat):
        raise SystemExit(f"depths not all different: {table}")
    return table
TOL = 1e-3


def _bottom(g) -> float:
    return float(g["pos"][2]) - float(g["size"][-1])


def _top(g) -> float:
    return float(g["pos"][2]) + float(g["size"][-1])


def _with_z(g, z0: float, z1: float) -> dict:
    g = {k: (list(v) if isinstance(v, list) else v) for k, v in g.items()}
    g["pos"][2], g["size"][-1] = round((z0 + z1) / 2, 6), round((z1 - z0) / 2, 6)
    return g


def deepen(geoms: list[dict], depth: float) -> list[dict]:
    """The terrain with its pit floor top at -depth: the pit floor keeps its thickness, the geoms standing on it reach down to it."""
    pits = [g for g in geoms if g["name"] == "pit_floor"]
    if len(pits) != 1:
        raise SystemExit(f"expected one pit_floor, got {len(pits)}")
    old = _top(pits[0])
    out = []
    for g in geoms:
        if g["type"] not in ("box", "cylinder") or not np.allclose(g.get("quat", [1, 0, 0, 0]), [1, 0, 0, 0]):
            raise SystemExit(f"only axis-aligned boxes / cylinders are expected: {g}")
        if g["name"] == "pit_floor":
            out.append(_with_z(g, -depth - (_top(g) - _bottom(g)), -depth))
        elif abs(_bottom(g) - old) < TOL:
            if _top(g) <= -depth + TOL:
                raise SystemExit(f"{g['name']}: top {_top(g):.3f} is not above the new pit floor {-depth}")
            out.append(_with_z(g, -depth, _top(g)))
        else:
            raise SystemExit(f"{g['name']}: bottom {_bottom(g):.3f} is not on the pit floor {old:.3f}")
    return out


def deepen_stl(src: str, dst: str, old: float, thick: float, depth: float) -> None:
    """The parent's mesh with its vertices on the old pit floor top (z = -old: the pit floor top and the bottoms of the geoms standing on it)
    moved to -depth and those of the pit floor bottom (-old - thick) to -depth - thick; every other vertex must be on a top (z > -old). The
    tessellation (cylinder sections) stays the parent's, so the tops are exactly the parent's."""
    mesh = trimesh.load(src, force="mesh", process=False)
    z = mesh.vertices[:, 2].copy()
    on_top, on_bot = np.abs(z + old) < TOL, np.abs(z + old + thick) < TOL
    if not (on_top | on_bot | (z > -old + TOL)).all():
        raise SystemExit(f"{src}: vertices below the pit floor top other than its bottom: {sorted(set(np.round(z[~(on_top | on_bot | (z > -old + TOL))], 4)))}")
    z[on_top], z[on_bot] = -depth, -depth - thick
    mesh.vertices[:, 2] = z
    mesh.export(dst)


def main() -> None:
    root = ds_guard.begin(PARENT, TARGET, __file__, sys.argv[1:])
    meta_path = os.path.join(root, "metadata.yaml")
    meta = yaml.safe_load(open(meta_path, encoding="utf-8"))
    terrains = {t["terrain_id"]: t for t in meta["terrains"]}
    next_id = max(terrains) + 1
    clips = [e for e in meta["motion_files"] if e.get("dataset") == DATASET]
    if len(clips) != 9:
        raise SystemExit(f"expected the 9 stepping-stone clips of v9, got {len(clips)}")
    n_var = 1 + len(BANDS)
    table = depth_table(len(clips))
    new_clips, lines = [], []
    for e, depths in zip(clips, table):
        t = terrains[e["terrain_id"]]
        geoms = yaml.safe_load(open(os.path.join(root, t["terrain_geoms"]), encoding="utf-8"))
        stem = os.path.basename(e["motion_file"])[:-4]
        tstem = os.path.basename(t["terrain_geoms"])[: -len(".geoms.yaml")]
        e["weight"] = float(e["weight"]) / n_var
        pit = [g for g in geoms if g["name"] == "pit_floor"][0]
        old_depth, thick = -_top(pit), _top(pit) - _bottom(pit)
        for d in depths:
            tag = f"pit{round(d * 100):03d}"
            deep = deepen(geoms, d)
            gpath, spath = f"terrains/{tstem}__{tag}.geoms.yaml", f"terrains/{tstem}__{tag}.stl"
            with open(os.path.join(root, gpath), "w", encoding="utf-8") as f:
                yaml.safe_dump(deep, f, sort_keys=False)
            deepen_stl(os.path.join(root, t["terrain_file"]), os.path.join(root, spath), old_depth, thick, d)
            meta["terrains"].append({"terrain_id": next_id, "terrain_file": spath, "terrain_geoms": gpath})
            for suf in (".npz", ".contacts.npz"):
                os.link(os.path.join(root, "motions", stem + suf), os.path.join(root, "motions", f"{stem}__{tag}{suf}"))
            new_clips.append({**e, "motion_file": f"motions/{stem}__{tag}.npz", "terrain_id": next_id})
            lines.append(f"{stem}: pit {old_depth:.2f} m -> {d:.2f} m, terrain {next_id} ({tstem}__{tag})")
            next_id += 1
    meta["motion_files"] += new_clips
    os.unlink(meta_path)  # never write through a hard link shared with the parent
    with open(meta_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False, allow_unicode=True)
    with open(os.path.join(root, "_build", "CHANGES.md"), "w", encoding="utf-8") as f:
        f.write(f"stepping_stones: {len(clips)} clips x {len(BANDS)} new pit depths (one per band {BANDS}) = {len(new_clips)} clips added; "
                f"stepping_stones weights / {n_var}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"{len(meta['motion_files'])} clips, {len(meta['terrains'])} terrains")
    ds_guard.end(TARGET)


if __name__ == "__main__":
    main()

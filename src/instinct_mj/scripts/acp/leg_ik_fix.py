"""Leg (and arm) IK repair of deep terrain penetrations of G1 / RP1 ACP reference motions (feet / knees sunk 5-25 cm).

    python -m instinct_mj.scripts.acp.leg_ik_fix --dataset DATA --out OUT --report report.json [--robot g1] [--limbs legs arms] [--clips-file clips.txt] [--device cuda:0]

The retargeted sources pin hips / knees at the retargeter's joint limits in deep kneels (e.g. hip pitch at exactly -90 deg while the G1 reaches
-145 deg), leaving the leg pointed into the floor. ``fix_penetration`` keeps its corrections small (10 deg / 8 cm) and cannot lift a leg 25 cm;
here only the joints of the limbs (``--limbs``: the subtrees of the hip pitch / shoulder pitch links, default the legs) are re-solved, with
the full joint ranges of the robot (the R2R retarget to the RP1 sinks its feet and hands the same way):
  * the pelvis pose, the other joints and every frame outside the padded penetration windows stay bit-identical;
  * limb corrections are cubic B-splines with C2 envelopes inside the windows (``fix_penetration.window_basis``);
  * constraints: no terrain penetration (exact capsule SDF of ``fix_penetration``), bodies labeled in contact (``<clip>.contacts.npz``) stay
    on the surface (gap at most max(source gap, 0) + ``--contact-slack``), joint ranges, no new / deeper self-overlap of limb capsules, joint
    speeds not above max(source speed, the robot's velocity limit of ``tasks.acp.robot_limits``); objective: small limb joint and body-position changes.
Rows that are left penetrating by geoms outside the limbs (pelvis, torso) cannot be repaired here and are reported. Repaired clips lose their
contact sidecar (relabel with ``label_contacts``); every other file is copied unchanged.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from mjlab.utils.lab_api.string import resolve_matching_names_values

from instinct_mj.rl.acp.robot_profile import get_profile
from instinct_mj.scripts.acp.fix_penetration import (
    Robot,
    Terrain,
    candidate_metrics,
    capsule_pair_distance,
    paired_sdf,
    window_basis,
    windows,
    write_json,
)
from instinct_mj.tasks.acp.robot_limits import ACP_G1_JOINT_VELOCITY_LIMITS, ACP_RP1_JOINT_VELOCITY_LIMITS

SIDES = ("left", "right")
LIMB_ROOTS = {"legs": "{side}_hip_pitch_link", "arms": "{side}_shoulder_pitch_link"}
VELOCITY_LIMITS = {"g1": ACP_G1_JOINT_VELOCITY_LIMITS, "rp1": ACP_RP1_JOINT_VELOCITY_LIMITS}


def limb_bodies(robot: Robot, limbs: list[str]) -> dict[str, set[int]]:
    """Body ids of each selected limb ("left_legs", ...): the subtree of its root link."""
    out = {}
    for limb in limbs:
        for side in SIDES:
            root = robot.body_names.index(LIMB_ROOTS[limb].format(side=side))
            ids = {root}
            for b in range(root + 1, robot.model.nbody):
                if robot.parent[b] in ids:
                    ids.add(b)
            out[f"{side}_{limb}"] = ids
    return out


def repair_clip(robot: Robot, motion: dict, terrain: Terrain, labels: dict | None, args) -> tuple[dict, dict]:
    """(the candidate motion, its report row); the candidate is accepted when the row's status is "repaired"."""
    device, fps = robot.device, float(motion["framerate"])
    p0, R0, q0, cols = robot.pose(motion)
    T, G = len(p0), len(robot.ids)
    before = robot.measure(motion, terrain)
    spans = windows(before.min(-1) < 0, fps, args.padding)
    info = dict(min_sd_before=float(before.min()), windows=[[s / fps, e / fps] for s, e in spans])
    if not spans:
        return motion, dict(info, status="clean")

    limbs = limb_bodies(robot, args.limbs)
    moving = set().union(*limbs.values())
    limb_cols = torch.tensor(sorted(j for b, (j, _) in robot.joints.items() if b in moving), device=device)
    owner = robot.owner.cpu().numpy()
    limb_of = np.array([next((k for k, ids in limbs.items() if o in ids), "") for o in owner])
    attached = {
        robot.parent[min(ids)] for ids in limbs.values()
    }  # the pelvis / torso: overlap the limb roots by construction
    pairs = [
        (i, k)
        for i in range(G)
        if limb_of[i]
        for k in range(G)
        if limb_of[k] != limb_of[i] and owner[k] not in attached and (not limb_of[k] or i < k)
    ]
    ix, iy = (torch.tensor(v, device=device) for v in zip(*pairs))
    radii = robot.radius

    frames = np.concatenate([np.arange(s, e) for s, e in spans])
    n = len(frames)
    basis = torch.block_diag(*[robot.t(window_basis(s, e, T, fps, args.padding, args.knot_seconds)) for s, e in spans])
    theta = torch.zeros(basis.shape[1], len(limb_cols), device=device, requires_grad=True)
    fi = torch.tensor(frames, device=device)
    p, R, qs = p0[fi], R0[fi], q0[fi]
    with torch.no_grad():
        a0, b0, bp0 = robot.segments(p, R, qs)
        old_pair = capsule_pair_distance(a0[:, ix], b0[:, ix], a0[:, iy], b0[:, iy], radii[ix] + radii[iy])
    src = torch.as_tensor(before[frames], device=device, dtype=robot.dtype)
    # contact keep: a labeled contact body that touches in the source (or penetrates) keeps touching (its nearest geom, as ACP's contact
    # of a body; requiring every geom on the surface would force e.g. a flat foot)
    src_body = torch.stack([src[:, g].amin(1) for g in robot.contact_geoms], 1)
    keep_mask = torch.zeros_like(src_body, dtype=torch.bool)
    if labels is not None:
        keep_mask = torch.as_tensor(labels["contact_flag"][frames], device=device) & (src_body < args.contact_near)
    keep_bound = src_body.clamp(min=0) + args.contact_slack
    # speeds: the window frames are contiguous per span; the one-sided differences at span starts use the unchanged previous frame
    v0 = torch.diff(q0, dim=0).abs() * fps
    idx, _, lim = resolve_matching_names_values(VELOCITY_LIMITS[args.robot], robot.names)
    limit = torch.full((len(robot.names),), float("inf"), device=device)
    limit[idx] = torch.tensor(lim, device=device)
    vmax = torch.maximum(v0, limit)

    opt = torch.optim.Adam([theta], lr=args.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iterations, eta_min=0.05 * args.learning_rate)
    best, best_val, witness = None, float("inf"), None
    start = time.time()
    for it in range(args.iterations):
        delta = basis @ theta
        q = qs.index_add(1, limb_cols, delta)
        a, b, bp = robot.segments(p, R, q)
        aa, bb = a.reshape(-1, 3), b.reshape(-1, 3)
        if it % args.refresh == 0:
            # a wide cutoff: a kept contact lifted off by more than the default 3 cm would lose its gradient
            witness = terrain.witnesses(aa.detach(), bb.detach(), radii.repeat(n), iterations=20, cutoff=0.5)[1]
        row, gi, t = witness
        x = aa[row] + t[:, None] * (bb[row] - aa[row])
        d = paired_sdf(terrain.local(x, gi), terrain.size[gi], terrain.kind[gi]) - radii[row % G]
        dist = aa.new_full((n * G,), 1.0).scatter_reduce(0, row, d, reduce="amin", include_self=True).reshape(n, G)
        pen = torch.relu(args.safety - d).square().sum() / n
        dist_body = torch.stack([dist[:, g].amin(1) for g in robot.contact_geoms], 1)
        keep = (torch.relu(dist_body - keep_bound) * keep_mask).square().sum() / n
        now_pair = capsule_pair_distance(a[:, ix], b[:, ix], a[:, iy], b[:, iy], radii[ix] + radii[iy])
        self_pen = torch.relu(old_pair.clamp(max=0) - now_pair).square().sum() / n
        limits = (torch.relu(robot.ranges[:, 0] - q).square() + torch.relu(q - robot.ranges[:, 1]).square()).sum() / n
        full = q0.index_put((fi,), q)
        speed = torch.relu(torch.diff(full, dim=0).abs() * fps - vmax).square().sum() / n
        fit = (
            args.joint_weight * delta.square().sum() + args.body_weight * (bp - bp0).square().sum() / robot.model.nbody
        ) / n
        loss = (
            fit
            + args.pen_weight * pen
            + args.keep_weight * keep
            + 20000 * self_pen
            + 1000 * limits
            + args.speed_weight * speed
        )
        if it % args.refresh == 0:
            mind = float(d.detach().min()) if len(d) else 1.0
            k, s, lim, sp, f = (float(v.detach()) for v in (keep, self_pen, limits, speed, fit))
            feasible = mind >= 0 and k < 1e-9 and s < 1e-11 and lim < 1e-12 and sp < 1e-6
            if feasible and f < best_val:
                best_val, best = f, theta.detach().clone()
            if it % (5 * args.refresh) == 0:
                print(
                    f"  iter {it} min={mind * 1000:+.1f}mm keep={k:.2e} self={s:.2e} speed={sp:.2e} fit={f:.3g} feasible={feasible} "
                    f"{time.time() - start:.0f}s",
                    flush=True,
                )
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()

    theta = best if best is not None else theta.detach()
    with torch.no_grad():
        q = qs.index_add(1, limb_cols, basis @ theta).clamp(robot.ranges[:, 0], robot.ranges[:, 1])
    out = dict(motion)
    joint_pos = motion["joint_pos"].copy()
    joint_pos[np.ix_(frames, cols)] = q.cpu().numpy().astype(joint_pos.dtype)
    out["joint_pos"] = joint_pos
    after = robot.measure(out, terrain)
    changed = np.zeros(T, bool)
    changed[frames] = np.any(joint_pos[frames] != motion["joint_pos"][frames], axis=1)
    metrics = candidate_metrics(robot, motion, out, before, after, changed)
    vel = np.abs(np.diff(joint_pos[:, cols], axis=0)) * fps
    vel0 = np.abs(np.diff(motion["joint_pos"][:, cols], axis=0)) * fps
    metrics["joint_speed_max"] = dict(before=float(vel0.max()), after=float(vel.max()))
    metrics["frames_changed"] = int(changed.sum())
    remaining = np.nonzero(after.min(0) < 0)[0]
    metrics["penetrating_geoms_after"] = sorted({robot.geom_names[g] for g in remaining})
    pen_frames = np.nonzero(after.min(1) < 0)[0]
    metrics["penetrating_seconds_after"] = (
        [float(pen_frames.min() / fps), float(pen_frames.max() / fps)] if len(pen_frames) else []
    )
    with torch.no_grad():
        dist_after = torch.as_tensor(after[frames], device=device, dtype=robot.dtype)
        excess = torch.stack([dist_after[:, g].amin(1) for g in robot.contact_geoms], 1) - keep_bound
        excess = torch.where(keep_mask, excess, torch.zeros_like(excess)).cpu().numpy()
    metrics["contact_lifted"] = {
        robot.body_names[robot.owner[int(robot.contact_geoms[c][0])]]: dict(
            frames=int((excess[:, c] > 1e-4).sum()),
            max_cm=float(100 * excess[:, c].max()),
            seconds=[float(frames[i] / fps) for i in np.nonzero(excess[:, c] > 1e-4)[0][[0, -1]]],
        )
        for c in range(excess.shape[1])
        if (excess[:, c] > 1e-4).any()
    }
    # the sources have joint jumps of their own (> 0.35 rad / frame): none may be added
    metrics["source_joint_jump_count"] = int((np.abs(np.diff(motion["joint_pos"][:, cols], axis=0)) > 0.35).sum())
    # acceptance is the exact check of the final candidate (the best feasible iterate, else the last one)
    ok = (
        after.min() >= 0
        and metrics["joint_limit_count"] == 0
        and metrics["joint_jump_count"] <= metrics["source_joint_jump_count"]
        and metrics["new_self_collision_count"] == 0
    )
    return out, dict(info, **metrics, status="repaired" if ok else "unresolved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--clips-file", help="motion paths (relative to the dataset) to repair; default: all")
    ap.add_argument("--robot", default="g1", help="ACP robot profile of the motions (g1, rp1)")
    ap.add_argument(
        "--limbs", nargs="+", choices=sorted(LIMB_ROOTS), default=["legs"], help="limbs whose joints are re-solved"
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--iterations", type=int, default=4000)
    ap.add_argument("--learning-rate", type=float, default=0.02)
    ap.add_argument("--refresh", type=int, default=10)
    ap.add_argument("--padding", type=float, default=0.3, help="s around the penetrating frames, incl. the C2 ramps")
    ap.add_argument("--knot-seconds", type=float, default=0.08)
    ap.add_argument("--safety", type=float, default=0.004, help="m of clearance the optimization aims for")
    ap.add_argument(
        "--contact-slack",
        type=float,
        default=0.03,
        help="m a labeled contact may lift above max(source gap, 0) (label_contacts keeps a kneeling knee up to 5 cm)",
    )
    ap.add_argument(
        "--contact-near", type=float, default=0.02, help="m, contact geoms farther than this in the source are not kept"
    )
    ap.add_argument("--pen-weight", type=float, default=20000.0)
    ap.add_argument("--keep-weight", type=float, default=3000.0)
    ap.add_argument("--joint-weight", type=float, default=0.02)
    ap.add_argument("--body-weight", type=float, default=2.0)
    ap.add_argument("--speed-weight", type=float, default=1.0)
    ap.add_argument(
        "--save-unresolved", action="store_true", help="also write rejected candidates as <clip>.unresolved.npz"
    )
    args = ap.parse_args()

    root, out = Path(args.dataset).expanduser(), Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    shutil.copytree(root, out)
    meta = yaml.safe_load((root / "metadata.yaml").read_text())
    terrains = {t["terrain_id"]: t for t in meta["terrains"]}
    clips = [m["motion_file"] for m in meta["motion_files"]]
    if args.clips_file:
        wanted = set(Path(args.clips_file).read_text().split())
        clips = [c for c in clips if c in wanted]
    robot = Robot(args.device, profile=get_profile(args.robot))
    report = dict(args=vars(args), clips={})
    for m in meta["motion_files"]:
        rel = m["motion_file"]
        if rel not in clips:
            continue
        print(f"== {rel}", flush=True)
        motion = dict(np.load(root / rel))
        terrain = Terrain(yaml.safe_load((root / terrains[m["terrain_id"]]["terrain_geoms"]).read_text()), args.device)
        sidecar = root / (rel[:-4] + ".contacts.npz")
        labels = dict(np.load(sidecar)) if sidecar.is_file() else None
        fixed, info = repair_clip(robot, motion, terrain, labels, args)
        if info["status"] == "repaired":
            np.savez(out / rel, **fixed)
            (out / (rel[:-4] + ".contacts.npz")).unlink(missing_ok=True)
        elif args.save_unresolved and info["status"] == "unresolved":
            np.savez(out / (rel[:-4] + ".unresolved.npz"), **fixed)
        report["clips"][rel] = info
        print(
            f"{rel}: {info['status']} {info['min_sd_before'] * 1000:+.1f} -> {info.get('min_sd_after', info['min_sd_before']) * 1000:+.1f} mm, "
            f"joint max {info.get('joint_max_deg', 0):.1f} deg, body max {info.get('body_max_cm', 0):.1f} cm, "
            f"left: {info.get('penetrating_geoms_after', [])} at {info.get('penetrating_seconds_after')}, lifted contacts: {info.get('contact_lifted')}",
            flush=True,
        )
    write_json(args.report, report)


if __name__ == "__main__":
    main()

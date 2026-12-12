"""Env vs imagination parity, statistics and cost of the scan model of ``tasks/acp/scan_cfg.py`` (max per cell, structured noise, occlusion holes).

Robots are put at random poses on the terrain tiles (random yaw, 0.6-1.2 m above the ground), the env senses, and per cell:

* the critic scan of the env (true pose, pooling only) vs the exact imagined scan (``ExactHeightScanner.height_scan``);
* the tracker / planner scans of the env (estimated pose, the actor view: occlusion holes) vs ``ACPMDP.actor_scans`` (structured noise must be off
  for this check: it is random; the per-cell noise of the terms is not applied here);
* the visibility mask of the env's actor sensor vs ``ExactHeightScanner.visibility``;
* statistics: cells whose pooled value is higher than the centre ray (> 2 cm), occluded cells; and the cost of ``env.sim.sense()`` and of
  ``actor_scans`` at the batch sizes of the runner.

    ACP_SCAN_NOISE=off python -m instinct_mj.scripts.acp.check_scan_model [--dataset-dir DIR] [--num-envs 64] [--poses 8]

(pooling and occlusion are on by default; the structured noise too: turn it off for the parity check)
"""

from __future__ import annotations

import argparse
import os
import time

import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.sim import ACPSimReader, build_mdp
from instinct_mj.tasks.acp import scan_cfg
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls

TASK = "Instinct-ACP-Track-RP1-v1"  # (the cfg of the G1 runs since 12-08: MOTION_FOLDER sets/g1_main)


def _stats(name: str, a: torch.Tensor, b: torch.Tensor) -> float:
    valid = (a < 4.4) & (b < 4.4)  # not saturated (miss / no terrain within range)
    d = (a - b).abs()[valid]
    sat = int(((a >= 4.4) != (b >= 4.4)).sum())
    print(f"  {name:34s} cells {a.numel():7d}  saturation disagreements {sat:4d}  max |diff| {d.max():.2e}  cells > 1 cm {int((d > 0.01).sum()):5d} "
          f"({100 * float((d > 0.01).float().mean()):.3f} %)")
    return float((d > 0.01).float().mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--dataset-dir", default=None, help="motion dataset (default: the task's MOTION_FOLDER)")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--poses", type=int, default=8)
    parser.add_argument("--heightmap-cache", default="/tmp/acp_geoms_heightmaps")
    args = parser.parse_args()
    print(scan_cfg.summary(), flush=True)
    if scan_cfg.noise() is not None:
        print("ACP_SCAN_NOISE is on: the actor-view parity below compares random draws (expect differences); set ACP_SCAN_NOISE=off for the parity check")
    if args.dataset_dir:
        import importlib

        acp_g1 = importlib.import_module(f"instinct_mj.tasks.acp.config.{'rp1' if 'RP1' in args.task else 'g1'}.acp_tracking_cfg")

        buffer = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
        buffer.path, buffer.metadata_yaml = args.dataset_dir, os.path.join(args.dataset_dir, "metadata.yaml")
    device = "cuda:0"
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.disable_randomization()
    env = load_env_cls(args.task)(cfg=cfg, device=device)
    vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
    vec.reset()
    motion, kin, exact, mdp = build_mdp(env, 0.05, args.heightmap_cache, device, exact_scan=True)
    reader = ACPSimReader(env)
    robot = env.scene["robot"]
    free_q = robot.indexing.free_joint_q_adr.long()
    from instinct_mj.tasks.acp.mdp.observations import critic_height_scan, planner_height_scan, tracker_height_scan

    pterms = env.cfg.observations["policy"].terms["tracker_height_scan"].params
    plterms = dict(env.cfg.observations["planner"].terms["planner_height_scan"].params, z_noise_std=0.0)
    actor_sensor = env.scene[pterms["sensor_name"]]
    print(f"tracker scan: {pterms['sensor_name']} ({pterms['grid']}), planner scan: {plterms['sensor_name']}; sub-rays {actor_sensor._k2}, "
          f"actor view {actor_sensor.has_actor_view}")
    buf = next(iter(env.scene["motion_reference"].motion_buffers.values()))
    g = torch.Generator(device=device).manual_seed(0)
    out = {"critic": [], "tracker": [], "planner": [], "visible": [], "higher": [], "occluded": []}
    n = args.num_envs
    for _ in range(args.poses):
        origin = buf._assigned_env_origins
        qpos = env.sim.data.qpos.clone()
        xy = origin[:, :2] + (torch.rand(n, 2, device=device, generator=g) - 0.5) * torch.tensor([12.0, 5.0], device=device)
        yaw = (torch.rand(n, device=device, generator=g) - 0.5) * 2 * torch.pi
        ground = exact.ground_height(xy[:, None]).squeeze(1)
        qpos[:, free_q[:2]] = xy
        qpos[:, free_q[2]] = ground + 0.6 + 0.6 * torch.rand(n, device=device, generator=g)
        qpos[:, free_q[3]], qpos[:, free_q[6]] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        qpos[:, free_q[4]] = qpos[:, free_q[5]] = 0.0
        env.sim.data.qpos[:] = qpos
        env.sim.data.qvel[:] = 0
        env.sim.forward()
        for name in ("height_scanner", "critic_height_scanner", "pi_scanner"):  # a fresh history: the estimated pose is this pose
            if name in env.scene.sensors:
                env.scene[name].reset_pending[:] = True
        env.sim.sense()
        S = reader.state()
        bp, bR, _, _ = mdp.base_of(kin.forward(*S))
        # critic: true pose, pooling only
        ref = critic_height_scan(env).view(n, -1)
        mine = exact.height_scan(bp, bR) - 0.5
        out["critic"].append((ref, mine))
        # actor: the estimated pose of the actor sensor
        ep = actor_sensor.estimated_pos_w
        w, x, y, z = actor_sensor.estimated_quat_w.unbind(-1)
        eR = mdp.yaw_rotation(torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        scan, pscan = mdp.actor_scans(ep, eR)
        out["tracker"].append((tracker_height_scan(env, **pterms), pscan))
        env_pl = planner_height_scan(env, **plterms).view(n, -1, 3)[..., 2]
        out["planner"].append((env_pl, mdp.planner_scan(scan, pscan)))
        if mdp.view_occ is not None:
            shape = actor_sensor.grid_shape
            offsets = mdp.pi_offsets if pterms["grid"] == "wide" else None
            raw, hit, top = exact.exact_cells(ep, eR, offsets, shape)
            vis = exact.visibility(ep, eR, top, hit, mdp.view_occ, mdp.view_range)
            out["visible"].append(float((vis != actor_sensor.visible).float().mean()))
            out["occluded"].append(float((~actor_sensor.visible).float().mean()))
        if exact.sub is not None:  # pooled vs the centre ray (the critic grid, true pose)
            sub, exact.sub = exact.sub, None
            centre = exact.height_scan(bp, bR) - 0.5
            exact.sub = sub
            out["higher"].append(float(((centre - mine) > 0.02).float().mean()))
    print("parity, env vs imagination:")
    for k in ("critic", "tracker", "planner"):
        _stats(k, torch.cat([a for a, _ in out[k]]), torch.cat([b for _, b in out[k]]))
    if out["visible"]:
        print(f"  visibility mask disagreement {100 * sum(out['visible']) / len(out['visible']):.3f} %; occluded cells (env) "
              f"{100 * sum(out['occluded']) / len(out['occluded']):.2f} %")
    if out["higher"]:
        print(f"pooled cells > 2 cm higher than the centre ray: {100 * sum(out['higher']) / len(out['higher']):.2f} %")

    # cost: one env sense, and the imagined actor scans at the runner's batch sizes
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        env.sim.sense()
    torch.cuda.synchronize()
    print(f"env.sim.sense() with {n} envs: {(time.time() - t0) / 20 * 1e3:.3f} ms")
    for B in (1024, 4096):
        p = torch.randn(B, 3, device=device) * 0.5 + bp[:1]
        R = bR[:1].expand(B, 3, 3).contiguous()
        mdp.actor_scans(p, R)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            mdp.actor_scans(p, R)
        torch.cuda.synchronize()
        print(f"  actor_scans B={B:5d}: {(time.time() - t0) / 20 * 1e3:7.3f} ms")


if __name__ == "__main__":
    main()

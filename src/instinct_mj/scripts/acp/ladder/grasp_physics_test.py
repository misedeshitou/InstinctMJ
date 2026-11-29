"""Physics test of the hand grasp (``tasks/acp/grasp.py``) on mujoco_warp with a CUDA-graph step, as the training env runs it.

    CUDA_VISIBLE_DEVICES=<gpu> python -m instinct_mj.scripts.acp.ladder.grasp_physics_test [--out result.yaml] [--max-force 250]

Scene: a horizontal rung (cylinder r 2 cm, as the ladder rungs), a floor box, a free "torso" (box, ``--mass`` kg) carrying a "hand" (the RP1 wrist
capsule, 0.5 kg) on a vertical slide joint with a position actuator (the arm). The hand starts 2 cm below the rung (the capsule within the engage
distance). One world per scenario, all stepped together (one ``mjw.step`` CUDA graph per 5 ms substep), the grasp wrench written to ``xfrc_applied``
between the graph launches by the same ``GraspCore`` / ``bar_closest`` the env uses:

  hang       label on: the hand closes on the rung, the body hangs (weight < max force) -> the hand stays within ~2 cm of the anchor.
  pull_up    hang, then the arm contracts 0.25 m: the torso is lifted while the hand keeps its hold.
  overload   hang, then a downward force on the torso ramps up: the hold gives way when the load exceeds max force (load at the slip ~ max force).
  release    hang, then the label turns off: the force is 0 from that substep on and the body falls away freely (no sticking).
  no_bar     label on, but the labelled point is on no bar (bar id -1): never any force (the body falls).
  sweep      label on, the hand passes the rung at 1 m/s: no hold (speed gate), the body falls.
Also checks ``bars_from_geoms`` on the terrains of a dataset (``--dataset``): only the ladder rungs / stiles are bars (no floor, platform, box, tread,
beam or stone). Exit code 1 if a check fails.
"""

from __future__ import annotations

import argparse
import os

import mujoco
import numpy as np
import torch
import warp as wp
import yaml

from instinct_mj.tasks.acp.grasp import GraspCfg, GraspCore, bar_closest, bars_from_geoms

XML = """
<mujoco>
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 -9.81" cone="pyramidal" solver="Newton" iterations="10" ls_iterations="20"/>
  <worldbody>
    <geom name="rung" type="cylinder" pos="0 0 1.5" quat="0.7071068 0.7071068 0 0" size="0.02 0.4" friction="0.3"/>
    <geom name="floor" type="box" pos="0 0 -0.5" size="3 3 0.5" friction="0.3"/>
    <body name="torso" pos="0 0 {torso_z}">
      <freejoint/>
      <geom type="box" size="0.08 0.08 0.15" mass="{mass}"/>
      <body name="hand" pos="0 0 0.35">
        <joint name="arm" type="slide" axis="0 0 1" range="-0.4 0.3" damping="5"/>
        <geom name="hand" type="capsule" fromto="-0.084 0 0 0.061 0 0" size="0.03948" mass="0.5"/>
      </body>
    </body>
  </worldbody>
  <actuator><position name="arm" joint="arm" kp="20000" kv="600" forcerange="-800 800"/></actuator>
</mujoco>
"""
SCENARIOS = ("hang", "pull_up", "overload", "release", "no_bar", "sweep")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=15.0, help="torso mass [kg] (with the 0.5 kg hand: ~152 N, below the max force)")
    ap.add_argument("--max-force", type=float, default=GraspCfg().max_force)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--dataset", default=None, help="dataset folder whose terrains are checked with bars_from_geoms (e.g. the merged RP1 set)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    import mujoco_warp as mjw

    cfg = GraspCfg(max_force=args.max_force)
    r_hand = 0.03948
    rung_z, rung_r = 1.5, 0.02
    grip_z0 = rung_z - rung_r - r_hand - 0.02  # grip point 2 cm below contact
    torso_z = grip_z0 - 0.35
    m = mujoco.MjModel.from_xml_string(XML.format(mass=args.mass, torso_z=torso_z))
    d = mujoco.MjData(m)
    W = len(SCENARIOS)
    mm = mjw.put_model(m)
    dd = mjw.put_data(m, d, nworld=W, nconmax=64, njmax=256)
    hand = m.body("hand").id
    dt = m.opt.timestep
    xfrc = wp.to_torch(dd.xfrc_applied)
    ctrl = wp.to_torch(dd.ctrl)
    qvel = wp.to_torch(dd.qvel)
    xpos, xquat, xipos, cvel, subtree_com = (wp.to_torch(getattr(dd, k)) for k in ("xpos", "xquat", "xipos", "cvel", "subtree_com"))
    sweep = SCENARIOS.index("sweep")
    qvel[sweep, 0] = 1.0  # the whole body moves along x at 1 m/s: the hand passes under the rung
    qpos = wp.to_torch(dd.qpos)
    qpos[sweep, 0] = -0.3
    graph = None
    if device.startswith("cuda"):
        mjw.step(mm, dd)  # warm-up (kernel compilation), then the state is reset
        wp.synchronize()
        mjw.reset_data(mm, dd)
        qvel[sweep, 0], qpos[sweep, 0] = 1.0, -0.3
        with wp.ScopedCapture() as cap:
            mjw.step(mm, dd)
        graph = cap.graph
        mjw.reset_data(mm, dd)
        qvel[sweep, 0], qpos[sweep, 0] = 1.0, -0.3
    bars = {k: torch.as_tensor(v, device=device) for k, v in bars_from_geoms([{"type": "cylinder", "pos": [0, 0, rung_z], "quat": [0.7071068, 0.7071068, 0, 0], "size": [rung_r, 0.4]}]).items()}
    core = GraspCore(cfg, W, 1, torch.tensor([r_hand]), dt, device)
    steps = int(args.seconds / dt)
    t_event = 1.5  # pull-up / overload ramp / release start
    log = {k: np.zeros((steps, W)) for k in ("held", "force", "stretch", "torso_z", "grip_z", "load", "gap")}
    for i in range(steps):
        t = i * dt
        # grip point of the hand (capsule centre line, x 0.1 in the hand frame -> -0.1 + 0.1 = 0 with the geom offset: the body origin)
        p = xpos[:, hand].clone()
        rv = cvel[:, hand]  # (ang, lin) at the subtree CoM of the root
        v = rv[:, 3:6] + torch.cross(rv[:, 0:3], p - subtree_com[:, 1], dim=-1)
        p = p + v * dt
        label = torch.ones(W, dtype=torch.bool, device=device)
        label[SCENARIOS.index("release")] = t < t_event
        bar_id = torch.where(label, 0, -1).unsqueeze(-1)
        bar_id[SCENARIOS.index("no_bar")] = -1
        q, n, dist = bar_closest(p.unsqueeze(1), bars["center"][0], bars["rot"][0], bars["half"][0], bars["kind"][0])
        f = core.update(p.unsqueeze(1), v.unsqueeze(1), bar_id, q, n, dist)[:, 0]
        xfrc.zero_()
        xfrc[:, hand, 0:3] = f
        xfrc[:, hand, 3:6] = torch.cross(p - xipos[:, hand], f, dim=-1)
        load = torch.zeros(W, device=device)
        ov = SCENARIOS.index("overload")
        if t > t_event:
            load[ov] = 150.0 * (t - t_event)  # N/s ramp of the extra downward load on the torso
        xfrc[:, 1, 2] = -load
        xfrc[sweep, 1, 2] = 9.81 * args.mass  # the sweep moves level (gravity of the torso cancelled; the 0.5 kg hand still sags ~2 cm)
        ctrl.zero_()
        if t > t_event:
            ctrl[SCENARIOS.index("pull_up"), 0] = -min(0.25, 0.25 * (t - t_event) / 1.0)
        if graph is not None:
            wp.capture_launch(graph)
        else:
            mjw.step(mm, dd)
        log["held"][i] = core.held[:, 0].float().cpu().numpy()
        log["force"][i] = f.norm(dim=-1).cpu().numpy()
        log["stretch"][i] = core.stretch[:, 0].cpu().numpy()
        log["torso_z"][i] = xpos[:, 1, 2].cpu().numpy()
        log["grip_z"][i] = p[:, 2].cpu().numpy()
        log["load"][i] = load.cpu().numpy()
        log["gap"][i] = dist[:, 0].cpu().numpy() - r_hand
    if graph is None:
        print("[warn] no CUDA: stepped without the graph")
    S = {s: k for k, s in enumerate(SCENARIOS)}
    g = 9.81 * (args.mass + 0.5)
    ev = int(t_event / dt)
    res, ok = {}, {}

    def first(mask):
        idx = np.nonzero(mask)[0]
        return int(idx[0]) if len(idx) else None

    k = S["hang"]
    on = first(log["held"][:, k] > 0)
    res["hang"] = dict(engaged_s=None if on is None else on * dt, held_at_end=bool(log["held"][-1, k]), force_end_N=float(log["force"][-200:, k].mean()), weight_N=g,
                       stretch_end_cm=float(100 * log["stretch"][-200:, k].mean()), torso_z_drift_cm=float(100 * (log["torso_z"][-1, k] - log["torso_z"][ev, k])))
    ok["hang"] = res["hang"]["held_at_end"] and abs(res["hang"]["force_end_N"] - g) < 0.1 * g and res["hang"]["stretch_end_cm"] < 3.0
    k = S["pull_up"]
    res["pull_up"] = dict(held_at_end=bool(log["held"][-1, k]), torso_rise_cm=float(100 * (log["torso_z"][-1, k] - log["torso_z"][ev, k])),
                          grip_move_cm=float(100 * abs(log["grip_z"][-1, k] - log["grip_z"][ev, k])), peak_force_N=float(log["force"][ev:, k].max()))
    ok["pull_up"] = res["pull_up"]["held_at_end"] and res["pull_up"]["torso_rise_cm"] > 20 and res["pull_up"]["grip_move_cm"] < 3
    k = S["overload"]
    slip = first((log["held"][:, k] == 0) & (np.arange(steps) > ev))
    res["overload"] = dict(slipped=slip is not None, slip_s=None if slip is None else slip * dt, total_load_at_slip_N=None if slip is None else float(g + log["load"][slip, k]),
                           max_force_N=float(log["force"][:, k].max()), force_after_slip_N=None if slip is None else float(log["force"][slip:, k].max()),
                           fall_after_slip_cm=None if slip is None else float(100 * (log["torso_z"][slip, k] - log["torso_z"][-1, k])))
    cross = first((g + log["load"][:, k]) > args.max_force)  # the static load passes the max force
    res["overload"]["load_passes_max_force_s"] = None if cross is None else cross * dt
    res["overload"]["slip_delay_after_crossing_s"] = None if (cross is None or slip is None) else (slip - cross) * dt
    # every load below the max force is carried, the hold gives way within 0.5 s after the load passes it (the body stretching the capped spring from
    # max_force / k to break_dist), the force never exceeds the cap and is 0 after the slip
    ok["overload"] = slip is not None and cross is not None and 0 <= slip - cross <= int(0.5 / dt) and res["overload"]["max_force_N"] <= args.max_force + 1e-3 \
        and res["overload"]["force_after_slip_N"] < 1e-6 and res["overload"]["fall_after_slip_cm"] > 10
    k = S["release"]
    t1 = ev + int(0.3 / dt)
    res["release"] = dict(held_before=bool(log["held"][ev - 1, k]), force_after_N=float(log["force"][ev:, k].max()), fall_0p3s_cm=float(100 * (log["torso_z"][ev, k] - log["torso_z"][t1, k])),
                          free_fall_0p3s_cm=float(100 * 0.5 * 9.81 * 0.3**2), gap_after_0p3s_cm=float(100 * log["gap"][t1, k]))
    ok["release"] = res["release"]["held_before"] and res["release"]["force_after_N"] == 0.0 and res["release"]["fall_0p3s_cm"] > 0.8 * res["release"]["free_fall_0p3s_cm"]
    k = S["no_bar"]
    res["no_bar"] = dict(max_force_N=float(log["force"][:, k].max()), ever_held=bool(log["held"][:, k].any()))
    ok["no_bar"] = not res["no_bar"]["ever_held"]
    k = S["sweep"]
    res["sweep"] = dict(ever_held=bool(log["held"][:, k].any()), min_gap_cm=float(100 * log["gap"][:, k].min()))
    ok["sweep"] = not res["sweep"]["ever_held"] and res["sweep"]["min_gap_cm"] < 100 * cfg.engage_dist
    if args.dataset:
        meta = yaml.safe_load(open(os.path.join(args.dataset, "metadata.yaml")))
        per_group: dict[str, list[int]] = {}
        seen = set()
        for e in meta["motion_files"]:
            tid = e["terrain_id"]
            if tid in seen:
                continue
            seen.add(tid)
            t = next(t for t in meta["terrains"] if t["terrain_id"] == tid)
            if not t.get("terrain_geoms"):
                continue
            b = bars_from_geoms(yaml.safe_load(open(os.path.join(args.dataset, t["terrain_geoms"]))))
            grp = str(e.get("group", e.get("dataset", "?")))
            acc = per_group.setdefault(grp, [0, 0, 0])
            acc[0] += 1
            acc[1] += int((b["kind"] == 0).sum())
            acc[2] += int((b["kind"] == 1).sum())
        # geometric bars per group; the grasp only uses the clips matching clip_pattern ("ladder"): thin boxes of other terrains (box edges, parkour
        # obstacles) pass the geometric test but are never grippable
        res["bars_by_group"] = {k_: dict(terrains=v[0], rungs=v[1], stiles=v[2], grippable="ladder" in k_) for k_, v in sorted(per_group.items())}
        res["thin_boxes_outside_ladder_clips"] = {k_: v[2] for k_, v in per_group.items() if "ladder" not in k_ and v[1] + v[2] > 0}
        ok["every_ladder_terrain_has_bars"] = all(v[1] > 0 and v[2] > 0 for k_, v in per_group.items() if "ladder" in k_)
        ok["no_rung_outside_ladders"] = all(v[1] == 0 for k_, v in per_group.items() if "ladder" not in k_)
    res["ok"] = ok
    res["params"] = dict(max_force=cfg.max_force, stiffness=cfg.stiffness, damping=cfg.damping, break_dist=cfg.break_dist, engage_dist=cfg.engage_dist,
                         mass=args.mass, dt=dt, cuda_graph=graph is not None, worlds=W)
    print(yaml.safe_dump(res, sort_keys=False))
    if args.out:
        yaml.safe_dump(res, open(args.out, "w"), sort_keys=False)
        np.savez_compressed(os.path.splitext(args.out)[0] + ".npz", scenarios=np.array(SCENARIOS), dt=dt, **log)
    print("ALL OK" if all(ok.values()) else f"FAILED: {[k_ for k_, v in ok.items() if not v]}")
    raise SystemExit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()

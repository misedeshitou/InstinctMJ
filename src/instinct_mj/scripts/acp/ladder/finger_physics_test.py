"""Physics test of the DH116S finger grasp (``tasks/acp/grasp.py`` FingerGrasp settings) on mujoco_warp.

    CUDA_VISIBLE_DEVICES=<gpu> python -m instinct_mj.scripts.acp.ladder.finger_physics_test [--out result.yaml] [--torque 5.0]

Scene per scenario (one world each): a horizontal rung (cylinder r 2 cm along y), a free torso box (``mass``), a vertical slide joint "arm" with a stiff
position actuator ending in a "wrist" body, and the left DH116S hand (``dh116s_left.xml``) welded to the wrist exactly as the env welds it to the wrist
link (``weld_solref`` of FingerGraspCfg). Overhand hang: the forearm points up, the palm faces the rung, the rung sits on the palm at the grip centre
(GRIP_CENTER_BASE) -- which the open hand's own geometry already overlaps, so the torso + hand pose is held fixed (not just supported) while the hand
closes, then released to hang from the grip alone. The flexion actuators are those of FingerGraspCfg (kp / kd / torque limit, deliberately high-gain:
the grasp is meant to be binary -- closed holds regardless of load -- not a match to the DH116S hardware's real grip force), the command u ramps with
``close_time`` / ``open_time``.

  hang_<m>     torso mass m: does the hand hold (grip centre stays within 3 cm of the rung axis for 2 s)?
  pull_up      hang (8 kg), then the arm contracts 0.25 m: the torso rises, the hand keeps its hold
  overload     hang (4 kg), then a downward load on the torso ramps at 50 N/s: the load at which the hand slips
  release      hang (8 kg), then u -> 0: the hand opens and the body falls freely (no sticking)
  fingertip    the rung 5 cm further along the fingers (at the finger tips): the trigger rule (grip centre within trigger_dist of the axis) does not
               close; forced closed anyway, does it hold?
Also the deepest finger / palm penetration into the rung while closing on it.
"""

from __future__ import annotations

import argparse
import math
import os

import mujoco
import numpy as np
import yaml

from instinct_mj.assets.acp_rp1 import ACP_RP1_DIR, ACP_RP1_MODEL_DIR
from instinct_mj.tasks.acp.grasp import GRIP_CENTER_BASE, FingerGraspCfg

R_BAR = 0.02


def build(cfg: FingerGraspCfg, mass: float, bar_shift: float = 0.0) -> tuple[mujoco.MjModel, dict]:
    hand = mujoco.MjSpec.from_file(str(ACP_RP1_DIR / "dh116s_left.xml"))
    hand.meshdir = str(ACP_RP1_MODEL_DIR)
    for a in list(hand.actuators):
        hand.delete(a)
    for g in hand.geoms:  # no meshes needed
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            hand.delete(g)
    for m in list(hand.meshes):
        hand.delete(m)
    s = mujoco.MjSpec()
    s.option.timestep, s.option.integrator = 0.005, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone, s.option.solver, s.option.iterations, s.option.ls_iterations = mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtSolver.mjSOL_NEWTON, 10, 20
    # hand base orientation: z (fingers) up, y (palm normal of the left hand) towards +x, x = y cross z = -y_world
    q_base = np.array([math.cos(math.pi / 4), 0.0, 0.0, -math.sin(math.pi / 4)])
    Rb = np.zeros(9)
    mujoco.mju_quat2Mat(Rb, q_base)
    Rb = Rb.reshape(3, 3)
    base_pos = np.array([0.0, 0.0, 1.5])
    gc = base_pos + Rb @ np.array(GRIP_CENTER_BASE["left"])
    bar = gc + Rb @ np.array([0.0, 0.0, bar_shift])
    s.worldbody.add_geom(name="rung", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=list(bar), quat=[0.7071068, 0.7071068, 0, 0], size=[R_BAR, 0.3, 0], friction=[0.3, 0.005, 0.0001])
    torso = s.worldbody.add_body(name="torso", pos=list(base_pos - np.array([0, 0, 0.45])))
    torso.add_freejoint()
    torso.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, 0.12], mass=mass, contype=0, conaffinity=0)
    wrist = torso.add_body(name="wrist", pos=[0, 0, 0.45], quat=list(q_base))
    wrist.add_joint(name="arm", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[-0.4, 0.3], damping=5.0)
    wrist.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], mass=0.5, contype=0, conaffinity=0)
    frame = s.worldbody.add_frame(pos=list(base_pos), quat=list(q_base))
    s.attach(hand, prefix="hand/", frame=frame)
    e = s.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="wrist", name2="hand/L_base_link", objtype=mujoco.mjtObj.mjOBJ_BODY)
    e.data[:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    e.solref = list(cfg.weld_solref)
    a = s.add_actuator(name="arm", target="arm", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=20000.0, kv=600.0)
    a.forcerange, a.forcelimited = [-2000.0, 2000.0], True
    for f in ("finger12", "finger21", "finger31", "finger41", "finger51"):
        a = s.add_actuator(name=f, target=f"hand/L_{f}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=cfg.finger_kp, kv=cfg.finger_kd)
        a.forcerange, a.forcelimited = [-cfg.finger_torque, cfg.finger_torque], True
    for g in s.geoms:
        if g.name != "rung" and (g.contype or g.conaffinity):
            g.contype, g.conaffinity = 2, 1
    m = s.compile()
    torso_dofadr = m.jnt_dofadr[m.body("torso").jntadr[0]]
    m.dof_damping[torso_dofadr + 3 : torso_dofadr + 6] = 3.0  # damp the free torso's rotation: undamped, it picks up unbounded spin from any small
    # contact torque (e.g. the hand settling onto the bar off-axis from the torso's CoM) since nothing else opposes rotation
    info = dict(bar=bar, rung=m.geom("rung").id, torso=m.body("torso").id, base=m.body("hand/L_base_link").id, gc_local=np.array(GRIP_CENTER_BASE["left"]),
                hand_geoms=[g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("hand/") and m.geom_contype[g]])
    return m, info


def run(cfg: FingerGraspCfg, mass: float, *, bar_shift=0.0, pull=False, load_rate=0.0, release_t=None, close=True, seconds=3.0, device="cuda:0"):
    import mujoco_warp as mjw
    import torch
    import warp as wp

    m, info = build(cfg, mass, bar_shift)
    d = mujoco.MjData(m)
    tq, tdof = m.jnt_qposadr[m.body("torso").jntadr[0]], m.jnt_dofadr[m.body("torso").jntadr[0]]
    hq, hdof = m.jnt_qposadr[m.body("hand/L_base_link").jntadr[0]], m.jnt_dofadr[m.body("hand/L_base_link").jntadr[0]]
    torso_q0, hand_q0 = d.qpos[tq : tq + 7].copy(), d.qpos[hq : hq + 7].copy()
    mm = mjw.put_model(m)
    dd = mjw.put_data(m, d, nworld=1, nconmax=128, njmax=512)
    xfrc, ctrl = wp.to_torch(dd.xfrc_applied), wp.to_torch(dd.ctrl)
    xpos, xquat = wp.to_torch(dd.xpos), wp.to_torch(dd.xquat)
    qpos, qvel = wp.to_torch(dd.qpos), wp.to_torch(dd.qvel)
    torso_q0_t, hand_q0_t = torch.tensor(torso_q0, dtype=qpos.dtype, device=qpos.device), torch.tensor(hand_q0, dtype=qpos.dtype, device=qpos.device)
    dt = m.opt.timestep
    # settle: the open hand's grip centre already sits inside the 2 cm rung (the rung is placed exactly where the CLOSED hand should hold it), so
    # the first contact would launch the torso before the fingers finish closing. Holding the torso + hand pose fixed while the fingers close (then
    # releasing) lets the quasi-static contact configuration form without ever turning into unbounded velocity.
    t_support = 0.1 + cfg.close_time + 0.3  # also how long the settle clamp holds
    total = mass + 0.5 + 0.314  # torso + wrist sphere + hand, for the logged total load only (the settle clamp carries the weight, not xfrc)
    u, log = 0.0, {k: [] for k in ("t", "u", "torso_z", "axis_dist", "load", "pen")}
    rung = info["rung"]
    for i in range(int(seconds / dt)):
        t = i * dt
        if t < t_support:
            qpos[0, tq : tq + 7], qpos[0, hq : hq + 7] = torso_q0_t, hand_q0_t
            qvel[0, tdof : tdof + 6].zero_(), qvel[0, hdof : hdof + 6].zero_()
        target = 1.0 if (close and t >= 0.1 and (release_t is None or t < release_t)) else 0.0
        u += float(np.clip(target - u, -dt / cfg.open_time, dt / cfg.close_time))
        ctrl.zero_()
        ctrl[0, 1:] = cfg.closed_angle * u
        if pull and t > t_support + 0.5:
            ctrl[0, 0] = -min(0.25, 0.25 * (t - t_support - 0.5))
        load = load_rate * max(0.0, t - t_support - 0.3)
        xfrc.zero_()
        xfrc[0, info["torso"], 2] = -load
        mjw.step(mm, dd)
        if i % 4 == 0:
            p = xpos[0, info["base"]].cpu().numpy()
            qb = xquat[0, info["base"]].cpu().numpy()
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, qb)
            gc = p + R.reshape(3, 3) @ info["gc_local"]
            rel = gc - info["bar"]
            dist = math.hypot(rel[0], rel[2])  # bar along y
            # deepest hand penetration into the rung (contacts of the step)
            nc = int(dd.nacon.numpy()[0]) if hasattr(dd, "nacon") else 0
            pen = 0.0
            if nc:
                g = dd.contact.geom.numpy()[:nc]
                dist_c = dd.contact.dist.numpy()[:nc]
                sel = (g[:, 0] == rung) | (g[:, 1] == rung)
                if sel.any():
                    pen = float(max(0.0, -dist_c[sel].min()))
            log["t"].append(t), log["u"].append(u), log["torso_z"].append(float(xpos[0, info["torso"], 2])), log["axis_dist"].append(dist), log["load"].append(load + 9.81 * total), log["pen"].append(pen)
    return {k: np.array(v) for k, v in log.items()}, t_support


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--torque", type=float, default=None, help="flexion torque limit [N m] (default: FingerGraspCfg)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = FingerGraspCfg() if a.torque is None else FingerGraspCfg(finger_torque=a.torque)
    res, ok = {}, {}
    held_masses = []
    for mass in (2.0, 4.0, 8.0, 12.0, 16.0, 20.0):
        L, ts = run(cfg, mass, seconds=ts_total(cfg) + 2.0)
        after = L["t"] > ts + 0.2
        slip = bool((L["axis_dist"][after] > 0.03).any())
        res[f"hang_{mass:g}kg"] = dict(weight_N=round(9.81 * (mass + 0.814), 1), held=not slip, max_axis_dist_cm=round(100 * float(L["axis_dist"][after].max()), 2),
                                    torso_drop_cm=round(100 * float(L["torso_z"][L["t"] <= ts][-1] - L["torso_z"][-1]), 2), max_pen_cm=round(100 * float(L["pen"].max()), 2))
        if not slip:
            held_masses.append(mass)
    ok["hang_some_weight"] = len(held_masses) > 0
    L, ts = run(cfg, 8.0, pull=True, seconds=ts_total(cfg) + 2.0)
    after = L["t"] > ts + 0.5
    res["pull_up"] = dict(torso_rise_cm=round(100 * float(L["torso_z"][-1] - L["torso_z"][after][0]), 2), max_axis_dist_cm=round(100 * float(L["axis_dist"][after].max()), 2))
    ok["pull_up"] = res["pull_up"]["torso_rise_cm"] > 15 and res["pull_up"]["max_axis_dist_cm"] < 3
    L, ts = run(cfg, 4.0, load_rate=50.0, seconds=ts_total(cfg) + 8.0)
    after = L["t"] > ts + 0.2
    slip_i = np.nonzero(after & (L["axis_dist"] > 0.03))[0]
    res["overload"] = dict(slipped=bool(len(slip_i)), load_at_slip_N=None if not len(slip_i) else round(float(L["load"][slip_i[0]]), 1),
                           fall_after_slip_cm=None if not len(slip_i) else round(100 * float(L["torso_z"][slip_i[0]] - L["torso_z"][-1]), 1))
    ok["overload_slips"] = bool(len(slip_i))
    L, ts = run(cfg, 8.0, release_t=ts_total(cfg) + 1.0, seconds=ts_total(cfg) + 2.0)
    t_r = ts_total(cfg) + 1.0
    i0 = np.searchsorted(L["t"], t_r)
    i1 = np.searchsorted(L["t"], t_r + 0.6)
    res["release"] = dict(held_before=bool(L["axis_dist"][i0] < 0.03), fall_0p6s_cm=round(100 * float(L["torso_z"][i0] - L["torso_z"][i1]), 1),
                          free_fall_0p6s_cm=round(100 * 0.5 * 9.81 * 0.6**2, 1), note="the fingers open in open_time; the hand slides off once they clear the bar")
    ok["release_falls"] = res["release"]["held_before"] and res["release"]["fall_0p6s_cm"] > 30
    L, ts = run(cfg, 8.0, bar_shift=0.05, seconds=ts_total(cfg) + 2.0)
    after = L["t"] > ts + 0.2
    res["fingertip"] = dict(grip_centre_to_axis_at_contact_cm=round(100 * float(L["axis_dist"][0]), 1), trigger_dist_cm=100 * cfg.trigger_dist,
                            would_trigger=bool(L["axis_dist"][0] <= cfg.trigger_dist), forced_close_held=bool(not (L["axis_dist"][after] > L["axis_dist"][0] + 0.03).any()),
                            max_pen_cm=round(100 * float(L["pen"].max()), 2))
    ok["fingertip_no_trigger"] = not res["fingertip"]["would_trigger"]
    res["hang_capacity"] = dict(heaviest_held_kg=max(held_masses) if held_masses else 0.0, per_hand_weight_N=round(9.81 * ((max(held_masses) if held_masses else 0) + 0.814), 1))
    res["ok"] = ok
    res["params"] = dict(finger_torque=cfg.finger_torque, finger_kp=cfg.finger_kp, finger_kd=cfg.finger_kd, close_time=cfg.close_time, open_time=cfg.open_time,
                         weld_solref=list(cfg.weld_solref), rung_radius=R_BAR, friction="hand 0.9 / rung 0.3 (max-combined 0.9)")
    print(yaml.safe_dump(res, sort_keys=False))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        yaml.safe_dump(res, open(a.out, "w"), sort_keys=False)
    print("ALL OK" if all(ok.values()) else f"FAILED: {[k for k, v in ok.items() if not v]}")


def ts_total(cfg: FingerGraspCfg) -> float:
    return 0.1 + cfg.close_time + 0.3


if __name__ == "__main__":
    main()

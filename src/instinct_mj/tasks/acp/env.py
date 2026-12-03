"""Environment class of the ACP tasks: ``InstinctRlEnv`` with fresh kinematics for the terminations and rewards, and the hand grasp of the ladder clips."""

from __future__ import annotations

from instinct_mj.envs import InstinctRlEnv

ACP_ENV_ENTRY_POINT = "instinct_mj.tasks.acp.env:AcpRlEnv"


class AcpRlEnv(InstinctRlEnv):
    """``ManagerBasedRlEnv.step`` calls ``sim.forward()`` once, after the reset block and before the observations; the terminations and rewards before it
    read ``xpos`` / ``xquat`` / ``cvel`` that lag ``qpos`` / ``qvel`` by the last physics substep (the last ``mj_step`` computed them from the pre-integration state).
    The ACP rewards and terminations compare body positions and velocities with the reference at the 1 cm / 0.1 m/s level (and the analytic MDP of
    the imagination evaluates them on the exact end state), so the kinematics are refreshed once before the termination manager. No other
    step logic changes (nothing between the physics loop and the terminations writes state; the actuator forces ``qfrc_actuator`` come from the
    control the last substep used, which the refresh keeps).

    ``cfg.grasp`` (None = off): the hands can hold the ladder bars, ``grasp.GraspCfg`` the external-force grasp (``grasp.HandGrasp``), ``grasp.FingerGraspCfg``
    the DH116S finger grasp (``grasp.FingerGrasp``: hand entities welded to the wrists, ``grasp.apply_finger_grasp`` adds them to the cfg), ``grasp.PolicyGraspCfg``
    the force grasp the policy closes / opens itself (``grasp.PolicyGrasp``, two grip actions, ``grasp.apply_policy_grasp``). The hold of the current reference
    frame is looked up once per step (with ``process_action``), the grip wrench is written to ``xfrc_applied`` before every physics substep (with
    ``apply_action``), the holds are dropped at a reset. ``self.grasp`` is the live object (None without a grasp or without a grippable clip)."""

    def load_managers(self) -> None:
        super().load_managers()
        compute = self.termination_manager.compute

        def compute_with_fresh_kinematics(*args, **kwargs):
            self.sim.forward()
            return compute(*args, **kwargs)

        self.termination_manager.compute = compute_with_fresh_kinematics
        self.grasp = None
        if getattr(self.cfg, "grasp", None) is not None:
            from instinct_mj.tasks.acp.grasp import FingerGrasp, FingerGraspCfg, HandGrasp, PolicyGrasp, PolicyGraspCfg

            kind = FingerGrasp if isinstance(self.cfg.grasp, FingerGraspCfg) else PolicyGrasp if isinstance(self.cfg.grasp, PolicyGraspCfg) else HandGrasp
            grasp = kind(self.cfg.grasp, self)
            if (grasp.num_clips > 0 or grasp.goal_tile_bars is not None) and grasp.num_bars > 0:
                self.grasp = grasp
                am = self.action_manager
                process_action, apply_action = am.process_action, am.apply_action

                def process_action_and_hold(action):
                    process_action(action)
                    grasp.prepare()

                def apply_action_and_grip():
                    apply_action()
                    grasp.apply()

                am.process_action, am.apply_action = process_action_and_hold, apply_action_and_grip

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        grasp = getattr(self, "grasp", None)
        if grasp is not None:
            import torch

            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            self.extras.setdefault("log", {}).update(grasp.reset(ids))

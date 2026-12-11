"""Position-velocity PD actuators of the ACP tracking task whose action delay is ONE lag per env shared by all actuator groups, and their
DC-motor variant (``ACP_DC_MOTOR=1``): the joint effort limit follows the torque-speed curve of the motor."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import requires_model_fields
from mjlab.actuator import BuiltinPdActuator, BuiltinPdActuatorCfg
from mjlab.utils.buffers import DelayBuffer

if TYPE_CHECKING:
    from mjlab.entity import Entity


class FollowerDelayBuffer(DelayBuffer):
    """Delay buffer of one actuator group whose lag is the lag of the leader group's buffer (same env, same physics step)."""

    def __init__(self, leader: DelayBuffer, **kwargs):
        super().__init__(**kwargs)
        self.leader = leader

    def _update_lags(self) -> None:
        # the leader group computes before its followers within a physics step (the entity applies the actuators in order)
        self._current_lags = self.leader.current_lags.clone()
        self._step_count += 1


@dataclass(kw_only=True)
class SharedDelayPdActuatorCfg(BuiltinPdActuatorCfg):
    """``BuiltinPdActuatorCfg`` whose delay lag is shared with the first actuator of the entity (paper Table S2: one action delay
    U(0, 20) ms per env). mjlab fuses the delay buffers of delayed actuators only for ``BuiltinActuatorType``, which ``BuiltinPdActuator``
    is not, so without this every group would draw its own lag."""

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> SharedDelayPdActuator:
        return SharedDelayPdActuator(self, entity, target_ids, target_names)


class SharedDelayPdActuator(BuiltinPdActuator):
    def _init_delay_buffer(self, num_envs: int, device: str) -> None:
        if not self.has_delay:
            return
        leader = self.entity._actuators[0]
        if leader is self:
            super()._init_delay_buffer(num_envs, device)
            return
        assert isinstance(leader, SharedDelayPdActuator) and leader._delay_buffer is not None
        self._delay_buffer = FollowerDelayBuffer(
            leader._delay_buffer,
            min_lag=self.cfg.delay_min_lag,
            max_lag=self.cfg.delay_max_lag,
            batch_size=num_envs,
            device=device,
            hold_prob=self.cfg.delay_hold_prob,
            update_period=self.cfg.delay_update_period,
            per_env_phase=self.cfg.delay_per_env_phase,
        )


def dc_motor_on() -> bool:
    """``ACP_DC_MOTOR`` (read when the config is built; default ON since 2026-12-11, user; ``ACP_DC_MOTOR=0`` / ``off``: the plain PD
    actuators with fixed effort limits, as every run before): the G1 PD actuators get the DC-motor torque-speed curve
    (``SharedDelayDcPdActuatorCfg``; user 2026-12-11, parameters of NVIDIA WBC-AGILE ``agile/rl_env/assets/robots/unitree_g1.py``)."""
    return os.environ.get("ACP_DC_MOTOR", "").strip().lower() not in ("0", "off", "false", "no")


@requires_model_fields("jnt_actfrcrange")
def dc_motor_fields(env, env_ids) -> None:
    """No-op startup event: makes ``jnt_actfrcrange`` a per-env model field, which ``SharedDelayDcPdActuator`` rewrites every physics step."""


@dataclass(kw_only=True)
class SharedDelayDcPdActuatorCfg(SharedDelayPdActuatorCfg):
    """``SharedDelayPdActuatorCfg`` with the linear torque-speed curve of mjlab's ``DcMotorActuator`` (``dc_motor_clip``), kept on the
    built-in (implicit) PD: every physics step, before the step, the joint effort range ``jnt_actfrcrange`` of every env becomes
    [max(sat (-1 - qd / v_max), -effort_limit), min(sat (1 - qd / v_max), effort_limit)] at the current joint velocity qd. The PD gains,
    their randomization and every reader of ``actuator_gainprm`` are unchanged. Needs the ``dc_motor_fields`` startup event."""

    saturation_effort: float
    """Stall torque [N m] (at qd = 0)."""
    velocity_limit: float
    """No-load speed [rad/s] (the torque in the direction of motion reaches 0)."""

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> SharedDelayDcPdActuator:
        return SharedDelayDcPdActuator(self, entity, target_ids, target_names)


class SharedDelayDcPdActuator(SharedDelayPdActuator):
    def edit_spec(self, spec, target_names: list[str]) -> None:
        super().edit_spec(spec, target_names)
        self._mjs_joints = [spec.joint(name) for name in target_names]

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        self._wp_model, self._nworld = model, data.nworld
        self._jnt_ids = torch.tensor([j.id for j in self._mjs_joints], dtype=torch.long, device=device)
        self._range_src = None
        c = self.cfg
        self._corner = c.velocity_limit * (1.0 + c.effort_limit / c.saturation_effort)  # (``dc_motor_clip``: the curve ends at -effort_limit)

    def _frc_range(self):
        """``jnt_actfrcrange`` of the model bridge (a ``TorchArray``: its ``__setitem__`` writes on the simulation stream). The bridge re-wraps
        the field after ``expand_model_fields``, so it is re-read every call and checked once per new wrapper."""
        arr = self._wp_model.jnt_actfrcrange
        if arr is not self._range_src:
            if arr.dim() != 3 or arr.shape[0] != self._nworld or arr.stride(0) == 0:
                raise RuntimeError(f"ACP_DC_MOTOR: jnt_actfrcrange {tuple(arr.shape)} is not a per-env field (add the dc_motor_fields startup event)")
            self._range_src = arr
        return arr

    def compute(self, cmd):
        c = self.cfg
        v = cmd.vel.clamp(-self._corner, self._corner) / c.velocity_limit
        r = self._frc_range()
        r[:, self._jnt_ids, 1] = (c.saturation_effort * (1.0 - v)).clamp(max=c.effort_limit)
        r[:, self._jnt_ids, 0] = (c.saturation_effort * (-1.0 - v)).clamp(min=-c.effort_limit)
        return super().compute(cmd)

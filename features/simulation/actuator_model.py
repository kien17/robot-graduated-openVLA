"""
MG995-style actuator model for RX238 MuJoCo simulation.

This module adds control-side realism for hobby servos:
- command delay (ring buffer)
- first-order lag
- speed limiting
- deadband / backlash around the commanded position

The model is intentionally lightweight and deterministic when configured with
fixed parameters, while still supporting randomized reset for sim-to-real tests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np


@dataclass
class MG995ActuatorConfig:
    num_joints: int = 17
    dt: float = 0.02
    delay_steps: int = 2  # 1..3 control steps (20..60 ms at 50 Hz)
    delay_steps_min: int = 1
    delay_steps_max: int = 3
    tau: float = 0.055  # first-order lag time constant (s)
    tau_min: float = 0.04
    tau_max: float = 0.07
    max_speed_rad_s: float = 3.5
    deadband_rad: float = 0.015
    output_init: float = 0.0


class MG995ActuatorModel:
    """Simple MG995 actuator model used to filter target joint commands.

    The model operates in joint-command space (radians). It does not simulate
    PWM pulses; instead it approximates the visible effects relevant for control:
    delayed response, limited slew rate, smoothing, and small backlash/deadband.
    """

    def __init__(
        self,
        num_joints: int = 17,
        dt: float = 0.02,
        delay_steps: int = 2,
        delay_steps_min: int = 1,
        delay_steps_max: int = 3,
        tau: float = 0.055,
        tau_min: float = 0.04,
        tau_max: float = 0.07,
        max_speed_rad_s: float = 3.5,
        deadband_rad: float = 0.015,
        output_init: float = 0.0,
    ):
        self.cfg = MG995ActuatorConfig(
            num_joints=int(num_joints),
            dt=float(dt),
            delay_steps=int(delay_steps),
            delay_steps_min=int(delay_steps_min),
            delay_steps_max=int(delay_steps_max),
            tau=float(tau),
            tau_min=float(tau_min),
            tau_max=float(tau_max),
            max_speed_rad_s=float(max_speed_rad_s),
            deadband_rad=float(deadband_rad),
            output_init=float(output_init),
        )
        self._validate_config()
        self._rng = np.random.default_rng(0)
        self._dynamics_scale = 1.0
        self._delay_steps = self.cfg.delay_steps
        self._tau = self.cfg.tau
        self._deadband_rad = self.cfg.deadband_rad
        self._max_speed_rad_s = self.cfg.max_speed_rad_s
        self._buffer: Deque[np.ndarray] = deque()
        self._output = np.zeros(self.cfg.num_joints, dtype=np.float64)
        self.reset()

    def _validate_config(self) -> None:
        c = self.cfg
        if c.num_joints <= 0:
            raise ValueError("num_joints must be > 0")
        if c.dt <= 0:
            raise ValueError("dt must be > 0")
        for name in ("delay_steps", "delay_steps_min", "delay_steps_max"):
            v = getattr(c, name)
            if not isinstance(v, int) or v < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if c.delay_steps_min > c.delay_steps_max:
            raise ValueError("delay_steps_min must be <= delay_steps_max")
        if not (c.delay_steps_min <= c.delay_steps <= c.delay_steps_max):
            # keep configured default usable even if bounds are narrow; clamp later in reset
            pass
        if c.tau_min <= 0 or c.tau_max <= 0 or c.tau_min > c.tau_max:
            raise ValueError("tau_min/tau_max must be positive and min <= max")
        if c.max_speed_rad_s <= 0:
            raise ValueError("max_speed_rad_s must be > 0")
        if c.deadband_rad < 0:
            raise ValueError("deadband_rad must be >= 0")

    @property
    def delay_steps(self) -> int:
        return self._delay_steps

    @property
    def tau(self) -> float:
        return self._tau

    @property
    def output(self) -> np.ndarray:
        return self._output.copy()

    def set_dynamics_scale(self, scale: float) -> None:
        scale = float(scale)
        if not np.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError("dynamics scale must be finite and in [0, 1]")
        self._dynamics_scale = scale
        self._delay_steps = int(round(self.cfg.delay_steps * scale))
        self._tau = 0.005 + (self.cfg.tau - 0.005) * scale
        self._deadband_rad = self.cfg.deadband_rad * scale
        self._max_speed_rad_s = self.cfg.max_speed_rad_s + (30.0 - self.cfg.max_speed_rad_s) * (1.0 - scale)
        self._buffer = self._make_buffer(self._output)

    def _make_buffer(self, value: np.ndarray) -> Deque[np.ndarray]:
        # Buffer holds pending commands; oldest is popped first.
        # delay_steps=N means N control-step delay:
        #   step 1..N -> initial value, step N+1 -> first command.
        size = max(0, self._delay_steps)
        return deque([value.copy() for _ in range(size)])

    def reset(
        self,
        seed: int | None = None,
        randomize: bool = False,
        initial: np.ndarray | None = None,
    ) -> np.ndarray:
        """Reset internal state.

        Args:
            seed: optional RNG seed.
            randomize: if True, sample delay/tau within configured bounds.
            initial: initial joint command/output in radians.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if randomize:
            base_delay = int(self._rng.integers(self.cfg.delay_steps_min, self.cfg.delay_steps_max + 1))
            base_tau = float(self._rng.uniform(self.cfg.tau_min, self.cfg.tau_max))
        else:
            # Use configured values directly; min/max bounds are for randomization.
            base_delay = int(self.cfg.delay_steps)
            base_tau = float(self.cfg.tau)
        self._delay_steps = int(round(base_delay * self._dynamics_scale))
        self._tau = 0.005 + (base_tau - 0.005) * self._dynamics_scale
        self._deadband_rad = self.cfg.deadband_rad * self._dynamics_scale
        self._max_speed_rad_s = self.cfg.max_speed_rad_s + (30.0 - self.cfg.max_speed_rad_s) * (1.0 - self._dynamics_scale)

        if initial is None:
            init = np.full(self.cfg.num_joints, self.cfg.output_init, dtype=np.float64)
        else:
            init = np.asarray(initial, dtype=np.float64).reshape(-1)
            if init.size != self.cfg.num_joints:
                raise ValueError(f"initial must have {self.cfg.num_joints} elements, got {init.size}")

        self._output = init.copy()
        self._buffer = self._make_buffer(init)
        return self.output

    def _apply_deadband(self, desired: np.ndarray) -> np.ndarray:
        """Apply backlash/deadband around current output.

        If the target is within +/-deadband of current output, the servo does not
        move (play in the geartrain). Once outside, movement resumes toward the
        target with the deadband as a small lost-motion offset.
        """
        err = desired - self._output
        db = self._deadband_rad
        if db <= 0:
            return desired
        adjusted = self._output.copy()
        move = np.abs(err) > db
        adjusted[move] = desired[move] - np.sign(err[move]) * db
        return adjusted

    def step(self, target_rad: np.ndarray) -> np.ndarray:
        """Advance one control step and return the command to send to actuators."""
        target = np.asarray(target_rad, dtype=np.float64).reshape(-1)
        if target.size != self.cfg.num_joints:
            raise ValueError(f"target_rad must have {self.cfg.num_joints} elements, got {target.size}")

        # Delay: push current target, consume delayed target.
        # delay_steps=0 => immediate. delay_steps=N => N-step delay.
        if self._delay_steps <= 0:
            delayed = target
        else:
            self._buffer.append(target.copy())
            delayed = self._buffer.popleft()

        # Deadband/backlash: ignore tiny command changes inside gear play.
        desired = self._apply_deadband(delayed)

        # First-order lag toward desired.
        alpha = float(np.clip(self.cfg.dt / max(self._tau, 1e-9), 0.0, 1.0))
        candidate = self._output + alpha * (desired - self._output)

        # Physical speed limit.
        max_delta = self._max_speed_rad_s * self.cfg.dt
        delta = np.clip(candidate - self._output, -max_delta, max_delta)
        self._output = self._output + delta
        return self.output

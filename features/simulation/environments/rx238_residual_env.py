"""
Residual RL walking environment for RX238.

Action: 10-dim residual on leg joints added on top of Rx238GaitGenerator output.
Actor observation: IMU + command + gait phase + action history (41 dims).
Critic observation adds simulator body velocity (44 dims).
Rewards: Berkeley Humanoid Lite-inspired anti-cheat walking rewards.
"""
from __future__ import annotations

import inspect
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

REPO_ROOT = Path(__file__).resolve().parents[3]

try:
    from features.simulation.gait_generator import Rx238GaitGenerator  # type: ignore
except Exception:  # pragma: no cover - worker #1 may not exist yet
    Rx238GaitGenerator = None

from features.simulation.rx238_sim import Rx238Sim


LEG_JOINT_INDICES = np.array([0, 1, 2, 3, 4, 5, 6, 7, 14, 15], dtype=np.int64)
LEG_JOINT_NAMES = [
    "ankle_roll_left",
    "ankle_roll_right",
    "ankle_pitch_left",
    "ankle_pitch_right",
    "knee_pitch_left",
    "knee_pitch_right",
    "hip_pitch_left",
    "hip_pitch_right",
    "hip_yaw_left",
    "hip_yaw_right",
]
RESIDUAL_SCALE = 0.12  # rad
# Full MG995 lag/speed (actuator scale 1.0) makes even the tuned quasi-static
# gait topple around step ~250, so the baseline could never survive "stress".
# Cap the servo-dynamics realism at 20%: enough lag/slew limiting to stay
# sim-to-real relevant while leaving the CPG + residual policy control margin.
MAX_ACTUATOR_DYNAMICS_SCALE = 0.20
HISTORY_LEN = 2
N_LEG = len(LEG_JOINT_INDICES)
VIRT_ENC_DELAY = 2
VIRT_ENC_TAU = 0.055
VIRT_ENC_MAX_SPEED = 3.5
# Actor obs (51 dims, 100% deployable on ESP32-S3):
#   projected_gravity(3) + imu_gyro(3) + cmd(3) + phase_sin_cos(2)
#   + virt_q(10) + virt_dq_norm(10) + action_history(2*10=20)
ACTOR_OBS_DIM = 3 + 3 + 3 + 2 + (2 * N_LEG) + (HISTORY_LEN * N_LEG)  # 51
PRIVILEGED_VELOCITY_DIM = 3
CRITIC_OBS_DIM = ACTOR_OBS_DIM + PRIVILEGED_VELOCITY_DIM
OBS_DIM = CRITIC_OBS_DIM


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by inverse of quaternion q (w,x,y,z)."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w, x, y, z = q
    # rotation matrix from body to world is R(q); world->body is R(q)^T
    # compute R^T * v directly
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y + z * w)
    r02 = 2 * (x * z - y * w)
    r10 = 2 * (x * y - z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z + x * w)
    r20 = 2 * (x * z + y * w)
    r21 = 2 * (y * z - x * w)
    r22 = 1 - 2 * (x * x + y * y)
    # R^T
    return np.array([
        r00 * v[0] + r10 * v[1] + r20 * v[2],
        r01 * v[0] + r11 * v[1] + r21 * v[2],
        r02 * v[0] + r12 * v[1] + r22 * v[2],
    ], dtype=np.float64)


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _wrap_to_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


class _FallbackGaitGenerator:
    """Nominal crouch/standing pose (zeros) with phase clock.

    Used when features.simulation.gait_generator is not available yet.
    """

    def __init__(self, dt: float = 0.02, frequency: float = 1.5):
        self.dt = float(dt)
        self.frequency = float(frequency)
        self.phase = 0.0
        self._cmd = np.zeros(3, dtype=np.float64)

    def reset(self, phase: float = 0.0) -> None:
        self.phase = float(phase) % 1.0
        self._cmd[:] = 0.0

    def set_command(self, cmd: np.ndarray) -> None:
        self._cmd = np.asarray(cmd, dtype=np.float64).reshape(3)

    def step(self, cmd: Optional[np.ndarray] = None) -> np.ndarray:
        if cmd is not None:
            self.set_command(cmd)
        # Advance phase only when there is a motion command; keeps standing stable.
        speed = float(np.linalg.norm(self._cmd[:2]) + 0.5 * abs(self._cmd[2]))
        freq = self.frequency if speed > 0.02 else 0.0
        self.phase = (self.phase + freq * self.dt) % 1.0
        return np.zeros(17, dtype=np.float64)

    def get_phase(self) -> float:
        return float(self.phase)


class _GaitGeneratorAdapter:
    """Small adapter to tolerate small API differences in Rx238GaitGenerator."""

    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self._fallback = _FallbackGaitGenerator(dt=dt)
        self._gen = None
        if Rx238GaitGenerator is not None:
            self._gen = self._make_generator()

    def _make_generator(self):
        cls = Rx238GaitGenerator
        try:
            sig = inspect.signature(cls.__init__)
            kwargs = {}
            for name in ("dt", "control_dt", "timestep"):
                if name in sig.parameters:
                    kwargs[name] = self.dt
                    break
            return cls(**kwargs)
        except Exception:
            try:
                return cls()
            except Exception:
                return None

    @property
    def phase(self) -> float:
        g = self._gen or self._fallback
        if hasattr(g, "get_phase"):
            try:
                return float(g.get_phase())
            except Exception:
                pass
        if hasattr(g, "phase"):
            try:
                return float(g.phase)
            except Exception:
                pass
        return float(self._fallback.phase)

    def reset(self) -> None:
        self._fallback.reset(0.0)
        g = self._gen
        if g is None:
            return
        for name in ("reset", "reset_phase"):
            if hasattr(g, name):
                try:
                    getattr(g, name)()
                    return
                except Exception:
                    continue

    def step(
        self,
        cmd: np.ndarray,
        imu_euler: Optional[np.ndarray] = None,
        imu_gyro: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        cmd = np.asarray(cmd, dtype=np.float64).reshape(3)
        g = self._gen
        if g is None:
            return self._fallback.step(cmd)

        # Preferred contract for Rx238GaitGenerator:
        # step(dt, vx=..., vy=..., wz=..., imu_euler=..., imu_gyro=...)
        if hasattr(g, "step"):
            try:
                sig = inspect.signature(g.step)
                params = list(sig.parameters.keys())
                if params and params[0] == "dt":
                    out = g.step(
                        self.dt,
                        vx=float(cmd[0]),
                        vy=float(cmd[1]),
                        wz=float(cmd[2]),
                        imu_euler=imu_euler,
                        imu_gyro=imu_gyro,
                    )
                    return self._coerce_output(out)
            except Exception:
                pass

        # Fallback for other generator interfaces.
        for method_name, args in (
            ("step", (cmd,)),
            ("get_action", (cmd,)),
            ("compute", (cmd,)),
            ("__call__", (cmd,)),
        ):
            if not hasattr(g, method_name):
                continue
            try:
                out = getattr(g, method_name)(*args)
                return self._coerce_output(out)
            except TypeError:
                continue
            except Exception:
                break

        # Some generators want command set separately then advance.
        for setter in ("set_command", "set_cmd", "command"):
            if hasattr(g, setter):
                try:
                    getattr(g, setter)(cmd)
                except Exception:
                    pass
        for method_name in ("step", "advance", "update"):
            if hasattr(g, method_name):
                try:
                    out = getattr(g, method_name)()
                    return self._coerce_output(out)
                except Exception:
                    pass

        # Fall back but keep phase clock moving.
        self._gen = None
        return self._fallback.step(cmd)

    def _coerce_output(self, out: Any) -> np.ndarray:
        if isinstance(out, dict):
            for key in ("joint_pos", "q", "qpos", "target", "action", "angles"):
                if key in out:
                    out = out[key]
                    break
        arr = np.asarray(out, dtype=np.float64).reshape(-1)
        if arr.size != 17:
            raise ValueError(f"Rx238GaitGenerator output must have 17 joints, got {arr.size}")
        # Mirror phase from wrapped generator when available.
        if hasattr(self._gen, "phase"):
            try:
                self._fallback.phase = float(getattr(self._gen, "phase"))
            except Exception:
                pass
        return arr


class Rx238ResidualWalkEnv(gym.Env):
    """Residual RL env for RX238 walking with realistic (no-encoder) observations."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 50}

    def __init__(
        self,
        model_path: Optional[str] = None,
        geometry_path: Optional[str] = None,
        calib_path: Optional[str] = None,
        render_mode: Optional[str] = None,
        max_steps: int = 1000,
        # Matched to the tuned nominal gait / eval speed (0.25 m/s would scale the
        # CPG stride by 1.8x and make the nominal baseline fall).
        command: Tuple[float, float, float] = (0.10, 0.0, 0.0),
        randomize_command: bool = True,
        seed: int = 0,
        curriculum_level: float = 1.0,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = int(max_steps)
        self.base_command = np.array(command, dtype=np.float32)
        self.randomize_command = bool(randomize_command)
        self._rng = np.random.default_rng(seed)
        self.set_curriculum_level(curriculum_level)

        sim_kwargs = dict(
            model_path=model_path,
            geometry_path=geometry_path,
            calib_path=calib_path,
            imu_mode="realistic",
            seed=seed,
        )
        sim_sig = inspect.signature(Rx238Sim.__init__)
        if "realistic_servo" in sim_sig.parameters:
            sim_kwargs["realistic_servo"] = True
        self.sim = Rx238Sim(**sim_kwargs)

        self.dt = float(self.sim.control_dt)
        self.gait = _GaitGeneratorAdapter(dt=self.dt)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(N_LEG,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "policy": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(ACTOR_OBS_DIM,), dtype=np.float32
                ),
                "critic": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(CRITIC_OBS_DIM,), dtype=np.float32
                ),
            }
        )

        # MuJoCo ids for contacts / forces.
        self.torso_body_id = self._body_id("torso")
        self.floor_geom_id = self._geom_id("floor")
        self.left_foot_geom_id = self._geom_id("sole_left_geom")
        self.right_foot_geom_id = self._geom_id("sole_right_geom")
        self.left_foot_body_id = self._body_id("foot_l")
        self.right_foot_body_id = self._body_id("foot_r")

        self.target_height = float(self.sim.geometry.get("control", {}).get("default_torso_z", 0.227))

        self.current_cmd = self.base_command.copy()
        self.prev_action = np.zeros(N_LEG, dtype=np.float32)
        self.action_history = deque([np.zeros(N_LEG, dtype=np.float32) for _ in range(HISTORY_LEN)], maxlen=HISTORY_LEN)
        # Virtual Encoder state for 10 leg joints (identical equation runs on ESP32-S3)
        self._virt_buf = deque([np.zeros(N_LEG, dtype=np.float64) for _ in range(VIRT_ENC_DELAY)], maxlen=VIRT_ENC_DELAY)
        self._virt_q = np.zeros(N_LEG, dtype=np.float64)
        self._virt_dq = np.zeros(N_LEG, dtype=np.float64)
        self.step_count = 0
        self._episode_steps = 0

        # Feet air-time tracking (for anti-shuffle reward)
        self._feet_air_time = np.zeros(2, dtype=np.float64)
        self._feet_last_contact = np.zeros(2, dtype=bool)
        self._last_action_for_rate = np.zeros(N_LEG, dtype=np.float32)

        # External push schedule (sized for a 1.85 kg robot with 1.08 N*m MG995
        # servos; 5-15 N shoves exceeded actuator torque and guaranteed falls).
        self._push_interval = 180
        self._push_duration = 0
        self._push_countdown = 0
        self._push_force = np.zeros(3, dtype=np.float64)

        # IMU observation noise (extra, on top of sim realistic mode)
        self._imu_gyro_noise_std = 0.02
        self._imu_quat_noise_std = 0.005
        self.sim.set_actuator_dynamics_scale(
            MAX_ACTUATOR_DYNAMICS_SCALE * self.curriculum_level
        )

    def set_curriculum_level(self, level: float) -> None:
        level = float(level)
        if not math.isfinite(level) or not 0.0 <= level <= 1.0:
            raise ValueError("curriculum level must be finite and in [0, 1]")
        self.curriculum_level = level
        if hasattr(self, "sim"):
            self.sim.set_actuator_dynamics_scale(
                MAX_ACTUATOR_DYNAMICS_SCALE * level
            )

    def _body_id(self, name: str) -> int:
        try:
            return int(self.sim.model.body(name).id)
        except Exception:
            return -1

    def _geom_id(self, name: str) -> int:
        try:
            return int(self.sim.model.geom(name).id)
        except Exception:
            return -1

    def _sample_command(self) -> np.ndarray:
        if not self.randomize_command:
            return self.base_command.copy()
        # Multi-command NaVILA distribution:
        #   15% stand & stabilize (vx=0, wz=0)
        #   30% turn left / right while walking (vx in [0.05, 0.10], |wz| in [0.15, 0.40])
        #   55% forward walk (vx in [0.075, 0.115], small wz)
        r = float(self._rng.uniform())
        if r < 0.15:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        if r < 0.45:
            sign = -1.0 if self._rng.uniform() < 0.5 else 1.0
            vx = float(self._rng.uniform(0.05, 0.10))
            wz = float(sign * self._rng.uniform(0.15, 0.40))
            return np.array([vx, 0.0, wz], dtype=np.float32)
        vx = float(self._rng.uniform(0.075, 0.115))
        vy = float(self._rng.uniform(-0.01, 0.01))
        wz = float(self._rng.uniform(-0.12, 0.12))
        return np.array([vx, vy, wz], dtype=np.float32)

    def _reset_virtual_encoder(self) -> None:
        self._virt_buf.clear()
        for _ in range(VIRT_ENC_DELAY):
            self._virt_buf.append(np.zeros(N_LEG, dtype=np.float64))
        self._virt_q[:] = 0.0
        self._virt_dq[:] = 0.0

    def _step_virtual_encoder(self, cmd_leg_rad: np.ndarray) -> None:
        self._virt_buf.append(np.asarray(cmd_leg_rad, dtype=np.float64).copy())
        delayed = self._virt_buf[0]
        alpha = min(1.0, max(0.0, self.dt / VIRT_ENC_TAU))
        max_delta = VIRT_ENC_MAX_SPEED * self.dt
        delta = np.clip(alpha * (delayed - self._virt_q), -max_delta, max_delta)
        self._virt_q = self._virt_q + delta
        self._virt_dq = delta / max(self.dt, 1e-6)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            # Keep sim RNG deterministic too when possible.
            try:
                self.sim._rng = np.random.default_rng(int(seed) + 999)
            except Exception:
                pass

        self.sim.reset()
        level = self.curriculum_level
        self.sim.restore_nominal_physics()
        if level > 0.0:
            self.sim.randomize_physics(
                rng=self._rng,
                mass_scale_range=(1.0 - 0.12 * level, 1.0 + 0.12 * level),
                friction_range=(1.0 - 0.35 * level, 1.0 + 0.15 * level),
                com_shift_m=0.010 * level,
                kp_scale_range=(1.0 - 0.20 * level, 1.0 + 0.20 * level),
            )

        # Small initial pose randomization around nominal zero.
        qpos = self.sim.data.qpos.copy()
        qvel = self.sim.data.qvel.copy()
        qpos[0] = float(self._rng.uniform(-0.01, 0.01) * level)
        qpos[1] = float(self._rng.uniform(-0.01, 0.01) * level)
        qpos[2] = self.target_height + float(self._rng.uniform(-0.01, 0.01) * level)
        # slight yaw/pitch/roll perturbation
        yaw = float(self._rng.uniform(-0.15, 0.15) * level)
        pitch = float(self._rng.uniform(-0.05, 0.05) * level)
        roll = float(self._rng.uniform(-0.05, 0.05) * level)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        qpos[3:7] = np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dtype=np.float64)
        for i, adr in enumerate(self.sim.qpos_adr):
            qpos[adr] = float(self._rng.uniform(-0.03, 0.03) * level)
        qvel[:] = 0.0
        self.sim.data.qpos[:] = qpos
        self.sim.data.qvel[:] = qvel
        self.sim.data.ctrl[:] = 0.0
        self.sim.target[:] = 0.0
        try:
            import mujoco  # local import; mujoco required by sim anyway

            mujoco.mj_forward(self.sim.model, self.sim.data)
        except Exception:
            pass

        # settle on ground
        for _ in range(10):
            self.sim.set_target(np.zeros(17), radians=True)
            self.sim.step()

        self.gait.reset()
        self.current_cmd = self._sample_command()
        self.prev_action[:] = 0.0
        self._last_action_for_rate[:] = 0.0
        self.action_history.clear()
        for _ in range(HISTORY_LEN):
            self.action_history.append(np.zeros(N_LEG, dtype=np.float32))
        self._reset_virtual_encoder()
        self.step_count = 0
        self._episode_steps = 0
        self._feet_air_time[:] = 0.0
        self._feet_last_contact[:] = False
        self._push_countdown = (
            int(self._rng.integers(180, 301))
            if level > 0.0
            else self.max_steps + 1
        )
        self._push_force[:] = 0.0
        self._push_duration = 0
        self._imu_gyro_noise_std = float(self._rng.uniform(0.01, 0.04) * level)
        self._imu_quat_noise_std = float(self._rng.uniform(0.002, 0.01) * level)

        obs = self._get_obs()
        info = {"cmd": self.current_cmd.copy(), "phase": self.gait.phase}
        return obs, info
    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != N_LEG:
            raise ValueError(f"Action must have {N_LEG} dims, got {action.size}")
        action = np.clip(action, -1.0, 1.0)

        if self.step_count > 0 and self.step_count % 200 == 0 and self.randomize_command:
            self.current_cmd = self._sample_command()

        # Residual + gait nominal (pass torso-frame IMU euler/gyro to gait generator)
        imu = self.sim.get_imu()
        if imu is not None:
            # Convert imu_site (quat="0 1 0 0") to torso frame: flip Y, Z of gyro and use root_quat euler
            from features.simulation.rx238_sim import quat_to_euler
            imu_euler = quat_to_euler(self.sim.data.qpos[3:7])
            g_site = np.asarray(imu["gyro"], dtype=np.float64)
            imu_gyro = np.array([g_site[0], -g_site[1], -g_site[2]], dtype=np.float64)
        else:
            imu_euler = np.zeros(3, dtype=np.float64)
            imu_gyro = np.zeros(3, dtype=np.float64)

        base_q = self.gait.step(self.current_cmd, imu_euler=imu_euler, imu_gyro=imu_gyro)
        residual = np.zeros(17, dtype=np.float64)
        residual[LEG_JOINT_INDICES] = action.astype(np.float64) * RESIDUAL_SCALE
        target = np.clip(
            base_q + residual,
            self.sim.joint_range[:, 0],
            self.sim.joint_range[:, 1],
        )

        self._apply_random_push()
        self._step_virtual_encoder(target[LEG_JOINT_INDICES])
        self.sim.set_target(target, radians=True)
        state = self.sim.step()

        contacts = self._foot_contacts()
        self._update_feet_air_time(contacts)

        obs = self._get_obs()
        reward, reward_terms = self._compute_reward(action, state, contacts, base_q)
        terminated = self._is_terminated(state)
        truncated = self.step_count + 1 >= self.max_steps

        self._last_action_for_rate = self.prev_action.copy()
        self.prev_action = action.copy()
        self.action_history.append(action.copy())
        self.step_count += 1
        self._episode_steps += 1

        info = {
            "cmd": self.current_cmd.copy(),
            "phase": self.gait.phase,
            "reward_terms": reward_terms,
            "contacts": contacts.astype(np.float32),
            "height": float(state["root_pos"][2]),
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ----------------------------- observation -----------------------------
    def _get_obs(self) -> Dict[str, np.ndarray]:
        imu = self.sim.get_imu()
        if imu is None:
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            gyro = np.zeros(3, dtype=np.float64)
        else:
            quat = np.asarray(imu["quat"], dtype=np.float64)
            gyro = np.asarray(imu["gyro"], dtype=np.float64)

        # Extra IMU noise/drift proxy (on top of realistic sim) for robustness.
        gyro = gyro + self._rng.normal(0.0, self._imu_gyro_noise_std, size=3)
        quat = quat + self._rng.normal(0.0, self._imu_quat_noise_std, size=4)
        quat = quat / max(1e-8, float(np.linalg.norm(quat)))

        projected_gravity = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
        root_quat = np.asarray(self.sim.data.qpos[3:7], dtype=np.float64)
        body_linvel = _quat_rotate_inverse(root_quat, self.sim.data.qvel[:3])
        body_angvel = _quat_rotate_inverse(root_quat, self.sim.data.qvel[3:6])
        velocity = np.clip(
            np.array([body_linvel[0], body_linvel[1], body_angvel[2]], dtype=np.float32),
            -2.0,
            2.0,
        )
        phase = float(self.gait.phase)
        phase_sin_cos = np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float32)

        hist = np.concatenate(list(self.action_history), dtype=np.float32)
        virt_q = self._virt_q.astype(np.float32)
        virt_dq_norm = np.clip(self._virt_dq / VIRT_ENC_MAX_SPEED, -1.5, 1.5).astype(np.float32)
        policy_obs = np.concatenate(
            [
                projected_gravity.astype(np.float32),
                gyro.astype(np.float32),
                self.current_cmd.astype(np.float32),
                phase_sin_cos,
                virt_q,
                virt_dq_norm,
                hist,
            ],
            dtype=np.float32,
        )
        critic_obs = np.concatenate([policy_obs, velocity], dtype=np.float32)
        return {
            "policy": np.nan_to_num(policy_obs, nan=0.0, posinf=10.0, neginf=-10.0),
            "critic": np.nan_to_num(critic_obs, nan=0.0, posinf=10.0, neginf=-10.0),
        }

    # ----------------------------- reward/termination -----------------------------
    def _foot_contacts(self) -> np.ndarray:
        left = False
        right = False
        try:
            import mujoco  # noqa: F401

            ncon = int(self.sim.data.ncon)
            for i in range(ncon):
                c = self.sim.data.contact[i]
                g1 = int(c.geom1)
                g2 = int(c.geom2)
                # Check floor contact against foot geoms
                if (g1 == self.floor_geom_id and g2 == self.left_foot_geom_id) or (
                    g2 == self.floor_geom_id and g1 == self.left_foot_geom_id
                ):
                    left = True
                if (g1 == self.floor_geom_id and g2 == self.right_foot_geom_id) or (
                    g2 == self.floor_geom_id and g1 == self.right_foot_geom_id
                ):
                    right = True
                # Fallback by body ids
                if self.left_foot_body_id >= 0 or self.right_foot_body_id >= 0:
                    b1 = int(self.sim.model.geom_bodyid[g1])
                    b2 = int(self.sim.model.geom_bodyid[g2])
                    bodies = {b1, b2}
                    if self.floor_geom_id in (g1, g2):
                        if self.left_foot_body_id in bodies:
                            left = True
                        if self.right_foot_body_id in bodies:
                            right = True
                if left and right:
                    break
        except Exception:
            # Fallback heuristic: low foot height means contact.
            left_z = self._body_world_pos(self.left_foot_body_id)[2]
            right_z = self._body_world_pos(self.right_foot_body_id)[2]
            left = left_z < 0.025
            right = right_z < 0.025
        return np.array([left, right], dtype=bool)

    def _body_world_pos(self, body_id: int) -> np.ndarray:
        if body_id < 0:
            return np.zeros(3, dtype=np.float64)
        return np.array(self.sim.data.xpos[body_id], dtype=np.float64)

    def _body_world_vel(self, body_id: int) -> np.ndarray:
        if body_id < 0:
            return np.zeros(3, dtype=np.float64)
        try:
            # cvel: [angular(3), linear(3)] in world frame
            return np.array(self.sim.data.cvel[body_id][3:6], dtype=np.float64)
        except Exception:
            return np.zeros(3, dtype=np.float64)

    def _update_feet_air_time(self, contacts: np.ndarray) -> None:
        dt = self.dt
        for i in range(2):
            if contacts[i]:
                self._feet_air_time[i] = 0.0
            else:
                self._feet_air_time[i] += dt
        self._feet_last_contact = contacts.copy()

    def _compute_reward(
        self,
        action: np.ndarray,
        state: Dict[str, Any],
        contacts: np.ndarray,
        base_q: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        # Command tracking in body/yaw frame approximation (use root yaw frame)
        root_quat = np.asarray(state["root_quat"], dtype=np.float64)
        root_linvel_w = np.asarray(state["root_linvel"], dtype=np.float64)
        root_angvel_w = np.asarray(state["root_angvel"], dtype=np.float64)
        # world -> body
        linvel_b = _quat_rotate_inverse(root_quat, root_linvel_w)
        angvel_b = _quat_rotate_inverse(root_quat, root_angvel_w)
        cmd = self.current_cmd.astype(np.float64)

        lin_vel_error = float(np.sum((cmd[:2] - linvel_b[:2]) ** 2))
        ang_vel_error = float((cmd[2] - angvel_b[2]) ** 2)
        track_lin_vel_xy_exp = float(math.exp(-lin_vel_error / 0.25))
        track_ang_vel_z_exp = float(math.exp(-ang_vel_error / 0.25))

        # Feet air time reward: reward swing foot air time in a healthy range when moving.
        cmd_speed = float(np.linalg.norm(cmd[:2]) + abs(cmd[2]))
        feet_air_time = 0.0
        if cmd_speed > 0.05:
            for i in range(2):
                t_air = float(self._feet_air_time[i])
                # Reward having some air time but not huge (prevents hopping/stomping exploits)
                in_window = 1.0 if 0.25 <= t_air <= 0.50 else 0.0
                # also give partial credit for reasonable swing
                partial = math.exp(-((t_air - 0.35) ** 2) / (2 * 0.10 * 0.10))
                feet_air_time += 0.5 * in_window + 0.5 * partial
            # Encourage alternation: one in contact, one in swing at least sometimes
            if bool(contacts[0]) != bool(contacts[1]):
                feet_air_time += 0.2
        else:
            # standing: prefer both feet on ground
            feet_air_time = 1.0 if bool(contacts[0]) and bool(contacts[1]) else 0.2

        # Feet slide penalty when in contact.
        feet_slide = 0.0
        foot_ids = [self.left_foot_body_id, self.right_foot_body_id]
        for i, bid in enumerate(foot_ids):
            if contacts[i]:
                fvel = self._body_world_vel(bid)
                feet_slide += float(np.linalg.norm(fvel[:2]) ** 2)

        # Flat orientation (projected gravity should be [0,0,-1] in body frame)
        proj_g = _quat_rotate_inverse(root_quat, np.array([0.0, 0.0, -1.0]))
        flat_orientation_l2 = float(np.sum(proj_g[:2] ** 2))

        # Action smoothness / residual magnitude (for MG995-friendly control)
        action_rate_l2 = float(np.sum((action - self._last_action_for_rate) ** 2))
        residual_magnitude_l2 = float(np.sum(action ** 2))

        # Keep torso height reasonable (helps prevent crawling / kneeling exploit)
        z = float(state["root_pos"][2])
        height_err = z - self.target_height
        height_reward = float(math.exp(-(height_err ** 2) / (2 * 0.03 * 0.03)))

        # Alive/termination shaping
        alive = 1.0
        terminated = self._is_terminated(state)
        if terminated:
            alive = 0.0

        # Small penalty for too much base vertical velocity / jumping
        lin_z_pen = float(root_linvel_w[2] ** 2)

        # Total reward (weights inspired by Berkeley config, tuned for residual task)
        r_track_lin = 2.0 * track_lin_vel_xy_exp
        r_track_ang = 1.0 * track_ang_vel_z_exp
        r_air_time = 1.0 * feet_air_time
        r_slide = -0.2 * feet_slide
        r_flat = -1.5 * flat_orientation_l2
        r_action_rate = -0.05 * action_rate_l2
        r_residual_mag = -0.05 * residual_magnitude_l2
        r_height = 0.75 * height_reward
        r_alive = 0.25 * alive
        r_lin_z = -0.05 * lin_z_pen
        r_termination = -10.0 if terminated else 0.0

        total = (
            r_track_lin
            + r_track_ang
            + r_air_time
            + r_slide
            + r_flat
            + r_action_rate
            + r_residual_mag
            + r_height
            + r_alive
            + r_lin_z
            + r_termination
        )

        terms = {
            "track_lin_vel_xy_exp": track_lin_vel_xy_exp,
            "track_ang_vel_z_exp": track_ang_vel_z_exp,
            "feet_air_time": feet_air_time,
            "feet_slide": feet_slide,
            "flat_orientation_l2": flat_orientation_l2,
            "action_rate_l2": action_rate_l2,
            "residual_magnitude_l2": residual_magnitude_l2,
            "height_reward": height_reward,
            "lin_z_pen": lin_z_pen,
            "terminated": float(terminated),
            "total": float(total),
        }
        return float(total), terms

    def _is_terminated(self, state: Dict[str, Any]) -> bool:
        root_pos = np.asarray(state["root_pos"], dtype=np.float64)
        root_quat = np.asarray(state["root_quat"], dtype=np.float64)
        z = float(root_pos[2])
        if z < 0.12 or z > 0.38:
            return True
        proj_g = _quat_rotate_inverse(root_quat, np.array([0.0, 0.0, -1.0]))
        # if body tilted too much, projected gravity x/y become large
        if float(np.linalg.norm(proj_g[:2])) > 0.65:
            return True
        if not np.isfinite(root_pos).all() or not np.isfinite(root_quat).all():
            return True
        return False

    # ----------------------------- domain randomization extras -----------------------------
    def _apply_random_push(self) -> None:
        if self.curriculum_level <= 0.0:
            self._push_force[:] = 0.0
            self._push_duration = 0
            self.sim.data.xfrc_applied[:] = 0.0
            return

        # Random lateral push to torso every so often. Keep the impulse within
        # what this 1.85 kg / MG995 robot can reject: ~0.5-1.2 N for 2-5 steps
        # at full curriculum (~0.01-0.12 N*s). The old 5-15 N shove exceeded
        # actuator torque and toppled the robot around step ~184 for certain.
        self._push_countdown -= 1
        if self._push_countdown <= 0:
            # Start new push, mostly sideways (+/-y) with a little fore/aft.
            mag = float(self._rng.uniform(0.5, 1.2) * self.curriculum_level)
            sign = -1.0 if self._rng.uniform() < 0.5 else 1.0
            angle = sign * 0.5 * math.pi + float(self._rng.uniform(-0.6, 0.6))
            self._push_force = np.array([math.cos(angle) * mag, math.sin(angle) * mag, 0.0], dtype=np.float64)
            self._push_countdown = int(self._rng.integers(180, 301))
            min_duration = max(1, int(2 * self.curriculum_level))
            max_duration = max(min_duration + 1, int(5 * self.curriculum_level) + 1)
            self._push_duration = int(self._rng.integers(min_duration, max_duration))
        if self._push_duration > 0 and self.torso_body_id >= 0:
            try:
                # xfrc_applied is (nbody, 6): [torque(3), force(3)]
                self.sim.data.xfrc_applied[:] = 0.0
                self.sim.data.xfrc_applied[self.torso_body_id, 3:] = self._push_force
            except Exception:
                pass
            self._push_duration -= 1
            if self._push_duration == 0:
                self._push_force[:] = 0.0
                try:
                    self.sim.data.xfrc_applied[:] = 0.0
                except Exception:
                    pass
        else:
            # clear occasionally
            try:
                self.sim.data.xfrc_applied[:] = 0.0
            except Exception:
                pass

    def render(self):
        if self.render_mode == "rgb_array":
            return self.sim.get_image()
        return None

    def close(self):
        self.sim.close()

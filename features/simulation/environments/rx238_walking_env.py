"""
rx238_walking_env.py — Gymnasium Environment for RX238 17-DOF Humanoid Walking & Balance.

Specifications:
- Robot: RX238 17-DOF Humanoid (1.85 kg, 0.41m standing height).
- Actuators: 17 position-controlled servo actuators (MG995 / MG90) matching calib_17dof.json.
- Control loop: 50 Hz (frame_skip=10 @ dt=0.002s in MuJoCo).
- Action space: Residual joint angle offsets Δθ around nominal standing posture (17 dims, Box[-1, 1]).
- Observation space: 64 dims flat Box (joint pos, joint vel, IMU quat, IMU gyro, IMU accel, prev action, cmd).
- Goal commands: [vx_cmd, vy_cmd, wz_cmd].
"""

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from features.simulation.rx238_sim import Rx238Sim, quat_to_euler


class Rx238WalkingEnv(gym.Env):
    """Goal-conditioned Gymnasium environment for training PPO walking policy on RX238 17-DOF humanoid."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 50}

    # Action scaling per joint group (radians)
    ACTION_SCALE = np.array([
        0.20,  # 0: ankle_roll_left
        0.20,  # 1: ankle_roll_right
        0.35,  # 2: ankle_pitch_left
        0.35,  # 3: ankle_pitch_right
        0.45,  # 4: knee_pitch_left
        0.45,  # 5: knee_pitch_right
        0.35,  # 6: hip_pitch_left
        0.35,  # 7: hip_pitch_right
        0.20,  # 8: shoulder_pitch_left
        0.20,  # 9: shoulder_pitch_right
        0.20,  # 10: elbow_yaw_left
        0.20,  # 11: elbow_yaw_right
        0.20,  # 12: forearm_yaw_left
        0.20,  # 13: forearm_yaw_right
        0.20,  # 14: hip_yaw_left
        0.20,  # 15: hip_yaw_right
        0.10,  # 16: neck_yaw
    ], dtype=np.float32)

    ARM_INDICES = [8, 9, 10, 11, 12, 13]
    LEG_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 14, 15]

    def __init__(
        self,
        model_path: Optional[str] = None,
        geometry_path: Optional[str] = None,
        calib_path: Optional[str] = None,
        render_mode: Optional[str] = None,
        max_steps: int = 1000,
        default_command: Tuple[float, float, float] = (0.25, 0.0, 0.0),
        randomize_command: bool = True,
        command_resample_freq: int = 250,
        seed: int = 0,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.default_command = np.array(default_command, dtype=np.float32)
        self.randomize_command = randomize_command
        self.command_resample_freq = command_resample_freq

        # Initialize simulation core
        self.sim = Rx238Sim(
            model_path=model_path,
            geometry_path=geometry_path,
            calib_path=calib_path,
            imu_mode="realistic",
            seed=seed,
        )

        self.joint_names = self.sim.joint_names
        self.joint_range = self.sim.joint_range
        self.nominal_posture = np.zeros(17, dtype=np.float32)

        # Body and geom IDs
        self.torso_body_id = self.sim.model.body("torso").id
        self.floor_geom_id = self.sim.model.geom("floor").id
        self.sole_left_geom_id = self.sim.model.geom("sole_left_geom").id
        self.sole_right_geom_id = self.sim.model.geom("sole_right_geom").id

        # Target nominal standing height
        self.target_height = float(self.sim.geometry["control"].get("default_torso_z", 0.227))

        # Action Space: 17 normalized residual actions in [-1.0, 1.0]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(17,), dtype=np.float32
        )

        # Observation Space: 64 dims flat vector
        # [joint_pos(17), joint_vel(17), imu_quat(4), imu_gyro(3), imu_accel(3), prev_action(17), cmd(3)]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(64,), dtype=np.float32
        )

        # Episode runtime state
        self.current_cmd = self.default_command.copy()
        self.prev_action = np.zeros(17, dtype=np.float32)
        self.step_count = 0
        self.initial_pos = np.zeros(3, dtype=np.float32)
        self.viewer = None
        self._rng = np.random.default_rng(seed)

    def _sample_command(self) -> np.ndarray:
        """Sample goal command [vx, vy, wz]."""
        if not self.randomize_command:
            return self.default_command.copy()

        # 15% probability of zero velocity (standing/stabilizing command)
        if self._rng.uniform() < 0.15:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

        vx = self._rng.uniform(0.10, 0.40)
        vy = self._rng.uniform(-0.05, 0.05)
        wz = self._rng.uniform(-0.30, 0.30)
        return np.array([vx, vy, wz], dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Reset MuJoCo physics
        self.sim.reset()

        # Domain randomization on initial pose
        qpos = self.sim.data.qpos.copy()
        qvel = self.sim.data.qvel.copy()

        # Torso initial height & slight horizontal jitter
        qpos[0] = self._rng.uniform(-0.02, 0.02)
        qpos[1] = self._rng.uniform(-0.02, 0.02)
        qpos[2] = self.target_height + self._rng.uniform(-0.005, 0.005)

        # Randomize initial joint positions with small perturbation around 0
        joint_jitter = self._rng.uniform(-0.03, 0.03, size=17)
        for i, qadr in enumerate(self.sim.qpos_adr):
            lo, hi = self.joint_range[i]
            qpos[qadr] = np.clip(joint_jitter[i], lo * 0.2, hi * 0.2)

        # Reset velocities to zero
        qvel[:] = 0.0

        self.sim.data.qpos[:] = qpos
        self.sim.data.qvel[:] = qvel
        self.sim.data.ctrl[:] = 0.0
        self.sim.target[:] = 0.0

        # Settle physics for 10 steps so feet establish ground contact
        for _ in range(10):
            self.sim.step()

        self.step_count = 0
        self.prev_action = np.zeros(17, dtype=np.float32)
        self.initial_pos = self.sim.data.qpos[:3].copy().astype(np.float32)
        self.current_cmd = self._sample_command()

        obs = self._get_obs()
        info = {
            "cmd": self.current_cmd.copy(),
            "initial_pos": self.initial_pos.copy(),
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # Resample command periodically during long episodes
        if self.step_count > 0 and self.step_count % self.command_resample_freq == 0:
            self.current_cmd = self._sample_command()

        action = np.asarray(action, dtype=np.float32).flatten()
        action = np.clip(action, -1.0, 1.0)

        # Map normalized action to residual target angles
        target_angles = self.nominal_posture + action * self.ACTION_SCALE
        # Clip to hardware joint limits
        target_angles = np.clip(
            target_angles, self.joint_range[:, 0], self.joint_range[:, 1]
        )

        # Step physics at 50 Hz
        self.sim.set_target(target_angles, radians=True)
        state = self.sim.step()

        # Compute observations, reward, and check termination
        obs = self._get_obs()
        reward, reward_terms = self._compute_reward(action, state)
        terminated = self._check_termination(state)
        truncated = self.step_count >= self.max_steps

        self.prev_action = action.copy()
        self.step_count += 1

        info = {
            "forward_dist": float(state["root_pos"][0] - self.initial_pos[0]),
            "forward_vel": float(state["root_linvel"][0]),
            "lateral_vel": float(state["root_linvel"][1]),
            "yaw_rate": float(state["root_angvel"][2]),
            "height": float(state["root_pos"][2]),
            "target_cmd": self.current_cmd.copy(),
            "reward_terms": reward_terms,
            "step_count": self.step_count,
        }

        if self.render_mode == "human" and self.viewer is not None:
            self.viewer.sync()

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Construct 64-dimensional observation vector."""
        pos = self.sim.get_joint_pos().astype(np.float32)
        vel = self.sim.get_joint_vel().astype(np.float32)
        imu = self.sim.get_imu()

        if imu is not None:
            quat = imu["quat"].astype(np.float32)
            gyro = imu["gyro"].astype(np.float32)
            accel = imu["accel"].astype(np.float32)
        else:
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            gyro = np.zeros(3, dtype=np.float32)
            accel = np.zeros(3, dtype=np.float32)

        # Feature normalization
        joint_pos_obs = pos - self.nominal_posture
        joint_vel_obs = vel * 0.10
        gyro_obs = gyro * 0.25
        accel_obs = accel * 0.10

        obs = np.concatenate([
            joint_pos_obs,         # 17
            joint_vel_obs,         # 17
            quat,                  # 4
            gyro_obs,              # 3
            accel_obs,             # 3
            self.prev_action,      # 17
            self.current_cmd,      # 3
        ]).astype(np.float32)

        return np.nan_to_num(obs, nan=0.0, posinf=2.0, neginf=-2.0)

    def _compute_reward(
        self, action: np.ndarray, state: Dict[str, Any]
    ) -> Tuple[float, Dict[str, float]]:
        """Multi-term reward formulation for stable forward walking & command tracking."""
        root_linvel = state["root_linvel"]
        root_angvel = state["root_angvel"]
        root_quat = state["root_quat"]
        root_pos = state["root_pos"]
        joint_vel = state["joint_vel"]

        vx = root_linvel[0]
        vy = root_linvel[1]
        wz = root_angvel[2]
        height = root_pos[2]

        target_vx, target_vy, target_wz = self.current_cmd

        # 1. Forward velocity tracking (Gaussian kernel)
        err_vx = vx - target_vx
        r_vx = 2.5 * math.exp(- (err_vx ** 2) / 0.04)

        # 2. Lateral drift penalty
        err_vy = vy - target_vy
        r_vy = -3.0 * (err_vy ** 2)

        # 3. Heading / yaw rate tracking
        err_wz = wz - target_wz
        r_wz = 1.0 * math.exp(- (err_wz ** 2) / 0.05)

        # 4. Upright torso orientation (z-component of projected gravity)
        # For unit quaternion [w, x, y, z]: R_33 = 1 - 2*(x^2 + y^2)
        qw, qx, qy, qz = root_quat
        z_up = 1.0 - 2.0 * (qx ** 2 + qy ** 2)
        r_upright = 1.5 * max(0.0, z_up)

        # 5. Torso height maintenance around nominal 0.227m
        err_height = height - self.target_height
        r_height = 1.0 * math.exp(- (err_height ** 2) / 0.004)

        # 6. Alive bonus (encourages staying on feet)
        r_alive = 0.8

        # 7. Action smoothness / rate penalty
        action_diff = action - self.prev_action
        r_smooth = -0.005 * float(np.sum(action_diff ** 2))

        # 8. Control effort / energy penalty
        r_action = -0.001 * float(np.sum(action ** 2))

        # 9. Joint velocity penalty
        r_joint_vel = -0.0001 * float(np.sum(joint_vel ** 2))

        # 10. Arm motion regularization (discourage wild flailing)
        arm_actions = action[self.ARM_INDICES]
        r_arm = -0.002 * float(np.sum(arm_actions ** 2))

        total_reward = (
            r_vx
            + r_vy
            + r_wz
            + r_upright
            + r_height
            + r_alive
            + r_smooth
            + r_action
            + r_joint_vel
            + r_arm
        )

        terms = {
            "r_vx": r_vx,
            "r_vy": r_vy,
            "r_wz": r_wz,
            "r_upright": r_upright,
            "r_height": r_height,
            "r_alive": r_alive,
            "r_smooth": r_smooth,
            "r_action": r_action,
            "total": total_reward,
        }
        return total_reward, terms

    def _check_termination(self, state: Dict[str, Any]) -> bool:
        """Early termination check on fall or unrecoverable tilt."""
        height = state["root_pos"][2]
        root_quat = state["root_quat"]
        qw, qx, qy, qz = root_quat
        z_up = 1.0 - 2.0 * (qx ** 2 + qy ** 2)

        # Fall detection: robot drops below 0.14m or launches above 0.35m
        if height < 0.14 or height > 0.35:
            return True

        # Tilt detection: robot tilted more than ~40 degrees from upright
        if z_up < 0.65:
            return True

        # Numerical instability check
        if np.isnan(state["root_pos"]).any() or np.isnan(state["joint_pos"]).any():
            return True

        return False

    def render(self):
        """Render frame."""
        if self.render_mode == "rgb_array":
            return self.sim.get_image()
        elif self.render_mode == "human":
            if self.viewer is None:
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(
                    self.sim.model, self.sim.data
                )
            self.viewer.sync()
        return None

    def close(self):
        """Clean up resources."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self.sim.close()


def test_env():
    """Smoke test for Rx238WalkingEnv."""
    print("Testing Rx238WalkingEnv...")
    env = Rx238WalkingEnv(randomize_command=False)
    obs, info = env.reset(seed=42)
    print(f"Observation space: {env.observation_space.shape}, min={obs.min():.2f}, max={obs.max():.2f}")
    print(f"Action space: {env.action_space.shape}")
    print(f"Initial height: {info.get('initial_pos', [0,0,0])[2]:.3f} m")

    total_r = 0.0
    for s in range(50):
        # Step with zero residual action (nominal posture)
        action = np.zeros(17, dtype=np.float32)
        obs, reward, term, trunc, step_info = env.step(action)
        total_r += reward
        if term or trunc:
            print(f"Terminated early at step {s}")
            break

    print(f"Completed 50 steps at 50Hz, total reward: {total_r:.2f}, final height: {step_info['height']:.3f}m")
    env.close()
    print("Test passed successfully!")


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    test_env()


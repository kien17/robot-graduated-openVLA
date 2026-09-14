"""
Otto Humanoid Environment for MuJoCo RL Training

Robot specs:
- 15 DOF total (Otto DIY Humanoid)
- 2 arms (2 DOF each + gripper)
- 2 legs (3 DOF each: hip pitch, hip roll, knee, ankle)
- 1 head (1 DOF)

Action space: Joint torques (15 dimensions)
Observation space: Joint positions + velocities + IMU + root position (40 dims)
"""

import numpy as np
import mujoco
from gymnasium import spaces, Env
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_XML = str(REPO_ROOT / "models" / "otto_humanoid.xml")


class OttoHumanoidEnv(Env):
    """MuJoCo environment for Otto Humanoid robot."""

    def __init__(self, render=False):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(MODEL_XML)
        self.data = mujoco.MjData(self.model)

        self.render_mode = render
        self.viewer = None
        if render:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.model.nu,),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.model.nu * 2 + 10,),
            dtype=np.float32
        )

        self.max_steps = 1000
        self.step_count = 0
        self.total_reward = 0.0

        self.prev_ctrl = None
        self.target_height = 0.35
        self.initial_x = 0.0

        self._torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[2] = self.target_height
        self.data.qpos[0] = self.np_random.uniform(-0.05, 0.05)
        self.data.qpos[1] = self.np_random.uniform(-0.05, 0.05)
        self.initial_x = self.data.qpos[0]

        if self.model.nu > 0:
            self.data.qpos[7:7 + self.model.nu] = self.np_random.uniform(
                -0.05, 0.05, self.model.nu
            )

        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

        self.step_count = 0
        self.total_reward = 0.0
        self.prev_ctrl = np.zeros(self.model.nu)

        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)

        self.prev_ctrl = self.data.ctrl.copy()
        self.data.ctrl[:] = action

        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps

        self.step_count += 1
        self.total_reward += reward

        if self.render_mode and self.viewer is not None:
            self.viewer.sync()

        info = {
            "total_reward": self.total_reward,
            "height": self.data.qpos[2],
            "x_pos": self.data.qpos[0],
            "forward_dist": self.data.qpos[0] - self.initial_x,
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        mujoco.mj_forward(self.model, self.data)

        joint_pos = self.data.qpos[7:7 + self.model.nu].copy()
        joint_vel = self.data.qvel[6:6 + self.model.nu].copy()
        root_pos = self.data.xpos[self._torso_id].copy()
        root_quat = self.data.xquat[self._torso_id].copy()
        ang_vel = self.data.cvel[self._torso_id, 3:].copy()

        obs = np.concatenate([joint_pos, joint_vel, root_pos, root_quat, ang_vel])
        return obs.astype(np.float32)

    def _compute_reward(self):
        reward = 0.0

        quat = self.data.xquat[self._torso_id]
        height = self.data.qpos[2]
        forward_vel = self.data.qvel[0]
        forward_dist = self.data.qpos[0] - self.initial_x

        # 1. Forward velocity (DOMINANT - must exceed standing reward)
        reward += 8.0 * forward_vel

        # 2. Forward distance accumulated
        reward += 4.0 * max(0, forward_dist)

        # 3. Height (only penalty if too far off)
        height_error = abs(height - self.target_height)
        if height_error > 0.10:
            reward -= 1.0 * height_error

        # 4. Upright (small)
        z_up = 1.0 - 2.0 * (quat[1]**2 + quat[2]**2)
        reward += 0.3 * max(0, z_up)

        # 5. Alive bonus (tiny)
        reward += 0.1

        # 6. Balance
        ang_vel = self.data.cvel[self._torso_id, 3:]
        reward -= 0.02 * np.sum(ang_vel ** 2)

        # 7. Energy (light)
        reward -= 0.001 * np.sum(self.data.ctrl ** 2)

        # 8. Smoothness
        if self.prev_ctrl is not None:
            reward -= 0.003 * np.sum((self.data.ctrl - self.prev_ctrl) ** 2)

        return reward

    def _is_terminated(self):
        if self.data.qpos[2] < 0.15:
            return True

        quat = self.data.xquat[self._torso_id]
        z_up = 1.0 - 2.0 * (quat[1]**2 + quat[2]**2)
        if z_up < 0.5:
            return True

        if np.any(np.isnan(self.data.qpos)) or np.any(np.isnan(self.data.ctrl)):
            return True

        return False

    def render(self):
        if self.render_mode and self.viewer is not None:
            self.viewer.sync()

    def close(self):
        if hasattr(self, 'viewer') and self.viewer is not None:
            self.viewer.close()


def test_environment():
    env = OttoHumanoidEnv(render=False)
    obs, _ = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Action shape: {env.action_space.shape}")

    total_reward = 0
    for i in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            print(f"Episode ended at step {i}, total_reward={total_reward:.2f}")
            break

    env.close()


if __name__ == "__main__":
    test_environment()

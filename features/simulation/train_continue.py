"""
Continue training from best checkpoint.
Uses lower learning rate for fine-tuning.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from features.simulation.environments.otto_env import OttoHumanoidEnv


def make_env(render=False):
    def _init():
        env = OttoHumanoidEnv(render=render)
        env = Monitor(env)
        return env
    return _init


def continue_train(
    model_path="models/checkpoints/best_model",
    total_timesteps=5_000_000,
    save_dir="models/checkpoints_v2",
    log_dir="models/logs_v2",
):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Load best model
    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path)

    # Lower learning rate for fine-tuning
    model.learning_rate = 1e-4
    model.n_steps = 2048
    model.batch_size = 256
    model.ent_coef = 0.005  # Less exploration, more exploitation

    # Create envs
    env = DummyVecEnv([make_env(render=False)])
    model.set_env(env)

    eval_env = DummyVecEnv([make_env(render=False)])

    # Callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=50000,
        save_path=save_dir,
        name_prefix="otto_v2"
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=log_dir,
        eval_freq=10000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    print(f"Continuing training for {total_timesteps} steps...")
    print(f"Save: {save_dir}")
    print(f"LR: {model.learning_rate}")

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_cb, eval_cb],
    )

    final_path = os.path.join(save_dir, "final_v2")
    model.save(final_path)
    print(f"Final model saved: {final_path}")
    return model


if __name__ == "__main__":
    continue_train()

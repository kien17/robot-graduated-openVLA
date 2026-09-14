"""
Otto Humanoid Training Script

Train robot to walk using PPO (Proximal Policy Optimization).
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from features.simulation.environments.otto_env import OttoHumanoidEnv


def make_env(render=False):
    """Create environment wrapper."""
    def _init():
        env = OttoHumanoidEnv(render=render)
        env = Monitor(env)
        return env
    return _init


def train(
    total_timesteps=1_000_000,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    save_dir="models/checkpoints",
    log_dir="models/logs",
    save_freq=10000,
):
    """Train Otto Humanoid with PPO."""

    # Create save directories
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Create training environment
    print("Creating training environment...")
    env = DummyVecEnv([make_env(render=False)])

    # Create evaluation environment
    print("Creating evaluation environment...")
    eval_env = DummyVecEnv([make_env(render=False)])

    # Create PPO model
    print("Creating PPO model...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        verbose=1,
        tensorboard_log=log_dir,
        device="auto",
    )

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=save_dir,
        name_prefix="otto_humanoid"
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=log_dir,
        eval_freq=5000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    # Train
    print(f"Starting training for {total_timesteps} timesteps...")
    print(f"Save directory: {save_dir}")
    print(f"Log directory: {log_dir}")

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
    )

    # Save final model
    final_path = os.path.join(save_dir, "final_model")
    model.save(final_path)
    print(f"Final model saved to {final_path}")

    return model


def test(model_path=None, render=True, episodes=5):
    """Test trained model."""
    # Create environment
    env = OttoHumanoidEnv(render=render)

    # Load model if provided
    if model_path:
        print(f"Loading model from {model_path}")
        model = PPO.load(model_path)
    else:
        print("No model provided, using random actions")
        model = None

    # Run episodes
    for episode in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        steps = 0

        while True:
            if model:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

            if terminated or truncated:
                print(f"Episode {episode + 1}: {steps} steps, reward: {total_reward:.2f}")
                break

    env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Otto Humanoid Training")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--model", type=str, default=None, help="Model path for testing")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Training timesteps")
    parser.add_argument("--episodes", type=int, default=5, help="Test episodes")
    parser.add_argument("--render", action="store_true", help="Enable rendering")

    args = parser.parse_args()

    if args.mode == "train":
        train(total_timesteps=args.timesteps)
    else:
        test(model_path=args.model, render=args.render, episodes=args.episodes)

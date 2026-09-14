"""
Multi-Core Training - Uses all CPU cores for faster RL training.

With 36 cores, we can run 16-24 envs in parallel.
This gives ~16-24x speedup on policy collection.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import multiprocessing

from features.simulation.environments.otto_env import OttoHumanoidEnv


def make_env(seed=0):
    def _init():
        env = OttoHumanoidEnv(render=False)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def train_multicore(
    model_path=None,
    total_timesteps=5_000_000,
    n_envs=None,
    save_dir="models/checkpoints_mc",
    log_dir="models/logs_mc",
):
    if n_envs is None:
        n_envs = min(16, multiprocessing.cpu_count() - 2)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print(f"Training with {n_envs} parallel environments")
    print(f"CPU cores available: {multiprocessing.cpu_count()}")

    # Create parallel envs
    import platform
    method = "spawn" if platform.system() == "Windows" else "forkserver"
    env = SubprocVecEnv(
        [make_env(seed=i) for i in range(n_envs)],
        start_method=method,
    )

    # Load or create model
    if model_path and os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        model = PPO.load(model_path, env=env, n_envs=n_envs)
    else:
        print("Creating new model")
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048 // n_envs,
            batch_size=512,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            tensorboard_log=log_dir,
            device="cpu",
            n_envs=n_envs,
        )

    # Eval env (single)
    eval_env = DummyVecEnv([make_env(seed=999)])

    # Callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=100000,
        save_path=save_dir,
        name_prefix="otto_mc"
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=log_dir,
        eval_freq=20000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    print(f"\nTraining {total_timesteps} steps...")
    print(f"Effective throughput: ~{n_envs}x single env")
    print(f"Save: {save_dir}\n")

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_cb, eval_cb],
    )

    final_path = os.path.join(save_dir, "final_mc")
    model.save(final_path)
    print(f"\nFinal model saved: {final_path}")

    env.close()
    return model


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--envs", type=int, default=None, help="Number of parallel envs")
    args = parser.parse_args()

    # Try to resume from best v2 model
    resume_path = args.model
    if resume_path is None:
        for p in ["models/checkpoints_v2/best_model.zip",
                   "models/checkpoints/best_model.zip"]:
            if os.path.exists(p):
                resume_path = p
                break

    train_multicore(
        model_path=resume_path,
        total_timesteps=args.timesteps,
        n_envs=args.envs,
    )

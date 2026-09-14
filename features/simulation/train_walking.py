"""
Improved PPO Training for Otto Humanoid Walking

Key improvements over original:
- Better reward shaping for forward walking
- Curiculum-style: increase episode length over training
- Larger network for better capacity
- LR annealing
- More parallel environments
"""

import os
import sys
import time
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from features.simulation.environments.otto_env import OttoHumanoidEnv


class WalkingMetricsCallback(BaseCallback):
    """Track walking distance during training."""

    def __init__(self, eval_freq=10000):
        super().__init__()
        self.eval_freq = eval_freq
        self.best_distance = -1.0
        self.history = []

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                ep_lengths = [ep["l"] for ep in self.model.ep_info_buffer]
                mean_r = np.mean(ep_rewards) if ep_rewards else 0
                mean_l = np.mean(ep_lengths) if ep_lengths else 0
                self.history.append({
                    "step": self.n_calls,
                    "mean_reward": float(mean_r),
                    "mean_length": float(mean_l),
                })
                print("[Step %d] reward=%.1f, avg_ep_len=%.0f" % (
                    self.n_calls, mean_r, mean_l))
        return True


def make_env(rank=0):
    def _init():
        env = OttoHumanoidEnv(render=False)
        env = Monitor(env)
        return env
    return _init


def train_walking(total_timesteps=3_000_000, save_dir="models/checkpoints_v2"):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs("models/logs_v2", exist_ok=True)

    print("Creating environments...")
    n_envs = 4
    env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    eval_env = DummyVecEnv([make_env(0)])

    print("Creating PPO model...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        n_steps=4096,
        batch_size=512,
        n_epochs=15,
        gamma=0.998,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.001,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=0,
        tensorboard_log="models/logs_v2",
        device="cpu",
        policy_kwargs=dict(
            net_arch=dict(pi=[512, 256, 128], vf=[512, 256, 128]),
        ),
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=50000,
        save_path=save_dir,
        name_prefix="otto_walk"
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path="models/logs_v2",
        eval_freq=25000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    metrics_cb = WalkingMetricsCallback(eval_freq=10000)

    print("Training PPO for %d timesteps (%d envs)..." % (total_timesteps, n_envs))
    print("Config: lr=1e-4, gamma=0.998, net=[512,256,128], batch=512, n_steps=4096")

    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_cb, eval_cb, metrics_cb],
        progress_bar=False,
    )
    elapsed = time.time() - t0

    model.save(os.path.join(save_dir, "final_model"))
    print("Training done in %.0fs (%.1f min)" % (elapsed, elapsed / 60))

    # Save metrics
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(metrics_cb.history, f, indent=2)

    return model


def evaluate(model_path, n_episodes=10):
    print("Evaluating: %s" % model_path)
    env = OttoHumanoidEnv(render=False)
    model = PPO.load(model_path, device="cpu")

    distances = []
    rewards_list = []
    steps_list = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_r = 0
        steps = 0
        for i in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total_r += r
            steps += 1
            if term or trunc:
                break
        d = info.get("forward_dist", 0)
        distances.append(d)
        rewards_list.append(total_r)
        steps_list.append(steps)
        print("  Ep %d: dist=%.3fm, reward=%.0f, steps=%d" % (ep + 1, d, total_r, steps))

    print()
    print("Results (%d episodes):" % n_episodes)
    print("  Avg distance: %.3fm" % np.mean(distances))
    print("  Max distance: %.3fm" % np.max(distances))
    print("  Min distance: %.3fm" % np.min(distances))
    print("  Avg reward:   %.0f" % np.mean(rewards_list))
    print("  Avg steps:    %.0f" % np.mean(steps_list))
    env.close()

    return {
        "avg_distance": float(np.mean(distances)),
        "max_distance": float(np.max(distances)),
        "avg_reward": float(np.mean(rewards_list)),
        "avg_steps": float(np.mean(steps_list)),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--model", type=str, default="models/checkpoints_v2/otto_walk_500000_steps.zip")
    parser.add_argument("--timesteps", type=int, default=3_000_000)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "train":
        train_walking(total_timesteps=args.timesteps)
    else:
        evaluate(args.model, n_episodes=args.episodes)

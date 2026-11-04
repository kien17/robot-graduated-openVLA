"""
train_rx238_ppo.py — Training & Evaluation Script for RX238 17-DOF Humanoid PPO Walking Policy.

Supports:
- Multi-process vectorized environments (DummyVecEnv / SubprocVecEnv).
- Command-conditioned walking policy (tracking vx, vy, wz).
- Realtime metrics callback with tabular logging.
- Periodic checkpointing and best-model evaluation saving.
- Deterministic evaluation mode with metrics breakdown and optional 3D visualization.
- Export to ONNX / TorchScript for downstream TinyML deployment.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from tabulate import tabulate

from features.simulation.environments.rx238_walking_env import Rx238WalkingEnv


class Rx238ProgressCallback(BaseCallback):
    """Realtime training dashboard callback tracking walking stability, speed, and rewards."""

    def __init__(self, log_freq: int = 5000, verbose: int = 1):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.history = []
        self._start_time = None
        self._last_log_step = 0

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        self._last_log_step = 0
        print("\n" + "=" * 80)
        print("  RX238 HUMANOID PPO TRAINING STARTED")
        print("=" * 80)

    def _on_step(self) -> bool:
        if self.n_calls - self._last_log_step >= self.log_freq:
            self._last_log_step = self.n_calls
            elapsed = max(1e-3, time.time() - self._start_time)
            fps = int(self.n_calls / elapsed)

            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                ep_lengths = [ep["l"] for ep in self.model.ep_info_buffer]
                mean_r = float(np.mean(ep_rewards))
                std_r = float(np.std(ep_rewards))
                mean_len = float(np.mean(ep_lengths))

                record = {
                    "step": self.n_calls,
                    "mean_reward": round(mean_r, 2),
                    "std_reward": round(std_r, 2),
                    "mean_ep_len": round(mean_len, 1),
                    "fps": fps,
                    "elapsed_sec": round(elapsed, 1),
                }
                self.history.append(record)

                table_data = [
                    ["Step", f"{self.n_calls:,}"],
                    ["Mean Reward", f"{mean_r:.2f} ± {std_r:.2f}"],
                    ["Mean Ep Length", f"{mean_len:.1f} steps ({mean_len / 50.0:.2f} s)"],
                    ["Training Speed", f"{fps:,} FPS"],
                    ["Elapsed Time", f"{elapsed / 60.0:.1f} min"],
                ]
                print("\n" + tabulate(table_data, tablefmt="rounded_grid"))

        return True


def make_env_fn(
    rank: int,
    randomize_cmd: bool = True,
    default_cmd: tuple = (0.25, 0.0, 0.0),
    max_steps: int = 1000,
    seed: int = 0,
) -> Callable[[], gym.Env]:
    """Factory helper creating isolated Gym instances for vectorization."""
    def _init():
        env = Rx238WalkingEnv(
            max_steps=max_steps,
            default_command=default_cmd,
            randomize_command=randomize_cmd,
            seed=seed + rank * 100,
        )
        return Monitor(env)
    return _init


def train_rx238(
    total_timesteps: int = 1_000_000,
    n_envs: int = 4,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 256,
    n_epochs: int = 10,
    save_dir: str = "models/checkpoints_rx238",
    log_dir: str = "models/logs_rx238",
    eval_freq: int = 20_000,
    eval_episodes: int = 5,
    resume_path: Optional[str] = None,
    device: str = "auto",
):
    """Main PPO training entry point."""
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    if device == "auto":
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        target_device = device

    print(f"Device: {target_device.upper()} | Envs: {n_envs} | Target Timesteps: {total_timesteps:,}")

    # Vectorized environments
    if n_envs > 1 and os.name != "nt":
        # SubprocVecEnv on Linux / Colab
        env = SubprocVecEnv([make_env_fn(i, randomize_cmd=True) for i in range(n_envs)])
    else:
        # DummyVecEnv for Windows / single-core
        env = DummyVecEnv([make_env_fn(i, randomize_cmd=True) for i in range(n_envs)])

    eval_env = DummyVecEnv([make_env_fn(0, randomize_cmd=False, max_steps=1000)])

    # Initialize or resume model
    if resume_path and os.path.isfile(resume_path):
        print(f"Resuming training from checkpoint: {resume_path}")
        model = PPO.load(resume_path, env=env, device=target_device)
    else:
        policy_kwargs = dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=torch.nn.Tanh,
        )
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.20,
            ent_coef=0.005,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log=log_dir,
            device=target_device,
            verbose=0,
        )

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1000, eval_freq // n_envs),
        save_path=save_dir,
        name_prefix="rx238_ppo",
        save_replay_buffer=False,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=log_dir,
        eval_freq=max(1000, eval_freq // n_envs),
        n_eval_episodes=eval_episodes,
        deterministic=True,
        render=False,
    )

    progress_callback = Rx238ProgressCallback(log_freq=max(1000, 5000 // n_envs))

    t0 = time.time()
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_callback, eval_callback, progress_callback],
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\n[!] Training interrupted by user.")

    elapsed = time.time() - t0
    final_path = os.path.join(save_dir, "final_model.zip")
    model.save(final_path)

    # Save training history
    history_file = os.path.join(save_dir, "training_history.json")
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(progress_callback.history, f, indent=2)

    print("\n" + "=" * 80)
    print(f"  TRAINING COMPLETED: {elapsed:.1f}s ({elapsed / 60.0:.2f} min)")
    print(f"  Saved final model: {final_path}")
    print(f"  Saved history:     {history_file}")
    print("=" * 80 + "\n")

    env.close()
    eval_env.close()
    return model


def evaluate_policy(
    model_path: str,
    n_episodes: int = 5,
    render: bool = False,
    command: tuple = (0.25, 0.0, 0.0),
):
    """Run rigorous deterministic evaluation on trained policy."""
    print("\n" + "=" * 80)
    print(f"  EVALUATING RX238 POLICY: {model_path}")
    print(f"  Command: vx={command[0]} m/s, vy={command[1]} m/s, wz={command[2]} rad/s")
    print("=" * 80)

    render_mode = "human" if render else None
    env = Rx238WalkingEnv(
        render_mode=render_mode,
        max_steps=1000,
        default_command=command,
        randomize_command=False,
    )

    model = PPO.load(model_path, device="cpu")

    results = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep * 77)
        total_reward = 0.0
        steps = 0
        forward_dist = 0.0
        max_tilt = 0.0
        fallen = False

        for s in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, step_info = env.step(action)
            total_reward += r
            steps += 1
            forward_dist = step_info["forward_dist"]

            # Track tilt
            qw, qx, qy, qz = env.sim.data.qpos[3:7]
            z_up = 1.0 - 2.0 * (qx ** 2 + qy ** 2)
            tilt_deg = math.degrees(math.acos(np.clip(z_up, -1.0, 1.0)))
            if tilt_deg > max_tilt:
                max_tilt = tilt_deg

            if term:
                fallen = True
                break
            if trunc:
                break

        duration_sec = steps / 50.0
        avg_speed = forward_dist / max(duration_sec, 1e-3)
        status = "Fallen" if fallen else "Completed"

        results.append({
            "episode": ep + 1,
            "reward": round(total_reward, 1),
            "distance_m": round(forward_dist, 3),
            "duration_s": round(duration_sec, 2),
            "avg_speed_mps": round(avg_speed, 3),
            "max_tilt_deg": round(max_tilt, 1),
            "status": status,
        })

    env.close()

    # Summary table
    table_rows = [
        [
            r["episode"],
            r["reward"],
            r["distance_m"],
            f"{r['duration_s']} s",
            f"{r['avg_speed_mps']} m/s",
            f"{r['max_tilt_deg']}°",
            r["status"],
        ]
        for r in results
    ]
    headers = ["Episode", "Reward", "Distance (m)", "Duration", "Avg Speed", "Max Tilt", "Status"]
    print("\n" + tabulate(table_rows, headers=headers, tablefmt="rounded_grid"))

    avg_dist = np.mean([r["distance_m"] for r in results])
    avg_rew = np.mean([r["reward"] for r in results])
    success_rate = np.mean([1.0 if r["status"] == "Completed" else 0.0 for r in results]) * 100.0

    print(f"\nSummary across {n_episodes} episodes:")
    print(f"  • Mean Reward   : {avg_rew:.2f}")
    print(f"  • Mean Distance : {avg_dist:.3f} m")
    print(f"  • Success Rate  : {success_rate:.1f}%")
    print("=" * 80 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="RX238 Humanoid PPO Walking Training & Evaluation")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total training timesteps")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--n-steps", type=int, default=2048, help="Rollout steps per environment")
    parser.add_argument("--batch-size", type=int, default=256, help="Minibatch size")
    parser.add_argument("--save-dir", type=str, default="models/checkpoints_rx238", help="Directory for checkpoints")
    parser.add_argument("--log-dir", type=str, default="models/logs_rx238", help="Directory for TensorBoard logs")
    parser.add_argument("--eval-freq", type=int, default=20_000, help="Evaluation interval in steps")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device")
    parser.add_argument("--eval-only", type=str, default=None, help="Path to checkpoint to evaluate instead of training")
    parser.add_argument("--render", action="store_true", help="Render 3D viewer during evaluation")
    parser.add_argument("--target-vx", type=float, default=0.25, help="Target forward velocity for evaluation (m/s)")
    return parser.parse_args()


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    args = parse_args()
    if args.eval_only:
        evaluate_policy(
            model_path=args.eval_only,
            n_episodes=args.eval_episodes,
            render=args.render,
            command=(args.target_vx, 0.0, 0.0),
        )
    else:
        train_rx238(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            save_dir=args.save_dir,
            log_dir=args.log_dir,
            eval_freq=args.eval_freq,
            eval_episodes=args.eval_episodes,
            resume_path=args.resume,
            device=args.device,
        )

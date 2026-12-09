"""
Train residual PPO policy for RX238 walking.

Usage:
  python features/simulation/train_residual_ppo.py --smoke-test
  python features/simulation/train_residual_ppo.py --timesteps 200000 --n-envs 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from features.simulation.environments.rx238_residual_env import (
    OBS_DIM,
    N_LEG,
    RESIDUAL_SCALE,
    Rx238ResidualWalkEnv,
)


class SmokeTestCallback(BaseCallback):
    """Stop early when smoke-test target reached; also print progress."""

    def __init__(self, target_steps: int, verbose: int = 1):
        super().__init__(verbose)
        self.target_steps = int(target_steps)
        self._start = None

    def _on_training_start(self) -> None:
        self._start = time.time()
        print(f"[smoke] training started, target_steps={self.target_steps}")

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.target_steps:
            print(f"[smoke] reached {self.num_timesteps} steps, stopping.")
            return False
        if self.num_timesteps % max(256, self.target_steps // 4) < (self.training_env.num_envs if self.training_env else 1):
            elapsed = max(1e-6, time.time() - (self._start or time.time()))
            fps = self.num_timesteps / elapsed
            if len(self.model.ep_info_buffer) > 0:
                mean_r = float(np.mean([ep["r"] for ep in self.model.ep_info_buffer]))
                mean_l = float(np.mean([ep["l"] for ep in self.model.ep_info_buffer]))
                print(f"[smoke] step={self.num_timesteps} fps={fps:.0f} mean_reward={mean_r:.2f} mean_ep_len={mean_l:.1f}")
            else:
                print(f"[smoke] step={self.num_timesteps} fps={fps:.0f}")
        return True


def make_env(rank: int, seed: int = 0, max_steps: int = 1000, randomize_command: bool = True) -> Callable:
    def _init():
        env = Rx238ResidualWalkEnv(
            max_steps=max_steps,
            randomize_command=randomize_command,
            seed=seed + rank * 1000,
        )
        env = Monitor(env)
        return env
    return _init


def build_model(env, learning_rate: float = 3e-4, n_steps: int = 1024, batch_size: int = 256, device: str = "auto"):
    policy_kwargs = dict(
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
        activation_fn=nn.Tanh,
    )
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=0,
        policy_kwargs=policy_kwargs,
        device=device,
    )
    return model


def _extract_mlp_policy(model: PPO) -> dict:
    """Extract small actor MLP (obs -> action mean) as JSON-serializable dict."""
    policy = model.policy
    # SB3 MlpPolicy: mlp_extractor.policy_net is Sequential(Linear,Tanh,Linear,Tanh)
    # action_net is Linear(64 -> action_dim)
    layers = []
    for mod in policy.mlp_extractor.policy_net:
        if isinstance(mod, nn.Linear):
            layers.append(
                {
                    "type": "linear",
                    "weight": mod.weight.detach().cpu().numpy().tolist(),
                    "bias": mod.bias.detach().cpu().numpy().tolist(),
                }
            )
        elif isinstance(mod, nn.Tanh):
            layers.append({"type": "tanh"})
        else:
            layers.append({"type": mod.__class__.__name__.lower()})

    action_net = policy.action_net
    if isinstance(action_net, nn.Linear):
        layers.append(
            {
                "type": "linear",
                "weight": action_net.weight.detach().cpu().numpy().tolist(),
                "bias": action_net.bias.detach().cpu().numpy().tolist(),
            }
        )
    else:
        # Fallback: try to serialize state dict
        raise TypeError(f"Unsupported action_net type: {type(action_net)}")

    # Also capture log_std if present (diag gaussian)
    log_std = None
    if hasattr(policy, "log_std"):
        try:
            log_std = policy.log_std.detach().cpu().numpy().tolist()
        except Exception:
            log_std = None

    obs_dim = int(policy.observation_space.shape[0])
    act_dim = int(policy.action_space.shape[0])
    return {
        "format": "rx238_residual_ppo_mlp_v1",
        "obs_dim": obs_dim,
        "action_dim": act_dim,
        "residual_scale_rad": RESIDUAL_SCALE,
        "activation": "tanh",
        "hidden_sizes": [64, 64],
        "layers": layers,
        "log_std": log_std,
        "note": "Deterministic deployment: use action_mean (no sampling). Apply tanh to final linear output if your runtime expects squashed actions; SB3 squashes via SquashedDiagGaussian for gSDE off by default uses DiagGaussian + clip. For this policy (DiagGaussian), use mean then clip to [-1,1] and scale by residual_scale_rad.",
    }


def export_policy_json(model: PPO, out_path: Path) -> Path:
    payload = _extract_mlp_policy(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def export_policy_c_header(model: PPO, out_path: Path) -> Path:
    payload = _extract_mlp_policy(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("// Auto-exported RX238 residual PPO policy (MLP 64-64, tanh)")
    lines.append("// Deterministic inference: y = clip(MLP(obs), -1, 1) * RESIDUAL_SCALE_RAD")
    lines.append("#pragma once")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f"#define RX238_RESIDUAL_OBS_DIM {payload['obs_dim']}")
    lines.append(f"#define RX238_RESIDUAL_ACT_DIM {payload['action_dim']}")
    lines.append(f"#define RX238_RESIDUAL_SCALE_RAD {payload['residual_scale_rad']}f")
    lines.append("")
    # Emit each linear layer as float arrays
    linear_idx = 0
    for layer in payload["layers"]:
        if layer.get("type") != "linear":
            continue
        w = np.array(layer["weight"], dtype=np.float32)  # (out,in)
        b = np.array(layer["bias"], dtype=np.float32)
        out_dim, in_dim = w.shape
        lines.append(f"static const uint16_t rx238_w{linear_idx}_out = {out_dim};")
        lines.append(f"static const uint16_t rx238_w{linear_idx}_in = {in_dim};")
        w_flat = ", ".join(f"{v:.8e}f" for v in w.flatten(order="C"))
        b_flat = ", ".join(f"{v:.8e}f" for v in b.flatten())
        lines.append(f"static const float rx238_w{linear_idx}[{out_dim * in_dim}] = {{ {w_flat} }};")
        lines.append(f"static const float rx238_b{linear_idx}[{out_dim}] = {{ {b_flat} }};")
        lines.append("")
        linear_idx += 1
    lines.append(f"static const uint8_t rx238_num_linear_layers = {linear_idx};")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def parse_args():
    p = argparse.ArgumentParser(description="Train RX238 residual PPO (sim-to-real oriented)")
    p.add_argument("--timesteps", type=int, default=200_000, help="Total PPO timesteps")
    p.add_argument("--n-envs", type=int, default=1, help="Number of parallel envs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--smoke-test", action="store_true", help="Run a quick 2048-step sanity check")
    p.add_argument("--save-dir", type=str, default="models/checkpoints_rx238_residual")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--learning-rate", type=float, default=3e-4)
    return p.parse_args()


def main():
    args = parse_args()
    total_timesteps = 2048 if args.smoke_test else int(args.timesteps)
    n_envs = 1 if args.smoke_test else max(1, int(args.n_envs))
    n_steps = 256 if args.smoke_test else 1024
    batch_size = 256 if args.smoke_test else 256
    max_steps = 400 if args.smoke_test else int(args.max_steps)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("RX238 Residual PPO Training")
    print(f"  smoke_test={args.smoke_test}")
    print(f"  timesteps={total_timesteps}  n_envs={n_envs}  n_steps={n_steps}")
    print(f"  obs_dim={OBS_DIM}  action_dim={N_LEG}  residual_scale={RESIDUAL_SCALE} rad")
    print(f"  save_dir={save_dir}")
    print("=" * 72)

    env_fns = [make_env(i, seed=args.seed, max_steps=max_steps, randomize_command=True) for i in range(n_envs)]
    if n_envs > 1 and os.name != "nt":
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    model = build_model(
        env,
        learning_rate=args.learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        device=args.device,
    )

    callbacks = []
    if args.smoke_test:
        callbacks.append(SmokeTestCallback(target_steps=total_timesteps))
    else:
        callbacks.append(CheckpointCallback(save_freq=max(1024 // max(1, n_envs), 1), save_path=str(save_dir), name_prefix="rx238_residual_ppo"))

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    ckpt_path = save_dir / ("smoke_model.zip" if args.smoke_test else "final_model.zip")
    model.save(str(ckpt_path))

    json_path = save_dir / ("smoke_policy.json" if args.smoke_test else "policy.json")
    header_path = save_dir / ("smoke_policy.h" if args.smoke_test else "policy.h")
    export_policy_json(model, json_path)
    export_policy_c_header(model, header_path)

    # Quick deterministic rollout sanity check (1 episode)
    eval_env = Rx238ResidualWalkEnv(max_steps=200, randomize_command=False, seed=args.seed + 123)
    obs, _ = eval_env.reset()
    ep_r = 0.0
    for _ in range(200):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _info = eval_env.step(action)
        ep_r += float(r)
        if term or trunc:
            break
    eval_env.close()

    print("-" * 72)
    print(f"Training done in {elapsed:.1f}s ({total_timesteps/max(elapsed,1e-6):.0f} steps/s)")
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved policy JSON: {json_path}")
    print(f"Saved policy C header: {header_path}")
    print(f"Sanity rollout return: {ep_r:.2f}")
    print("-" * 72)
    env.close()


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    main()

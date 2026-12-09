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
from gymnasium import spaces

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from features.simulation.environments.rx238_residual_env import (
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    OBS_DIM,
    N_LEG,
    RESIDUAL_SCALE,
    Rx238ResidualWalkEnv,
)
from features.simulation.rx238_sim import quat_to_euler


class _AsymmetricObservationExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, features_dim: int = CRITIC_OBS_DIM):
        super().__init__(observation_space, features_dim)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return observations["critic"]


class AsymmetricActorCriticPolicy(MultiInputActorCriticPolicy):
    """Train the critic with privileged simulator velocity; deploy the actor without it."""

    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = _AsymmetricObservationExtractor
        kwargs["features_extractor_kwargs"] = {"features_dim": CRITIC_OBS_DIM}
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def extract_features(
        self,
        obs: dict[str, torch.Tensor],
        features_extractor: BaseFeaturesExtractor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del features_extractor
        policy_obs = obs["policy"]
        critic_obs = obs["critic"]
        padding = torch.zeros(
            (policy_obs.shape[0], CRITIC_OBS_DIM - ACTOR_OBS_DIM),
            dtype=policy_obs.dtype,
            device=policy_obs.device,
        )
        return torch.cat([policy_obs, padding], dim=1), critic_obs

    def predict_values(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        _, critic_features = self.extract_features(obs)
        latent_vf = self.mlp_extractor.forward_critic(critic_features)
        return self.value_net(latent_vf)

    def get_distribution(self, obs: dict[str, torch.Tensor]):
        actor_features, _ = self.extract_features(obs)
        latent_pi = self.mlp_extractor.forward_actor(actor_features)
        return self._get_action_dist_from_latent(latent_pi)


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
            curriculum_level=0.0,
        )
        env = Monitor(env)
        return env
    return _init


class CurriculumCallback(BaseCallback):
    def __init__(self, ramp_steps: int, verbose: int = 1):
        super().__init__(verbose)
        self.ramp_steps = max(1, int(ramp_steps))
        self._level = -1.0

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_curriculum_level", 0.0)
        self._level = 0.0
        if self.verbose:
            print("[curriculum] level=0.00")

    def _on_step(self) -> bool:
        level = min(1.0, self.num_timesteps / self.ramp_steps)
        if level - self._level >= 0.05 - 1e-9 or (level >= 1.0 and self._level < 1.0):
            self.training_env.env_method("set_curriculum_level", level)
            self._level = level
            if self.verbose:
                print(f"[curriculum] step={self.num_timesteps} level={level:.2f}")
        return True


class FixedSeedEvalCallback(BaseCallback):
    def __init__(
        self,
        save_dir: Path,
        eval_freq: int,
        eval_episodes: int,
        max_steps: int,
        seed: int,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.save_dir = Path(save_dir)
        self.eval_freq = max(1, int(eval_freq))
        self.eval_episodes = max(1, int(eval_episodes))
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.best_score = -float("inf")
        self.best_model_path = self.save_dir / "best_model.zip"
        self.best_metrics_path = self.save_dir / "best_metrics.json"
        self.has_best_model = False

    def _run_episode(self, policy, seed: int, curriculum_level: float) -> dict:
        env = Rx238ResidualWalkEnv(
            max_steps=self.max_steps,
            command=(0.10, 0.0, 0.0),
            randomize_command=False,
            seed=seed,
            curriculum_level=curriculum_level,
        )
        try:
            obs, _ = env.reset(seed=seed)
            start_x = float(env.sim.data.qpos[0])
            total_reward = 0.0
            max_tilt = 0.0
            terminated = truncated = False
            steps = 0
            while not (terminated or truncated):
                if policy is None:
                    action = np.zeros(N_LEG, dtype=np.float32)
                else:
                    action, _ = policy.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                roll, pitch, _ = np.degrees(quat_to_euler(env.sim.data.qpos[3:7]))
                max_tilt = max(max_tilt, abs(float(roll)), abs(float(pitch)))
                total_reward += float(reward)
                steps += 1
            return {
                "steps": steps,
                "fell": bool(terminated),
                "dx_m": float(env.sim.data.qpos[0] - start_x),
                "return": total_reward,
                "max_tilt_deg": max_tilt,
            }
        finally:
            env.close()

    def _evaluate_condition(self, name: str, curriculum_level: float) -> dict:
        policy_results = []
        baseline_results = []
        for offset in range(self.eval_episodes):
            seed = self.seed + offset
            baseline_results.append(self._run_episode(None, seed, curriculum_level))
            policy_results.append(self._run_episode(self.model, seed, curriculum_level))

        def summarize(results: list[dict]) -> dict:
            return {
                "mean_steps": float(np.mean([row["steps"] for row in results])),
                "fall_rate": float(np.mean([row["fell"] for row in results])),
                "mean_dx_m": float(np.mean([row["dx_m"] for row in results])),
                "mean_return": float(np.mean([row["return"] for row in results])),
                "mean_max_tilt_deg": float(np.mean([row["max_tilt_deg"] for row in results])),
            }

        result = {
            "baseline": summarize(baseline_results),
            "policy": summarize(policy_results),
        }
        if self.verbose:
            policy = result["policy"]
            baseline = result["baseline"]
            print(
                f"[eval:{name}] policy steps={policy['mean_steps']:.0f}/{self.max_steps} "
                f"falls={policy['fall_rate']:.0%} dx={policy['mean_dx_m']:+.3f}m "
                f"return={policy['mean_return']:.1f}; "
                f"base steps={baseline['mean_steps']:.0f} "
                f"falls={baseline['fall_rate']:.0%} dx={baseline['mean_dx_m']:+.3f}m"
            )
        return result

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        results = {
            "nominal": self._evaluate_condition("nominal", 0.0),
            "stress": self._evaluate_condition("stress", 1.0),
        }
        nominal = results["nominal"]["policy"]
        stress = results["stress"]["policy"]
        score = 0.5 * (
            nominal["mean_steps"] + stress["mean_steps"]
            + 250.0 * (nominal["mean_dx_m"] + stress["mean_dx_m"])
        )
        baseline_nominal = results["nominal"]["baseline"]
        baseline_stress = results["stress"]["baseline"]
        baseline_score = 0.5 * (
            baseline_nominal["mean_steps"] + baseline_stress["mean_steps"]
            + 250.0 * (baseline_nominal["mean_dx_m"] + baseline_stress["mean_dx_m"])
        )
        beats_baseline = score > baseline_score
        self.logger.record("eval/nominal_survival", nominal["mean_steps"])
        self.logger.record("eval/nominal_fall_rate", nominal["fall_rate"])
        self.logger.record("eval/nominal_dx_m", nominal["mean_dx_m"])
        self.logger.record("eval/stress_survival", stress["mean_steps"])
        self.logger.record("eval/stress_fall_rate", stress["fall_rate"])
        self.logger.record("eval/stress_dx_m", stress["mean_dx_m"])
        self.logger.record("eval/selection_score", score)
        self.logger.record("eval/baseline_score", baseline_score)
        self.logger.record("eval/beats_baseline", float(beats_baseline))

        history_path = self.save_dir / "eval_history.jsonl"
        with history_path.open("a", encoding="utf-8") as history_file:
            history_file.write(json.dumps({
                "timesteps": self.num_timesteps,
                "selection_score": score,
                "baseline_score": baseline_score,
                "beats_baseline": beats_baseline,
                "conditions": results,
            }) + "\n")

        if beats_baseline and score > self.best_score:
            self.best_score = score
            self.has_best_model = True
            self.model.save(str(self.best_model_path))
            self.best_metrics_path.write_text(
                json.dumps(
                    {
                        "timesteps": self.num_timesteps,
                        "selection_score": score,
                        "baseline_score": baseline_score,
                        "conditions": results,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if self.verbose:
                print(f"[eval] new best score={score:.2f}; saved {self.best_model_path}")
        elif self.verbose and not beats_baseline:
            print(f"[eval] policy score={score:.2f} did not beat baseline={baseline_score:.2f}")
        self.logger.dump(self.num_timesteps)
        return True


def _init_residual_actor(
    model: PPO,
    weight_scale: float = 0.01,
    log_std_init: float = -2.0,
) -> None:
    """Start PPO at the nominal gait baseline (i.e. ~zero residual).

    SB3 initializes the actor head with orthogonal weights, which immediately
    emits a random residual and perturbs the hand-tuned CPG gait. Scaling the
    output layer by 0.01 and zeroing its bias makes the deterministic policy
    start at zero residual, so the first rollouts reproduce Baseline behavior.
    A small log_std keeps exploration gentle around that operating point.
    """
    policy = model.policy
    with torch.no_grad():
        action_net = getattr(policy, "action_net", None)
        if isinstance(action_net, nn.Linear):
            action_net.weight.mul_(weight_scale)
            action_net.bias.zero_()
        log_std = getattr(policy, "log_std", None)
        if log_std is not None:
            log_std.fill_(log_std_init)


def build_model(
    env,
    learning_rate: float = 1e-4,
    n_steps: int = 1024,
    batch_size: int = 256,
    device: str = "auto",
):
    policy_kwargs = dict(
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
        activation_fn=nn.Tanh,
    )
    model = PPO(
        policy=AsymmetricActorCriticPolicy,
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=0,
        policy_kwargs=policy_kwargs,
        device=device,
    )
    _init_residual_actor(model)
    return model


def _extract_mlp_policy(model: PPO) -> dict:
    """Extract the deployable actor MLP, excluding privileged critic inputs."""
    policy = model.policy
    layers = []
    actor_input_trimmed = False
    for mod in policy.mlp_extractor.policy_net:
        if isinstance(mod, nn.Linear):
            weight = mod.weight.detach()
            if not actor_input_trimmed:
                if mod.in_features != CRITIC_OBS_DIM:
                    raise ValueError(f"Unexpected actor input dimension: {mod.in_features}")
                weight = weight[:, :ACTOR_OBS_DIM]
                actor_input_trimmed = True
            layers.append(
                {
                    "type": "linear",
                    "weight": weight.cpu().numpy().tolist(),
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

    if not actor_input_trimmed:
        raise ValueError("Actor policy has no linear input layer")
    act_dim = int(policy.action_space.shape[0])
    return {
        "format": "rx238_asymmetric_residual_ppo_mlp_v2",
        "obs_dim": ACTOR_OBS_DIM,
        "critic_obs_dim": CRITIC_OBS_DIM,
        "action_dim": act_dim,
        "residual_scale_rad": RESIDUAL_SCALE,
        "activation": "tanh",
        "hidden_sizes": [64, 64],
        "layers": layers,
        "log_std": log_std,
        "note": "Actor uses only the 41 deployable policy observations. The critic's final 3 simulator-velocity inputs are excluded. For deterministic inference, use the action mean, clip to [-1,1], then multiply by residual_scale_rad.",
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
    lines.append("// Auto-exported RX238 asymmetric residual PPO actor (MLP 64-64, tanh)")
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
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--eval-freq", type=int, default=25000, help="Timesteps between fixed-seed evaluations")
    p.add_argument("--eval-episodes", type=int, default=3, help="Fixed seeds per evaluation condition")
    p.add_argument("--curriculum-fraction", type=float, default=0.5, help="Fraction of training used to ramp disturbances")
    return p.parse_args()


def main():
    args = parse_args()
    if args.eval_freq <= 0 or args.eval_episodes <= 0:
        raise ValueError("--eval-freq and --eval-episodes must be positive")
    if not 0.0 < args.curriculum_fraction <= 1.0:
        raise ValueError("--curriculum-fraction must be in (0, 1]")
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
    print(
        f"  actor_obs_dim={ACTOR_OBS_DIM}  critic_obs_dim={OBS_DIM}  "
        f"action_dim={N_LEG}  residual_scale={RESIDUAL_SCALE} rad"
    )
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

    callbacks = [CurriculumCallback(ramp_steps=max(1, int(total_timesteps * args.curriculum_fraction)))]
    evaluation_callback = None
    if args.smoke_test:
        callbacks.append(SmokeTestCallback(target_steps=total_timesteps))
    else:
        # No per-checkpoint zips: only best_model.zip + final_model.zip are
        # written (plus eval_history.jsonl / best_metrics.json / policy.*).
        evaluation_callback = FixedSeedEvalCallback(
            save_dir=save_dir,
            eval_freq=max(args.eval_freq // max(1, n_envs), 1),
            eval_episodes=args.eval_episodes,
            max_steps=min(args.max_steps, 500),
            seed=args.seed + 10000,
        )
        callbacks.append(evaluation_callback)

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0

    ckpt_path = save_dir / ("smoke_model.zip" if args.smoke_test else "final_model.zip")
    selected_model = model
    if evaluation_callback is not None and evaluation_callback.has_best_model:
        selected_model = PPO.load(str(evaluation_callback.best_model_path), device=args.device)
    elif evaluation_callback is not None:
        print("[warning] no evaluated checkpoint beat the zero-residual baseline")
    selected_model.save(str(ckpt_path))

    json_path = save_dir / ("smoke_policy.json" if args.smoke_test else "policy.json")
    header_path = save_dir / ("smoke_policy.h" if args.smoke_test else "policy.h")
    export_policy_json(selected_model, json_path)
    export_policy_c_header(selected_model, header_path)

    # Quick deterministic rollout sanity check (1 episode)
    eval_env = Rx238ResidualWalkEnv(
        max_steps=200,
        randomize_command=False,
        seed=args.seed + 123,
        curriculum_level=1.0,
    )
    obs, _ = eval_env.reset()
    ep_r = 0.0
    for _ in range(200):
        action, _ = selected_model.predict(obs, deterministic=True)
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

"""Demo chạy RX238 Residual PPO (v9) trong môi trường mô phỏng MuJoCo.

Cách dùng:
  # 1. Xem trực tiếp cửa sổ 3D MuJoCo (máy Windows/Linux có màn hình, VD máy Xeon/4060):
  python features/simulation/demo_residual_v9.py --viewer

  # 2. So sánh Baseline (tắt RL) vs v9 (bật RL) dưới điều kiện stress:
  python features/simulation/demo_residual_v9.py --viewer --stress
  python features/simulation/demo_residual_v9.py --viewer --stress --no-rl

  # 3. Chạy headless (WSL không màn hình) + in bảng chỉ số từng giây:
  python features/simulation/demo_residual_v9.py --steps 500 --stress
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from features.simulation.environments.rx238_residual_env import Rx238ResidualWalkEnv
from features.simulation.rx238_sim import quat_to_euler


def parse_args():
    p = argparse.ArgumentParser(description="Demo RX238 v9 walking in MuJoCo")
    p.add_argument(
        "--model",
        type=str,
        default="models/checkpoints_rx238_residual_v9/best_model.zip",
        help="Path to SB3 PPO .zip checkpoint",
    )
    p.add_argument("--steps", type=int, default=500, help="Number of 50Hz steps (500 = 10s)")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier when --viewer/--realtime is set (e.g. 0.25 = 4x slower)")
    p.add_argument("--seed", type=int, default=10000, help="Evaluation seed")
    p.add_argument("--stress", action="store_true", help="Enable full DR + lateral pushes (curriculum=1.0)")
    p.add_argument("--no-rl", action="store_true", help="Run zero-residual CPG Baseline only")
    p.add_argument("--viewer", action="store_true", help="Open interactive 3D MuJoCo viewer")
    p.add_argument("--realtime", action="store_true", help="Sleep to match 50Hz real time (auto-on with --viewer)")
    return p.parse_args()


def main():
    args = parse_args()
    policy = None
    if not args.no_rl:
        from stable_baselines3 import PPO

        model_path = Path(args.model)
        if not model_path.is_file():
            fallback = model_path.parent / "final_model.zip"
            if fallback.is_file():
                model_path = fallback
            else:
                raise FileNotFoundError(f"Khong tim thay checkpoint: {model_path}")
        try:
            policy = PPO.load(str(model_path), device="cpu")
        except TypeError:
            from features.simulation.train_residual_ppo import AsymmetricActorCriticPolicy

            policy = PPO.load(
                str(model_path),
                device="cpu",
                custom_objects={
                    "policy_class": AsymmetricActorCriticPolicy,
                    "lr_schedule": lambda _: 3e-4,
                    "clip_range": lambda _: 0.2,
                },
            )
        print(f"[demo] Loaded RL policy: {model_path}")
    else:
        print("[demo] Mode: CPG Baseline ONLY (--no-rl)")

    lvl = 1.0 if args.stress else 0.0
    env = Rx238ResidualWalkEnv(
        max_steps=args.steps,
        randomize_command=False,
        curriculum_level=lvl,
        seed=args.seed,
    )
    obs, _ = env.reset(seed=args.seed)
    start_x = float(env.sim.data.qpos[0])
    start_y = float(env.sim.data.qpos[1])
    dt = env.sim.control_dt

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(env.sim.model, env.sim.data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = mujoco.mj_name2id(env.sim.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        viewer.cam.distance = 0.85
        viewer.cam.azimuth = 128.0
        viewer.cam.elevation = -16.0

    realtime = args.realtime or args.viewer
    total_r = 0.0
    max_roll = 0.0
    max_pitch = 0.0
    fell = False
    steps_done = 0

    print(f"[demo] Running {args.steps} steps ({args.steps * dt:.1f}s @ 50Hz) | stress={args.stress} | seed={args.seed}")
    try:
        for k in range(args.steps):
            t0 = time.perf_counter()
            if viewer is not None and not viewer.is_running():
                break

            if policy is None:
                action = np.zeros(10, dtype=np.float32)
            else:
                action, _ = policy.predict(obs, deterministic=True)

            obs, r, term, trunc, info = env.step(action)
            total_r += float(r)
            steps_done = k + 1

            dx = float(env.sim.data.qpos[0]) - start_x
            dy = float(env.sim.data.qpos[1]) - start_y
            e = quat_to_euler(env.sim.data.qpos[3:7])
            rd, pd = math.degrees(float(e[0])), math.degrees(float(e[1]))
            max_roll = max(max_roll, abs(rd))
            max_pitch = max(max_pitch, abs(pd))

            if viewer is not None:
                viewer.sync()

            if steps_done % 50 == 0 or steps_done == 1:
                c = info.get("contacts", [0, 0])
                print(
                    f"  t={steps_done*dt:4.1f}s | dx={dx:+.3f}m dy={dy:+.3f}m | "
                    f"roll={rd:+5.1f} pitch={pd:+5.1f} | contact L/R={int(c[0])}/{int(c[1])}"
                )

            if realtime:
                step_dt = dt / max(1e-3, float(args.speed))
                sleep_s = step_dt - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)

            if term or trunc:
                fell = bool(term)
                break
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    dx_end = float(env.sim.data.qpos[0]) - start_x
    print("-" * 68)
    print(
        f"[DONE] steps={steps_done}/{args.steps} | fell={'YES' if fell else 'NO'} | "
        f"dx={dx_end:+.3f}m | max|roll|={max_roll:.1f}deg | max|pitch|={max_pitch:.1f}deg | return={total_r:.1f}"
    )
    print("-" * 68)


if __name__ == "__main__":
    main()

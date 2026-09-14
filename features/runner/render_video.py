"""Render robot walking video from simulation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import mujoco
from stable_baselines3 import PPO
from features.simulation.environments.otto_env import OttoHumanoidEnv

WIDTH, HEIGHT = 640, 480
FPS = 30
EPISODES = 3
MAX_STEPS = 600
OUTPUT = "robot_walk_video.mp4"


def render_episode(model, video_frames):
    env = OttoHumanoidEnv(render=False)
    obs, _ = env.reset()

    renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.25]
    cam.distance = 1.2
    cam.azimuth = 90
    cam.elevation = -15

    total_reward = 0
    for step in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        renderer.update_scene(env.data, cam)
        frame = renderer.render()
        video_frames.append(frame.copy())

        if terminated or truncated:
            break

    env.close()
    renderer.close()
    return total_reward, step + 1, info


def main():
    import importlib
    try:
        import imageio
        use_imageio = True
    except ImportError:
        use_imageio = False

    import cv2

    # Find best model
    model_path = None
    for p in ["models/checkpoints/best_model.zip",
              "models/checkpoints_v2/best_model.zip",
              "models/checkpoints_mc/best_model.zip",
              "models/checkpoints/final_model.zip"]:
        if Path(p).exists():
            model_path = p
            break

    if model_path is None:
        print("No trained model found! Using random policy.")
        model = None
    else:
        print(f"Loading model: {model_path}")
        model = PPO.load(model_path)

    video_frames = []
    for ep in range(EPISODES):
        print(f"Rendering episode {ep+1}/{EPISODES}...")
        if model:
            rew, steps, info = render_episode(model, video_frames)
        else:
            env = OttoHumanoidEnv(render=False)
            obs, _ = env.reset()
            renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [0.0, 0.0, 0.25]
            cam.distance = 1.2
            cam.azimuth = 90
            cam.elevation = -15
            rew = 0
            for step in range(MAX_STEPS):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                rew += reward
                renderer.update_scene(env.data, cam)
                frame = renderer.render()
                video_frames.append(frame.copy())
                if terminated or truncated:
                    break
            steps = step + 1
            env.close()
            renderer.close()

        fwd = info.get('forward_dist', info.get('x_pos', 0))
        print(f"  Episode {ep+1}: {steps} steps, reward={rew:.1f}, forward={fwd:.3f}m")

    # Add pause frames between episodes
    pause_frames = []
    if video_frames:
        blank = np.zeros_like(video_frames[0])
        for _ in range(FPS):
            pause_frames.append(blank.copy())

    # Interleave
    final_frames = []
    for i, ep_start in enumerate(range(0, len(video_frames), MAX_STEPS)):
        ep_end = min(ep_start + MAX_STEPS, len(video_frames))
        final_frames.extend(video_frames[ep_start:ep_end])
        if i < EPISODES - 1:
            final_frames.extend(pause_frames)

    print(f"\nTotal frames: {len(final_frames)}")
    print(f"Duration: {len(final_frames)/FPS:.1f}s")

    # Write video with OpenCV
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT, fourcc, FPS, (WIDTH, HEIGHT))

    for frame in final_frames:
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(bgr)

    out.release()
    print(f"Video saved: {OUTPUT}")

    # Also save with imageio for better compression
    try:
        import imageio
        OUTPUT_GIF = "robot_walk_video.gif"
        imageio.mimsave(OUTPUT_GIF, final_frames[:300], fps=FPS, loop=0)
        print(f"GIF saved: {OUTPUT_GIF} (first {min(300, len(final_frames))} frames)")
    except Exception as e:
        print(f"GIF save failed: {e}")


if __name__ == "__main__":
    main()

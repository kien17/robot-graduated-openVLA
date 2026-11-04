"""Sinh du lieu smoke-test P0 tu sim RX238 (render 8 frame + annotations.json).

Chay:
    python features/simulation/make_p0_data.py

Ket qua trong data/p0_rx238/:
    frames/frame_0.jpg ... frame_7.jpg
    clip.mp4
    annotations.json   (50 record, dung dinh dang LazyVLNCEDataset)
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from features.simulation.rx238_sim import Rx238Sim

DEFAULT_OUT = REPO_ROOT / "data" / "p0_rx238"
NUM_FRAMES = 8

INSTRUCTIONS = [
    "Move forward 50 cm.",
    "Turn left 30 degrees.",
    "Turn right 15 degrees.",
    "Walk forward 75 cm and stop.",
    "Stop here.",
]

ANSWERS = [
    "The next action is move forward 50 cm.",
    "The next action is turn left 30 degree.",
    "The next action is turn right 15 degree.",
    "The next action is move forward 75 cm.",
    "The next action is stop.",
]


def render_frames(out_dir: Path) -> None:
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    sim = Rx238Sim()
    try:
        sim.go_home(settle_steps=200)
        images = []
        for i in range(NUM_FRAMES):
            images.append(sim.get_image())
            yaw_deg = -20.0 + 40.0 * i / (NUM_FRAMES - 1)
            sim.set_target({"neck_yaw": np.deg2rad(yaw_deg)})
            sim.step()
    finally:
        sim.close()

    for i, img in enumerate(images):
        ok = cv2.imwrite(str(frames_dir / f"frame_{i}.jpg"), img[:, :, ::-1])
        if not ok:
            raise RuntimeError(f"Khong ghi duoc frame_{i}.jpg")

    h, w = images[0].shape[:2]
    writer = cv2.VideoWriter(
        str(out_dir / "clip.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        2.0,
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError("Khong mo duoc VideoWriter mp4v")
    for img in images:
        writer.write(img[:, :, ::-1])
    writer.release()


def write_annotations(out_dir: Path, num_clips: int) -> None:
    frame_paths = [f"frames/frame_{i}.jpg" for i in range(NUM_FRAMES)]
    records = []
    for i in range(num_clips):
        records.append(
            {
                "video_id": f"p0_{i:03d}",
                "frames": list(frame_paths),
                "q": INSTRUCTIONS[i % len(INSTRUCTIONS)],
                "a": ANSWERS[i % len(ANSWERS)],
            }
        )
    path = out_dir / "annotations.json"
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--clips", type=int, default=50)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    render_frames(args.out)
    write_annotations(args.out, args.clips)
    print(f"OK: {args.out} ({args.clips} records, {NUM_FRAMES} frames)")


if __name__ == "__main__":
    main()

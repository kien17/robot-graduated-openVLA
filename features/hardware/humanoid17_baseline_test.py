"""Supervised, short-duration baseline gait test for Humanoid17."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from aiohttp import WSMsgType


REPO_ROOT = Path(__file__).resolve().parents[2]
JOINTS_PATH = REPO_ROOT / "features" / "configs" / "robot17_joints.json"
WALK_COMMAND = {"type": "walk", "vx": 0.10, "vy": 0.0, "wz": 0.0}
STOP_COMMAND = {"type": "stop_walk"}
STATUS_TIMEOUT_S = 5.0
SENSOR_TIMEOUT_S = 1.0
WATCHDOG_REFRESH_S = 1.0
MAX_TEST_DURATION_S = 5.0
MAX_TILT_LIMIT_DEG = 25.0


class SafetyCheckError(RuntimeError):
    pass


class JsonlRecorder:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def write(self, event: str, data: dict[str, Any]) -> None:
        self._file.write(
            json.dumps(
                {"timestamp": time.time(), "event": event, "data": data},
                separators=(",", ":"),
            )
            + "\n"
        )
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def expected_joint_names(path: Path = JOINTS_PATH) -> list[str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    names = [joint["name"] for joint in config.get("joints", [])]
    if config.get("dof") != 17 or len(names) != 17:
        raise ValueError(f"Expected 17 joints in {path}")
    return names


def validate_config_response(message: dict[str, Any], names: list[str]) -> None:
    joints = message.get("joints")
    actual_names = [joint.get("name") for joint in joints] if isinstance(joints, list) else []
    if message.get("dof") != 17 or actual_names != names:
        raise SafetyCheckError(
            "Humanoid17 joint metadata does not match robot17_joints.json; refusing to move."
        )


def validate_tilt(sensor: dict[str, Any], max_tilt_deg: float) -> tuple[float, float]:
    imu = sensor.get("imu")
    if not isinstance(imu, dict):
        raise SafetyCheckError("Sensor message has no IMU data.")
    try:
        roll = float(imu["roll"])
        pitch = float(imu["pitch"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SafetyCheckError("IMU roll/pitch is missing or invalid.") from exc
    if not math.isfinite(roll) or not math.isfinite(pitch):
        raise SafetyCheckError("IMU roll/pitch is not finite.")
    roll_deg, pitch_deg = math.degrees(roll), math.degrees(pitch)
    if max(abs(roll_deg), abs(pitch_deg)) >= max_tilt_deg:
        raise SafetyCheckError(
            f"Tilt limit reached: roll={roll_deg:.1f}°, pitch={pitch_deg:.1f}°."
        )
    return roll_deg, pitch_deg


def validate_cli_args(args: argparse.Namespace) -> None:
    if not math.isfinite(args.duration_sec) or not 0.5 <= args.duration_sec <= MAX_TEST_DURATION_S:
        raise ValueError(f"--duration-sec must be between 0.5 and {MAX_TEST_DURATION_S:g}")
    if not math.isfinite(args.max_tilt_deg) or not 5.0 <= args.max_tilt_deg <= MAX_TILT_LIMIT_DEG:
        raise ValueError(f"--max-tilt-deg must be between 5 and {MAX_TILT_LIMIT_DEG:g}")

    confirmations = (
        args.confirm_tether,
        args.confirm_independent_cutoff,
        args.confirm_channel_order,
    )
    if args.arm and not all(confirmations):
        raise ValueError(
            "--arm requires --confirm-tether, --confirm-independent-cutoff, "
            "and --confirm-channel-order"
        )
    if not args.arm and any(confirmations):
        raise ValueError("Hardware confirmations are only valid together with --arm")

    url = urlsplit(args.hub_url)
    if url.scheme not in {"ws", "wss"} or url.path != "/ws/web" or url.username or url.password:
        raise ValueError("--hub-url must be a ws(s) URL ending in /ws/web")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Short, supervised Humanoid17 baseline gait test; PPO is not used."
    )
    parser.add_argument("--hub-url", default="ws://127.0.0.1:8080/ws/web")
    parser.add_argument("--duration-sec", type=float, default=3.0)
    parser.add_argument("--max-tilt-deg", type=float, default=20.0)
    parser.add_argument("--arm", action="store_true", help="Allow the bounded walk command")
    parser.add_argument("--confirm-tether", action="store_true")
    parser.add_argument("--confirm-independent-cutoff", action="store_true")
    parser.add_argument("--confirm-channel-order", action="store_true")
    parser.add_argument("--log", type=Path, default=None, help="Optional JSONL telemetry log")
    return parser


async def receive_json(ws: aiohttp.ClientWebSocketResponse, timeout: float) -> dict[str, Any] | None:
    try:
        message = await ws.receive(timeout=timeout)
    except asyncio.TimeoutError:
        return None
    if message.type == WSMsgType.TEXT:
        data = json.loads(message.data)
        if not isinstance(data, dict):
            raise SafetyCheckError("Hub sent a non-object JSON message.")
        return data
    if message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}:
        raise ConnectionError("Hub WebSocket closed.")
    return None


async def wait_for_preflight(
    ws: aiohttp.ClientWebSocketResponse,
    recorder: JsonlRecorder,
    names: list[str],
    max_tilt_deg: float,
) -> tuple[dict[str, Any], float]:
    await ws.send_json({"type": "config"})
    deadline = time.monotonic() + STATUS_TIMEOUT_S
    status: dict[str, Any] | None = None
    config_ok = False
    latest_sensor: dict[str, Any] | None = None
    sensor_received_at = 0.0

    while time.monotonic() < deadline:
        message = await receive_json(ws, min(0.25, deadline - time.monotonic()))
        if message is None:
            continue
        recorder.write("hub_message", message)
        msg_type = message.get("type")
        if msg_type == "error":
            raise SafetyCheckError(f"Robot rejected a preflight command: {message}")
        if msg_type == "config_resp":
            validate_config_response(message, names)
            config_ok = True
        elif msg_type == "status":
            status = message
            state = status.get("state")
            if state not in {"ready", "stopped"} or status.get("hub_connected") is False:
                raise SafetyCheckError(f"Robot is not idle and ready: {status}")
        elif msg_type == "sensor":
            latest_sensor = message
            sensor_received_at = time.monotonic()
            if message.get("gait_active") is not False:
                raise SafetyCheckError("Robot gait is active or sensor status is missing.")
            validate_tilt(message, max_tilt_deg)

        if status is not None and config_ok and latest_sensor is not None:
            if time.monotonic() - sensor_received_at > SENSOR_TIMEOUT_S:
                raise SafetyCheckError("Robot sensor telemetry is stale.")
            return latest_sensor, sensor_received_at

    raise TimeoutError("Timed out waiting for ready status, sensor data, and joint configuration.")


async def monitor_walk(
    ws: aiohttp.ClientWebSocketResponse,
    recorder: JsonlRecorder,
    sensor: dict[str, Any],
    sensor_received_at: float,
    duration_sec: float,
    max_tilt_deg: float,
) -> tuple[dict[str, Any], float]:
    start = time.monotonic()
    stop_at = start + duration_sec
    refresh_at = start + WATCHDOG_REFRESH_S
    last_status: dict[str, Any] | None = None

    while time.monotonic() < stop_at:
        now = time.monotonic()
        if now - sensor_received_at > SENSOR_TIMEOUT_S:
            raise SafetyCheckError("Sensor telemetry became stale during the walk.")
        validate_tilt(sensor, max_tilt_deg)
        if last_status is not None and last_status.get("state") in {"offline", "error", "homing"}:
            raise SafetyCheckError(f"Robot entered an unsafe state: {last_status}")
        if now >= refresh_at:
            await ws.send_json(WALK_COMMAND)
            recorder.write("command", WALK_COMMAND)
            refresh_at = now + WATCHDOG_REFRESH_S

        message = await receive_json(ws, min(0.1, max(0.0, stop_at - now)))
        if message is None:
            continue
        recorder.write("hub_message", message)
        msg_type = message.get("type")
        if msg_type == "sensor":
            sensor = message
            sensor_received_at = time.monotonic()
            validate_tilt(sensor, max_tilt_deg)
        elif msg_type == "status":
            last_status = message
        elif msg_type == "error":
            raise SafetyCheckError(f"Robot reported an error: {message}")

    return sensor, sensor_received_at


async def stop_and_confirm(
    ws: aiohttp.ClientWebSocketResponse,
    recorder: JsonlRecorder,
) -> bool:
    await ws.send_json(STOP_COMMAND)
    recorder.write("command", STOP_COMMAND)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        message = await receive_json(ws, min(0.25, deadline - time.monotonic()))
        if message is None:
            continue
        recorder.write("hub_message", message)
        if message.get("type") == "sensor" and message.get("gait_active") is False:
            return True
        if message.get("type") == "error":
            raise SafetyCheckError(f"Robot rejected stop_walk: {message}")
    return False


async def run_test(args: argparse.Namespace) -> None:
    names = expected_joint_names()
    log_path = args.log or (
        REPO_ROOT
        / "logs"
        / "robot_tests"
        / f"humanoid17_baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    recorder = JsonlRecorder(log_path)
    try:
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(args.hub_url, heartbeat=15) as ws:
                print(f"Connected to hub: {args.hub_url}")
                sensor, _ = await wait_for_preflight(ws, recorder, names, args.max_tilt_deg)
                roll_deg, pitch_deg = validate_tilt(sensor, args.max_tilt_deg)
                print(
                    f"Preflight passed: Humanoid17, 17-joint order verified, "
                    f"gait idle, roll={roll_deg:.1f}°, pitch={pitch_deg:.1f}°."
                )
                print(f"Telemetry log: {log_path}")

                if not args.arm:
                    print("Dry run only: no movement command was sent.")
                    return

                if not sys.stdin.isatty():
                    raise SafetyCheckError("Armed test requires an interactive terminal.")
                phrase = input(
                    "Confirm tether, independent servo power cutoff, and clear test area. "
                    "Type START WALK TEST: "
                ).strip()
                if phrase != "START WALK TEST":
                    raise SafetyCheckError("Operator confirmation did not match; no walk command sent.")

                sensor, sensor_received_at = await wait_for_preflight(
                    ws, recorder, names, args.max_tilt_deg
                )
                stopped = False
                try:
                    await ws.send_json(WALK_COMMAND)
                    recorder.write("command", WALK_COMMAND)
                    print(
                        f"Started baseline walk at vx=0.10 for at most {args.duration_sec:.1f}s; "
                        "PPO is disabled."
                    )
                    await monitor_walk(
                        ws,
                        recorder,
                        sensor,
                        sensor_received_at,
                        args.duration_sec,
                        args.max_tilt_deg,
                    )
                finally:
                    stopped = await stop_and_confirm(ws, recorder)
                if not stopped:
                    raise SafetyCheckError(
                        "No stopped gait telemetry received within 3 seconds; "
                        "use the independent servo power cutoff."
                    )
                print("Baseline walk stopped and gait-inactive telemetry confirmed.")
    finally:
        recorder.close()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_cli_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.arm:
        print(
            "SAFETY: This runs the Humanoid17 baseline gait only, not the PPO policy. "
            "Keep the robot tethered and the independent servo power cutoff within reach."
        )
    asyncio.run(run_test(args))


if __name__ == "__main__":
    main()

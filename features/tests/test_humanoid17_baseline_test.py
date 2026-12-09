import argparse
import asyncio
import json

import pytest
from aiohttp import web

from features.hardware.humanoid17_baseline_test import (
    JOINTS_PATH,
    SafetyCheckError,
    build_parser,
    expected_joint_names,
    run_test,
    validate_cli_args,
    validate_config_response,
    validate_tilt,
)


def test_humanoid17_config_preflight_checks_exact_joint_order():
    config = json.loads(JOINTS_PATH.read_text(encoding="utf-8"))
    names = expected_joint_names()

    validate_config_response(config, names)

    swapped = dict(config)
    swapped["joints"] = list(config["joints"])
    swapped["joints"][0], swapped["joints"][1] = swapped["joints"][1], swapped["joints"][0]
    with pytest.raises(SafetyCheckError, match="joint metadata"):
        validate_config_response(swapped, names)


def test_tilt_preflight_rejects_invalid_or_excessive_tilt():
    assert validate_tilt({"imu": {"roll": 0.1, "pitch": -0.1}}, 20.0) == pytest.approx(
        (5.7296, -5.7296), abs=0.001
    )
    with pytest.raises(SafetyCheckError, match="Tilt limit"):
        validate_tilt({"imu": {"roll": 0.4, "pitch": 0.0}}, 20.0)
    with pytest.raises(SafetyCheckError, match="not finite"):
        validate_tilt({"imu": {"roll": float("nan"), "pitch": 0.0}}, 20.0)


def test_armed_test_requires_all_hardware_confirmations():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--arm",
            "--confirm-tether",
            "--confirm-independent-cutoff",
            "--confirm-channel-order",
        ]
    )
    validate_cli_args(args)

    args.confirm_channel_order = False
    with pytest.raises(ValueError, match="--confirm-channel-order"):
        validate_cli_args(args)


def test_test_limits_and_websocket_endpoint_are_restricted():
    parser = build_parser()
    args = parser.parse_args([])
    validate_cli_args(args)

    args.duration_sec = 10.0
    with pytest.raises(ValueError, match="duration"):
        validate_cli_args(args)

    args.duration_sec = 3.0
    args.hub_url = "ws://localhost:8080/ws/robot"
    with pytest.raises(ValueError, match="/ws/web"):
        validate_cli_args(args)


def test_dry_run_against_local_hub_never_sends_walk(tmp_path):
    async def run_with_local_hub():
        received_commands = []
        app = web.Application()

        async def websocket_handler(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            async for message in ws:
                command = json.loads(message.data)
                received_commands.append(command)
                if command.get("type") == "config":
                    config = json.loads(JOINTS_PATH.read_text(encoding="utf-8"))
                    config["type"] = "config_resp"
                    await ws.send_json(config)
                    await ws.send_json({"type": "status", "state": "ready", "hub_connected": True})
                    await ws.send_json(
                        {
                            "type": "sensor",
                            "gait_active": False,
                            "imu": {"roll": 0.0, "pitch": 0.0},
                        }
                    )
            return ws

        app.router.add_get("/ws/web", websocket_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        args = build_parser().parse_args(
            [
                "--hub-url",
                f"ws://127.0.0.1:{port}/ws/web",
                "--log",
                str(tmp_path / "dry-run.jsonl"),
            ]
        )
        try:
            await run_test(args)
        finally:
            await runner.cleanup()
        return received_commands

    commands = asyncio.run(run_with_local_hub())
    assert commands == [{"type": "config"}]

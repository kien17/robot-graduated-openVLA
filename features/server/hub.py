"""
Hub — WebSocket hub + web panel cho robot 17DOF.

Router:
  /ws/robot  : ESP32 (bridge) ket noi vao
  /ws/web    : browser (web panel) ket noi vao
  /          : trang web dieu khien (server/web/index.html)

Giao thuc: docs/protocol.md. Joint metadata duoc inject vao web tu
features/configs/robot17_joints.json (nguon duy nhat = features/configs/robot_config.yaml).

Chay:  python features/server/hub.py  [--host 0.0.0.0 --port 8080]
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from aiohttp import web, WSMsgType

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("hub")

SERVER_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVER_DIR.parents[2]
WEB_DIR = SERVER_DIR / "web"
JOINTS_JSON = REPO_ROOT / "features" / "configs" / "robot17_joints.json"

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080


class Hub:
    def __init__(self, joints_meta) -> None:
        self.robots: set = set()
        self.web_clients: set = set()
        self.joints_meta = joints_meta
        self.last_sensor: dict | None = None
        self.last_status: dict | None = None

    # ---- relay helpers ----
    def _broadcast(self, clients, message: dict, exclude=None) -> None:
        data = json.dumps(message, ensure_ascii=False)
        for ws in list(clients):
            if ws is exclude:
                continue
            if ws.closed:
                clients.discard(ws)
                continue
            asyncio.ensure_future(ws.send_str(data))

    def forward_from_web(self, message: dict, exclude=None) -> None:
        self._broadcast(self.robots, message, exclude)

    def forward_from_robot(self, message: dict, exclude=None) -> None:
        self._broadcast(self.web_clients, message, exclude)

    # ---- websocket handler ----
    async def ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=64 * 1024)
        await ws.prepare(request)

        is_robot = request.path.endswith("/robot")
        clients = self.robots if is_robot else self.web_clients
        clients.add(ws)
        log.info("%s connected (%s)", "ROBOT" if is_robot else "WEB", request.remote)

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        log.warning("bad json from %s", request.path)
                        continue
                    self.on_message(data, is_robot, ws)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        finally:
            clients.discard(ws)
            log.info("%s disconnected (%s)", "ROBOT" if is_robot else "WEB", request.remote)
            if is_robot:
                self.forward_from_robot({"type": "status", "state": "offline", "hub_connected": False})
        return ws

    def on_message(self, data: dict, is_robot: bool, ws) -> None:
        msg_type = data.get("type", "?")
        if is_robot:
            if msg_type == "sensor":
                self.last_sensor = data
            elif msg_type == "status":
                self.last_status = data
            self.forward_from_robot(data, exclude=ws)
        else:
            if msg_type == "set_joints":
                n = len(data.get("angles", []))
                log.info("set_joints[%d]", n)
            elif msg_type == "motion":
                log.info("motion: %s", data.get("name"))
            self.forward_from_web(data, exclude=ws)

    # ---- http ----
    async def index(self, request: web.Request) -> web.Response:
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        html = html.replace("__JOINTS_JSON__", json.dumps(self.joints_meta, ensure_ascii=False))
        return web.Response(text=html, content_type="text/html", charset="utf-8")


def build_app() -> web.Application:
    joints_meta = {"dof": 0, "joints": []}
    try:
        with open(JOINTS_JSON, "r", encoding="utf-8") as f:
            joints_meta = json.load(f)
    except FileNotFoundError:
        log.warning("features/configs/robot17_joints.json khong ton tai — chay features/firmware/tools/gen_config.py")

    hub = Hub(joints_meta)
    app = web.Application()
    app["hub"] = hub
    app.router.add_get("/ws/robot", hub.ws_handler)
    app.router.add_get("/ws/web", hub.ws_handler)
    app.router.add_get("/", hub.index)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenVLA humanoid hub")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    host, port = args.host, args.port
    app = build_app()
    log.info("Hub chay tai ws://%s:%d (robot) / ws://%s:%d (web) / http://%s:%d/",
             host, port, host, port, host, port)
    web.run_app(app, host=host, port=port, print=None)


if __name__ == "__main__":
    main()
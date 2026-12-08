"""
Hub — WebSocket hub + web panel + Camera Receiver cho robot 17DOF & ESP32-S3 CAM.

Router:
  /ws/robot       : ESP32 điều khiển khớp (bridge) kết nối vào
  /ws/camera      : ESP32-S3 CAM kết nối vào gửi binary JPEG (hoặc AI client nhận stream)
  /ws/web         : Web browser kết nối vào
  /cam/stream     : HTTP MJPEG stream (xem trực tiếp trên browser / OpenCV)
  /cam/latest.jpg : Lấy 1 ảnh JPEG mới nhất (cho NaVILA / CV pipeline)
  /cam/status     : Trạng thái kết nối camera & FPS
  /               : Trang web điều khiển & xem camera (server/web/index.html)

Giao thức: docs/protocol.md. Joint metadata được inject vào web từ
features/configs/robot17_joints.json (nguồn duy nhất = features/configs/robot_config.yaml).

Chạy:  python features/server/hub.py  [--host 0.0.0.0 --port 8080]
"""

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

from aiohttp import web, WSMsgType

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("hub")

SERVER_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVER_DIR.parents[1]
WEB_DIR = SERVER_DIR / "web"
JOINTS_JSON = REPO_ROOT / "features" / "configs" / "robot17_joints.json"

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080


class Hub:
    def __init__(self, joints_meta) -> None:
        self.robots: set = set()
        self.web_clients: set = set()
        self.camera_publishers: set = set()
        self.camera_subscribers: set = set()
        self.joints_meta = joints_meta
        self.last_sensor: dict | None = None
        self.last_status: dict | None = None

        # Camera frame storage & statistics
        self.last_frame: bytes | None = None
        self.last_frame_ts: float = 0.0
        self.frame_count: int = 0
        self.fps: float = 0.0
        self._fps_frames: int = 0
        self._fps_start_time: float = time.time()
        self.new_frame_event = asyncio.Event()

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

    # ---- robot & web websocket handler ----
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

    # ---- camera websocket handler (/ws/camera) ----
    def update_camera_frame(self, frame_bytes: bytes) -> None:
        """Cập nhật frame ảnh JPEG mới nhất và tính toán FPS."""
        now = time.time()
        self.last_frame = frame_bytes
        self.last_frame_ts = now
        self.frame_count += 1
        self._fps_frames += 1

        # Tính FPS mỗi 1 giây
        dt = now - self._fps_start_time
        if dt >= 1.0:
            self.fps = self._fps_frames / dt
            self._fps_frames = 0
            self._fps_start_time = now

        # Đánh thức các HTTP MJPEG streaming tasks
        self.new_frame_event.set()
        self.new_frame_event.clear()

        # Chuyển tiếp binary frame tới các subscribers
        for sub in list(self.camera_subscribers):
            if sub.closed:
                self.camera_subscribers.discard(sub)
                continue
            asyncio.ensure_future(sub.send_bytes(frame_bytes))

    async def camera_ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        """
        WebSocket endpoint nhận tín hiệu trực tiếp từ ESP32-S3 CAM.
        ESP32-S3 CAM gửi raw binary JPEG qua webSocket.sendBIN(buf, len).
        AI client hoặc subscriber có thể kết nối với ?role=subscriber để nhận stream.
        """
        role = request.query.get("role", "publisher")
        # Cho phép nhận frame JPEG lên tới 4MB
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)

        is_sub = (role == "subscriber")
        if is_sub:
            self.camera_subscribers.add(ws)
            log.info("Camera SUBSCRIBER connected (%s)", request.remote)
        else:
            self.camera_publishers.add(ws)
            log.info("ESP32-S3 CAM PUBLISHER connected (%s)", request.remote)

        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    # Raw JPEG binary từ ESP32-S3 CAM
                    if len(msg.data) > 0:
                        self.update_camera_frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        if data.get("type") == "subscribe":
                            self.camera_publishers.discard(ws)
                            self.camera_subscribers.add(ws)
                        elif data.get("type") == "ping":
                            await ws.send_json({"type": "pong", "ts": time.time()})
                    except json.JSONDecodeError:
                        pass
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        finally:
            if is_sub:
                self.camera_subscribers.discard(ws)
                log.info("Camera SUBSCRIBER disconnected (%s)", request.remote)
            else:
                self.camera_publishers.discard(ws)
                log.info("ESP32-S3 CAM PUBLISHER disconnected (%s)", request.remote)
        return ws

    # ---- camera HTTP endpoints ----
    async def mjpeg_handler(self, request: web.Request) -> web.StreamResponse:
        """
        HTTP MJPEG stream tương thích chuẩn web browser và OpenCV:
        <img src="/cam/stream" /> hoặc cv2.VideoCapture("http://hub_ip:8080/cam/stream")
        """
        response = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
                "Access-Control-Allow-Origin": "*",
            },
        )
        await response.prepare(request)

        try:
            while True:
                # Chờ frame mới
                if self.last_frame is None:
                    await asyncio.sleep(0.1)
                    continue

                frame = self.last_frame
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                )
                await response.write(header + frame + b"\r\n")

                # Chờ frame tiếp theo hoặc timeout 0.5s
                try:
                    await asyncio.wait_for(self.new_frame_event.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        return response

    async def latest_jpg_handler(self, request: web.Request) -> web.Response:
        """Trả về 1 ảnh JPEG mới nhất. Tiện cho NaVILA / AI client lấy frame tức thời."""
        if self.last_frame is None:
            return web.Response(
                status=404,
                text="Chưa có khung hình camera từ ESP32-S3 CAM",
                content_type="text/plain; charset=utf-8",
            )
        return web.Response(
            body=self.last_frame,
            content_type="image/jpeg",
            headers={
                "Cache-Control": "no-cache, no-store",
                "Access-Control-Allow-Origin": "*",
                "X-Camera-FPS": str(round(self.fps, 1)),
                "X-Frame-Timestamp": str(self.last_frame_ts),
            },
        )

    async def cam_status_handler(self, request: web.Request) -> web.Response:
        """Trả về thông tin trạng thái camera."""
        now = time.time()
        has_publisher = len(self.camera_publishers) > 0
        last_seen = round(now - self.last_frame_ts, 2) if self.last_frame_ts > 0 else -1
        is_streaming = (last_seen >= 0 and last_seen < 3.0)

        data = {
            "connected": has_publisher or is_streaming,
            "has_publisher": has_publisher,
            "streaming": is_streaming,
            "publishers_count": len(self.camera_publishers),
            "subscribers_count": len(self.camera_subscribers),
            "fps": round(self.fps, 1),
            "frame_count": self.frame_count,
            "last_frame_size_bytes": len(self.last_frame) if self.last_frame else 0,
            "last_seen_sec_ago": last_seen,
        }
        return web.json_response(data, headers={"Access-Control-Allow-Origin": "*"})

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

    # WebSocket routes
    app.router.add_get("/ws/robot", hub.ws_handler)
    app.router.add_get("/ws/web", hub.ws_handler)
    app.router.add_get("/ws/camera", hub.camera_ws_handler)

    # HTTP Camera routes
    app.router.add_get("/cam/stream", hub.mjpeg_handler)
    app.router.add_get("/cam/latest.jpg", hub.latest_jpg_handler)
    app.router.add_get("/cam/status", hub.cam_status_handler)

    # Web Panel
    app.router.add_get("/", hub.index)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenVLA humanoid hub with ESP32-S3 CAM support")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    host, port = args.host, args.port
    app = build_app()
    log.info("Hub chạy tại:")
    log.info("  - Robot WS    : ws://%s:%d/ws/robot", host, port)
    log.info("  - Camera WS   : ws://%s:%d/ws/camera", host, port)
    log.info("  - Web Panel WS: ws://%s:%d/ws/web", host, port)
    log.info("  - MJPEG Stream: http://%s:%d/cam/stream", host, port)
    log.info("  - Camera Snap : http://%s:%d/cam/latest.jpg", host, port)
    log.info("  - Web UI      : http://%s:%d/", host, port)
    web.run_app(app, host=host, port=port, print=None)


if __name__ == "__main__":
    main()

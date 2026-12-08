"""
test_hub_camera.py — Kiểm thử tự động tính năng nhận tín hiệu camera ESP32-S3 qua WebSocket và HTTP.
"""

import asyncio
import io
import sys
import time
import unittest
from pathlib import Path

# Thêm root repo vào sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image
from aiohttp import web, ClientSession, WSMsgType
from features.server.hub import build_app
from features.hardware.esp32.camera_client import HubCameraClient


def make_dummy_jpeg(color=(255, 0, 0), size=(64, 64)) -> bytes:
    """Tạo 1 ảnh JPEG giả lập kích thước nhỏ để test."""
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestHubCamera(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = build_app()
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.port = 8899
        self.site = web.TCPSite(self.runner, "127.0.0.1", self.port)
        await self.site.start()

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_camera_stream_and_endpoints(self):
        url_ws_cam = f"ws://127.0.0.1:{self.port}/ws/camera"
        url_ws_sub = f"ws://127.0.0.1:{self.port}/ws/camera?role=subscriber"
        url_status = f"http://127.0.0.1:{self.port}/cam/status"
        url_latest = f"http://127.0.0.1:{self.port}/cam/latest.jpg"

        test_jpeg = make_dummy_jpeg((0, 255, 0), (100, 100))

        async with ClientSession() as session:
            # 1. Ban đầu camera chưa kết nối
            async with session.get(url_status) as resp:
                self.assertEqual(resp.status, 200)
                data = await resp.json()
                self.assertFalse(data["connected"])
                self.assertEqual(data["frame_count"], 0)

            # 2. Tạo 1 subscriber lắng nghe luồng
            async with session.ws_connect(url_ws_sub) as ws_sub:
                # 3. Giả lập ESP32-S3 CAM kết nối publisher và gửi binary frame
                async with session.ws_connect(url_ws_cam) as ws_cam:
                    await ws_cam.send_bytes(test_jpeg)
                    await asyncio.sleep(0.05)

                    # Subscriber nhận được binary frame
                    msg = await asyncio.wait_for(ws_sub.receive(), timeout=2.0)
                    self.assertEqual(msg.type, WSMsgType.BINARY)
                    self.assertEqual(msg.data, test_jpeg)

                    # 4. Kiểm tra endpoint status báo trực tuyến khi đang kết nối
                    async with session.get(url_status) as resp:
                        data = await resp.json()
                        self.assertTrue(data["connected"])
                        self.assertTrue(data["has_publisher"])
                        self.assertGreaterEqual(data["frame_count"], 1)

                    # 5. Kiểm tra tải ảnh tĩnh /cam/latest.jpg
                    async with session.get(url_latest) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.content_type, "image/jpeg")
                        body = await resp.read()
                        self.assertEqual(body, test_jpeg)

                    # 6. Kiểm tra qua Python client HubCameraClient khi publisher đang stream
                    cam_client = HubCameraClient(hub_host="127.0.0.1", hub_port=self.port)
                    st = await asyncio.to_thread(cam_client.get_status)
                    self.assertTrue(st["connected"])

                    pil_img = await asyncio.to_thread(cam_client.get_snapshot_pil)
                    self.assertIsNotNone(pil_img)
                    self.assertEqual(pil_img.size, (100, 100))

                    # Kiểm tra get_history_frames (8 frames cho NaVILA)
                    history = await asyncio.to_thread(cam_client.get_history_frames, 8, (224, 224))
                    self.assertEqual(len(history), 8)
                    self.assertEqual(history[-1].size, (224, 224))
                    print("\n--> [PASS] Tất cả kiểm thử WebSocket Camera và Endpoints thành công!")
        print("\n--> [PASS] Tất cả kiểm thử WebSocket Camera và Endpoints thành công!")


if __name__ == "__main__":
    unittest.main()

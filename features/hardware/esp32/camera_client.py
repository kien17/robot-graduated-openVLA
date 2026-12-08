"""
camera_client.py — Python Client nhận tín hiệu ảnh từ ESP32-S3 CAM qua Hub WebSocket / HTTP.

Cung cấp:
- Lấy ảnh JPEG / PIL Image / OpenCV BGR tức thời từ Hub
- Bộ đệm lịch sử N khung hình (mặc định 8 frame) phục vụ trực tiếp cho mô hình NaVILA (VLA)
- Luồng nhận WebSocket thời gian thực tốc độ cao (role=subscriber)

Sử dụng:
    from features.hardware.esp32.camera_client import HubCameraClient

    client = HubCameraClient(hub_host="127.0.0.1", hub_port=8080)
    
    # 1. Lấy 1 ảnh tĩnh
    img_pil = client.get_snapshot_pil()
    
    # 2. Lấy 8 frame liên tiếp cho NaVILA:
    history_8f = client.get_history_frames(n=8)
"""

import io
import time
import urllib.request
import urllib.error
import json
import logging
from typing import List, Optional
from collections import deque

log = logging.getLogger("camera_client")

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import numpy as np
except ImportError:
    np = None


class HubCameraClient:
    def __init__(self, hub_host: str = "127.0.0.1", hub_port: int = 8080, history_len: int = 16):
        self.host = hub_host
        self.port = hub_port
        self.http_base = f"http://{hub_host}:{hub_port}"
        self.ws_url = f"ws://{hub_host}:{hub_port}/ws/camera?role=subscriber"
        
        self.history: deque = deque(maxlen=history_len)
        self.last_frame_bytes: Optional[bytes] = None
        self.last_frame_time: float = 0.0

    def get_status(self) -> dict:
        """Lấy thông tin trạng thái camera từ Hub."""
        url = f"{self.http_base}/cam/status"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HubCameraClient"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"connected": False, "error": str(e), "fps": 0.0}

    def is_connected(self) -> bool:
        """Kiểm tra camera có đang trực tuyến và gửi frame trong 2s gần đây không."""
        st = self.get_status()
        return bool(st.get("connected", False))

    def get_snapshot_bytes(self) -> Optional[bytes]:
        """Tải 1 frame JPEG nhị phân mới nhất từ endpoint /cam/latest.jpg."""
        url = f"{self.http_base}/cam/latest.jpg"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HubCameraClient"})
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    data = resp.read()
                    self.last_frame_bytes = data
                    self.last_frame_time = time.time()
                    self.history.append((self.last_frame_time, data))
                    return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                log.debug("Hub chua co frame camera")
            else:
                log.warning("HTTP error get_snapshot: %s", e)
        except Exception as e:
            log.warning("Error fetching snapshot: %s", e)
        return None

    def get_snapshot_pil(self):
        """Trả về đối tượng PIL.Image (RGB) từ khung hình mới nhất."""
        if Image is None:
            raise RuntimeError("Cần cài đặt thư viện Pillow: pip install pillow")

        raw_bytes = self.get_snapshot_bytes()
        if not raw_bytes:
            return None
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    def get_snapshot_cv2(self):
        """Trả về mảng numpy OpenCV (BGR) từ khung hình mới nhất."""
        raw_bytes = self.get_snapshot_bytes()
        if not raw_bytes:
            return None

        try:
            import cv2
            nparr = np.frombuffer(raw_bytes, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except ImportError:
            # Fallback nếu không có cv2
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            arr = np.array(pil_img)
            return arr[:, :, ::-1]  # RGB to BGR

    def get_history_frames(self, n: int = 8, target_size=(224, 224)) -> list:
        """
        Lấy N frame ảnh PIL phục vụ trực tiếp cho mô hình NaVILA.
        Nếu camera chưa có đủ N frame, tự động pad thêm các frame màu đen ở đầu.
        """
        if Image is None:
            raise RuntimeError("Cần cài đặt thư viện Pillow: pip install pillow")

        # Cố gắng lấy 1 snapshot mới nhất
        latest_bytes = self.get_snapshot_bytes()

        frames = []
        # Lấy từ bộ đệm lịch sử
        raw_list = [item[1] for item in list(self.history)[-n:]]
        for b in raw_list:
            try:
                img = Image.open(io.BytesIO(b)).convert("RGB")
                if target_size and img.size != target_size:
                    img = img.resize(target_size, Image.Resampling.BILINEAR)
                frames.append(img)
            except Exception:
                pass

        # Pad frame đen nếu chưa đủ N frame
        black_img = Image.new("RGB", target_size if target_size else (224, 224), (0, 0, 0))
        while len(frames) < n:
            frames.insert(0, black_img)

        return frames


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test HubCameraClient")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    client = HubCameraClient(hub_host=args.host, hub_port=args.port)
    print("Trạng thái camera:", client.get_status())
    
    img = client.get_snapshot_pil()
    if img:
        print(f"Lấy ảnh thành công: size={img.size}, format={img.format}")
    else:
        print("Chưa có frame camera từ ESP32-S3 CAM trên Hub.")

"""
ESP32 Bridge - Giao tiep robot 17DOF voi AI Server qua Hub.

Architecture moi:
  ESP32/Hub (features/server/hub.py) la trung tam.
  AI Server (bridge.py) = WebSocket CLIENT -> ws://<hub>/ws/robot

Pyhon-side "robot ao": bridge ket noi vao hub nhu 1 robot de test end-to-end
khi khong co phan cung. Giu nguyen API cu (SensorData/ActionCommand/MockESP32Bridge).
Protocol: docs/protocol.md"""

import asyncio
import json
import time
import threading
import numpy as np
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict

ACTION_DIM = 17  # 17DOF (features/configs/robot_config.yaml)


@dataclass
class SensorData:
    """Data tu robot/ESP32."""
    timestamp: float
    joint_positions: List[float]    # 17 values
    joint_velocities: List[float]   # 17 values
    imu_orientation: List[float]    # quaternion [w, x, y, z]
    imu_accel: List[float]          # [ax, ay, az]
    imu_gyro: List[float]           # [gx, gy, gz]
    battery_voltage: float
    camera_available: bool = False


@dataclass
class ActionCommand:
    """Lenh gui toi robot/ESP32."""
    timestamp: float
    joint_positions: List[float]    # 17 target positions
    joint_velocities: List[float]   # 17 target velocities
    head_pan: float = 0.0
    head_tilt: float = 0.0
    gripper_left: float = 0.0
    gripper_right: float = 0.0


def _zeros17() -> List[float]:
    return [0.0] * ACTION_DIM


class ESP32Bridge:
    """
    Bridge (robot ao) — WebSocket client ket noi toi hub.

    - Nhan lenh tu hub (set_joints/motion/home/stop...) -> cap nhat target noi bo.
    - Gui mock sensor (IMU/battery/joint) len hub de web panel hien thi.
    - Tu dong reconnect.
    """

    def __init__(self, esp32_ip: str = "127.0.0.1", port: int = 8080):
        self.host = esp32_ip
        self.port = port
        self.ws_url = f"ws://{esp32_ip}:{port}/ws/robot"
        self.is_connected = False

        self.on_sensor_data: Optional[Callable] = None
        self.on_disconnect: Optional[Callable] = None
        self.last_sensor_data: Optional[SensorData] = None
        self.reconnect_delay = 1.0

        self._loop = None
        self._thread = None
        self._stop = False
        self._lock = threading.Lock()

        self.step_count = 0
        self.current = np.array(_zeros17(), dtype=float)
        self.target = np.array(_zeros17(), dtype=float)
        self.last_control: Optional[dict] = None

    # ------------------------------------------------------------------ API
    def connect(self) -> bool:
        self._stop = False
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        for _ in range(50):  # cho toi 2.5s ket noi
            if self.is_connected:
                break
            time.sleep(0.05)
        print(f"[Bridge] {'Connected' if self.is_connected else 'Connecting in background'} to {self.ws_url}")
        return True

    def disconnect(self):
        self._stop = True
        self.is_connected = False
        if self.on_disconnect:
            self.on_disconnect()

    def reconnect(self) -> bool:
        self.disconnect()
        time.sleep(self.reconnect_delay)
        return self.connect()

    def receive_sensor_data(self) -> Optional[SensorData]:
        sensor = self._mock_sensor()
        self.last_sensor_data = sensor
        if self.on_sensor_data:
            self.on_sensor_data(sensor)
        return sensor

    def send_action(self, command: ActionCommand) -> bool:
        with self._lock:
            self.target = np.array(command.joint_positions[:ACTION_DIM], dtype=float)
        self._mirror_to_hub("set_joints", {"angles": self.target.tolist(), "speed": 1.0})
        return True

    def send_action_array(self, joint_positions: np.ndarray) -> bool:
        command = ActionCommand(
            timestamp=time.time(),
            joint_positions=np.asarray(joint_positions).tolist(),
            joint_velocities=_zeros17(),
        )
        return self.send_action(command)

    def request_camera_frame(self) -> Optional[bytes]:
        return None  # v1: camera tuong lai

    def get_status(self) -> Dict[str, Any]:
        return {
            "is_connected": self.is_connected,
            "ws_url": self.ws_url,
            "last_control": self.last_control,
            "last_sensor_data": asdict(self.last_sensor_data) if self.last_sensor_data else None,
        }

    # ------------------------------------------------------------- internal
    def _run_loop(self):
        import asyncio
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._client())
        except Exception as e:  # pragma: no cover
            print(f"[Bridge] loop error: {e}")

    async def _client(self):
        import websockets
        while not self._stop:
            try:
                async with websockets.connect(self.ws_url, ping_interval=15) as ws:
                    self.is_connected = True
                    print(f"[Bridge] connected: {self.ws_url}")
                    telemetry = asyncio.create_task(self._send_telemetry(ws))
                    try:
                        async for raw in ws:
                            try:
                                msg = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            self._handle_control(msg)
                    finally:
                        telemetry.cancel()
            except Exception as e:
                print(f"[Bridge] connect error: {type(e).__name__}: {e}")
            if not self._stop:
                self.is_connected = False
                await asyncio.sleep(self.reconnect_delay)

    async def _send_telemetry(self, ws):
        """Gui sensor/status 1Hz de web panel + hub.last_sensor luon moi."""
        while not self._stop:
            sensor = self._mock_sensor()
            await self._send(ws, {
                "type": "sensor",
                "joint_positions": sensor.joint_positions,
                "joint_velocities": sensor.joint_velocities,
                "imu_orientation": sensor.imu_orientation,
                "imu_accel": sensor.imu_accel,
                "battery_voltage": sensor.battery_voltage,
                "timestamp": sensor.timestamp,
            })
            await self._send(ws, {"type": "status", "state": "ready", "hub_connected": True})
            await asyncio.sleep(1.0)

    async def _send(self, ws, obj: dict):
        try:
            await ws.send(json.dumps(obj))
        except Exception:
            pass

    def _mirror_to_hub(self, msg_type: str, payload: dict):
        """Gui thong diep len hub tu thread asyncio."""
        if self._loop is None or not self.is_connected:
            return

        async def _do():
            import websockets
            try:
                async with websockets.connect(self.ws_url, ping_interval=15) as ws:
                    await self._send(ws, {"type": msg_type, **payload})
            except Exception:
                pass

        asyncio.run_coroutine_threadsafe(_do(), self._loop)

    def _handle_control(self, msg: dict):
        with self._lock:
            self.last_control = msg
        t = msg.get("type")
        if t == "set_joints":
            arr = msg.get("angles", _zeros17())
            with self._lock:
                self.target = np.array(arr[:ACTION_DIM], dtype=float)
        elif t == "home":
            with self._lock:
                self.target = np.zeros(ACTION_DIM)
        elif t == "stop":
            with self._lock:
                self.target = self.current.copy()
        elif t == "config":
            pass  # firmware that gui config_resp; v1 bo qua

    def _mock_sensor(self) -> SensorData:
        self.step_count += 1
        with self._lock:
            cur = self.current.copy()
            tgt = self.target.copy()
        cur += (tgt - cur) * 0.3  # noi suy don gian
        t = time.time()
        ang_vel = [0.0] * ACTION_DIM
        return SensorData(
            timestamp=t,
            joint_positions=cur.tolist(),
            joint_velocities=ang_vel,
            imu_orientation=[1, 0, 0, 0],
            imu_accel=[0, 0, 9.8],
            imu_gyro=[0, 0, 0],
            battery_voltage=7.4,
            camera_available=False,
        )


class MockESP32Bridge(ESP32Bridge):
    """Mock bridge — khong can mang/websockets."""

    def __init__(self):
        super().__init__(esp32_ip="mock", port=0)
        self.is_connected = True

    def connect(self) -> bool:
        print("[MOCK] Connected to ESP32")
        self.is_connected = True
        return True

    def disconnect(self):
        self.is_connected = False

    def send_action(self, command: ActionCommand) -> bool:
        with self._lock:
            self.target = np.array(command.joint_positions[:ACTION_DIM], dtype=float)
        return True


if __name__ == "__main__":
    bridge = MockESP32Bridge()
    bridge.connect()

    for _ in range(3):
        sensor_data = bridge.receive_sensor_data()
        print(f"Sensor joint_positions len: {len(sensor_data.joint_positions)}")

    command = ActionCommand(
        timestamp=time.time(),
        joint_positions=[0.1] * ACTION_DIM,
        joint_velocities=_zeros17(),
    )
    bridge.send_action(command)

    print(f"Status: {bridge.get_status()}")
    print(f"ACTION_DIM = {ACTION_DIM}")
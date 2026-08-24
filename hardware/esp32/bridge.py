"""
ESP32 Bridge - WiFi communication between ESP32 and AI Server.

Architecture:
  ESP32 (sensors/motors) <--WiFi--> AI Server (OpenVLA + Memory)

Protocol:
  - ESP32 sends: sensor data (IMU, encoders, camera)
  - Server sends: action commands (joint positions)
"""

import json
import time
import struct
import numpy as np
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict


@dataclass
class SensorData:
    """Data from ESP32 sensors."""
    timestamp: float
    joint_positions: List[float]    # 15 encoder values
    joint_velocities: List[float]   # 15 velocities
    imu_orientation: List[float]    # quaternion [w, x, y, z]
    imu_accel: List[float]          # [ax, ay, az]
    imu_gyro: List[float]           # [gx, gy, gz]
    battery_voltage: float
    camera_available: bool = False


@dataclass
class ActionCommand:
    """Command to send to ESP32."""
    timestamp: float
    joint_positions: List[float]    # 15 target positions
    joint_velocities: List[float]   # 15 target velocities
    head_pan: float = 0.0
    head_tilt: float = 0.0
    gripper_left: float = 0.0
    gripper_right: float = 0.0


class ESP32Bridge:
    """
    Bridge between ESP32 and AI Server.
    
    Responsibilities:
    1. Connect to ESP32 via WiFi
    2. Receive sensor data (IMU, encoders)
    3. Send action commands (motor positions)
    4. Handle camera stream (optional)
    5. Reconnect on failure
    
    Communication protocol:
    - JSON over TCP socket
    - Binary for camera stream
    """
    
    def __init__(self, esp32_ip: str = "192.168.4.1", port: int = 8080):
        self.esp32_ip = esp32_ip
        self.port = port
        self.socket = None
        self.is_connected = False
        
        # Callbacks
        self.on_sensor_data: Optional[Callable] = None
        self.on_disconnect: Optional[Callable] = None
        
        # State
        self.last_sensor_data: Optional[SensorData] = None
        self.reconnect_delay = 1.0  # seconds
        
    def connect(self) -> bool:
        """Connect to ESP32."""
        try:
            import socket
            
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(5.0)
            
            print(f"Connecting to ESP32 at {self.esp32_ip}:{self.port}...")
            self.socket.connect((self.esp32_ip, self.port))
            
            self.is_connected = True
            print("Connected to ESP32!")
            return True
            
        except ImportError:
            print("socket module not available (MicroPython?)")
            return False
        except Exception as e:
            print(f"Connection failed: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from ESP32."""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
        
        self.is_connected = False
        self.socket = None
        print("Disconnected from ESP32")
    
    def receive_sensor_data(self) -> Optional[SensorData]:
        """Receive sensor data from ESP32."""
        if not self.is_connected:
            return None
        
        try:
            # Receive data
            data = self.socket.recv(4096)
            if not data:
                self._handle_disconnect()
                return None
            
            # Parse JSON
            json_data = json.loads(data.decode('utf-8'))
            
            # Create SensorData
            sensor_data = SensorData(
                timestamp=json_data.get('timestamp', time.time()),
                joint_positions=json_data.get('joint_positions', [0.0] * 15),
                joint_velocities=json_data.get('joint_velocities', [0.0] * 15),
                imu_orientation=json_data.get('imu_orientation', [1, 0, 0, 0]),
                imu_accel=json_data.get('imu_accel', [0, 0, 0]),
                imu_gyro=json_data.get('imu_gyro', [0, 0, 0]),
                battery_voltage=json_data.get('battery_voltage', 7.4),
                camera_available=json_data.get('camera_available', False),
            )
            
            self.last_sensor_data = sensor_data
            
            # Callback
            if self.on_sensor_data:
                self.on_sensor_data(sensor_data)
            
            return sensor_data
            
        except Exception as e:
            print(f"Receive error: {e}")
            self._handle_disconnect()
            return None
    
    def send_action(self, command: ActionCommand) -> bool:
        """Send action command to ESP32."""
        if not self.is_connected:
            return False
        
        try:
            # Serialize command
            json_data = json.dumps({
                'timestamp': command.timestamp,
                'joint_positions': command.joint_positions,
                'joint_velocities': command.joint_velocities,
                'head_pan': command.head_pan,
                'head_tilt': command.head_tilt,
                'gripper_left': command.gripper_left,
                'gripper_right': command.gripper_right,
            })
            
            # Send
            self.socket.sendall(json_data.encode('utf-8'))
            return True
            
        except Exception as e:
            print(f"Send error: {e}")
            self._handle_disconnect()
            return False
    
    def send_action_array(self, joint_positions: np.ndarray) -> bool:
        """Send action as numpy array (convenience method)."""
        command = ActionCommand(
            timestamp=time.time(),
            joint_positions=joint_positions.tolist(),
            joint_velocities=[0.0] * 15,
        )
        return self.send_action(command)
    
    def request_camera_frame(self) -> Optional[bytes]:
        """Request a camera frame from ESP32."""
        if not self.is_connected:
            return None
        
        try:
            # Send request
            self.socket.sendall(json.dumps({'request': 'camera'}).encode('utf-8'))
            
            # Receive frame
            data = self.socket.recv(65536)  # 64KB max
            return data
            
        except Exception as e:
            print(f"Camera request error: {e}")
            return None
    
    def _handle_disconnect(self):
        """Handle unexpected disconnect."""
        self.is_connected = False
        
        if self.on_disconnect:
            self.on_disconnect()
        
        print("ESP32 disconnected")
    
    def reconnect(self) -> bool:
        """Attempt to reconnect to ESP32."""
        print(f"Reconnecting in {self.reconnect_delay} seconds...")
        time.sleep(self.reconnect_delay)
        return self.connect()
    
    def get_status(self) -> Dict[str, Any]:
        """Get bridge status."""
        return {
            "is_connected": self.is_connected,
            "esp32_ip": self.esp32_ip,
            "port": self.port,
            "last_sensor_data": asdict(self.last_sensor_data) if self.last_sensor_data else None,
        }


class MockESP32Bridge(ESP32Bridge):
    """Mock ESP32 Bridge for testing without hardware."""
    
    def __init__(self):
        super().__init__(esp32_ip="mock", port=0)
        self.is_connected = True
        self.step_count = 0
        
    def connect(self) -> bool:
        print("[MOCK] Connected to ESP32")
        self.is_connected = True
        return True
    
    def receive_sensor_data(self) -> SensorData:
        """Generate mock sensor data."""
        self.step_count += 1
        
        return SensorData(
            timestamp=time.time(),
            joint_positions=[float(np.sin(self.step_count * 0.01))] * 15,
            joint_velocities=[float(np.cos(self.step_count * 0.01))] * 15,
            imu_orientation=[1, 0, 0, 0],
            imu_accel=[0, 0, 9.8],
            imu_gyro=[0, 0, 0],
            battery_voltage=7.4,
            camera_available=True,
        )
    
    def send_action(self, command: ActionCommand) -> bool:
        """Mock send action."""
        return True


if __name__ == "__main__":
    # Test with mock bridge
    bridge = MockESP32Bridge()
    bridge.connect()
    
    # Test receive
    for i in range(3):
        sensor_data = bridge.receive_sensor_data()
        print(f"Sensor data: {sensor_data.joint_positions[:3]}...")
    
    # Test send
    command = ActionCommand(
        timestamp=time.time(),
        joint_positions=[0.1] * 15,
        joint_velocities=[0.0] * 15,
    )
    bridge.send_action(command)
    
    print(f"Status: {bridge.get_status()}")

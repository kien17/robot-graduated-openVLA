"""
Servo Control - Motor control for humanoid robot.

Handles:
- PWM signal generation
- Joint angle limits
- Speed control
- Home position
- Safety limits
"""

import json
import time
from pathlib import Path
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

_SERVO_CTRL_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SERVO_CTRL_DIR.parents[3]
_YAML_PATH = _REPO_ROOT / "features" / "configs" / "robot_config.yaml"
_JSON_PATH = _REPO_ROOT / "features" / "configs" / "robot17_joints.json"


@dataclass
class JointConfig:
    """Configuration for a single joint."""
    name: str
    channel: int          # PWM channel (0-15)
    min_angle: float      # Minimum angle (radians)
    max_angle: float      # Maximum angle (radians)
    home_angle: float     # Home/rest position (radians)
    direction: int = 1    # 1 or -1 (reversal)
    offset: float = 0.0   # Calibration offset (radians)


# Fallback: 17 DOF (nguon duy nhat la features/configs/robot_config.yaml).
_FALLBACK_JOINTS: List[List] = [
    # name, channel, min, max, home (channel 0-15 tren board1, neck tren board2)
    ["left_ankle_pitch",    0, -0.5,  0.5,  0.0],
    ["right_ankle_pitch",   1, -0.5,  0.5,  0.0],
    ["left_knee_pitch",     2, -2.5,  0.0,  0.0],
    ["right_knee_pitch",    3, -2.5,  0.0,  0.0],
    ["left_hip_pitch",      4, -1.5,  0.5,  0.0],
    ["right_hip_pitch",     5, -1.5,  0.5,  0.0],
    ["left_hip_roll",       6, -0.5,  0.5,  0.0],
    ["right_hip_roll",      7, -0.5,  0.5,  0.0],
    ["left_shoulder_pitch", 8, -1.5,  1.5,  0.0],
    ["right_shoulder_pitch", 9, -1.5,  1.5,  0.0],
    ["left_elbow_pitch",    10, 0.0,  2.5,  0.0],
    ["right_elbow_pitch",   11, 0.0,  2.5,  0.0],
    ["left_wrist_pitch",    12, -0.8,  0.8,  0.0],
    ["right_wrist_pitch",   13, -0.8,  0.8,  0.0],
    ["left_hip_yaw",        14, -0.5,  0.5,  0.0],
    ["right_hip_yaw",       15, -0.5,  0.5,  0.0],
    ["neck_yaw",            0,  -0.5,  0.5,  0.0],
]


def _load_joint_configs() -> List[JointConfig]:
    """Doc tu features/configs/robot_config.yaml (nguon duy nhat); fallback JSON/hardcode."""
    joints = None
    try:
        import yaml
        if _YAML_PATH.exists():
            with open(_YAML_PATH, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            joints = cfg["hardware"]["servos"]["joints"]
    except Exception:
        joints = None

    if joints is None and _JSON_PATH.exists():
        try:
            with open(_JSON_PATH, "r", encoding="utf-8") as f:
                joints = json.load(f)["joints"]
        except Exception:
            joints = None

    if joints is None:
        return [
            JointConfig(name, ch, mn, mx, h)
            for name, ch, mn, mx, h in _FALLBACK_JOINTS
        ]

    out = []
    for i, j in enumerate(joints):
        out.append(JointConfig(
            name=j["name"],
            channel=i if "channel" not in j else int(j["channel"]),
            min_angle=float(j["min"]),
            max_angle=float(j["max"]),
            home_angle=float(j["home"]),
            direction=int(j.get("direction", 1)),
            offset=float(j.get("offset", 0.0)),
        ))
    return out


# Joint definitions for humanoid robot (17 DOF — sinh tu features/configs/robot_config.yaml)
JOINT_CONFIGS: List[JointConfig] = _load_joint_configs()


class ServoController:
    """
    Servo Motor Controller.
    
    Features:
    - PWM signal generation
    - Joint angle limiting
    - Speed smoothing
    - Safety stops
    - Home position
    
    Hardware: PCA9685 (16-channel PWM) or ESP32 native PWM
    """
    
    def __init__(self, use_hardware: bool = False):
        self.use_hardware = use_hardware
        self.joints = {j.name: j for j in JOINT_CONFIGS}
        
        # Current state
        self.current_angles = {j.name: j.home_angle for j in JOINT_CONFIGS}
        self.target_angles = {j.name: j.home_angle for j in JOINT_CONFIGS}
        
        # Speed limits (radians per second)
        self.max_speed = 2.0  # rad/s
        self.smoothing = 0.3  # 0.0 = instant, 1.0 = no movement
        
        # Safety
        self.is_emergency_stop = False
        
        # Hardware connection
        self.pca = None  # PCA9685 instance
        
    def initialize(self) -> bool:
        """Initialize servo controller."""
        if self.use_hardware:
            try:
                from adafruit_pca9685 import PCA9685
                from adafruit_motor import servo
                import board
                import busio
                
                i2c = busio.I2C(board.SCL, board.SDA)
                self.pca = PCA9685(i2c)
                self.pca.frequency = 50  # 50Hz for servos
                
                print("PCA9685 initialized")
                return True
                
            except ImportError:
                print("Hardware libraries not available")
                return False
        else:
            print("Servo controller initialized (mock mode)")
            return True
    
    def set_target(self, joint_name: str, angle: float):
        """Set target angle for a joint."""
        if self.is_emergency_stop:
            return
        
        if joint_name not in self.joints:
            print(f"Unknown joint: {joint_name}")
            return
        
        joint = self.joints[joint_name]
        
        # Clamp to limits
        angle = max(joint.min_angle, min(joint.max_angle, angle))
        
        # Apply offset and direction
        angle = angle * joint.direction + joint.offset
        
        self.target_angles[joint_name] = angle
    
    def set_targets(self, angles: Dict[str, float]):
        """Set target angles for multiple joints."""
        for name, angle in angles.items():
            self.set_target(name, angle)
    
    def set_targets_array(self, angles: np.ndarray):
        """Set targets from numpy array (ordered by joint index)."""
        for i, joint in enumerate(JOINT_CONFIGS):
            if i < len(angles):
                self.set_target(joint.name, float(angles[i]))
    
    def update(self, dt: float = 0.01):
        """
        Update servo positions (call in control loop).
        
        Smooths movement toward target angles.
        """
        if self.is_emergency_stop:
            return
        
        for joint in JOINT_CONFIGS:
            name = joint.name
            current = self.current_angles[name]
            target = self.target_angles[name]
            
            # Calculate error
            error = target - current
            
            # Limit speed
            max_step = self.max_speed * dt
            step = np.clip(error, -max_step, max_step)
            
            # Apply smoothing
            step = step * (1 - self.smoothing)
            
            # Update current angle
            self.current_angles[name] = current + step
            
            # Generate PWM if hardware
            if self.use_hardware and self.pca:
                self._write_pwm(joint, self.current_angles[name])
    
    def _write_pwm(self, joint: JointConfig, angle: float):
        """Write PWM signal to servo."""
        try:
            from adafruit_motor import servo as servo_module
            
            # Convert angle to pulse width (1ms-2ms for 0-180 degrees)
            # Assuming ±90 degree range maps to 1ms-2ms
            pulse = 1500 + (angle * 1000 / np.pi)  # microseconds
            
            # Constrain
            pulse = max(500, min(2500, pulse))
            
            # Write to PCA9685
            servo_obj = servo_module.Servo(self.pca.channels[joint.channel])
            servo_obj.angle = np.degrees(angle) + 90  # Convert to 0-180
            
        except Exception as e:
            print(f"PWM write error: {e}")
    
    def go_home(self):
        """Move all joints to home position."""
        for joint in JOINT_CONFIGS:
            self.target_angles[joint.name] = joint.home_angle
    
    def emergency_stop(self):
        """Emergency stop - freeze all motors."""
        self.is_emergency_stop = True
        print("EMERGENCY STOP activated")
    
    def resume(self):
        """Resume after emergency stop."""
        self.is_emergency_stop = False
        print("Emergency stop released")
    
    def get_angles(self) -> Dict[str, float]:
        """Get current joint angles."""
        return self.current_angles.copy()
    
    def get_targets(self) -> Dict[str, float]:
        """Get target joint angles."""
        return self.target_angles.copy()
    
    def get_angles_array(self) -> np.ndarray:
        """Get current angles as numpy array."""
        return np.array([self.current_angles[j.name] for j in JOINT_CONFIGS])
    
    def get_joint_info(self) -> List[Dict]:
        """Get info for all joints."""
        return [
            {
                "name": j.name,
                "channel": j.channel,
                "current": self.current_angles[j.name],
                "target": self.target_angles[j.name],
                "min": j.min_angle,
                "max": j.max_angle,
                "home": j.home_angle,
            }
            for j in JOINT_CONFIGS
        ]
    
    def calibrate(self, joint_name: str, offset: float):
        """Set calibration offset for a joint."""
        if joint_name in self.joints:
            self.joints[joint_name].offset = offset
            print(f"Calibrated {joint_name}: offset={offset:.3f}")


class MockServoController(ServoController):
    """Mock servo controller for testing."""
    
    def __init__(self):
        super().__init__(use_hardware=False)
    
    def update(self, dt: float = 0.01):
        """Mock update - instant movement."""
        for joint in JOINT_CONFIGS:
            self.current_angles[joint.name] = self.target_angles[joint.name]


if __name__ == "__main__":
    # Test servo controller
    controller = MockServoController()
    controller.initialize()
    
    # Test setting targets
    controller.set_target("left_hip_pitch", -0.5)
    controller.set_target("left_knee_pitch", -1.0)
    
    # Update
    for _ in range(10):
        controller.update(dt=0.01)
    
    print("Current angles:")
    for name, angle in controller.get_angles().items():
        if abs(angle) > 0.001:
            print(f"  {name}: {angle:.3f} rad")
    
    # Go home
    controller.go_home()
    print("\nAfter go_home:")
    print(f"Angles: {controller.get_angles()}")
    
    # Joint info
    print(f"\nJoint info: {len(controller.get_joint_info())} joints")

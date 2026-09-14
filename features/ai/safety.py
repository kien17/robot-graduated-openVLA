"""Safety Monitor - Emergency stop, joint limits, temperature checks."""
import time
import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class SafetyConfig:
    max_joint_torque: float = 50.0      # Nm
    max_velocity: float = 3.0           # rad/s
    min_height: float = 0.15            # meters (below = fallen)
    max_temperature: float = 80.0       # Celsius
    max_joint_angle: float = np.pi      # radians
    emergency_stop_cooldown: float = 2.0 # seconds
    max_consecutive_errors: int = 10


class SafetyMonitor:
    """
    Safety monitoring system.
    Checks: kill switch, torque limits, velocity limits, height, temperature, NaN.
    """

    def __init__(self, config: SafetyConfig = None):
        self.config = config or SafetyConfig()
        self.is_emergency_stopped = False
        self.last_emergency_time = 0.0
        self.consecutive_errors = 0
        self.last_danger_reason = ""
        self.safety_log: List[Dict] = []

    def check(self, joint_positions: np.ndarray = None, joint_velocities: np.ndarray = None,
              joint_torques: np.ndarray = None, root_height: float = None,
              temperatures: np.ndarray = None, kill_switch: bool = False) -> bool:
        """Check if state is dangerous. Returns True if emergency stop needed."""
        reasons = []

        if kill_switch:
            reasons.append("kill_switch_pressed")

        if joint_positions is not None:
            if np.any(np.isnan(joint_positions)):
                reasons.append("nan_joint_positions")
            if np.any(np.abs(joint_positions) > self.config.max_joint_angle):
                reasons.append("joint_angle_exceeded")

        if joint_velocities is not None:
            if np.any(np.isnan(joint_velocities)):
                reasons.append("nan_joint_velocities")
            if np.any(np.abs(joint_velocities) > self.config.max_velocity):
                reasons.append("velocity_exceeded")

        if joint_torques is not None:
            if np.any(np.abs(joint_torques) > self.config.max_joint_torque):
                reasons.append("torque_exceeded")

        if root_height is not None and root_height < self.config.min_height:
            reasons.append(f"fallen_height={root_height:.3f}")

        if temperatures is not None:
            if np.any(temperatures > self.config.max_temperature):
                reasons.append("temperature_exceeded")

        if reasons:
            self.consecutive_errors += 1
            self.last_danger_reason = ", ".join(reasons)
            self._log_event("danger", reasons)

            if self.consecutive_errors >= self.config.max_consecutive_errors:
                self.trigger_emergency_stop(self.last_danger_reason)
                return True
        else:
            self.consecutive_errors = 0

        return self.is_emergency_stopped

    def check_reward_info(self, info: Dict[str, Any]) -> bool:
        """Check from RL environment info dict."""
        return self.check(
            root_height=info.get("height"),
        )

    def trigger_emergency_stop(self, reason: str = "unknown"):
        self.is_emergency_stopped = True
        self.last_emergency_time = time.time()
        self.last_danger_reason = reason
        self._log_event("emergency_stop", {"reason": reason})
        print(f"EMERGENCY STOP: {reason}")

    def release_emergency_stop(self):
        if time.time() - self.last_emergency_time < self.config.emergency_stop_cooldown:
            return False
        self.is_emergency_stopped = False
        self.consecutive_errors = 0
        self._log_event("emergency_release", {})
        print("Emergency stop released")
        return True

    def is_safe(self) -> bool:
        return not self.is_emergency_stopped

    def _log_event(self, event_type: str, details: Any):
        self.safety_log.append({
            "timestamp": time.time(),
            "type": event_type,
            "details": details,
        })
        if len(self.safety_log) > 1000:
            self.safety_log = self.safety_log[-500:]

    def get_status(self) -> Dict[str, Any]:
        return {
            "is_emergency_stopped": self.is_emergency_stopped,
            "consecutive_errors": self.consecutive_errors,
            "last_danger_reason": self.last_danger_reason,
            "log_entries": len(self.safety_log),
        }

    def get_log(self, n: int = 10) -> List[Dict]:
        return self.safety_log[-n:]


class BatteryManager:
    """Battery monitoring and sleep triggers."""

    def __init__(self, capacity_mah: float = 5000, nominal_voltage: float = 7.4):
        self.capacity_mah = capacity_mah
        self.nominal_voltage = nominal_voltage
        self.voltage = nominal_voltage
        self.is_charging = False
        self.last_read_time = time.time()

    def update(self, voltage: float):
        self.voltage = voltage
        self.last_read_time = time.time()

    def get_soc(self) -> float:
        """State of charge estimate (0.0 - 1.0)."""
        if self.voltage >= 8.4:
            return 1.0
        if self.voltage <= 6.0:
            return 0.0
        return (self.voltage - 6.0) / (8.4 - 6.0)

    def should_sleep(self) -> bool:
        soc = self.get_soc()
        if soc < 0.2:
            return True
        if self.is_charging and self._inactive_long_enough(300):
            return True
        return False

    def _inactive_long_enough(self, seconds: float) -> bool:
        return (time.time() - self.last_read_time) > seconds

    def enter_low_power_mode(self):
        self.is_charging = True

    def get_status(self) -> Dict[str, Any]:
        return {
            "voltage": self.voltage,
            "soc": self.get_soc(),
            "is_charging": self.is_charging,
            "should_sleep": self.should_sleep(),
        }


if __name__ == "__main__":
    sm = SafetyMonitor()
    print("Safe:", sm.is_safe())

    sm.check(root_height=0.10)  # fallen
    print("After fall check:", sm.get_status())

    sm.release_emergency_stop()
    print("After release:", sm.is_safe())

    bm = BatteryManager()
    bm.update(7.0)
    print(f"Battery: {bm.get_status()}")

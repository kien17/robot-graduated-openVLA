"""
Sensors - IMU and Encoder reading.

Sensors:
- MPU6050: 6-axis IMU (accelerometer + gyroscope)
- AS5600: 12-bit magnetic encoder (16 channels)
- Battery voltage monitoring
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class IMUData:
    """IMU sensor data."""
    timestamp: float
    orientation: np.ndarray  # quaternion [w, x, y, z]
    acceleration: np.ndarray  # [ax, ay, az] in m/s²
    angular_velocity: np.ndarray  # [gx, gy, gz] in rad/s
    euler: np.ndarray  # [roll, pitch, yaw] in radians


@dataclass
class EncoderData:
    """Encoder readings."""
    timestamp: float
    positions: List[float]  # 16 encoder positions (radians)
    velocities: List[float]  # 16 velocities (rad/s)


class IMU:
    """
    IMU Interface for MPU6050.
    
    Provides:
    - 3-axis accelerometer
    - 3-axis gyroscope
    - Orientation estimation (complementary filter)
    """
    
    def __init__(self, use_hardware: bool = False):
        self.use_hardware = use_hardware
        self.i2c = None
        self.mpu = None
        
        # Orientation estimation
        self.orientation = np.array([1.0, 0.0, 0.0, 0.0])  # quaternion
        self.gyro_offset = np.zeros(3)
        self.accel_offset = np.zeros(3)
        
        # Calibration
        self.calibration_samples = 100
        self.is_calibrated = False
        
    def initialize(self) -> bool:
        """Initialize IMU."""
        if self.use_hardware:
            try:
                from machine import Pin, I2C
                # MPU6050 address
                self.i2c = I2C(0, scl=Pin(22), sda=Pin(21), freq=400000)
                
                # Wake up MPU6050
                self.i2c.writeto_mem(0x68, 0x6B, b'\x00')
                
                # Set accelerometer range ±4g
                self.i2c.writeto_mem(0x68, 0x1C, b'\x08')
                
                # Set gyroscope range ±500°/s
                self.i2c.writeto_mem(0x68, 0x1B, b'\x08')
                
                print("MPU6050 initialized")
                return True
                
            except Exception as e:
                print(f"IMU init failed: {e}")
                return False
        else:
            print("IMU initialized (mock mode)")
            return True
    
    def calibrate(self):
        """Calibrate IMU (keep robot still!)."""
        if not self.use_hardware:
            self.is_calibrated = True
            return
        
        print("Calibrating IMU... Keep robot still!")
        accel_sum = np.zeros(3)
        gyro_sum = np.zeros(3)
        
        for _ in range(self.calibration_samples):
            accel, gyro = self._read_raw()
            accel_sum += accel
            gyro_sum += gyro
            time.sleep(0.01)
        
        self.accel_offset = accel_sum / self.calibration_samples
        self.accel_offset[2] -= 9.81  # Remove gravity
        
        self.gyro_offset = gyro_sum / self.calibration_samples
        
        self.is_calibrated = True
        print("IMU calibrated!")
    
    def _read_raw(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read raw IMU data."""
        if self.use_hardware and self.i2c:
            try:
                # Read accelerometer
                accel_data = self.i2c.readfrom_mem(0x68, 0x3B, 6)
                accel = np.array([
                    np.int16((accel_data[0] << 8) | accel_data[1]) / 8192.0,
                    np.int16((accel_data[2] << 8) | accel_data[3]) / 8192.0,
                    np.int16((accel_data[4] << 8) | accel_data[5]) / 8192.0,
                ]) * 9.81  # Convert to m/s²
                
                # Read gyroscope
                gyro_data = self.i2c.readfrom_mem(0x68, 0x43, 6)
                gyro = np.array([
                    np.int16((gyro_data[0] << 8) | gyro_data[1]) / 65.5,
                    np.int16((gyro_data[2] << 8) | gyro_data[3]) / 65.5,
                    np.int16((gyro_data[4] << 8) | gyro_data[5]) / 65.5,
                ]) * np.pi / 180.0  # Convert to rad/s
                
                return accel, gyro
                
            except Exception as e:
                print(f"IMU read error: {e}")
                return np.zeros(3), np.zeros(3)
        else:
            # Mock data
            return (
                np.array([0.0, 0.0, 9.81]) + np.random.randn(3) * 0.1,
                np.random.randn(3) * 0.01,
            )
    
    def read(self) -> IMUData:
        """Read IMU with orientation estimation."""
        accel, gyro = self._read_raw()
        
        # Apply calibration
        if self.is_calibrated:
            accel -= self.accel_offset
            gyro -= self.gyro_offset
        
        # Update orientation using complementary filter
        self._update_orientation(accel, gyro)
        
        # Calculate euler angles
        euler = self._quaternion_to_euler(self.orientation)
        
        return IMUData(
            timestamp=time.time(),
            orientation=self.orientation.copy(),
            acceleration=accel,
            angular_velocity=gyro,
            euler=euler,
        )
    
    def _update_orientation(self, accel: np.ndarray, gyro: np.ndarray, dt: float = 0.01):
        """Update orientation estimate using complementary filter."""
        # Normalize acceleration
        accel_norm = np.linalg.norm(accel)
        if accel_norm > 0:
            accel = accel / accel_norm
        
        # Gyro integration
        gyro_quat = np.array([0, gyro[0], gyro[1], gyro[2]])
        q_dot = 0.5 * self._quaternion_multiply(self.orientation, gyro_quat)
        self.orientation = self.orientation + q_dot * dt
        
        # Normalize
        self.orientation = self.orientation / np.linalg.norm(self.orientation)
    
    def _quaternion_multiply(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Multiply two quaternions."""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        
        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ])
    
    def _quaternion_to_euler(self, q: np.ndarray) -> np.ndarray:
        """Convert quaternion to euler angles (roll, pitch, yaw)."""
        w, x, y, z = q
        
        # Roll
        roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        
        # Pitch
        pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
        
        # Yaw
        yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        
        return np.array([roll, pitch, yaw])


class EncoderArray:
    """
    Encoder Array Interface for AS5600.
    
    Reads 16 magnetic encoders via I2C multiplexer.
    """
    
    def __init__(self, num_encoders: int = 16, use_hardware: bool = False):
        self.num_encoders = num_encoders
        self.use_hardware = use_hardware
        self.i2c = None
        self.mux_address = 0x70  # TCA9548A I2C multiplexer
        
        # State
        self.positions = np.zeros(num_encoders)
        self.velocities = np.zeros(num_encoders)
        self.last_positions = np.zeros(num_encoders)
        self.last_time = time.time()
        
        # Calibration
        self.offsets = np.zeros(num_encoders)
        
    def initialize(self) -> bool:
        """Initialize encoder array."""
        if self.use_hardware:
            try:
                from machine import Pin, I2C
                self.i2c = I2C(0, scl=Pin(22), sda=Pin(21), freq=400000)
                print("Encoder array initialized")
                return True
            except Exception as e:
                print(f"Encoder init failed: {e}")
                return False
        else:
            print("Encoder array initialized (mock mode)")
            return True
    
    def read(self) -> EncoderData:
        """Read all encoders."""
        current_time = time.time()
        dt = current_time - self.last_time
        
        if self.use_hardware and self.i2c:
            for i in range(self.num_encoders):
                try:
                    # Select channel on multiplexer
                    self.i2c.writeto(self.mux_address, bytes([1 << i]))
                    
                    # Read AS5600
                    data = self.i2c.readfrom_mem(0x36, 0x0C, 2)
                    raw = ((data[0] & 0x0F) << 8) | data[1]
                    
                    # Convert to radians (0-4095 -> 0-2π)
                    self.positions[i] = (raw / 4095.0) * 2 * np.pi
                    
                except Exception as e:
                    print(f"Encoder {i} read error: {e}")
        else:
            # Mock encoders with slight noise
            self.positions = np.sin(time.time() * 0.1) * 0.5 + np.random.randn(self.num_encoders) * 0.01
        
        # Calculate velocity
        if dt > 0:
            self.velocities = (self.positions - self.last_positions) / dt
        
        self.last_positions = self.positions.copy()
        self.last_time = current_time
        
        return EncoderData(
            timestamp=current_time,
            positions=self.positions.tolist(),
            velocities=self.velocities.tolist(),
        )
    
    def calibrate(self, num_samples: int = 100):
        """Calibrate encoder offsets."""
        print("Calibrating encoders...")
        readings = np.zeros(self.num_encoders)
        
        for _ in range(num_samples):
            data = self.read()
            readings += np.array(data.positions)
            time.sleep(0.01)
        
        self.offsets = readings / num_samples
        print("Encoders calibrated!")
    
    def get_positions(self) -> np.ndarray:
        """Get calibrated positions."""
        return self.positions - self.offsets


class BatteryMonitor:
    """Battery voltage monitoring."""
    
    def __init__(self, adc_pin: int = 34, voltage_divider: float = 2.0):
        self.adc_pin = adc_pin
        self.voltage_divider = voltage_divider
        
    def read_voltage(self) -> float:
        """Read battery voltage."""
        try:
            from machine import ADC, Pin
            adc = ADC(Pin(self.adc_pin))
            adc.atten(ADC.ATTN_11DB)
            raw = adc.read()
            voltage = (raw / 4095.0) * 3.3 * self.voltage_divider
            return voltage
        except:
            # Mock battery
            return 7.4 + np.random.randn() * 0.1
    
    def get_battery_percent(self) -> float:
        """Get battery percentage (for 2S LiPo)."""
        voltage = self.read_voltage()
        # 2S LiPo: 7.4V nominal (6.0V empty, 8.4V full)
        percent = (voltage - 6.0) / (8.4 - 6.0) * 100
        return max(0, min(100, percent))


if __name__ == "__main__":
    # Test sensors
    imu = IMU(use_hardware=False)
    imu.initialize()
    imu.calibrate()
    
    encoders = EncoderArray(num_encoders=16, use_hardware=False)
    encoders.initialize()
    
    battery = BatteryMonitor()
    
    for _ in range(5):
        imu_data = imu.read()
        enc_data = encoders.read()
        voltage = battery.read_voltage()
        
        print(f"IMU: euler={np.degrees(imu_data.euler)}")
        print(f"Encoders: {[f'{p:.2f}' for p in enc_data.positions[:3]]}")
        print(f"Battery: {voltage:.2f}V ({battery.get_battery_percent():.0f}%)")
        print()
        
        time.sleep(0.1)

"""
Hardware Test Script - Test all hardware components.

Tests:
1. Servo controller
2. IMU sensor
3. Encoders
4. Battery monitor
5. ESP32 bridge

Usage:
    python test_hw.py [--all] [--servo] [--imu] [--encoder] [--bridge]
"""

import sys
import time
import numpy as np
from pathlib import Path
from typing import List, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def test_servo_controller() -> Tuple[bool, str]:
    """Test servo controller."""
    try:
        from features.hardware.esp32.servo_ctrl import MockServoController
        
        controller = MockServoController()
        controller.initialize()
        
        # Test setting angles
        test_joints = [
            ("left_hip_pitch", -0.5),
            ("left_knee_pitch", -1.0),
            ("right_hip_pitch", -0.5),
            ("right_knee_pitch", -1.0),
        ]
        
        for name, angle in test_joints:
            controller.set_target(name, angle)
        
        # Update
        for _ in range(10):
            controller.update(dt=0.01)
        
        # Check results
        angles = controller.get_angles()
        for name, target in test_joints:
            actual = angles[name]
            if abs(actual - target) > 0.01:
                return False, f"Joint {name}: expected {target:.3f}, got {actual:.3f}"
        
        # Test home position
        controller.go_home()
        for _ in range(10):
            controller.update(dt=0.01)
        
        angles = controller.get_angles()
        for name, angle in angles.items():
            if abs(angle) > 0.001:
                return False, f"Joint {name} not at home: {angle:.3f}"
        
        return True, "Servo controller OK"
        
    except Exception as e:
        return False, f"Servo test failed: {e}"


def test_imu() -> Tuple[bool, str]:
    """Test IMU sensor."""
    try:
        from features.hardware.esp32.sensors import IMU
        
        imu = IMU(use_hardware=False)
        imu.initialize()
        imu.calibrate()
        
        # Read multiple samples
        orientations = []
        accelerations = []
        
        for _ in range(10):
            data = imu.read()
            orientations.append(data.orientation)
            accelerations.append(data.acceleration)
            time.sleep(0.01)
        
        # Check orientation is unit quaternion
        for q in orientations:
            norm = np.linalg.norm(q)
            if abs(norm - 1.0) > 0.01:
                return False, f"Orientation not unit quaternion: norm={norm:.3f}"
        
        # Check acceleration is reasonable (near gravity)
        for a in accelerations:
            norm = np.linalg.norm(a)
            if abs(norm - 9.81) > 1.0:
                return False, f"Acceleration unexpected: norm={norm:.3f}"
        
        return True, "IMU OK"
        
    except Exception as e:
        return False, f"IMU test failed: {e}"


def test_encoders() -> Tuple[bool, str]:
    """Test encoder array."""
    try:
        from features.hardware.esp32.sensors import EncoderArray
        
        encoders = EncoderArray(num_encoders=16, use_hardware=False)
        encoders.initialize()
        
        # Read multiple samples
        positions_list = []
        for _ in range(10):
            data = encoders.read()
            positions_list.append(data.positions)
            time.sleep(0.01)
        
        # Check positions are in valid range
        for positions in positions_list:
            for i, pos in enumerate(positions):
                if pos < -np.pi or pos > np.pi:
                    return False, f"Encoder {i} out of range: {pos:.3f}"
        
        # Check velocities are calculated
        if np.all(data.velocities == 0):
            return False, "Velocities not calculated"
        
        return True, "Encoders OK"
        
    except Exception as e:
        return False, f"Encoder test failed: {e}"


def test_battery() -> Tuple[bool, str]:
    """Test battery monitor."""
    try:
        from features.hardware.esp32.sensors import BatteryMonitor
        
        monitor = BatteryMonitor()
        
        # Read voltage
        voltage = monitor.read_voltage()
        percent = monitor.get_battery_percent()
        
        if voltage < 0 or voltage > 100:
            return False, f"Voltage out of range: {voltage:.2f}V"
        
        if percent < 0 or percent > 100:
            return False, f"Percentage out of range: {percent:.1f}%"
        
        return True, f"Battery OK ({voltage:.2f}V, {percent:.0f}%)"
        
    except Exception as e:
        return False, f"Battery test failed: {e}"


def test_esp32_bridge() -> Tuple[bool, str]:
    """Test ESP32 bridge (mock mode)."""
    try:
        from features.hardware.esp32.bridge import MockESP32Bridge, ActionCommand
        
        bridge = MockESP32Bridge()
        bridge.connect()
        
        # Test receive
        for _ in range(3):
            sensor_data = bridge.receive_sensor_data()
            if sensor_data is None:
                return False, "Failed to receive sensor data"
        
        # Test send
        command = ActionCommand(
            timestamp=time.time(),
            joint_positions=[0.1] * 17,
            joint_velocities=[0.0] * 17,
        )
        
        success = bridge.send_action(command)
        if not success:
            return False, "Failed to send action"
        
        return True, "ESP32 bridge OK"
        
    except Exception as e:
        return False, f"Bridge test failed: {e}"


def test_openvla() -> Tuple[bool, str]:
    """Test OpenVLA wrapper."""
    try:
        from features.ai.models.openvla_wrapper import OpenVLAWrapper
        from PIL import Image
        
        vla = OpenVLAWrapper()
        vla.load_model()
        
        # Test prediction
        image = Image.new("RGB", (224, 224), color="blue")
        action = vla.predict_action(image, "test action")
        
        if action is None or len(action) != 15:
            return False, f"Invalid action shape: {action.shape if action is not None else None}"
        
        return True, "OpenVLA OK (mock mode)"
        
    except Exception as e:
        return False, f"OpenVLA test failed: {e}"


def run_all_tests() -> List[Tuple[str, bool, str]]:
    """Run all hardware tests."""
    tests = [
        ("Servo Controller", test_servo_controller),
        ("IMU", test_imu),
        ("Encoders", test_encoders),
        ("Battery", test_battery),
        ("ESP32 Bridge", test_esp32_bridge),
        ("OpenVLA", test_openvla),
    ]
    
    results = []
    
    print("=" * 50)
    print("HARDWARE TEST SUITE")
    print("=" * 50)
    
    for name, test_func in tests:
        print(f"\nTesting {name}...", end=" ")
        success, message = test_func()
        results.append((name, success, message))
        
        if success:
            print(f"[OK] {message}")
        else:
            print(f"[FAIL] {message}")
    
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    
    passed = sum(1 for _, success, _ in results if success)
    total = len(results)
    
    for name, success, message in results:
        status = "PASS" if success else "FAIL"
        print(f"  [{status}] {name}: {message}")
    
    print(f"\nTotal: {passed}/{total} passed")
    
    return results


def main():
    """Main test runner."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Hardware test suite")
    parser.add_argument("--all", action="store_true", help="Run all tests")
    parser.add_argument("--servo", action="store_true", help="Test servo controller")
    parser.add_argument("--imu", action="store_true", help="Test IMU")
    parser.add_argument("--encoder", action="store_true", help="Test encoders")
    parser.add_argument("--battery", action="store_true", help="Test battery monitor")
    parser.add_argument("--bridge", action="store_true", help="Test ESP32 bridge")
    parser.add_argument("--vla", action="store_true", help="Test OpenVLA")
    
    args = parser.parse_args()
    
    # If no specific test, run all
    if not any([args.all, args.servo, args.imu, args.encoder, args.battery, args.bridge, args.vla]):
        args.all = True
    
    if args.all:
        results = run_all_tests()
        # Exit with error if any test failed
        if any(not success for _, success, _ in results):
            sys.exit(1)
    else:
        # Run specific tests
        tests_to_run = []
        if args.servo:
            tests_to_run.append(("Servo", test_servo_controller))
        if args.imu:
            tests_to_run.append(("IMU", test_imu))
        if args.encoder:
            tests_to_run.append(("Encoders", test_encoders))
        if args.battery:
            tests_to_run.append(("Battery", test_battery))
        if args.bridge:
            tests_to_run.append(("Bridge", test_esp32_bridge))
        if args.vla:
            tests_to_run.append(("OpenVLA", test_openvla))
        
        for name, test_func in tests_to_run:
            print(f"Testing {name}...", end=" ")
            success, message = test_func()
            print(f"{'[OK]' if success else '[FAIL]'} {message}")
            
            if not success:
                sys.exit(1)


if __name__ == "__main__":
    main()

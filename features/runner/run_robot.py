"""
Main Script - Run the humanoid robot.
Connects: AI Server + Hardware + Simulation

Usage:
    python run_robot.py [--sim] [--test] [--chat] [--sleep]
"""
import os
import sys
import time
import signal
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class Robot:
    """Main Robot Controller - orchestrates ALL components."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.ai_server = None
        self.servo_controller = None
        self.imu = None
        self.encoders = None
        self.bridge = None
        self.is_running = False
        self.mode = "idle"
        self.control_freq = 50
        self.dt = 1.0 / self.control_freq

    def initialize(self):
        print("=" * 60)
        print("  OTTO HUMANOID ROBOT - FULL SYSTEM INIT")
        print("=" * 60)

        # 1. AI Server
        print("\n[1/5] AI Server...")
        try:
            from features.ai.inference.server import AIServer
            self.ai_server = AIServer()
            self.ai_server.initialize()
            print("  >> AI Server OK")
        except Exception as e:
            print(f"  >> AI Server failed: {e}")

        # 2. Servo Controller
        print("\n[2/5] Servo Controller...")
        try:
            from features.hardware.esp32.servo_ctrl import MockServoController
            self.servo_controller = MockServoController()
            self.servo_controller.initialize()
            print("  >> Servo Controller OK")
        except Exception as e:
            print(f"  >> Servo Controller failed: {e}")

        # 3. IMU
        print("\n[3/5] IMU Sensor...")
        try:
            from features.hardware.esp32.sensors import IMU
            self.imu = IMU(use_hardware=False)
            self.imu.initialize()
            self.imu.calibrate()
            print("  >> IMU OK")
        except Exception as e:
            print(f"  >> IMU failed: {e}")

        # 4. Encoders
        print("\n[4/5] Encoders...")
        try:
            from features.hardware.esp32.sensors import EncoderArray
            self.encoders = EncoderArray(num_encoders=16, use_hardware=False)
            self.encoders.initialize()
            print("  >> Encoders OK")
        except Exception as e:
            print(f"  >> Encoders failed: {e}")

        # 5. ESP32 Bridge
        print("\n[5/5] ESP32 Bridge...")
        try:
            from features.hardware.esp32.bridge import MockESP32Bridge
            self.bridge = MockESP32Bridge()
            self.bridge.connect()
            print("  >> ESP32 Bridge OK")
        except Exception as e:
            print(f"  >> ESP32 Bridge failed: {e}")

        print("\n" + "=" * 60)
        print("  INIT COMPLETE")
        print("=" * 60)

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        self.is_running = True

    def _signal_handler(self, signum, frame):
        print("\nShutdown signal...")
        self.shutdown()

    def run(self):
        print(f"\nControl loop @ {self.control_freq} Hz")
        print("Press Ctrl+C to stop\n")

        step = 0
        while self.is_running:
            loop_start = time.time()

            sensor_data = self._read_sensors()

            if self.mode == "autonomous" and self.ai_server:
                action = self._process_autonomous(sensor_data)
            elif self.mode == "manual":
                action = self._process_manual()
            else:
                action = self._idle_action()

            self._apply_action(action)
            if self.servo_controller:
                self.servo_controller.update(self.dt)

            if step % 100 == 0:
                self._print_status(sensor_data, action)

            step += 1
            elapsed = time.time() - loop_start
            time.sleep(max(0, self.dt - elapsed))

    def _read_sensors(self) -> Dict[str, Any]:
        data = {}
        if self.imu:
            imu_data = self.imu.read()
            data['orientation'] = imu_data.orientation
            data['acceleration'] = imu_data.acceleration
            data['gyro'] = imu_data.angular_velocity
        if self.encoders:
            enc_data = self.encoders.read()
            data['joint_positions'] = enc_data.positions
            data['joint_velocities'] = enc_data.velocities
        return data

    def _process_autonomous(self, sensor_data: Dict) -> np.ndarray:
        if self.ai_server and self.bridge:
            from features.ai.inference.server import RobotState
            bridge_data = self.bridge.receive_sensor_data()
            if bridge_data:
                state = RobotState(
                    timestamp=bridge_data.timestamp,
                    joint_positions=bridge_data.joint_positions,
                    joint_velocities=bridge_data.joint_velocities,
                    imu_orientation=bridge_data.imu_orientation,
                    imu_accel=bridge_data.imu_accel if hasattr(bridge_data, 'imu_accel') else [0, 0, 9.8],
                    imu_gyro=bridge_data.imu_gyro if hasattr(bridge_data, 'imu_gyro') else [0, 0, 0],
                    battery_voltage=bridge_data.battery_voltage,
                )
                command = self.ai_server.process_frame(state)
                return np.array(command.joint_positions)
        return np.zeros(17)

    def _process_manual(self) -> np.ndarray:
        return np.zeros(17)

    def _idle_action(self) -> np.ndarray:
        return np.zeros(17)

    def _apply_action(self, action: np.ndarray):
        if self.servo_controller and action is not None:
            self.servo_controller.set_targets_array(action)

    def _print_status(self, sensor_data: Dict, action: np.ndarray):
        print(f"\r[Mode: {self.mode}] step={self.step_count if hasattr(self, '_step') else 0} "
              f"action_norm={np.linalg.norm(action):.3f} "
              f"joints={len(self.servo_controller.get_angles()) if self.servo_controller else 0}",
              end="", flush=True)

    def set_mode(self, mode: str):
        if mode in ["idle", "manual", "autonomous"]:
            self.mode = mode
            print(f"Mode: {mode}")

    def emergency_stop(self):
        if self.servo_controller:
            self.servo_controller.emergency_stop()
        if self.ai_server and self.ai_server.safety:
            self.ai_server.safety.trigger_emergency_stop("user_button")
        print("EMERGENCY STOP!")

    def shutdown(self):
        print("\nShutting down...")
        self.is_running = False
        if self.servo_controller:
            self.servo_controller.go_home()
            time.sleep(0.5)
        if self.ai_server:
            self.ai_server.shutdown()
        print("Shutdown complete")


def run_full_integration_test():
    """Run comprehensive test of ALL components."""
    print("=" * 60)
    print("  FULL INTEGRATION TEST")
    print("=" * 60)

    results = {}

    # 1. Simulation
    print("\n[TEST] Simulation Environment...")
    try:
        from features.simulation.environments.otto_env import OttoHumanoidEnv
        env = OttoHumanoidEnv(render=False)
        obs, _ = env.reset()
        total_rew = 0
        for i in range(100):
            action = env.action_space.sample()
            obs, rew, term, trunc, info = env.step(action)
            total_rew += rew
            if term or trunc:
                break
        env.close()
        results["simulation"] = f"OK ({i+1} steps, reward={total_rew:.1f})"
    except Exception as e:
        results["simulation"] = f"FAIL: {e}"

    # 2. Servo Controller
    print("[TEST] Servo Controller...")
    try:
        from features.hardware.esp32.servo_ctrl import MockServoController
        c = MockServoController()
        c.initialize()
        c.set_target("left_hip_pitch", -0.5)
        for _ in range(10):
            c.update(0.01)
        assert abs(c.get_angles()["left_hip_pitch"] - (-0.5)) < 0.01
        c.go_home()
        results["servo"] = "OK"
    except Exception as e:
        results["servo"] = f"FAIL: {e}"

    # 3. IMU
    print("[TEST] IMU...")
    try:
        from features.hardware.esp32.sensors import IMU
        imu = IMU(use_hardware=False)
        imu.initialize()
        imu.calibrate()
        data = imu.read()
        assert np.linalg.norm(data.orientation) > 0.99
        results["imu"] = "OK"
    except Exception as e:
        results["imu"] = f"FAIL: {e}"

    # 4. Encoders
    print("[TEST] Encoders...")
    try:
        from features.hardware.esp32.sensors import EncoderArray
        enc = EncoderArray(num_encoders=16, use_hardware=False)
        enc.initialize()
        data = enc.read()
        assert len(data.positions) == 16
        results["encoders"] = "OK"
    except Exception as e:
        results["encoders"] = f"FAIL: {e}"

    # 5. ESP32 Bridge
    print("[TEST] ESP32 Bridge...")
    try:
        from features.hardware.esp32.bridge import MockESP32Bridge, ActionCommand
        bridge = MockESP32Bridge()
        bridge.connect()
        sd = bridge.receive_sensor_data()
        assert isinstance(sd.joint_positions, list)
        assert len(sd.joint_positions) == 17
        cmd = ActionCommand(timestamp=time.time(), joint_positions=[0.1]*17, joint_velocities=[0.0]*17)
        assert bridge.send_action(cmd)
        results["esp32_bridge"] = "OK"
    except Exception as e:
        results["esp32_bridge"] = f"FAIL: {e}"

    # 6. OpenVLA
    print("[TEST] OpenVLA...")
    try:
        from features.ai.models.openvla_wrapper import OpenVLAWrapper
        from PIL import Image
        vla = OpenVLAWrapper()
        vla.load_model()
        action = vla.predict_action(Image.new("RGB", (224, 224)), "test")
        assert action.shape == (17,)
        chunk = vla.predict_action_chunk(Image.new("RGB", (224, 224)), "test", horizon=5)
        assert chunk.shape == (5, 17)
        results["openvla"] = "OK"
    except Exception as e:
        results["openvla"] = f"FAIL: {e}"

    # 7. Language Pipeline
    print("[TEST] Language Pipeline...")
    try:
        from features.ai.language.pipeline import LanguagePipeline
        pipe = LanguagePipeline()
        pipe.initialize()
        r = pipe.process(text_input="Hello robot!")
        assert r["response"]
        r2 = pipe.process(text_input="Pick up the cup")
        assert r2["response"]
        results["language_pipeline"] = f"OK (mock responses work)"
    except Exception as e:
        results["language_pipeline"] = f"FAIL: {e}"

    # 8. Episodic Memory
    print("[TEST] Episodic Memory...")
    try:
        from features.ai.memory.episodic import EpisodicMemory
        mem = EpisodicMemory(db_path="test_integration_ep.db")
        mem.store_conversation("test user", "test robot")
        mem.store_action("pick", "ok", True)
        recent = mem.query_recent(hours=1)
        assert len(recent) >= 2
        results["episodic_memory"] = "OK"
    except Exception as e:
        results["episodic_memory"] = f"FAIL: {e}"

    # 9. Semantic Memory
    print("[TEST] Semantic Memory...")
    try:
        from features.ai.memory.semantic import SemanticMemory
        mem = SemanticMemory(db_path="test_integration_sem.db")
        mem.store_fact("test_key", "test_value", 0.9, "test")
        assert mem.get_fact("test_key") == "test_value"
        results["semantic_memory"] = "OK"
    except Exception as e:
        results["semantic_memory"] = f"FAIL: {e}"

    # 10. Working Memory
    print("[TEST] Working Memory...")
    try:
        from features.ai.memory.working import WorkingMemory
        wm = WorkingMemory()
        wm.add("context", "kitchen")
        wm.add("task", "pick cup")
        wm.add_dialogue("hi", "hello")
        ctx = wm.get_context_string()
        assert "kitchen" in ctx
        results["working_memory"] = "OK"
    except Exception as e:
        results["working_memory"] = f"FAIL: {e}"

    # 11. Procedural Memory
    print("[TEST] Procedural Memory...")
    try:
        from features.ai.memory.procedural import ProceduralMemory
        pm = ProceduralMemory(db_path="test_integration_proc.db")
        pm.store_skill("walk", "walk forward")
        pm.record_attempt("walk", True)
        assert pm.get_skill("walk") is not None
        results["procedural_memory"] = "OK"
    except Exception as e:
        results["procedural_memory"] = f"FAIL: {e}"

    # 12. Safety Monitor
    print("[TEST] Safety Monitor...")
    try:
        from features.ai.safety import SafetyMonitor, BatteryManager
        sm = SafetyMonitor()
        assert sm.is_safe()
        sm.check(root_height=0.10)  # fallen
        assert not sm.is_safe()
        sm.release_emergency_stop()
        assert sm.is_safe()
        bm = BatteryManager()
        bm.update(7.0)
        assert 0 < bm.get_soc() < 1
        results["safety"] = "OK"
    except Exception as e:
        results["safety"] = f"FAIL: {e}"

    # 13. Event Bus
    print("[TEST] Event Bus...")
    try:
        from features.ai.event_bus import EventBus, TaskQueue
        bus = EventBus()
        received = []
        bus.subscribe("test", lambda e: received.append(e.data))
        bus.publish("test", "hello")
        assert len(received) == 1
        q = TaskQueue()
        tid = q.enqueue("task1", {"x": 1})
        task = q.dequeue()
        assert task is not None
        q.complete(task.task_id, "done")
        results["event_bus"] = "OK"
    except Exception as e:
        results["event_bus"] = f"FAIL: {e}"

    # 14. Sleep Manager
    print("[TEST] Sleep Manager...")
    try:
        from features.ai.sleep.sleep_manager import SleepManager
        sm = SleepManager(db_path="test_integration_sleep.db")
        sm.buffer.add_conversation("hi", "hello")
        session = sm.run_full_sleep_cycle()
        assert session.status == "completed"
        assert len(session.phases_completed) == 4
        results["sleep_manager"] = "OK"
    except Exception as e:
        results["sleep_manager"] = f"FAIL: {e}"

    # 15. AI Server Full Integration
    print("[TEST] AI Server (full integration)...")
    try:
        from features.ai.inference.server import AIServer, RobotState
        server = AIServer()
        server.initialize()

        state = RobotState(
            timestamp=time.time(),
            joint_positions=[0.0]*17,
            joint_velocities=[0.0]*17,
            imu_orientation=[1,0,0,0],
            imu_angular_vel=[0,0,0],
            battery_voltage=7.4,
        )
        cmd = server.process_frame(state)
        assert cmd is not None
        assert len(cmd.joint_positions) == 17

        result = server.process_text_input("Hello!")
        assert result["response"]

        result2 = server.process_text_input("Walk forward")
        assert result2["response"]

        status = server.get_status()
        assert status["is_running"]
        server.shutdown()
        results["ai_server_full"] = "OK"
    except Exception as e:
        results["ai_server_full"] = f"FAIL: {e}"

    # Summary
    print("\n" + "=" * 60)
    print("  TEST RESULTS")
    print("=" * 60)
    passed = 0
    total = len(results)
    for name, result in results.items():
        status = "PASS" if result.startswith("OK") else "FAIL"
        if status == "PASS":
            passed += 1
        print(f"  [{status}] {name}: {result}")

    print(f"\n  Total: {passed}/{total} passed")
    print("=" * 60)

    return results


def main():
    parser = argparse.ArgumentParser(description="OTTO Humanoid Robot")
    parser.add_argument("--sim", action="store_true", help="Run in simulation")
    parser.add_argument("--test", action="store_true", help="Run full integration test")
    parser.add_argument("--chat", action="store_true", help="Interactive chat mode")
    parser.add_argument("--sleep", action="store_true", help="Run sleep mode cycle")
    parser.add_argument("--mode", choices=["idle", "manual", "autonomous"], default="idle")

    args = parser.parse_args()

    if args.test:
        run_full_integration_test()
        return

    if args.sleep:
        from features.ai.sleep.sleep_manager import SleepManager
        sm = SleepManager()
        sm.buffer.add_conversation("test", "response")
        session = sm.run_full_sleep_cycle()
        print(f"Sleep session: {session.status}, phases: {session.phases_completed}")
        return

    if args.chat:
        from features.ai.inference.server import AIServer
        server = AIServer()
        server.initialize()
        print("\nInteractive chat mode (type 'quit' to exit)")
        while True:
            try:
                text = input("\nYou: ").strip()
                if text.lower() in ("quit", "exit", "q"):
                    break
                result = server.process_text_input(text)
                print(f"Robot: {result['response']}")
                if result.get("action"):
                    print(f"  [Action: {result['action']}]")
            except (EOFError, KeyboardInterrupt):
                break
        server.shutdown()
        return

    if args.sim:
        from features.simulation.environments.otto_env import OttoHumanoidEnv
        env = OttoHumanoidEnv(render=False)
        obs, _ = env.reset()
        print("Simulation running (random actions, 500 steps)...")
        for i in range(500):
            action = env.action_space.sample()
            obs, rew, term, trunc, info = env.step(action)
            if i % 100 == 0:
                print(f"  Step {i}: height={info['height']:.3f}m, reward={rew:.3f}")
            if term or trunc:
                print(f"  Ended at step {i}")
                break
        env.close()
        return

    robot = Robot()
    robot.initialize()
    robot.set_mode(args.mode)
    try:
        robot.run()
    except KeyboardInterrupt:
        pass
    finally:
        robot.shutdown()


if __name__ == "__main__":
    main()

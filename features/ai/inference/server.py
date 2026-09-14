"""
AI Server - Brain of the robot. Integrates ALL components.

Architecture:
  ESP32 (sensors) --> AI Server --> Action commands --> ESP32
  Components: OpenVLA, Language, Memory, Safety, EventBus, TaskQueue, Sleep
"""
import json
import time
import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False


@dataclass
class RobotState:
    timestamp: float
    joint_positions: list
    joint_velocities: list
    imu_orientation: list
    imu_angular_vel: list
    battery_voltage: float
    camera_frame: Optional[bytes] = None
    audio_frame: Optional[bytes] = None


@dataclass
class ActionCommand:
    timestamp: float
    joint_positions: list
    joint_velocities: list
    head_pan: float = 0.0
    head_tilt: float = 0.0
    gripper_left: float = 0.0
    gripper_right: float = 0.0
    speech_text: str = ""


class AIServer:
    """
    AI Server integrating ALL robot subsystems:
    - OpenVLA (vision-language-action)
    - Language Pipeline (ASR/LLM/TTS)
    - Memory (episodic, semantic, working, procedural)
    - Safety Monitor
    - Event Bus + Task Queue
    - Sleep Manager
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

        # Core AI
        self.vla = None
        self.language = None

        # Memory
        self.episodic_memory = None
        self.semantic_memory = None
        self.working_memory = None
        self.procedural_memory = None

        # Infrastructure
        self.safety = None
        self.battery = None
        self.event_bus = None
        self.task_queue = None
        self.sleep_manager = None
        self.experience_buffer = None

        # State
        self.current_task = None
        self.is_running = False
        self.last_inference_time = 0
        self.inference_interval = 0.1
        self.step_count = 0

    def initialize(self):
        print("=" * 50)
        print("INITIALIZING AI SERVER")
        print("=" * 50)

        # 1. Safety Monitor (always needed first)
        try:
            from features.ai.safety import SafetyMonitor, BatteryManager
            self.safety = SafetyMonitor()
            self.battery = BatteryManager()
            print("  [OK] Safety Monitor")
        except Exception as e:
            print(f"  [WARN] Safety: {e}")

        # 2. Event Bus + Task Queue
        try:
            from features.ai.event_bus import EventBus, TaskQueue
            self.event_bus = EventBus()
            self.task_queue = TaskQueue()
            print("  [OK] Event Bus + Task Queue")
        except Exception as e:
            print(f"  [WARN] EventBus: {e}")

        # 3. OpenVLA
        try:
            from features.ai.models.openvla_wrapper import OpenVLAWrapper
            self.vla = OpenVLAWrapper()
            self.vla.load_model()
            print("  [OK] OpenVLA")
        except Exception as e:
            print(f"  [WARN] OpenVLA: {e}")

        # 4. Language Pipeline
        try:
            from features.ai.language.pipeline import LanguagePipeline
            self.language = LanguagePipeline()
            self.language.initialize()
            print("  [OK] Language Pipeline")
        except Exception as e:
            print(f"  [WARN] Language: {e}")

        # 5. Memory System
        try:
            from features.ai.memory.episodic import EpisodicMemory
            from features.ai.memory.semantic import SemanticMemory
            from features.ai.memory.working import WorkingMemory
            from features.ai.memory.procedural import ProceduralMemory
            self.episodic_memory = EpisodicMemory()
            self.semantic_memory = SemanticMemory()
            self.working_memory = WorkingMemory()
            self.procedural_memory = ProceduralMemory()
            print("  [OK] Memory System (episodic, semantic, working, procedural)")
        except Exception as e:
            print(f"  [WARN] Memory: {e}")

        # 6. Sleep Manager + Experience Buffer
        try:
            from features.ai.sleep.sleep_manager import SleepManager, ExperienceBuffer
            self.sleep_manager = SleepManager()
            self.experience_buffer = ExperienceBuffer()
            print("  [OK] Sleep Manager")
        except Exception as e:
            print(f"  [WARN] Sleep: {e}")

        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("sensor", self._on_sensor_event)
            self.event_bus.subscribe("language", self._on_language_event)
            self.event_bus.subscribe("safety", self._on_safety_event)

        self.is_running = True
        print("=" * 50)
        print("AI SERVER READY")
        print("=" * 50)

    def process_frame(self, state: RobotState) -> ActionCommand:
        current_time = time.time()
        self.step_count += 1

        # Throttle inference
        if current_time - self.last_inference_time < self.inference_interval:
            return self._idle_command(current_time)

        self.last_inference_time = current_time

        # 1. Safety check
        if self.safety:
            self.safety.check(
                joint_positions=np.array(state.joint_positions),
                joint_velocities=np.array(state.joint_velocities),
                root_height=None,
            )
            if not self.safety.is_safe():
                return self._emergency_command(current_time)

        # 2. Battery check
        if self.battery:
            self.battery.update(state.battery_voltage)
            if self.battery.should_sleep():
                self._enter_sleep_mode()

        # 3. Process vision -> action
        action = self._process_vision(state)

        # 4. Process audio -> speech
        speech = self._process_audio(state)

        # 5. Store experience
        if self.experience_buffer:
            self.experience_buffer.add_action(
                observation=state.joint_positions,
                action=action.tolist() if isinstance(action, np.ndarray) else action,
                reward=0.0, done=False,
            )

        # 6. Publish sensor event
        if self.event_bus:
            self.event_bus.publish("sensor", {
                "joint_positions": state.joint_positions,
                "battery": state.battery_voltage,
            }, source="esp32")

        # 7. Process task queue
        if self.task_queue and self.task_queue.has_tasks():
            task = self.task_queue.dequeue()
            if task:
                task.state = "completed"
                task.result = "processed"
                task.completed_at = time.time()

        command = ActionCommand(
            timestamp=current_time,
            joint_positions=action.tolist() if isinstance(action, np.ndarray) else action,
            joint_velocities=[0.0] * 17,
            speech_text=speech,
        )

        return command

    def _process_vision(self, state: RobotState) -> np.ndarray:
        if self.vla is None or state.camera_frame is None:
            return np.zeros(17)

        try:
            if HAS_OPENCV:
                nparr = np.frombuffer(state.camera_frame, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                from PIL import Image
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            else:
                from PIL import Image
                image = Image.new("RGB", (224, 224), color="blue")

            instruction = self._get_current_instruction()

            if self.working_memory:
                ctx = self.working_memory.get_context_string()
                if ctx:
                    instruction = f"{ctx}\n{instruction}"

            action = self.vla.predict_action(image, instruction)
            return action

        except Exception as e:
            print(f"Vision error: {e}")
            return np.zeros(17)

    def _process_audio(self, state: RobotState) -> str:
        if self.language is None or state.audio_frame is None:
            return ""

        try:
            context = self.working_memory.get_context_string() if self.working_memory else ""
            result = self.language.process(audio_input=state.audio_frame, context=context)

            if self.episodic_memory and result.get("user_text"):
                self.episodic_memory.store_conversation(
                    result["user_text"], result["response"]
                )

            if self.working_memory and result.get("user_text"):
                self.working_memory.add_dialogue(result["user_text"], result["response"])

            return result.get("response", "")

        except Exception as e:
            print(f"Audio error: {e}")
            return ""

    def process_text_input(self, text: str) -> Dict[str, Any]:
        """Process text input (for testing without audio)."""
        if self.language is None:
            return {"response": "Language pipeline not available", "action": None}

        context = self.working_memory.get_context_string() if self.working_memory else ""
        result = self.language.process(text_input=text, context=context)

        if self.episodic_memory and text:
            self.episodic_memory.store_conversation(text, result.get("response", ""))

        if self.working_memory and text:
            self.working_memory.add_dialogue(text, result.get("response", ""))

        # Extract action command from response
        response = result.get("response", "").lower()
        action = None
        if "walk" in response or "forward" in response:
            action = "walk_forward"
            if self.task_queue:
                self.task_queue.enqueue("walk", {"direction": "forward"})
        elif "pick" in response:
            action = "pick_up"
            if self.task_queue:
                self.task_queue.enqueue("pick", {"target": "object"})
        elif "stop" in response:
            action = "stop"

        return {
            "user_text": text,
            "response": result.get("response", ""),
            "action": action,
            "latency_ms": result.get("latency_ms", 0),
        }

    def _get_current_instruction(self) -> str:
        if self.current_task:
            return self.current_task
        return "stand still"

    def _enter_sleep_mode(self):
        if self.sleep_manager:
            print("[AI Server] Entering sleep mode...")
            session = self.sleep_manager.run_full_sleep_cycle()
            print(f"[AI Server] Sleep complete: {session.status}")

    def _idle_command(self, timestamp: float) -> ActionCommand:
        return ActionCommand(
            timestamp=timestamp,
            joint_positions=[0.0] * 17,
            joint_velocities=[0.0] * 17,
        )

    def _emergency_command(self, timestamp: float) -> ActionCommand:
        return ActionCommand(
            timestamp=timestamp,
            joint_positions=[0.0] * 17,
            joint_velocities=[0.0] * 17,
            speech_text="Emergency stop!",
        )

    def _on_sensor_event(self, event):
        pass

    def _on_language_event(self, event):
        pass

    def _on_safety_event(self, event):
        print(f"[Safety] {event.data}")

    def set_task(self, task: str):
        self.current_task = task
        if self.working_memory:
            self.working_memory.add("task", task, priority=2)
        print(f"New task: {task}")

    def get_status(self) -> Dict[str, Any]:
        status = {
            "is_running": self.is_running,
            "current_task": self.current_task,
            "step_count": self.step_count,
            "vla_loaded": self.vla is not None,
            "language_loaded": self.language is not None,
        }
        if self.safety:
            status["safety"] = self.safety.get_status()
        if self.battery:
            status["battery"] = self.battery.get_status()
        if self.event_bus:
            status["event_bus"] = self.event_bus.get_stats()
        if self.task_queue:
            status["task_queue"] = self.task_queue.get_stats()
        if self.episodic_memory:
            status["episodic_memory"] = self.episodic_memory.get_stats()
        if self.semantic_memory:
            status["semantic_memory"] = self.semantic_memory.get_stats()
        if self.working_memory:
            status["working_memory"] = self.working_memory.get_stats()
        if self.procedural_memory:
            status["procedural_memory"] = self.procedural_memory.get_stats()
        if self.experience_buffer:
            status["experience_buffer"] = self.experience_buffer.get_stats()
        if self.language:
            status["language"] = self.language.get_status()
        return status

    def shutdown(self):
        self.is_running = False
        if self.task_queue:
            self.task_queue.cleanup_expired()
        print("AI Server shutdown")


class AIServerHTTP:
    """HTTP wrapper for AI Server."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080):
        self.host = host
        self.port = port
        self.server = AIServer()

    def start(self):
        try:
            from flask import Flask, request, jsonify
        except ImportError:
            print("Flask not installed. Use AIServer directly.")
            return

        app = Flask(__name__)

        @app.route('/api/status', methods=['GET'])
        def status():
            return jsonify(self.server.get_status())

        @app.route('/api/action', methods=['POST'])
        def action():
            data = request.json
            state = RobotState(**data)
            command = self.server.process_frame(state)
            return jsonify(asdict(command))

        @app.route('/api/task', methods=['POST'])
        def set_task():
            data = request.json
            self.server.set_task(data.get('task', ''))
            return jsonify({"status": "ok"})

        @app.route('/api/chat', methods=['POST'])
        def chat():
            data = request.json
            result = self.server.process_text_input(data.get('text', ''))
            return jsonify(result)

        self.server.initialize()
        print(f"Starting AI Server on {self.host}:{self.port}")
        app.run(host=self.host, port=self.port, debug=False)


if __name__ == "__main__":
    server = AIServer()
    server.initialize()

    state = RobotState(
        timestamp=time.time(),
        joint_positions=[0.0] * 17,
        joint_velocities=[0.0] * 17,
        imu_orientation=[1, 0, 0, 0],
        imu_angular_vel=[0, 0, 0],
        battery_voltage=7.4,
    )

    command = server.process_frame(state)
    print(f"\nFrame command: positions[:3]={command.joint_positions[:3]}")

    result = server.process_text_input("Hello robot!")
    print(f"Chat: {result}")

    result2 = server.process_text_input("Walk forward")
    print(f"Chat: {result2}")

    print(f"\nFull status: {json.dumps(server.get_status(), indent=2, default=str)}")
    server.shutdown()

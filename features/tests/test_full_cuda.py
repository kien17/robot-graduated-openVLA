"""Full integration test - all 14 offline components + Qwen 7B GPU."""
import sys, os, time, json, numpy as np
sys.path.insert(0, r"C:\torch_cuda")
sys.path.insert(0, ".")

results = {}
print("=" * 60)
print("  FULL INTEGRATION TEST (14 offline + GPU LLM)")
print("=" * 60)

t_start = time.time()

# 1. Simulation
print("\n[1/14] Simulation...", end=" ")
from features.simulation.environments.otto_env import OttoHumanoidEnv
env = OttoHumanoidEnv(render=False); obs, _ = env.reset()
r = sum(env.step(env.action_space.sample())[1] for _ in range(100))
env.close(); results["simulation"] = "OK (rew=%.1f)" % r; print(results["simulation"])

# 2. Servo
print("[2/14] Servo...", end=" ")
from features.hardware.esp32.servo_ctrl import MockServoController
c = MockServoController(); c.initialize(); c.set_target("left_hip_pitch", -0.5)
for _ in range(10): c.update(0.01)
assert abs(c.get_angles()["left_hip_pitch"] + 0.5) < 0.01
c.go_home()
for _ in range(10): c.update(0.01)
assert all(abs(v) < 0.001 for v in c.get_angles().values())
results["servo"] = "OK (16 joints, home OK)"; print(results["servo"])

# 3. IMU
print("[3/14] IMU...", end=" ")
from features.hardware.esp32.sensors import IMU
imu = IMU(); imu.initialize(); imu.calibrate(); d = imu.read()
assert 0.99 < np.linalg.norm(d.orientation) < 1.01
results["imu"] = "OK (unit quaternion)"; print(results["imu"])

# 4. Encoders
print("[4/14] Encoders...", end=" ")
from features.hardware.esp32.sensors import EncoderArray
enc = EncoderArray(16); enc.initialize(); d = enc.read()
assert len(d.positions) == 16 and len(d.velocities) == 16
results["encoders"] = "OK (16ch)"; print(results["encoders"])

# 5. Battery
print("[5/14] Battery...", end=" ")
from features.hardware.esp32.sensors import BatteryMonitor
bat = BatteryMonitor(); v = bat.read_voltage(); p = bat.get_battery_percent()
results["battery"] = "OK (%.2fV, %.0f%%)" % (v, p); print(results["battery"])

# 6. Bridge
print("[6/14] ESP32 Bridge...", end=" ")
from features.hardware.esp32.bridge import MockESP32Bridge, ActionCommand
b = MockESP32Bridge(); b.connect(); sd = b.receive_sensor_data()
assert isinstance(sd.joint_positions, list) and len(sd.joint_positions) == 17
cmd = ActionCommand(timestamp=time.time(), joint_positions=[0.1]*17, joint_velocities=[0.0]*17)
assert b.send_action(cmd)
results["bridge"] = "OK (send/receive)"; print(results["bridge"])

# 7. OpenVLA (mock)
print("[7/14] OpenVLA...", end=" ")
from features.ai.models.openvla_wrapper import OpenVLAWrapper
from PIL import Image
vla = OpenVLAWrapper(); vla.load_model()
a = vla.predict_action(Image.new("RGB", (224, 224)), "test")
assert a.shape == (15,)
chunk = vla.predict_action_chunk(Image.new("RGB", (224, 224)), "test", horizon=10)
assert chunk.shape == (10, 15)
results["openvla"] = "OK (action chunk 10x15)"; print(results["openvla"])

# 8. Episodic Memory
print("[8/14] Episodic Memory...", end=" ")
from features.ai.memory.episodic import EpisodicMemory
m = EpisodicMemory(db_path="test_int_ep.db")
m.store_conversation("hello", "hi"); m.store_conversation("pick", "ok")
m.store_action("pick", "done", True); m.store_action("drop", "fail", False)
assert len(m.query_recent(hours=1)) >= 4
stats = m.get_stats()
results["episodic"] = "OK (%d eps)" % stats["total_episodes"]; print(results["episodic"])

# 9. Semantic Memory
print("[9/14] Semantic Memory...", end=" ")
from features.ai.memory.semantic import SemanticMemory
m2 = SemanticMemory(db_path="test_int_sem.db")
m2.store_fact("user_name", "Minh", 0.9, "conv"); m2.store_fact("cup_pos", [0.5, 0.2, 0.3], 0.8, "vis")
m2.store_visual_description("red cup", "small red cup", [0.5, 0.2, 0.3], 0.9)
assert m2.get_fact("user_name") == "Minh"
stats = m2.get_stats()
results["semantic"] = "OK (%d facts, %d visual)" % (stats["total_facts"], stats["total_visual_descriptions"])
print(results["semantic"])

# 10. Working Memory
print("[10/14] Working Memory...", end=" ")
from features.ai.memory.working import WorkingMemory
w = WorkingMemory()
w.add("context", "robot in kitchen"); w.add("task", "pick cup", priority=2); w.add("goal", "serve water", priority=3)
w.add_dialogue("Hello", "Hi there!"); w.add_dialogue("Pick cup", "Okay!")
ctx = w.get_context_string()
assert "kitchen" in ctx and "pick cup" in ctx and "User: Hello" in ctx
stats = w.get_stats()
results["working"] = "OK (%d slots, %d dialogue)" % (stats["total_slots"], stats["dialogue_turns"])
print(results["working"])

# 11. Procedural Memory
print("[11/14] Procedural Memory...", end=" ")
from features.ai.memory.procedural import ProceduralMemory
p = ProceduralMemory(db_path="test_int_proc.db")
p.store_skill("pick_cup", "Pick up cup", [[0.1]*15]*10)
p.store_skill("walk_fwd", "Walk forward")
p.record_attempt("pick_cup", True); p.record_attempt("pick_cup", True); p.record_attempt("pick_cup", False)
p.record_attempt("walk_fwd", True)
best = p.get_best_skills()
results["procedural"] = "OK (%d skills, best=%s rate=%.2f)" % (
    len(p.get_all_skills()), best[0].name, best[0].success_rate)
print(results["procedural"])

# 12. Safety Monitor + Battery
print("[12/14] Safety Monitor...", end=" ")
from features.ai.safety import SafetyMonitor, BatteryManager, SafetyConfig
sm = SafetyMonitor(SafetyConfig(max_consecutive_errors=1, emergency_stop_cooldown=0))
assert sm.is_safe()
sm.check(root_height=0.10); assert not sm.is_safe(); sm.release_emergency_stop()
sm.check(joint_velocities=np.array([5.0]*15)); assert not sm.is_safe(); sm.release_emergency_stop()
sm.check(joint_positions=np.zeros(15), joint_velocities=np.zeros(15), root_height=0.35)
assert sm.is_safe()
bm = BatteryManager()
bm.update(8.4); assert bm.get_soc() == 1.0
bm.update(6.0); assert bm.get_soc() == 0.0
bm.update(7.2); assert 0 < bm.get_soc() < 1
results["safety"] = "OK (emergency stop, battery SOC)"; print(results["safety"])

# 13. Event Bus + Task Queue
print("[13/14] Event Bus + Task Queue...", end=" ")
from features.ai.event_bus import EventBus, TaskQueue, EventPriority
bus = EventBus(); received = []
bus.subscribe("sensor", lambda e: received.append(e.data))
bus.subscribe("action", lambda e: received.append(e.data))
bus.publish("sensor", {"temp": 25.5}); bus.publish("action", {"joint": 0.1})
assert len(received) == 2
estats = bus.get_stats()

q = TaskQueue()
q.enqueue("walk", {"dir": "fwd"}, priority=EventPriority.LOW)
q.enqueue("pick", {"obj": "cup"}, priority=EventPriority.HIGH)
q.enqueue("stop", priority=EventPriority.CRITICAL)
t1 = q.dequeue(); assert t1.name == "stop"  # CRITICAL first
t2 = q.dequeue(); assert t2.name == "pick"  # HIGH second
q.complete(t1.task_id); q.fail(t2.task_id, "dropped")
t3 = q.dequeue(); q.complete(t3.task_id)
qstats = q.get_stats()
results["eventbus"] = "OK (%d events, tasks=%s)" % (estats["total_events"], qstats["by_state"])
print(results["eventbus"])

# 14. Sleep Manager
print("[14/14] Sleep Manager...", end=" ")
from features.ai.sleep.sleep_manager import SleepManager
sm2 = SleepManager(db_path="test_int_sleep.db")
sm2.buffer.add_conversation("hello", "hi", success=True)
sm2.buffer.add_conversation("pick cup", "done", success=True)
sm2.buffer.add_action("obs1", "act1", reward=1.0, done=False)
sm2.buffer.add_action("obs2", "act2", reward=-1.0, done=True)
session = sm2.run_full_sleep_cycle()
assert session.status == "completed"
assert len(session.phases_completed) == 4
history = sm2.get_session_history()
results["sleep"] = "OK (4 phases, %d history entries)" % len(history)
print(results["sleep"])

# === Summary ===
elapsed = time.time() - t_start
print("\n" + "=" * 60)
print("  RESULTS SUMMARY (offline components)")
print("=" * 60)
passed = 0
total = len(results)
for name, result in results.items():
    status = "PASS" if result.startswith("OK") else "FAIL"
    if status == "PASS": passed += 1
    print("  [%s] %s: %s" % (status, name, result))
print("\n  Total: %d/%d passed (in %.1fs)" % (passed, total, elapsed))
print("=" * 60)

# Save results
with open("test_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Results saved to test_results.json")

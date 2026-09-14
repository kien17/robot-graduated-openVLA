"""Full integration test - all components."""
import sys
import time
import json
import numpy as np
sys.path.insert(0, '.')

results = {}

print("=" * 60)
print("  FULL INTEGRATION TEST")
print("=" * 60)

# 1. Simulation
print("\n[1/15] Simulation...")
try:
    from features.simulation.environments.otto_env import OttoHumanoidEnv
    env = OttoHumanoidEnv(render=False)
    obs, _ = env.reset()
    r = sum(env.step(env.action_space.sample())[1] for _ in range(100))
    env.close()
    results["simulation"] = "OK (reward=%.1f)" % r
except Exception as e:
    results["simulation"] = "FAIL: %s" % e
print("  " + results["simulation"])

# 2. Servo
print("[2/15] Servo...")
try:
    from features.hardware.esp32.servo_ctrl import MockServoController
    c = MockServoController(); c.initialize()
    c.set_target("left_hip_pitch", -0.5)
    for _ in range(10): c.update(0.01)
    assert abs(c.get_angles()["left_hip_pitch"] - (-0.5)) < 0.01
    c.go_home()
    for _ in range(10): c.update(0.01)
    for v in c.get_angles().values():
        assert abs(v) < 0.001
    results["servo"] = "OK"
except Exception as e:
    results["servo"] = "FAIL: %s" % e
print("  " + results["servo"])

# 3. IMU
print("[3/15] IMU...")
try:
    from features.hardware.esp32.sensors import IMU
    imu = IMU(); imu.initialize(); imu.calibrate()
    d = imu.read()
    assert 0.99 < np.linalg.norm(d.orientation) < 1.01
    results["imu"] = "OK"
except Exception as e:
    results["imu"] = "FAIL: %s" % e
print("  " + results["imu"])

# 4. Encoders
print("[4/15] Encoders...")
try:
    from features.hardware.esp32.sensors import EncoderArray
    enc = EncoderArray(16); enc.initialize()
    d = enc.read()
    assert len(d.positions) == 16 and len(d.velocities) == 16
    results["encoders"] = "OK"
except Exception as e:
    results["encoders"] = "FAIL: %s" % e
print("  " + results["encoders"])

# 5. Battery
print("[5/15] Battery...")
try:
    from features.hardware.esp32.sensors import BatteryMonitor
    bat = BatteryMonitor()
    v = bat.read_voltage()
    p = bat.get_battery_percent()
    assert 0 < v < 100 and 0 <= p <= 100
    results["battery"] = "OK (%.2fV, %.0f%%)" % (v, p)
except Exception as e:
    results["battery"] = "FAIL: %s" % e
print("  " + results["battery"])

# 6. ESP32 Bridge
print("[6/15] ESP32 Bridge...")
try:
    from features.hardware.esp32.bridge import MockESP32Bridge, ActionCommand
    b = MockESP32Bridge(); b.connect()
    sd = b.receive_sensor_data()
    assert isinstance(sd.joint_positions, list) and len(sd.joint_positions) == 17
    cmd = ActionCommand(timestamp=time.time(), joint_positions=[0.1]*17, joint_velocities=[0.0]*17)
    assert b.send_action(cmd)
    results["bridge"] = "OK"
except Exception as e:
    results["bridge"] = "FAIL: %s" % e
print("  " + results["bridge"])

# 7. OpenVLA
print("[7/15] OpenVLA...")
try:
    from features.ai.models.openvla_wrapper import OpenVLAWrapper
    from PIL import Image
    vla = OpenVLAWrapper(); vla.load_model()
    a = vla.predict_action(Image.new("RGB", (224, 224)), "test")
    assert a.shape == (15,)
    chunk = vla.predict_action_chunk(Image.new("RGB", (224, 224)), "test", horizon=5)
    assert chunk.shape == (5, 15)
    results["openvla"] = "OK (chunk=%s)" % str(chunk.shape)
except Exception as e:
    results["openvla"] = "FAIL: %s" % e
print("  " + results["openvla"])

# 8. Episodic Memory
print("[8/15] Episodic Memory...")
try:
    from features.ai.memory.episodic import EpisodicMemory
    m = EpisodicMemory(db_path="test_int_ep.db")
    m.store_conversation("hello", "hi")
    m.store_conversation("pick cup", "okay")
    m.store_action("pick", "success", True)
    m.store_action("drop", "failed", False)
    recent = m.query_recent(hours=1)
    by_type = m.query_by_type("conversation")
    stats = m.get_stats()
    assert len(recent) >= 4
    assert stats["total_episodes"] >= 4
    results["episodic"] = "OK (%d episodes)" % stats["total_episodes"]
except Exception as e:
    results["episodic"] = "FAIL: %s" % e
print("  " + results["episodic"])

# 9. Semantic Memory
print("[9/15] Semantic Memory...")
try:
    from features.ai.memory.semantic import SemanticMemory
    m = SemanticMemory(db_path="test_int_sem.db")
    m.store_fact("user_name", "Minh", 0.9, "conversation")
    m.store_fact("fav_color", "blue", 0.7, "learned")
    m.store_fact("cup_pos", [0.5, 0.2, 0.3], 0.8, "vision")
    m.store_visual_description("red cup", "small red cup on table", [0.5, 0.2, 0.3], 0.9)
    assert m.get_fact("user_name") == "Minh"
    assert m.get_fact("cup_pos") == [0.5, 0.2, 0.3]
    stats = m.get_stats()
    export = m.export_knowledge()
    results["semantic"] = "OK (%d facts, %d visual)" % (stats["total_facts"], stats["total_visual_descriptions"])
except Exception as e:
    results["semantic"] = "FAIL: %s" % e
print("  " + results["semantic"])

# 10. Working Memory
print("[10/15] Working Memory...")
try:
    from features.ai.memory.working import WorkingMemory
    w = WorkingMemory()
    w.add("context", "robot in kitchen")
    w.add("task", "pick up cup", priority=2)
    w.add("goal", "serve water", priority=3)
    w.add_dialogue("Hello", "Hi there!")
    w.add_dialogue("Pick cup", "Okay, picking up.")
    ctx = w.get_context_string()
    recent = w.get_recent_dialogue(3)
    stats = w.get_stats()
    assert "kitchen" in ctx and len(recent) == 2
    results["working"] = "OK (%d slots, %d dialogue)" % (stats["total_slots"], stats["dialogue_turns"])
except Exception as e:
    results["working"] = "FAIL: %s" % e
print("  " + results["working"])

# 11. Procedural Memory
print("[11/15] Procedural Memory...")
try:
    from features.ai.memory.procedural import ProceduralMemory
    p = ProceduralMemory(db_path="test_int_proc.db")
    p.store_skill("pick_cup", "Pick up a cup", [[0.1, 0.2]] * 10)
    p.store_skill("walk_fwd", "Walk forward")
    p.record_attempt("pick_cup", True)
    p.record_attempt("pick_cup", True)
    p.record_attempt("pick_cup", False)
    p.record_attempt("walk_fwd", True)
    skill = p.get_skill("pick_cup")
    best = p.get_best_skills()
    stats = p.get_stats()
    assert skill.success_rate == 2.0 / 3.0
    results["procedural"] = "OK (%d skills, avg_rate=%.2f)" % (stats["total_skills"], stats["avg_success_rate"])
except Exception as e:
    results["procedural"] = "FAIL: %s" % e
print("  " + results["procedural"])

# 12. Safety Monitor + BatteryManager
print("[12/15] Safety + Battery...")
try:
    from features.ai.safety import SafetyMonitor, BatteryManager
    sm = SafetyMonitor()
    assert sm.is_safe()
    # Test fallen
    sm.check(root_height=0.10)
    assert not sm.is_safe()
    sm.release_emergency_stop()
    # Test velocity
    sm.check(joint_velocities=np.array([5.0] * 15))
    assert not sm.is_safe()
    sm.release_emergency_stop()
    # Test ok
    sm.check(joint_positions=np.zeros(15), joint_velocities=np.zeros(15), root_height=0.35)
    assert sm.is_safe()
    # Battery
    bm = BatteryManager()
    bm.update(8.4); assert bm.get_soc() == 1.0
    bm.update(6.0); assert bm.get_soc() == 0.0
    bm.update(7.2); assert 0.0 < bm.get_soc() < 1.0
    results["safety"] = "OK"
except Exception as e:
    results["safety"] = "FAIL: %s" % e
print("  " + results["safety"])

# 13. Event Bus + Task Queue
print("[13/15] Event Bus + Task Queue...")
try:
    from features.ai.event_bus import EventBus, TaskQueue, EventPriority
    bus = EventBus()
    received = []
    bus.subscribe("sensor", lambda e: received.append(e.data))
    bus.subscribe("action", lambda e: received.append(e.data))
    bus.publish("sensor", {"temp": 25.5}, source="imu")
    bus.publish("action", {"joint": 0.1}, source="vla")
    assert len(received) == 2
    stats = bus.get_stats()
    assert stats["total_events"] == 2

    q = TaskQueue()
    t1 = q.enqueue("walk", {"dir": "fwd"}, priority=EventPriority.NORMAL)
    t2 = q.enqueue("pick", {"obj": "cup"}, priority=EventPriority.HIGH)
    task = q.dequeue()
    assert task.name == "pick"  # HIGH priority first
    q.complete(task.task_id, result="done")
    task2 = q.dequeue()
    q.fail(task2.task_id, "dropped")
    qstats = q.get_stats()
    results["eventbus"] = "OK (%d events, tasks=%s)" % (stats["total_events"], qstats["by_state"])
except Exception as e:
    results["eventbus"] = "FAIL: %s" % e
print("  " + results["eventbus"])

# 14. Sleep Manager
print("[14/15] Sleep Manager...")
try:
    from features.ai.sleep.sleep_manager import SleepManager
    sm = SleepManager(db_path="test_int_sleep.db")
    sm.buffer.add_conversation("hello", "hi", success=True)
    sm.buffer.add_conversation("pick cup", "done", success=True)
    sm.buffer.add_action("obs1", "act1", reward=1.0, done=False)
    sm.buffer.add_action("obs2", "act2", reward=-1.0, done=True)
    session = sm.run_full_sleep_cycle()
    history = sm.get_session_history()
    assert session.status == "completed"
    assert len(session.phases_completed) == 4
    results["sleep"] = "OK (phases=%s, history=%d)" % (session.phases_completed, len(history))
except Exception as e:
    results["sleep"] = "FAIL: %s" % e
print("  " + results["sleep"])

# 15. Language Pipeline (Mock)
print("[15/15] Language Pipeline (mock)...")
try:
    from features.ai.language.pipeline import LanguagePipeline
    pipe = LanguagePipeline()
    pipe.initialize()
    r1 = pipe.process(text_input="Hello robot!")
    r2 = pipe.process(text_input="Pick up the red cup")
    r3 = pipe.process(text_input="What is your name?")
    assert r1["response"] and r2["response"] and r3["response"]
    status = pipe.get_status()
    results["language_mock"] = "OK (3 responses, LLM_loaded=%s)" % status["llm_loaded"]
except Exception as e:
    results["language_mock"] = "FAIL: %s" % e
print("  " + results["language_mock"])

# Summary
print("\n" + "=" * 60)
print("  RESULTS SUMMARY")
print("=" * 60)
passed = 0
total = len(results)
for name, result in results.items():
    status = "PASS" if result.startswith("OK") else "FAIL"
    if status == "PASS": passed += 1
    print("  [%s] %s: %s" % (status, name, result))
print("\n  Total: %d/%d passed" % (passed, total))
print("=" * 60)

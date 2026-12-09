import numpy as np
import pytest

from features.simulation.actuator_model import MG995ActuatorModel
from features.simulation.rx238_sim import Rx238Sim


def test_delay_steps_respected():
    model = MG995ActuatorModel(num_joints=1, dt=0.02, delay_steps=2, tau=1e-6, max_speed_rad_s=100.0, deadband_rad=0.0)
    model.reset(initial=np.zeros(1))
    # delay_steps=2 means command appears after 2 control steps
    y1 = model.step(np.array([1.0]))
    y2 = model.step(np.array([1.0]))
    y3 = model.step(np.array([1.0]))
    assert np.allclose(y1, 0.0, atol=1e-6)
    assert np.allclose(y2, 0.0, atol=1e-6)
    assert y3[0] > 0.99  # arrives on 3rd step (after 2-step delay)


def test_speed_limit_not_exceeded():
    dt = 0.02
    max_speed = 3.5
    model = MG995ActuatorModel(num_joints=1, dt=dt, delay_steps=0, tau=1e-6, max_speed_rad_s=max_speed, deadband_rad=0.0)
    model.reset(initial=np.zeros(1))
    prev = 0.0
    for _ in range(20):
        y = model.step(np.array([2.0]))[0]
        delta = abs(y - prev)
        assert delta <= max_speed * dt + 1e-9
        prev = y
    assert prev <= 2.0 + 1e-9


def test_deadband_holds_small_commands():
    model = MG995ActuatorModel(num_joints=1, dt=0.02, delay_steps=0, tau=1e-6, max_speed_rad_s=100.0, deadband_rad=0.015)
    model.reset(initial=np.zeros(1))
    # within deadband -> should not move
    y_small = model.step(np.array([0.01]))[0]
    assert abs(y_small) < 1e-6

    # outside deadband -> should move toward target (minus backlash offset effect)
    y_big = model.step(np.array([0.1]))[0]
    assert y_big > 0.05


def test_reset_randomize_bounds():
    model = MG995ActuatorModel(num_joints=3, dt=0.02, delay_steps=2, delay_steps_min=1, delay_steps_max=3,
                               tau=0.055, tau_min=0.04, tau_max=0.07)
    for seed in range(10):
        model.reset(seed=seed, randomize=True)
        assert 1 <= model.delay_steps <= 3
        assert 0.04 <= model.tau <= 0.07


def test_dynamics_scale_interpolates_ideal_and_realistic_response():
    model = MG995ActuatorModel(num_joints=1, dt=0.02)
    model.set_dynamics_scale(0.0)
    assert model.delay_steps == 0
    assert model.tau == pytest.approx(0.005)
    assert model.step(np.array([1.0]))[0] == pytest.approx(0.6)

    model.set_dynamics_scale(1.0)
    assert model.delay_steps == 2
    assert model.tau == pytest.approx(0.055)

    model.set_dynamics_scale(0.5)
    model.reset()
    assert model.delay_steps == 1
    assert model.tau == pytest.approx(0.03)


def test_rx238_sim_realistic_servo_runs_100_steps():
    sim = Rx238Sim(realistic_servo=True, servo_cfg={"delay_steps": 2, "tau": 0.05})
    try:
        sim.reset()
        target = np.zeros(17)
        target[0] = 0.3
        target[7] = -0.2
        sim.set_target(target)
        last = None
        for _ in range(100):
            last = sim.step()
        assert last is not None
        assert np.isfinite(last["joint_pos"]).all()
        assert np.isfinite(last["joint_vel"]).all()
        # with realistic servo, joint should move toward target but not be NaN/unstable
        pos = last["joint_pos"]
        assert abs(pos[0]) > 0.01
    finally:
        sim.close()

import numpy as np
import pytest

from features.simulation.environments.rx238_residual_env import (
    ACTOR_OBS_DIM,
    OBS_DIM,
    Rx238ResidualWalkEnv,
)
from features.simulation.train_residual_ppo import _extract_mlp_policy, build_model


def test_zero_curriculum_keeps_nominal_physics_and_disables_pushes():
    env = Rx238ResidualWalkEnv(
        max_steps=10,
        randomize_command=False,
        seed=7,
        curriculum_level=0.0,
    )
    try:
        obs, _ = env.reset(seed=7)

        assert obs["policy"].shape == (ACTOR_OBS_DIM,)
        assert obs["critic"].shape == (OBS_DIM,)
        assert np.array_equal(obs["policy"], obs["critic"][:ACTOR_OBS_DIM])
        assert env._push_countdown == env.max_steps + 1
        assert env._push_duration == 0
        assert np.array_equal(env.sim.model.body_mass, env.sim._nominal_body_mass)

        env._push_countdown = 0
        env._apply_random_push()
        assert np.all(env.sim.data.xfrc_applied == 0.0)
    finally:
        env.close()


def test_full_curriculum_delays_push_and_respects_force_bounds():
    env = Rx238ResidualWalkEnv(
        max_steps=500,
        randomize_command=False,
        seed=9,
        curriculum_level=1.0,
    )
    try:
        env.reset(seed=9)

        assert 150 <= env._push_countdown <= 220
        env._push_countdown = 1
        env._apply_random_push()

        force = np.linalg.norm(env._push_force)
        assert 5.0 <= force <= 15.0
        assert 5 <= env._push_duration <= 15
    finally:
        env.close()


def test_episode_truncates_at_configured_step_count():
    env = Rx238ResidualWalkEnv(
        max_steps=3,
        command=(0.0, 0.0, 0.0),
        randomize_command=False,
        curriculum_level=0.0,
    )
    try:
        obs, _ = env.reset(seed=3)
        for index in range(3):
            obs, _, terminated, truncated, _ = env.step(np.zeros(10, dtype=np.float32))
            assert not terminated
            assert truncated is (index == 2)
    finally:
        env.close()


@pytest.mark.parametrize("level", [-0.01, 1.01, float("nan")])
def test_curriculum_level_rejects_values_outside_unit_interval(level):
    env = Rx238ResidualWalkEnv(max_steps=10, curriculum_level=0.0)
    try:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            env.set_curriculum_level(level)
    finally:
        env.close()


def test_asymmetric_policy_hides_privileged_velocity_from_actor():
    env = Rx238ResidualWalkEnv(
        max_steps=10,
        command=(0.10, 0.0, 0.0),
        randomize_command=False,
        curriculum_level=0.0,
    )
    try:
        model = build_model(env, n_steps=4, batch_size=4, device="cpu")
        obs, _ = env.reset(seed=17)
        changed_critic_obs = obs["critic"].copy()
        changed_critic_obs[-3:] += np.array([0.5, -0.25, 0.2], dtype=np.float32)

        action, _ = model.predict(obs, deterministic=True)
        changed_action, _ = model.predict(
            {"policy": obs["policy"], "critic": changed_critic_obs},
            deterministic=True,
        )
        assert np.allclose(action, changed_action)

        model.learn(total_timesteps=4)
        payload = _extract_mlp_policy(model)
        assert payload["obs_dim"] == ACTOR_OBS_DIM
        assert payload["critic_obs_dim"] == OBS_DIM
        assert len(payload["layers"][0]["weight"][0]) == ACTOR_OBS_DIM
    finally:
        env.close()

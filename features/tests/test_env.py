import sys
sys.path.insert(0, '.')
from features.simulation.environments.otto_env import OttoHumanoidEnv

env = OttoHumanoidEnv(render=False)
obs, _ = env.reset()
print("Observation shape:", obs.shape)
print("Action shape:", env.action_space.shape)
print("Initial height:", round(env.data.qpos[2], 3), "m")

total_reward = 0
for i in range(500):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    if i % 100 == 0:
        print("Step %d: height=%.3fm, reward=%.3f" % (i, info["height"], reward))

    if terminated or truncated:
        print("Episode ended at step %d" % i)
        break

print("Total reward: %.2f" % total_reward)
env.close()
print("Environment test OK!")

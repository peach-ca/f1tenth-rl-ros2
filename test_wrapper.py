import os
import numpy as np
import gymnasium as gym
import f1tenth_gym
from wrapper import F1TenthWrapper

CENTERLINE = os.path.expanduser("~/f1tenth_rl/f1tenth_gym/maps/Spielberg/Spielberg_centerline.csv")

env = gym.make("f1tenth_gym:f1tenth-v0", config={"map": "Spielberg", "num_agents": 1})
env = F1TenthWrapper(env, CENTERLINE)
obs, info = env.reset()
print("観測の形:", obs.shape)

total = 0.0
for t in range(50):
    obs, r, term, trunc, info = env.step(np.array([0.0, 0.0]))   # まっすぐ、中くらいの速度
    total += r
print("50ステップの合計報酬:", round(total, 3))
import gymnasium as gym
import numpy as np
import f1tenth_gym

env = gym.make(
    "f1tenth_gym:f1tenth-v0",
    config={"map": "Spielberg", "num_agents": 1},
    render_mode="human",
)
obs, info = env.reset()

# 観測の中身を確認
for k, v in obs.items():
    print(k, type(v), getattr(v, "shape", v))

# 少し右に切りながら 2 m/s で走らせる
for t in range(500):
    action = np.array([[0.05, 2.0]])   # [[ステアリング角(rad), 速度(m/s)]] × 台数
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    if terminated or truncated:
        print("終了 step:", t)
        break
env.close()
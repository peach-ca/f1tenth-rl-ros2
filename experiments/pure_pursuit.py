import os
import numpy as np
import gymnasium as gym
import f1tenth_gym

CENTERLINE = os.path.expanduser("~/f1tenth_rl/f1tenth_gym/maps/Spielberg/Spielberg_centerline.csv")

# ① 中心線を読み込む
cl = np.loadtxt(CENTERLINE, delimiter=",", comments="#")
path = cl[:, :2]

env = gym.make("f1tenth_gym:f1tenth-v0",
               config={"map": "Spielberg", "num_agents": 1},
               render_mode="human")
obs, info = env.reset()

for t in range(20000):          # ← 5000 から 20000 に変更
    # ② 車の位置と向きを取り出す
    x = obs["poses_x"][0]
    y = obs["poses_y"][0]
    theta = obs["poses_theta"][0]

    # ③ 一番近い中心線の点の番号 i を探す
    p = np.array([x, y])
    i = np.argmin(np.linalg.norm(path - p, axis=1))

    # ④ 少し先の点を選ぶ
    target = path[(i + 5) % len(path)]

    # ⑤-1 目標が地図上で車からどれだけ離れているか
    dx = target[0] - x
    dy = target[1] - y

    # ⑤-2 それを「車から見た前・左」に直す
    front = np.cos(theta) * dx + np.sin(theta) * dy
    left = -np.sin(theta) * dx + np.cos(theta) * dy

    # ⑤-3 目標に向かうハンドル角を計算する
    WHEELBASE = 0.33
    dist2 = front**2 + left**2
    steer = np.arctan(2 * WHEELBASE * left / dist2)
    steer = np.clip(steer, -0.4, 0.4)

    if t % 500 == 0:
        print(t, "前:", round(front, 2), "左:", round(left, 2),
              "steer:", round(steer, 3), "周回:", obs["lap_counts"][0])

    obs, r, term, trunc, info = env.step(np.array([[steer, 2.0]]))
    env.render()
    if term or trunc:
        break

print("終了 step:", t, "周回:", obs["lap_counts"][0])
env.close()
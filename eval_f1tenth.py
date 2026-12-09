from stable_baselines3 import PPO
from train_f1tenth import make_env

model = PPO.load("ppo_f1tenth")
env = make_env()                 # render_mode を指定しない → 画面を出さない
obs, info = env.reset()

total = 0.0
for t in range(100000):
    action, _ = model.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env.step(action)
    total += r
    if term or trunc:
        break

# 結果をまとめる
u = env.unwrapped                # wrapper の中の gym 本体
laps = int(u.lap_counts[0])
crashed = bool(u.collisions[0])
time_s = (t + 1) * 0.01
dist = total + (10 if crashed else 0)   # 衝突の −10 を戻して、進んだ距離にする

print("周回:", laps, " 衝突:", "あり" if crashed else "なし")
print("走った時間:", round(time_s, 1), "秒  進んだ距離:", round(dist, 1), "m")
print("平均速度:", round(dist / time_s, 2), "m/s")
if laps >= 1:
    print("1周の平均タイム:", round(u.lap_times[0] / laps, 1), "秒")
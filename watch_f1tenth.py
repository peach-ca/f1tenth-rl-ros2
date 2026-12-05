from stable_baselines3 import PPO
from train_f1tenth import make_env

model = PPO.load("ppo_f1tenth")
env = make_env(render_mode="human")
obs, info = env.reset()
total = 0.0
for t in range(100000):
    action, _ = model.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env.step(action)
    total += r
    env.render()
    if term or trunc:
        break
print(f"終了 step: {t}, 合計報酬: {total:.1f}, コース1周: {env.track_len:.1f} m")
env.close()
import gymnasium as gym
from stable_baselines3 import PPO

# --- 学習 ---
env = gym.make("CartPole-v1")
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tb_logs/")
model.learn(total_timesteps=50_000)
model.save("ppo_cartpole")

# --- 読み込んで走らせる ---
model = PPO.load("ppo_cartpole")
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
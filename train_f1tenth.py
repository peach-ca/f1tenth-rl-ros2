import os
import gymnasium as gym
import f1tenth_gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from wrapper import F1TenthWrapper

CENTERLINE = os.path.expanduser("~/f1tenth_rl/f1tenth_gym/maps/Spielberg/Spielberg_centerline.csv")


def make_env(render_mode=None):
    env = gym.make("f1tenth_gym:f1tenth-v0",
                   config={"map": "Spielberg", "num_agents": 1},
                   render_mode=render_mode)
    return F1TenthWrapper(env, CENTERLINE)


if __name__ == "__main__":
    env = make_env()
    check_env(env)   # ラッパーの形が SB3 の決まりに合っているか確認
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tb_logs/")
    model.learn(total_timesteps=200_000)
    model.save("ppo_f1tenth")
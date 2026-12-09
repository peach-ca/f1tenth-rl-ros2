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
    return F1TenthWrapper(env, CENTERLINE, v_max=5.0)


if __name__ == "__main__":
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import CheckpointCallback

    check_env(make_env())                          # 1台で形を確認
    env = make_vec_env(make_env, n_envs=8)         # 8台を同時に走らせる
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tb_logs/")
    ckpt = CheckpointCallback(save_freq=50_000, save_path="./checkpoints/",
                              name_prefix="ppo_f1tenth")   # 途中経過も保存
    model.learn(total_timesteps=1_000_000, callback=ckpt)
    model.save("ppo_f1tenth")
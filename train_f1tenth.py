"""Train a PPO agent to race on an F1TENTH track.

Examples:
    # Train from scratch on Austin
    python train_f1tenth.py --map Austin --save ppo_f1tenth_Austin

    # Continue training from an existing model
    python train_f1tenth.py --map Austin --load ppo_f1tenth_Austin --save ppo_f1tenth_Austin_v2
"""
import argparse
import os

import gymnasium as gym
import f1tenth_gym  # noqa: F401  (registers the f1tenth-v0 environment)
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from wrapper import F1TenthWrapper

MAPS_DIR = os.path.expanduser(
    os.environ.get("F1TENTH_MAPS_DIR", "~/f1tenth_rl/f1tenth_gym/maps")
)


def make_env(map_name, render_mode=None, v_max=8.0):
    """Create a single F1TENTH environment wrapped for RL training."""
    centerline = f"{MAPS_DIR}/{map_name}/{map_name}_centerline.csv"
    env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={"map": map_name, "num_agents": 1},
        render_mode=render_mode,
    )
    return F1TenthWrapper(env, centerline, v_max=v_max)


def parse_args():
    p = argparse.ArgumentParser(description="Train PPO on F1TENTH")
    p.add_argument("--map", default="Austin", help="track name (folder in maps/)")
    p.add_argument("--v-max", type=float, default=8.0, help="maximum speed [m/s]")
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8, help="number of parallel envs")
    p.add_argument("--load", default=None,
                   help="model to continue training from (omit to train from scratch)")
    p.add_argument("--save", required=True, help="name of the model file to save")
    p.add_argument("--checkpoint-every", type=int, default=50_000,
                   help="save a checkpoint every N total timesteps")
    return p.parse_args()


if __name__ == "__main__":
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env

    args = parse_args()
    env_kwargs = {"map_name": args.map, "v_max": args.v_max}

    check_env(make_env(**env_kwargs))
    env = make_vec_env(make_env, n_envs=args.n_envs, env_kwargs=env_kwargs)

    resume = args.load is not None
    if resume:
        model = PPO.load(args.load, env=env, tensorboard_log="./tb_logs/")
    else:
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tb_logs/")

    # CheckpointCallback counts calls to env.step(), which advance all envs at once.
    ckpt = CheckpointCallback(
        save_freq=max(args.checkpoint_every // args.n_envs, 1),
        save_path=f"./checkpoints/{args.save}/",
        name_prefix=args.save,
    )
    model.learn(
        total_timesteps=args.timesteps,
        callback=ckpt,
        tb_log_name=args.save,
        reset_num_timesteps=not resume,
    )
    model.save(args.save)
    print(f"Saved model to {args.save}.zip")

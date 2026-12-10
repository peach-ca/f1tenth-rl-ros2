"""Evaluate a trained PPO agent on an F1TENTH track.

Example:
    python eval_f1tenth.py --model ppo_f1tenth_Austin_v2 --map Austin --v-max 8.0

    # Save the run as a GIF (first 15 s, real speed)
    python eval_f1tenth.py --model ppo_f1tenth_Austin_v2 --record results/demo_v2.gif --record-seconds 15

    # Save one lap at 4x speed
    python eval_f1tenth.py --model ppo_f1tenth_Austin_v2 --record results/demo_v2.gif --record-seconds 55 --speedup 4

Use the same --v-max that the model was trained with.
"""
import argparse

from stable_baselines3 import PPO

from train_f1tenth import make_env

DT = 0.01            # simulation timestep [s]
CRASH_PENALTY = 10   # must match the crash penalty in wrapper.py


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate PPO on F1TENTH")
    p.add_argument("--model", required=True, help="model file to load (without .zip)")
    p.add_argument("--map", default="Austin")
    p.add_argument("--v-max", type=float, default=8.0,
                   help="must match the value used in training")
    p.add_argument("--render", action="store_true", help="show the simulator window")
    p.add_argument("--record", default=None,
                   help="save the run to this file (.gif or .mp4) instead of showing it")
    p.add_argument("--record-seconds", type=float, default=None,
                   help="only record the first N simulated seconds")
    p.add_argument("--speedup", type=int, default=1,
                   help="playback speed of the recording (e.g. 4 = 4x faster)")
    p.add_argument("--fps", type=int, default=25, help="frames per second of the recording")
    return p.parse_args()


def save_recording(frames, path, fps):
    """Save a list of RGB frames as a GIF (Pillow) or a video such as MP4 (imageio)."""
    if not frames or frames[0] is None:
        raise RuntimeError("No frames were captured. Does this f1tenth_gym version "
                           "support render_mode='rgb_array'?")
    if path.endswith(".gif"):
        from PIL import Image
        images = [Image.fromarray(f) for f in frames]
        images[0].save(path, save_all=True, append_images=images[1:],
                       duration=round(1000 / fps), loop=0)
    else:
        import imageio.v2 as imageio
        imageio.mimsave(path, frames, fps=fps)
    print(f"Saved {len(frames)} frames to {path}")


def main():
    args = parse_args()
    model = PPO.load(args.model)
    if args.record:
        render_mode = "rgb_array"
    elif args.render:
        render_mode = "human"
    else:
        render_mode = None
    env = make_env(map_name=args.map, v_max=args.v_max, render_mode=render_mode)
    obs, info = env.reset()

    # Grab one frame every `every` simulation steps, so the video plays at
    # `speedup` times real speed when shown at `fps` frames per second.
    every = max(round(args.speedup / (args.fps * DT)), 1)
    frames = []

    total = 0.0
    for t in range(100_000):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        total += r
        if args.render:
            env.render()
        if args.record and t % every == 0:
            if args.record_seconds is None or t * DT <= args.record_seconds:
                frames.append(env.render())
        if term or trunc:
            break

    if args.record:
        save_recording(frames, args.record, args.fps)

    u = env.unwrapped
    laps = int(u.lap_counts[0])
    crashed = bool(u.collisions[0])
    time_s = (t + 1) * DT
    dist = total + (CRASH_PENALTY if crashed else 0)  # reward = progress [m] - crash penalty

    print(f"Laps: {laps}   Crashed: {'yes' if crashed else 'no'}")
    print(f"Time: {time_s:.1f} s   Distance: {dist:.1f} m")
    print(f"Average speed: {dist / time_s:.2f} m/s")
    if laps >= 1:
        print(f"Average lap time: {u.lap_times[0] / laps:.1f} s")
    env.close()


if __name__ == "__main__":
    main()
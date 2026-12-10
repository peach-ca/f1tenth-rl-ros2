# f1tenth-rl-ros2

Training a racing policy for a 1/10-scale autonomous car with reinforcement learning (PPO) in the [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym) simulator, with the goal of running it as a local control node on **ROS 2**.

F1TENTH（1/10 スケールの自動運転レースカー）のシミュレータで、強化学習（PPO）による走行方策を学習し、最終的に ROS 2 上の局所制御ノードとして動かすプロジェクトです。

![demo](results/demo_v2.gif)

*The current best model (v2) driving one lap of the Austin track, shown at 4x speed.*

## Status

- ✅ Train PPO in f1tenth_gym (without ROS) and complete two laps of **Spielberg** (3.1 m/s average, about 112 s per lap, speed limit 3.0 m/s)
- ✅ Add upcoming centerline points to the observation
- ✅ Complete two laps of **Austin** without crashing (**54.2 s per lap**, 7.76 m/s average, speed limit 8.0 m/s)
- 🔄 Set up ROS 2 ([f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros), Docker)
- ⬜ Richer observations (previous action), blind corners, opponent cars
- ⬜ Export the policy to ONNX and run inference in ROS 2

## Results on Austin

| Version | Trained on | Max speed | Result on Austin | Avg lap time | Avg speed |
|---|---|---|---|---|---|
| v0 | Spielberg | 8.0 m/s | Crashed after 52 m | – | 7.43 m/s |
| v1 | Austin, from scratch (1M steps) | 8.0 m/s | 2 laps, no crash | 70.4 s | 5.98 m/s |
| **v2** | **Austin, continued from v1 (+1M steps)** | **8.0 m/s** | **2 laps, no crash** | **54.2 s** | **7.76 m/s** |
| v3 | Austin, continued from v2 (+1M steps) | 10.0 m/s | Crashed after 308 m | – | 9.49 m/s |

### Learning curve

![learning curve](results/ep_rew_mean.png)

Mean episode reward during training (green: v1, orange: v2, continued from v1). Because the reward is the distance travelled, the y-axis is roughly the distance in metres covered per episode.

- **0.2M–0.7M steps:** the reward stayed around 30–40. The agent could not get past an early corner.
- **0.7M–1.0M steps:** it learned to handle that corner, and the reward increased quickly.
- **1.0M–2.0M steps:** continued training (v2) raised the reward from about 170 to about 435.

The reward during training is lower than in evaluation, because PPO adds random noise to its actions during training for exploration, which sometimes causes crashes. Evaluation uses deterministic actions.

## What I learned

### 1. Training and evaluation must use the same conditions

The first model performed well in training (about 380 m per episode on average) but crashed after only 52 m during evaluation. The cause was that `make_env()` defaulted to the **Spielberg** track, so the agent had been trained on a different track from the one I evaluated it on. After training on Austin, the agent completed two laps.

To prevent this from happening again, `map_name` is now a required argument, and the speed limit is passed explicitly to both training and evaluation.

### 2. Continued training made the car faster, even without a speed reward

The reward is the distance travelled along the centerline. Continuing training from v1 reduced the lap time from 70.4 s to 54.2 s. Because PPO discounts future rewards (`gamma = 0.99`), covering the same distance sooner gives a higher return, so the agent learns to drive faster without an explicit speed term. v2 drives at 97% of the speed limit on average.

### 3. A small crash penalty encourages risky driving

Raising the speed limit to 10.0 m/s (v3) made the car faster (9.49 m/s average) but it crashed in a corner on the first lap. The crash penalty (−10) is worth only about 10 m of progress, so driving at full speed and occasionally crashing still earns more reward than slowing down for corners. Possible fixes are a larger crash penalty, a lap-completion bonus, or raising the speed limit gradually (curriculum learning).

## Method

- **Algorithm:** PPO (`MlpPolicy`, Stable-Baselines3 default hyperparameters), 8 parallel environments
- **Observation (129 values, all scaled to [−1, 1]):**
  - **LiDAR (108):** every 10th beam of the 1,080-beam scan, clipped at 10 m and divided by 10
  - **Speed (1):** current forward speed divided by `v_max`
  - **Upcoming path (20):** the next 10 centerline points, given as forward and left distances from the car (vehicle frame), divided by 5 m
- **Action (2 values in [−1, 1]):**
  - **Steering:** multiplied by 0.4 rad
  - **Speed:** mapped linearly to [0.5, `v_max`] m/s
- **Reward:** distance travelled along the centerline since the last step [m] (the closest centerline point is used as the car's position, and the start/finish line is handled correctly), and −10 on collision
- **Episode end:** collision, two completed laps, or 100,000 steps

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate

git clone https://github.com/f1tenth/f1tenth_gym.git
cd f1tenth_gym && git checkout v1.0.0 && pip install -e . && cd ..

pip install -r requirements.txt
```

Each track needs its files in `f1tenth_gym/maps/<Track>/`: `<Track>_map.yaml`, `<Track>_map.png` and `<Track>_centerline.csv` (for example, `Austin_map.yaml`). By default, tracks are read from `~/f1tenth_rl/f1tenth_gym/maps`. To use another location, set the `F1TENTH_MAPS_DIR` environment variable.

## Usage

### Check the reward

```bash
python test_wrapper.py
```

Before training, check that the reward is positive when the car drives forward along the track.

### Train

```bash
# v1: train from scratch
python train_f1tenth.py --map Austin --save ppo_f1tenth_Austin

# v2: continue training from v1
python train_f1tenth.py --map Austin --load ppo_f1tenth_Austin --save ppo_f1tenth_Austin_v2
```

### Evaluate

```bash
python eval_f1tenth.py --model models/ppo_f1tenth_Austin_v2 --map Austin --v-max 8.0
```

Add `--render` to watch the car drive, or run `python watch_f1tenth.py`. To save the run as a GIF, use `--record`:

```bash
# one lap at 4x speed
python eval_f1tenth.py --model models/ppo_f1tenth_Austin_v2 --record results/demo_v2.gif --record-seconds 54.2 --speedup 4
```

### Monitor training

```bash
tensorboard --logdir ./tb_logs
```

## Repository structure

| File | Purpose |
|---|---|
| `wrapper.py` | Gym wrapper that turns f1tenth_gym into an RL environment (observation, action and reward) |
| `train_f1tenth.py` | PPO training (8 parallel environments) |
| `eval_f1tenth.py` | Evaluation: lap count, lap time, speed, and GIF recording |
| `watch_f1tenth.py` | Shows the trained model driving |
| `test_wrapper.py` | Checks the direction of the reward before training |
| `models/` | Trained models (v2 is the current best) |
| `results/` | GIFs and learning curves |
| `experiments/` | Early experiments: exploring the simulator, PPO on CartPole, and a pure pursuit (non-RL) controller |

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class F1TenthWrapper(gym.Wrapper):
    """f1tenth を PPO が扱いやすい形に整えるラッパー（最小版）"""

    def __init__(self, env, centerline_path, reverse=False, max_steps=100000,
                 steer_max=0.4, v_min=0.5, v_max=3.0):
        super().__init__(env)
        self.max_steps = max_steps
        self.steer_max = steer_max
        self.v_min, self.v_max = v_min, v_max

        # 中心線 (x, y) を読み込み、スタートからの距離 s を計算（進んだ距離の報酬用）
        cl = np.loadtxt(centerline_path, delimiter=",", comments="#")
        self.path = cl[:, :2][::-1] if reverse else cl[:, :2]
        seg = np.linalg.norm(np.roll(self.path, -1, axis=0) - self.path, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.track_len = seg.sum()

        # 行動：-1〜1 の2つ（ステアリング、速度）→ step() で実際の値に変換
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # 観測：LiDAR 108本 + 速度 1つ + 経路点 20個 = 129個
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(129,), dtype=np.float32)
    def _make_obs(self, obs):
        scan = np.clip(obs["scans"][0][::10], 0.0, 10.0) / 10.0   # 1080本→108本、10mで切って0〜1
        v = np.clip(obs["linear_vels_x"][0] / self.v_max, 0.0, 1.0)
        front, left = self._path_points(obs)
        front = np.clip(front / 5.0, -1.0, 1.0)
        left = np.clip(left / 5.0, -1.0, 1.0)
        return np.concatenate([scan, [v], front, left]).astype(np.float32)

    def _s_of(self, obs):
        p = np.array([obs["poses_x"][0], obs["poses_y"][0]])
        i = np.argmin(np.linalg.norm(self.path - p, axis=1))      # 一番近い中心線の点
        return self.s[i]

    def _path_points(self, obs):
        # 車の位置と向き(pure_pursuit.py の ② と同じ)
        x = obs["poses_x"][0]
        y = obs["poses_y"][0]
        theta = obs["poses_theta"][0]

        # 一番近い点を探して、その先の10点を取る(③④ とほぼ同じ)
        i = np.argmin(np.linalg.norm(self.path - np.array([x, y]), axis=1))
        idx = (i + np.arange(1, 11)) % len(self.path)
        pts = self.path[idx]

        # 10点まとめて「車から見た前・左」に直す(⑤-1, ⑤-2 と同じ)
        dx = pts[:, 0] - x
        dy = pts[:, 1] - y
        front = np.cos(theta) * dx + np.sin(theta) * dy
        left = -np.sin(theta) * dx + np.cos(theta) * dy
        return front, left

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.steps = 0
        self.last_s = self._s_of(obs)
        return self._make_obs(obs), info

    def step(self, action):
        a = np.clip(action, -1.0, 1.0)
        steer = float(a[0]) * self.steer_max
        speed = self.v_min + (float(a[1]) + 1.0) / 2.0 * (self.v_max - self.v_min)
        obs, _, terminated, truncated, info = self.env.step(np.array([[steer, speed]]))
        self.steps += 1

        # 報酬1：中心線に沿って進んだ距離（1周の継ぎ目をまたいでも正しく計算）
        s = self._s_of(obs)
        ds = s - self.last_s
        if ds < -self.track_len / 2:
            ds += self.track_len
        elif ds > self.track_len / 2:
            ds -= self.track_len
        self.last_s = s
        reward = ds

        # 報酬2：ぶつかったら -10 で終了
        if bool(obs["collisions"][0]):
            reward -= 10.0
            terminated = True
        if self.steps >= self.max_steps:
            truncated = True
        return self._make_obs(obs), float(reward), terminated, truncated, info

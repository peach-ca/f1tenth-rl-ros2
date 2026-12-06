# f1tenth-rl-ros2

F1TENTH（1/10 スケールの自動運転レースカー）のシミュレータで、強化学習（PPO）による走行方策を学習し、最終的に ROS 2 上の局所制御ノードとして動かすプロジェクトです。

## 現在の状況
- ✅ f1tenth_gym（ROS なし）で PPO を学習し、Spielberg コースを単独で2周完走（平均 3.1 m/s、1周約112秒）
- 🔄 ROS 2（f1tenth_gym_ros, Docker）の環境構築
- ⬜ 観測の強化（経路点・直前の行動）、死角コーナー、相手車
- ⬜ ONNX への書き出しと ROS 2 での推論

## 構成
| ファイル | 役割 |
|---|---|
| `wrapper.py` | f1tenth_gym を PPO 用に変換するラッパー（観測・行動・報酬） |
| `train_f1tenth.py` | PPO の学習（8環境並列） |
| `watch_f1tenth.py` | 学習済みモデルの走行を表示 |
| `test_wrapper.py` | 学習前に報酬の向きを確認 |

## 観測・行動・報酬（現在）
- 観測（109次元）：LiDAR 1080本を108本に間引き 0〜1 に正規化 + 速度
- 行動（2次元）：ステアリング角 ±0.4 rad、速度 0.5〜3.0 m/s
- 報酬：中心線に沿って進んだ距離、衝突で −10

## セットアップ
```bash
python3.12 -m venv .venv
source .venv/bin/activate

git clone https://github.com/f1tenth/f1tenth_gym.git
cd f1tenth_gym && git checkout v1.0.0 && pip install -e . && cd ..

pip install "stable-baselines3[extra]" onnx onnxruntime opencv-python-headless
```
Spielberg の地図は `f1tenth_gym/maps/Spielberg/` に `Spielberg_map.yaml` と `Spielberg_map.png` の名前で置く必要があります。

## 使い方
```bash
python test_wrapper.py     # 報酬がプラスになるか確認
python train_f1tenth.py    # 学習
python watch_f1tenth.py    # 走行を表示
```
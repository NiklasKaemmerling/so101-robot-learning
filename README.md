# so101-robot-learning

Imitation learning on the SO-101 robot arm with [LeRobot](https://github.com/huggingface/lerobot):
record demonstrations, train ACT and SmolVLA policies, evaluate them on the robot.

## Setup

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and `ffmpeg`.

```bash
uv sync --group lerobot   # recording and datasets
uv sync --group policy    # training and evaluation
```

## Scripts

| Folder | Purpose |
| --- | --- |
| `scripts/hardware/` | calibration, teleoperation, servo tuning, camera preview |
| `scripts/recording/` | record sessions (`collect.py`), live dashboard |
| `scripts/dataset/` | quality check, cutting hands out, swapping cameras, building training datasets |
| `scripts/training/` | train ACT and SmolVLA, fine-tune |
| `scripts/evaluation/` | run policies on the robot, shadow mode, live view, labeling, policy comparison |

Recording is configured in `config/robot.yaml`, evaluation in `.env` (see `.env.example`).
`data/` and `outputs/` (datasets, trained policies) are not tracked by git.

Documentation: [data collection](docs/data-collection.md), [training](docs/training.md),
[evaluation](docs/evaluation.md), [results](docs/results.md): which policies work and which do not.
The numbers behind it are in `results/`.

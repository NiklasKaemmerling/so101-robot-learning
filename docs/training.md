---
icon: lucide/brain
---

# Training

Install the dependencies with `uv sync --group policy` and activate the environment with
`source .venv/bin/activate`. The training scripts use `--policy.device=cuda`, so they need an
NVIDIA GPU.

## Build a training dataset

Build new datasets with `collect.py merge`. It takes the cleaned copies, stops if a session shows hands,
and neither cuts nor encodes anything again. The commands for `stack_cubes` and the reasons are in
[Dataset](dataset.md#build-the-training-dataset).

The datasets of the existing policies were built with `scripts/dataset/prepare_dataset.py`. It cuts the
last 10 s of each session and the first second of each later segment, and drops frames where the robot
stands completely still. `--idle-threshold 1.0` also drops very slow motion:

```bash
export OMP_NUM_THREADS=1  # about 8x faster on the 32-core machines
python scripts/dataset/prepare_dataset.py data/<output> <session folder> [<session folder> ...]
python scripts/dataset/prepare_dataset.py data/<output>_strict <session folder> ... --idle-threshold 1.0
```

Unlike `collect.py merge`, it does not check whether hands are visible or whether a session has a
cleaned copy. Cutting the first second was useful up to s016, because saving a segment paused the arm.
In newer sessions and in the cleaned copies the fixed cuts mainly remove good data, and the script
stops with an error on episodes that contain only standstill.

The existing policies were trained on these datasets:

| Dataset | Sessions | Idle threshold |
| --- | --- | --- |
| `stack_cubes_noidle` | s001 to s013 | 0.2 |
| `stack_cubes_noidle_strict` | s001 to s013 | 1.0 |
| `stack_cubes_noidle_from_s005` | s005 to s013, without the first slow and hesitant sessions | 0.2 |
| `stack_cubes_expert` | s005, s008, s012 (most experienced operator) | not documented |

The first recording, s001, had the labels `overhead` and `wrist` swapped; a corrected copy was used.
`scripts/dataset/swap_cameras.py` corrects such a dataset in place and keeps a backup.
Sessions s002 to s013 are already correct, so do not swap them.

The task is a loop: stack red, yellow, green, knock the tower over, start again. Recordings are
continuous 120 s segments, and each segment is one LeRobot episode. In the cleaned copies the episodes
are shorter, because every cut splits a segment. Do not split them into single attempts.

## Train

The scripts take the name of a dataset folder directly in `data/`. Models and logs stay local, in
`outputs/train/`.

```bash
scripts/training/train_act.sh stack_cubes_noidle
scripts/training/train_smolvla.sh stack_cubes_noidle
```

`scripts/training/finetune.sh` continues from a trained policy on a smaller dataset:

```bash
scripts/training/finetune.sh act <checkpoint>/pretrained_model stack_cubes_expert
```

LeRobot takes the joint scaling from the new dataset. Copy `meta/stats.json` from the dataset of the
first training into the new one before you start, otherwise the policy's movements shift.

ACT and SmolVLA work out of the box. Some other policies need another extra, for example `pi`: add
it to the `policy` group in `pyproject.toml`, then run `uv sync --group policy`.

#!/usr/bin/env bash
# Fine-tune a trained policy on a smaller, better dataset with a low learning rate.
# Usage: scripts/training/finetune.sh act|smolvla <checkpoint>/pretrained_model <dataset folder in data/> [extra lerobot-train options]
#
# LeRobot takes the joint scaling from the new dataset. Copy meta/stats.json from the dataset of the first training
# into the new one before you start, otherwise the policy's movements shift.
set -euo pipefail
cd "$(dirname "$0")/../.."
policy=$1; checkpoint=$2; name=$3; shift 3
case $policy in
  act) opts=(--policy.optimizer_lr=5e-6 --policy.optimizer_lr_backbone=5e-6 --batch_size=8 --steps=20000 --save_freq=5000) ;;
  smolvla) opts=(--policy.optimizer_lr=2e-5 --batch_size=64 --steps=4000 --save_freq=1000
    --rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}') ;;
esac
exec lerobot-train \
  --dataset.repo_id="local/$name" --dataset.root="data/$name" \
  --policy.path="$checkpoint" --policy.device=cuda \
  --job_name="${policy}_finetune_$name" --output_dir="outputs/train/${policy}_finetune_$name" \
  --policy.push_to_hub=false --trackio.push_to_hub=false "${opts[@]}" "$@"

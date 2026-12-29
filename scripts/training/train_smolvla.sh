#!/usr/bin/env bash
# Usage: scripts/training/train_smolvla.sh <dataset folder in data/> [extra lerobot-train options]
set -euo pipefail
cd "$(dirname "$0")/../.."
name=$1; shift
exec lerobot-train \
  --dataset.repo_id="local/$name" --dataset.root="data/$name" \
  --policy.path=lerobot/smolvla_base --policy.device=cuda \
  --rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=64 --steps=20000 \
  --job_name="smolvla_$name" --output_dir="outputs/train/smolvla_$name" \
  --policy.push_to_hub=false --trackio.push_to_hub=false "$@"

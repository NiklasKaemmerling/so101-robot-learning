#!/usr/bin/env bash
# Usage: scripts/training/train_act.sh <dataset folder in data/> [extra lerobot-train options]
set -euo pipefail
cd "$(dirname "$0")/../.."
name=$1; shift
exec lerobot-train \
  --dataset.repo_id="local/$name" --dataset.root="data/$name" \
  --policy.type=act --policy.device=cuda \
  --batch_size=8 --steps=100000 \
  --job_name="act_$name" --output_dir="outputs/train/act_$name" \
  --policy.push_to_hub=false --trackio.push_to_hub=false "$@"

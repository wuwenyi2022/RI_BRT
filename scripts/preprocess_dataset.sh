#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/preprocess_dataset.sh DATA_ROOT DATASET_DIRECTORY" >&2
  exit 2
fi

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"

DATA_ROOT=$1
DATASET_DIRECTORY=$2
GRAPH_PATH=${GRAPH_PATH:-ri_graphs}
WORKERS=${WORKERS:-12}
AZ=${AZ:-12}
EL=${EL:-6}

python -u preprocessing/preprocess.py \
  --dataset "$DATASET_DIRECTORY" --data_dir "$DATA_ROOT" --all \
  --folder "$GRAPH_PATH" --mesh_rays --az "$AZ" --el "$EL" \
  --num_processes "$WORKERS" --skip_existing

python -u preprocessing/preprocess.py \
  --dataset "$DATASET_DIRECTORY" --data_dir "$DATA_ROOT" --split test \
  --folder "$GRAPH_PATH" --rotate --mesh_rays --az "$AZ" --el "$EL" \
  --num_processes "$WORKERS" --skip_existing

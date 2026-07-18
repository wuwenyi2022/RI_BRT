#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash scripts/evaluate.sh DATASET DATA_ROOT CHECKPOINT" >&2
  exit 2
fi

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"

python -u main.py --mode test --dataset "$1" --data_root "$2" --ckpt "$3" \
  --graph_path "${GRAPH_PATH:-ri_graphs}" --backbone ri_brt \
  --batch_size "${BATCH_SIZE:-64}" --num_workers "${NUM_WORKERS:-12}" \
  --precision "${PRECISION:-32-true}" --relation_cache \
  --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local \
  --graph_pool max_avg --joint_bias

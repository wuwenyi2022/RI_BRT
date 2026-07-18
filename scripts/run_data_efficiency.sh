#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run_data_efficiency.sh DATASET DATA_ROOT" >&2
  exit 2
fi

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"

DATASET=$1
DATA_ROOT=$2
GRAPH_PATH=${GRAPH_PATH:-ri_graphs}
SIZES=${SIZES:-"25 50 100 250 1000 2500 10000 full"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
OUTPUT_DIR=${OUTPUT_DIR:-review_runs/${DATASET}_data_efficiency}
MAX_BATCH_TOKENS=${MAX_BATCH_TOKENS:-1200000}
mkdir -p "$OUTPUT_DIR"

COMMON=(
  --mode train --dataset "$DATASET" --data_root "$DATA_ROOT"
  --graph_path "$GRAPH_PATH" --backbone ri_brt
  --tf_layers 4 --tf_heads 4 --tf_hidden 128
  --relation_bias_init local --graph_pool max_avg --joint_bias
  --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03
  --weight_decay 0.0001 --grad_clip 1.0 --relation_cache
  --batch_size "${BATCH_SIZE:-64}" --epochs "${EPOCHS:-64}"
  --patience "${PATIENCE:-64}" --num_workers "${NUM_WORKERS:-12}"
  --precision "${PRECISION:-bf16-mixed}" --bucket_by_nodes --bucket_mult 5
  --max_batch_tokens "$MAX_BATCH_TOKENS"
)

for size in $SIZES; do
  for seed in $SEEDS; do
    LC_ARGS=()
    if [[ "$size" != "full" ]]; then LC_ARGS=(--lc "$size"); fi
    python -u main.py --seed "$seed" "${COMMON[@]}" "${LC_ARGS[@]}" \
      2>&1 | tee "$OUTPUT_DIR/n${size}_seed_${seed}.log"
  done
done

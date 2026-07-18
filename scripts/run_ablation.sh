#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run_ablation.sh DATASET DATA_ROOT [SEED]" >&2
  exit 2
fi

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"

DATASET=$1
DATA_ROOT=$2
SEED=${3:-0}
GRAPH_PATH=${GRAPH_PATH:-ri_graphs}
OUTPUT_DIR=${OUTPUT_DIR:-review_runs/${DATASET}_ablation_seed_${SEED}}
MAX_BATCH_TOKENS=${MAX_BATCH_TOKENS:-1200000}
mkdir -p "$OUTPUT_DIR"

COMMON=(
  --mode train --dataset "$DATASET" --data_root "$DATA_ROOT"
  --graph_path "$GRAPH_PATH" --seed "$SEED" --backbone ri_brt
  --tf_layers 4 --tf_heads 4 --tf_hidden 128
  --relation_bias_init local --graph_pool max_avg
  --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03
  --weight_decay 0.0001 --grad_clip 1.0 --relation_cache
  --batch_size "${BATCH_SIZE:-64}" --epochs "${EPOCHS:-64}"
  --patience "${PATIENCE:-64}" --num_workers "${NUM_WORKERS:-12}"
  --precision "${PRECISION:-bf16-mixed}" --bucket_by_nodes --bucket_mult 5
  --max_batch_tokens "$MAX_BATCH_TOKENS"
)

run_one() {
  local name=$1
  shift
  python -u main.py "${COMMON[@]}" "$@" \
    2>&1 | tee "$OUTPUT_DIR/${name}.log"
}

run_one full --joint_bias
run_one no_topology_bias --joint_bias --no_topo_bias
run_one no_visibility_bias --joint_bias --no_vis_bias
run_one no_joint_bias
run_one vanilla_transformer --no_topo_bias --no_vis_bias
run_one topology_only --joint_bias --topology_only

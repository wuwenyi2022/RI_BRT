#!/usr/bin/env bash
set -euo pipefail

# Strong single-dataset 3-seed run for the improved RI-BRepFormer.
# Usage from RI-BRT/code on the server:
#   bash scripts/run_solidletters_ribrt_plus_3seeds.sh /path/to/formal_data

DATA_ROOT=${1:-${DATA_ROOT:-$HOME/RI-BRT/formal_data}}
ENV_NAME=${ENV_NAME:-ribrt}
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-64}
PATIENCE=${PATIENCE:-20}
BATCH=${BATCH:-256}
WORKERS=${WORKERS:-12}
LR=${LR:-0.001}
LOGDIR=${LOGDIR:-logs/ribrt_plus_solidletters_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

COMMON=(
  --dataset solidletters
  --data_root "$DATA_ROOT"
  --graph_path ri_graphs
  --backbone fov_brepformer
  --tf_layers 4 --tf_heads 4 --tf_hidden 128
  --relation_bias_init local
  --graph_pool max_avg
  --joint_bias
  --view_dropout 0.05 --token_dropout 0.03
  --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0
  --batch_size "$BATCH" --epochs "$EPOCHS" --patience "$PATIENCE"
  --num_workers "$WORKERS" --lr "$LR"
  --precision bf16-mixed
  --bucket_by_nodes --fast_nondeterministic
)

for seed in $SEEDS; do
  echo "[RUN] seed=$seed"
  python -u main.py --mode train --seed "$seed" "${COMMON[@]}" 2>&1 | tee "$LOGDIR/seed_${seed}.log"
done

python scripts/summarize_runs.py "$LOGDIR" || true

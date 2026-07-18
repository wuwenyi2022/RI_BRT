#!/usr/bin/env bash
set -euo pipefail

# Minimal ablation suite for paper claims. Default: one seed for fast model selection.
DATA_ROOT=${1:-${DATA_ROOT:-$HOME/RI-BRT/formal_data}}
ENV_NAME=${ENV_NAME:-ribrt}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-35}
BATCH=${BATCH:-128}
WORKERS=${WORKERS:-8}
LOGDIR=${LOGDIR:-logs/ablation_solidletters_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
export PYTHONUNBUFFERED=1

base=(--dataset solidletters --data_root "$DATA_ROOT" --graph_path ri_graphs \
  --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local \
  --graph_pool max_avg --batch_size "$BATCH" --epochs "$EPOCHS" --patience "$PATIENCE" \
  --num_workers "$WORKERS" --lr 0.001 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0)

run () {
  name="$1"; shift
  echo "[ABLATION] $name"
  python -u main.py --mode train --seed "$SEED" "${base[@]}" "$@" 2>&1 | tee "$LOGDIR/${name}.log"
}

run full_plus --backbone fov_brepformer --joint_bias --vis_stats_bias --view_dropout 0.05 --token_dropout 0.03
run no_vis_stats --backbone fov_brepformer --joint_bias --view_dropout 0.05 --token_dropout 0.03
run no_joint --backbone fov_brepformer --vis_stats_bias --view_dropout 0.05 --token_dropout 0.03
run no_vis --backbone fov_brepformer --no_vis_bias --view_dropout 0.05 --token_dropout 0.03
run no_topo --backbone fov_brepformer --no_topo_bias --joint_bias --vis_stats_bias --view_dropout 0.05 --token_dropout 0.03
run vanilla_tf --backbone fov_brepformer --no_topo_bias --no_vis_bias --view_dropout 0.05 --token_dropout 0.03
run fov_gat --backbone gat --graph_pool max

python scripts/summarize_runs.py "$LOGDIR" || true

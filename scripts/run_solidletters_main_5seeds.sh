#!/usr/bin/env bash
set -euo pipefail

# Main SolidLetters reproduction protocol:
#   - 5 seeds, 64 epochs, matching FoV-Net paper's run count/budget
#   - Run FoV-Net/GAT baseline and RI-BRepFormer/Ours under the same split
#   - Ablations are intentionally NOT run here; run them only after main results
#
# Usage:
#   cd /root/RI-BRT/code
#   bash scripts/run_solidletters_main_5seeds.sh /root/autodl-tmp/formal_data
#
# Useful overrides:
#   SEEDS="0 1 2 3 4" METHODS="ours fovnet" bash ...
#   FAST=0 bash ...      # stricter deterministic kernels; slower
#   WORKERS=16 bash ...  # try if dataloader is bottleneck

DATA_ROOT=${1:-${DATA_ROOT:-/root/autodl-tmp/formal_data}}
ENV_NAME=${ENV_NAME:-ribrt}
SEEDS=${SEEDS:-"0 1 2 3 4"}
METHODS=${METHODS:-"ours fovnet"}
EPOCHS=${EPOCHS:-64}
PATIENCE=${PATIENCE:-64}
BATCH=${BATCH:-256}
WORKERS=${WORKERS:-12}
LR=${LR:-0.001}
BUCKET_MULT=${BUCKET_MULT:-5}
FAST=${FAST:-1}
PRECISION=${PRECISION:-bf16-mixed}
LOGDIR=${LOGDIR:-logs/solidletters_main_5seeds_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"
ulimit -n 65535 || true

source "$(conda info --base)/etc/profile.d/conda.sh"
# Some conda MKL activation hooks read unset variables; avoid nounset only
# around activation while keeping strict mode for the experiment itself.
set +u
conda activate "$ENV_NAME"
set -u

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

COMMON=(
  --mode train
  --dataset solidletters
  --data_root "$DATA_ROOT"
  --graph_path ri_graphs
  --batch_size "$BATCH"
  --epochs "$EPOCHS"
  --patience "$PATIENCE"
  --num_workers "$WORKERS"
  --lr "$LR"
  --precision "$PRECISION"
  --bucket_by_nodes
  --bucket_mult "$BUCKET_MULT"
)
if [[ "$FAST" == "1" ]]; then
  COMMON+=(--fast_nondeterministic)
fi

# FoV-Net baseline: original FoV descriptor streams + GAT graph encoder.
# Keep this free from RI-BRepFormer-specific modules/regularizers.
FOVNET=(
  --backbone gat
)

# Ours: improved rotation-invariant FoV-BRepFormer.  Do not enable
# --vis_stats_bias in the main run; keep it for later ablation because it is
# slower and not yet proven to improve the 5-seed mean.
OURS=(
  --backbone fov_brepformer
  --tf_layers 4
  --tf_heads 4
  --tf_hidden 128
  --relation_bias_init local
  --graph_pool max_avg
  --joint_bias
  --view_dropout 0.05
  --token_dropout 0.03
  --label_smoothing 0.03
  --weight_decay 0.0001
  --grad_clip 1.0
  --relation_cache
  --max_batch_tokens 2500000
)

echo "[INFO] DATA_ROOT=$DATA_ROOT" | tee "$LOGDIR/README.log"
echo "[INFO] SEEDS=$SEEDS METHODS=$METHODS EPOCHS=$EPOCHS BATCH=$BATCH WORKERS=$WORKERS PRECISION=$PRECISION FAST=$FAST" | tee -a "$LOGDIR/README.log"
echo "[INFO] LOGDIR=$LOGDIR" | tee -a "$LOGDIR/README.log"

run_one() {
  local method="$1"
  local seed="$2"
  local logfile="$LOGDIR/${method}_seed_${seed}.log"
  if [[ -f "$logfile" ]] && grep -q "Accuracy:" "$logfile"; then
    echo "[SKIP] $method seed=$seed appears completed: $logfile"
    return
  fi
  echo "[RUN] method=$method seed=$seed log=$logfile"
  local -a METHOD_ARGS
  case "$method" in
    fovnet) METHOD_ARGS=("${FOVNET[@]}") ;;
    ours) METHOD_ARGS=("${OURS[@]}") ;;
    *) echo "[ERROR] Unknown method '$method'. Use METHODS='ours fovnet'." >&2; exit 2 ;;
  esac
  {
    echo "============================================================"
    echo "method=$method seed=$seed start=$(date)"
    echo "command: python -u main.py --seed $seed ${COMMON[*]} ${METHOD_ARGS[*]}"
    echo "============================================================"
    python -u main.py --seed "$seed" "${COMMON[@]}" "${METHOD_ARGS[@]}"
    echo "============================================================"
    echo "method=$method seed=$seed end=$(date)"
    echo "============================================================"
  } 2>&1 | tee "$logfile"
}

# Interleave methods by seed so partial results remain comparable.
for seed in $SEEDS; do
  for method in $METHODS; do
    run_one "$method" "$seed"
    python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_latest.txt" || true
  done
done

python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_final.txt" || true
echo "[DONE] Main 5-seed SolidLetters experiments finished. Logs: $LOGDIR"

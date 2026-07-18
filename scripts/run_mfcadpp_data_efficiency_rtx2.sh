#!/usr/bin/env bash
set -euo pipefail
cd /root/RI-BRT/code
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/conda_envs/ribrt
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/formal_data}
GRAPH=${GRAPH:-ri_graphs}
SIZES=${SIZES:-"25 50 100 250 1000 2500 10000 full"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
METHODS=${METHODS:-"uvnet aagnet uvnet_aug aagnet_aug fovnet ours"}
LOGDIR=${LOGDIR:-logs/mfcadpp_data_efficiency_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"

echo "[INFO] logdir=$LOGDIR" | tee "$LOGDIR/README.log"
# Restore MFCAD++ graphs from RTX-0 backup if they are not already available.
if [ ! -d "$DATA_ROOT/MFCAD_dataset/train/$GRAPH" ] && [ -f "/root/autodl-tmp/backup/MFCAD++/RTX-0-MFCAD-backup/archives/mfcad_dataset_ri_graphs.tar.gz" ]; then
  echo "[INFO] extracting MFCAD++ ri_graphs backup..." | tee -a "$LOGDIR/README.log"
  mkdir -p "$DATA_ROOT"
  tar -xzf "/root/autodl-tmp/backup/MFCAD++/RTX-0-MFCAD-backup/archives/mfcad_dataset_ri_graphs.tar.gz" -C "$DATA_ROOT" || tar -xzf "/root/autodl-tmp/backup/MFCAD++/RTX-0-MFCAD-backup/archives/mfcad_dataset_ri_graphs.tar.gz" -C /root/autodl-tmp
fi

method_args(){
  case "$1" in
    uvnet) echo "--backbone gat --global_uv --no_vision --no_face_feat" ;;
    aagnet) echo "--backbone gat --global_uv --no_vision" ;;
    uvnet_aug) echo "--backbone gat --global_uv --no_vision --no_face_feat --aug" ;;
    aagnet_aug) echo "--backbone gat --global_uv --no_vision --aug" ;;
    fovnet) echo "--backbone gat" ;;
    ours) echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local --graph_pool max_avg --joint_bias --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 --max_batch_tokens 1200000" ;;
    *) echo "unknown method $1" >&2; exit 2 ;;
  esac
}
method_batch(){ case "$1" in ours) echo 64 ;; *) echo 128 ;; esac; }

run_one(){
  local method=$1 size=$2 seed=$3 batch log lcarg=()
  batch=$(method_batch "$method")
  log="$LOGDIR/${method}_n${size}_seed_${seed}.log"
  if [ -f "$log" ] && grep -q 'test Accuracy:' "$log"; then echo "[SKIP] $method n=$size seed=$seed"; return; fi
  if [ "$size" != "full" ]; then lcarg=(--lc "$size"); fi
  read -r -a EXTRA <<< "$(method_args "$method")"
  echo "[RUN] $(date) method=$method n=$size seed=$seed batch=$batch" | tee "$log"
  python -u main.py --seed "$seed" --mode train --dataset mfcad++ --data_root "$DATA_ROOT" --graph_path "$GRAPH" \
    --batch_size "$batch" --epochs 64 --patience 64 --num_workers 12 --lr 0.001 --precision bf16-mixed \
    --fast_nondeterministic --bucket_by_nodes --bucket_mult 5 --max_batch_tokens 1200000 \
    "${lcarg[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$log"
  echo "[DONE] $(date) method=$method n=$size seed=$seed" | tee -a "$log"
}

for size in $SIZES; do
  for seed in $SEEDS; do
    for method in $METHODS; do
      run_one "$method" "$size" "$seed"
    done
  done
done

python scripts/summarize_learning_curve.py --logdir "$LOGDIR" --out "$LOGDIR/data_efficiency_summary.csv" 2>/dev/null || true


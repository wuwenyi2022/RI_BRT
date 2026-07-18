#!/usr/bin/env bash
set -eo pipefail
cd /root/RI-BRT/code
set +u
if [ -f /root/miniconda3/etc/profile.d/conda.sh ]; then
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate ribrt
elif [ -f /root/autodl-tmp/conda/etc/profile.d/conda.sh ]; then
  source /root/autodl-tmp/conda/etc/profile.d/conda.sh
  conda activate ribrt
fi
set -u
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="ignore::FutureWarning"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ulimit -n 65535 || true
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/formal_data}
DATASET=mfinstseg
DATA_DIR_NAME=MFInstSeg
GRAPH=${GRAPH:-ri_graphs}
REL_WORKERS=${REL_WORKERS:-16}
TRAIN_WORKERS=${TRAIN_WORKERS:-12}
SEEDS=${SEEDS:-"0 1 2"}
METHODS=${METHODS:-"uvnet aagnet uvnet_aug aagnet_aug fovnet ours"}
EPOCHS=${EPOCHS:-64}
PATIENCE=${PATIENCE:-64}
LR=${LR:-0.001}
LOGDIR=${LOGDIR:-logs/mfinstseg_6models_3seeds_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"
echo "[INFO] RTX-2 MFInstSeg pipeline start $(date)" | tee "$LOGDIR/README.log"
echo "[INFO] DATA_ROOT=$DATA_ROOT SEEDS=$SEEDS METHODS=$METHODS EPOCHS=$EPOCHS GRAPH=$GRAPH" | tee -a "$LOGDIR/README.log"
for s in train val test test_rotated; do
  echo "[COUNT] $s bins=$(find "$DATA_ROOT/$DATA_DIR_NAME/$s/$GRAPH" -name '*.bin' 2>/dev/null | wc -l)" | tee -a "$LOGDIR/README.log"
done
# Precompute relation sidecars for RI-BRT only; skipped if sidecars already exist.
if ! find "$DATA_ROOT/$DATA_DIR_NAME/train/$GRAPH" -name '*.rel.pt' -print -quit | grep -q .; then
  echo "[STEP] relation cache $(date)" | tee -a "$LOGDIR/README.log"
  python -u scripts/precompute_relation_cache.py \
    "$DATA_ROOT/$DATA_DIR_NAME/train/$GRAPH" "$DATA_ROOT/$DATA_DIR_NAME/val/$GRAPH" \
    "$DATA_ROOT/$DATA_DIR_NAME/test/$GRAPH" "$DATA_ROOT/$DATA_DIR_NAME/test_rotated/$GRAPH" \
    --workers "$REL_WORKERS" 2>&1 | tee "$LOGDIR/relation_cache.log"
else
  echo "[SKIP] relation cache exists" | tee -a "$LOGDIR/README.log"
fi
method_args(){
  case "$1" in
    uvnet) echo "--backbone gat --global_uv --no_vision --no_face_feat" ;;
    aagnet) echo "--backbone gat --global_uv --no_vision" ;;
    uvnet_aug) echo "--backbone gat --global_uv --no_vision --no_face_feat --aug" ;;
    aagnet_aug) echo "--backbone gat --global_uv --no_vision --aug" ;;
    fovnet) echo "--backbone gat" ;;
    ours) echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local --graph_pool max_avg --joint_bias --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 --relation_cache --max_batch_tokens 1200000" ;;
    *) echo "unknown method $1" >&2; exit 2 ;;
  esac
}
method_batch(){
  case "$1" in
    ours) echo "64" ;;
    *) echo "128" ;;
  esac
}
run_one(){
  local method=$1 seed=$2 log="$LOGDIR/${method}_seed_${seed}.log" batch
  if [ -f "$log" ] && grep -q 'test Accuracy:' "$log"; then echo "[SKIP] $method seed=$seed"; return; fi
  batch=$(method_batch "$method")
  read -r -a EXTRA <<< "$(method_args "$method")"
  echo "[RUN] $(date) method=$method seed=$seed batch=$batch" | tee "$log"
  python -u main.py --seed "$seed" --mode train --dataset "$DATASET" --data_root "$DATA_ROOT" --graph_path "$GRAPH" \
    --batch_size "$batch" --epochs "$EPOCHS" --patience "$PATIENCE" --num_workers "$TRAIN_WORKERS" --lr "$LR" \
    --precision bf16-mixed --fast_nondeterministic --bucket_by_nodes --bucket_mult 5 \
    "${EXTRA[@]}" 2>&1 | tee -a "$log"
  echo "[DONE] $(date) method=$method seed=$seed" | tee -a "$log"
}
for seed in $SEEDS; do
  for method in $METHODS; do run_one "$method" "$seed"; done
done
echo "[ALL_DONE] $(date)" | tee -a "$LOGDIR/README.log"

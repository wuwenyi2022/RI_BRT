#!/usr/bin/env bash
set -eo pipefail
cd /root/RI-BRT/code
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ribrt
set -u
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="ignore::FutureWarning"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ulimit -n 65535 || true

DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/formal_data}
LOGDIR=${LOGDIR:-logs/solidletters_paper_ablation_1seed_$(date +%Y%m%d_%H%M%S)}
SEED=${SEED:-0}
mkdir -p "$LOGDIR"

COMMON=(--mode train --seed "$SEED" --dataset solidletters --data_root "$DATA_ROOT" --graph_path ri_graphs \
  --batch_size ${BATCH:-128} --epochs ${EPOCHS:-64} --patience ${PATIENCE:-64} --num_workers ${WORKERS:-16} \
  --lr 0.001 --precision bf16-mixed --fast_nondeterministic \
  --bucket_by_nodes --bucket_mult ${BUCKET_MULT:-5} --relation_cache --cache_graphs --max_batch_tokens ${MAX_BATCH_TOKENS:-2500000})

# Full RI-BRT setting consistent with the current main comparison setup.
FULL=(--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 \
  --relation_bias_init local --graph_pool max_avg --joint_bias \
  --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 \
  --weight_decay 0.0001 --grad_clip 1.0)

variant_args(){
  case "$1" in
    full)
      echo "${FULL[*]}" ;;

    # Table 1: Input descriptor ablation
    wo_face_attr)
      echo "${FULL[*]} --no_face_feat" ;;
    wo_lrf_uv)
      echo "${FULL[*]} --no_uv" ;;
    wo_ov)
      echo "${FULL[*]} --no_ov" ;;
    wo_iv)
      echo "${FULL[*]} --no_iv" ;;
    lrf_uv_only)
      echo "${FULL[*]} --no_vision --no_face_feat" ;;
    fov_only)
      echo "${FULL[*]} --no_uv --no_face_feat" ;;
    face_attr_only)
      echo "${FULL[*]} --no_uv --no_vision" ;;
    topology_only)
      echo "${FULL[*]} --topology_only" ;;

    # Table 2: Transformer / relation-bias ablation
    vanilla_transformer)
      echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 \
        --graph_pool max_avg --view_dropout 0.05 --token_dropout 0.03 \
        --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 \
        --no_topo_bias --no_vis_bias" ;;
    topology_bias_only)
      echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 \
        --relation_bias_init local --graph_pool max_avg --view_dropout 0.05 --token_dropout 0.03 \
        --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 \
        --no_vis_bias" ;;
    visibility_bias_only)
      echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 \
        --relation_bias_init local --graph_pool max_avg --view_dropout 0.05 --token_dropout 0.03 \
        --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 \
        --no_topo_bias" ;;
    gat_backbone)
      echo "--backbone gat --view_dropout 0.05 --token_dropout 0.03 \
        --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0" ;;
    *) echo "unknown variant $1" >&2; exit 2 ;;
  esac
}

VARIANTS=${VARIANTS:-"full wo_face_attr wo_lrf_uv wo_ov wo_iv lrf_uv_only fov_only face_attr_only topology_only vanilla_transformer topology_bias_only visibility_bias_only gat_backbone"}

echo "[INFO] RTX-2 SolidLetters paper ablation" | tee "$LOGDIR/README.log"
echo "[INFO] LOGDIR=$LOGDIR SEED=$SEED DATA_ROOT=$DATA_ROOT VARIANTS=$VARIANTS" | tee -a "$LOGDIR/README.log"
echo "[INFO] COMMON=${COMMON[*]}" | tee -a "$LOGDIR/README.log"

run_one(){
  local v="$1"
  local log="$LOGDIR/${v}.log"
  if [ -f "$log" ] && grep -q 'test Accuracy:' "$log"; then
    echo "[SKIP] $v already completed" | tee -a "$LOGDIR/README.log"
    return
  fi
  read -r -a EXTRA <<< "$(variant_args "$v")"
  echo "[RUN] $(date '+%F %T') variant=$v" | tee "$log"
  echo "[ARGS] ${COMMON[*]} ${EXTRA[*]}" | tee -a "$log"
  python -u main.py "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$log"
  python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_latest.txt" || true
}

for v in $VARIANTS; do
  run_one "$v"
done
python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_final.txt" || true
echo "[DONE] ablations finished: $LOGDIR"

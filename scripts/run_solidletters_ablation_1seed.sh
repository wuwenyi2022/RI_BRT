#!/usr/bin/env bash
set -euo pipefail
cd /root/RI-BRT/code
set +u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ribrt
set -u
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ulimit -n 65535 || true
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/formal_data}
LOGDIR=${LOGDIR:-logs/solidletters_ablation_1seed_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"
SEED=${SEED:-0}
COMMON=(--mode train --seed "$SEED" --dataset solidletters --data_root "$DATA_ROOT" --graph_path ri_graphs --batch_size 256 --epochs 64 --patience 64 --num_workers 12 --lr 0.001 --precision bf16-mixed --fast_nondeterministic --bucket_by_nodes --bucket_mult 5)
FULL=(--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local --graph_pool max_avg --joint_bias --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 --relation_cache --max_batch_tokens 2500000)
echo "[INFO] LOGDIR=$LOGDIR SEED=$SEED" | tee "$LOGDIR/README.log"
variant_args(){
  case "$1" in
    full) echo "${FULL[*]}" ;;
    desc_no_lrf_uv) echo "${FULL[*]} --no_uv" ;;
    desc_no_fov) echo "${FULL[*]} --no_vision" ;;
    desc_no_ov) echo "${FULL[*]} --no_ov" ;;
    desc_no_iv) echo "${FULL[*]} --no_iv" ;;
    desc_no_face_feat) echo "${FULL[*]} --no_face_feat" ;;
    rel_no_bias) echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --graph_pool max_avg --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 --relation_cache --max_batch_tokens 2500000 --no_topo_bias --no_vis_bias" ;;
    rel_topo_only) echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local --graph_pool max_avg --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 --relation_cache --max_batch_tokens 2500000 --no_vis_bias" ;;
    rel_vis_only) echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local --graph_pool max_avg --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 --relation_cache --max_batch_tokens 2500000 --no_topo_bias" ;;
    rel_no_joint) echo "--backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --relation_bias_init local --graph_pool max_avg --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0 --relation_cache --max_batch_tokens 2500000" ;;
    rel_gat_backbone) echo "--backbone gat --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 --weight_decay 0.0001 --grad_clip 1.0" ;;
    *) echo "unknown variant $1" >&2; exit 2 ;;
  esac
}
VARIANTS=${VARIANTS:-"full desc_no_lrf_uv desc_no_fov desc_no_ov desc_no_iv desc_no_face_feat rel_no_bias rel_topo_only rel_vis_only rel_no_joint rel_gat_backbone"}
run_one(){
  local v=$1 log="$LOGDIR/${v}.log"
  if [ -f "$log" ] && grep -q 'test Accuracy:' "$log"; then echo "[SKIP] $log"; return; fi
  read -r -a EXTRA <<< "$(variant_args "$v")"
  echo "[RUN] variant=$v" | tee "$log"
  python -u main.py "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$log"
  python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_latest.txt" || true
}
for v in $VARIANTS; do run_one "$v"; done
python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_final.txt" || true
echo "[DONE] ablations finished: $LOGDIR"


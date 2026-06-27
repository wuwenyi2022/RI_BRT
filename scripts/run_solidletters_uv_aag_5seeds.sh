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
LOGDIR=${LOGDIR:-logs/solidletters_uv_aag_5seeds_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"
SEEDS=${SEEDS:-"0 1 2"}
METHODS=${METHODS:-"uvnet aagnet uvnet_aug aagnet_aug"}
COMMON=(--mode train --dataset solidletters --data_root "$DATA_ROOT" --graph_path ri_graphs --batch_size 256 --epochs 64 --patience 64 --num_workers 16 --lr 0.001 --precision bf16-mixed --fast_nondeterministic --bucket_by_nodes --bucket_mult 5)
echo "[INFO] LOGDIR=$LOGDIR METHODS=$METHODS SEEDS=$SEEDS" | tee "$LOGDIR/README.log"
# In-project reproductions under the same preprocessed graphs and split:
# UV-Net: global UV grids + GAT, without visibility ray descriptors and face attributes.
# AAGNet-style: global UV grids + explicit face attributes + GAT, without visibility ray descriptors.
method_args(){
  case "$1" in
    uvnet) echo "--backbone gat --global_uv --no_vision --no_face_feat" ;;
    aagnet) echo "--backbone gat --global_uv --no_vision" ;;
    uvnet_aug) echo "--backbone gat --global_uv --no_vision --no_face_feat --aug" ;;
    aagnet_aug) echo "--backbone gat --global_uv --no_vision --aug" ;;
    *) echo "unknown method $1" >&2; exit 2 ;;
  esac
}
run_one(){
  local method=$1 seed=$2 log="$LOGDIR/${method}_seed_${seed}.log"
  if [ -f "$log" ] && grep -q 'test Accuracy:' "$log"; then echo "[SKIP] $log"; return; fi
  read -r -a EXTRA <<< "$(method_args "$method")"
  echo "[RUN] $method seed=$seed" | tee "$log"
  python -u main.py --seed "$seed" "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$log"
  python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_latest.txt" || true
}
for seed in $SEEDS; do
  for method in $METHODS; do run_one "$method" "$seed"; done
done
python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_final.txt" || true
echo "[DONE] UV/AAG baselines finished: $LOGDIR"



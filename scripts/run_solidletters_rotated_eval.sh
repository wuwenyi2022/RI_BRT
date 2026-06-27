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
ulimit -n 65535 || true
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/formal_data}
LOGDIR=${LOGDIR:-logs/solidletters_rotated_eval_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGDIR"
echo "[INFO] LOGDIR=$LOGDIR DATA_ROOT=$DATA_ROOT" | tee "$LOGDIR/README.log"
# Wait for rotated preprocessing if it is still running.
while ps -ef | grep -E 'preprocessing/preprocess.py|create_rotated_graphs_from_bins.py' | grep -v grep >/dev/null; do
  echo "[WAIT] rotated preprocessing still running: $(date)" | tee -a "$LOGDIR/README.log"
  sleep 300
done
ROT_DIR="$DATA_ROOT/solidletters/test_rotated/ri_graphs"
if [ ! -d "$ROT_DIR" ]; then
  echo "[ERROR] rotated graph dir not found: $ROT_DIR" | tee -a "$LOGDIR/README.log"
  exit 2
fi
COUNT=$(find "$ROT_DIR" -name '*.bin' | wc -l)
echo "[INFO] rotated graph count=$COUNT" | tee -a "$LOGDIR/README.log"
# Build relation cache for rotated test; skip existing.
python -u scripts/precompute_relation_cache.py "$ROT_DIR" --workers ${REL_WORKERS:-12} | tee "$LOGDIR/relation_cache_test_rotated.log"
COMMON=(--mode test --dataset solidletters --data_root "$DATA_ROOT" --graph_path ri_graphs --batch_size 256 --num_workers 12 --precision bf16-mixed --fast_nondeterministic --bucket_by_nodes --bucket_mult 5)
# Checkpoint mapping from the completed interleaved 5-seed run.
declare -A CKPT
CKPT[ours_0]=checkpoints/0626/1646/best.ckpt
CKPT[fovnet_0]=checkpoints/0626/1833/best.ckpt
CKPT[ours_1]=checkpoints/0626/1933/best.ckpt
CKPT[fovnet_1]=checkpoints/0626/2119/best.ckpt
CKPT[ours_2]=checkpoints/0626/2217/best.ckpt
CKPT[fovnet_2]=checkpoints/0627/0002/best.ckpt
CKPT[ours_3]=checkpoints/0627/0100/best.ckpt
CKPT[fovnet_3]=checkpoints/0627/0248/best.ckpt
CKPT[ours_4]=checkpoints/0627/0346/best.ckpt
CKPT[fovnet_4]=checkpoints/0627/0528/best.ckpt
run_test(){
  local method="$1" seed="$2"
  local key="${method}_${seed}"
  local ck="${CKPT[$key]:-}"
  local log="$LOGDIR/${method}_seed_${seed}_rotated_test.log"
  if [ ! -f "$ck" ]; then echo "[ERROR] missing ckpt $ck" | tee "$log"; return 1; fi
  local -a EXTRA=()
  if [ "$method" = "ours" ]; then EXTRA=(--relation_cache --max_batch_tokens 2500000); fi
  echo "[RUN] $method seed=$seed ckpt=$ck" | tee "$log"
  python -u main.py --seed "$seed" --ckpt "$ck" "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$log"
}
for seed in 0 1 2 3 4; do
  run_test ours "$seed"
  run_test fovnet "$seed"
  python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_latest.txt" || true
done
python scripts/summarize_main_runs.py "$LOGDIR" | tee "$LOGDIR/summary_final.txt" || true
echo "[DONE] rotated eval finished: $LOGDIR"


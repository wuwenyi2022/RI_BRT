#!/usr/bin/env bash
set -eo pipefail
cd /root/RI-BRT/code
mkdir -p logs/master
LOG=logs/master/solidletters_next_experiments_$(date +%Y%m%d_%H%M%S).log
echo "[MASTER] log=$LOG"
{
  echo "[MASTER] start $(date)"
  bash scripts/run_solidletters_rotated_eval.sh
  bash scripts/run_solidletters_uv_aag_5seeds.sh
  bash scripts/run_solidletters_ablation_1seed.sh
  echo "[MASTER] done $(date)"
} > "$LOG" 2>&1



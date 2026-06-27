#!/usr/bin/env bash
set -euo pipefail

# Generate rotated SolidLetters test graphs with mesh ray face ids.
# Usage: bash scripts/preprocess_solidletters_rotated_test.sh /path/to/formal_data
DATA_ROOT=${1:-${DATA_ROOT:-$HOME/RI-BRT/formal_data}}
ENV_NAME=${ENV_NAME:-ribrt}
WORKERS=${WORKERS:-8}
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
set -u
python -u preprocessing/preprocess.py \
  --dataset solidletters \
  --data_dir "$DATA_ROOT" \
  --split test \
  --folder ri_graphs \
  --rotate \
  --mesh_rays \
  --az 12 --el 6 \
  --num_processes "$WORKERS" \
  --skip_existing


#!/usr/bin/env bash
set -euo pipefail

# Run once on the 3090 server from the RI-BRT/code directory.
# It creates/updates the CUDA environment used by all experiment scripts.

ENV_NAME=${ENV_NAME:-ribrt}
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[INFO] Updating conda env $ENV_NAME"
    conda env update -n "$ENV_NAME" -f environment_server.yaml --prune
  else
    echo "[INFO] Creating conda env $ENV_NAME"
    conda env create -f environment_server.yaml
  fi
  conda activate "$ENV_NAME"
elif command -v micromamba >/dev/null 2>&1; then
  micromamba create -y -n "$ENV_NAME" -f environment_server.yaml || micromamba env update -n "$ENV_NAME" -f environment_server.yaml
  eval "$(micromamba shell hook --shell=bash)"
  micromamba activate "$ENV_NAME"
else
  echo "[ERROR] conda/micromamba not found. Install Miniconda first." >&2
  exit 1
fi

python - <<'PY'
import torch, dgl, lightning, sys
print('python', sys.version)
print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu', torch.cuda.get_device_name(0))
print('dgl', dgl.__version__)
print('lightning', lightning.__version__)
PY


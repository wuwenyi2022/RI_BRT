#!/usr/bin/env bash
set -e
cd /root/RI-BRT/code
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ribrt
set -u
BASE=/root/autodl-tmp/formal_data/MFInstSeg
LOGDIR=logs/mfinstseg_preprocess_watch_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGDIR" logs/manual
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ulimit -n 65535 || true
for iter in $(seq 1 72); do
  echo "[WATCH] iter=$iter date=$(date)" | tee -a "$LOGDIR/README.log"
  count=$(find "$BASE/steps" -maxdepth 1 \( -name '*.step' -o -name '*.stp' \) 2>/dev/null | wc -l || echo 0)
  echo "[WATCH] available steps=$count" | tee -a "$LOGDIR/README.log"
  if [ "$count" -lt 100 ]; then sleep 60; continue; fi
  python - <<'PY'
from pathlib import Path
import os, hashlib
base=Path('/root/autodl-tmp/formal_data/MFInstSeg')
steps=sorted([p for p in (base/'steps').glob('*') if p.suffix.lower() in ('.step','.stp')], key=lambda p:p.name)
for split in ['train','val','test']:
    (base/split).mkdir(parents=True, exist_ok=True)
counts={'train':0,'val':0,'test':0}; new=0
for p in steps:
    h=int(hashlib.md5(p.stem.encode()).hexdigest(),16)%100
    split='test' if h>=90 else ('val' if h>=80 else 'train')
    out=base/split/p.name
    if not out.exists():
        try: os.symlink(p, out); new += 1
        except FileExistsError: pass
    counts[split]+=1
print('[SPLIT]', counts, 'new', new)
PY
  for s in train val test; do echo "[COUNT] $s step=$(find -L $BASE/$s -maxdepth 1 \( -name '*.step' -o -name '*.stp' \) | wc -l) bin=$(find -L $BASE/$s/ri_graphs -name '*.bin' 2>/dev/null | wc -l)" | tee -a "$LOGDIR/README.log"; done
  python -u preprocessing/preprocess.py --dataset MFInstSeg --data_dir /root/autodl-tmp/formal_data --all --folder ri_graphs --mesh_rays --az 12 --el 6 --num_processes 12 --skip_existing 2>&1 | tee -a "$LOGDIR/preprocess_original.log" || true
  # Once test has many bins, rotated preprocessing can also proceed incrementally.
  testbins=$(find -L $BASE/test/ri_graphs -name '*.bin' 2>/dev/null | wc -l || echo 0)
  if [ "$testbins" -gt 100 ]; then
    python -u preprocessing/preprocess.py --dataset MFInstSeg --data_dir /root/autodl-tmp/formal_data --split test --folder ri_graphs --rotate --mesh_rays --az 12 --el 6 --num_processes 12 --skip_existing 2>&1 | tee -a "$LOGDIR/preprocess_rotated.log" || true
  fi
  sleep 60
done
echo "[WATCH_DONE] $(date)" | tee -a "$LOGDIR/README.log"

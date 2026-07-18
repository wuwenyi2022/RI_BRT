$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'

# CPU-friendly quick experiment using the already generated standard graphs.
# This intentionally skips rotated-test preprocessing/evaluation for speed.
# Goal: get the first directionally useful comparison quickly.

Set-Location 'C:\Users\lenovo\Desktop\RI-BRT\code'
New-Item -ItemType Directory -Force -Path 'logs' | Out-Null

# Keep CPU oversubscription under control.  DataLoader has its own workers.
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:NUMEXPR_NUM_THREADS = '4'

$DATA_ROOT = 'C:\Users\lenovo\Desktop\RI-BRT\formal_data'
$GRAPH_PATH = 'ri_graphs'

# Fast settings:
# - lc=12000: stratified subset of train files, enough for a quick signal.
# - val/test remain full unless main.py is extended later.
# - epochs/patience deliberately small to avoid multi-day CPU runs.
$LC = 12000
$BATCH = 64
$WORKERS = 2
$EPOCHS_GAT = 12
$EPOCHS_BRT = 12
$PATIENCE = 4

"==== $(Get-Date) quick CPU SolidLetters: GAT baseline ====" | Tee-Object -FilePath logs\quick_cpu_pipeline.log -Append
conda run -n pyocc python -u main.py `
  --mode train `
  --data_root $DATA_ROOT `
  --dataset solidletters `
  --graph_path $GRAPH_PATH `
  --backbone gat `
  --lc $LC `
  --batch_size $BATCH `
  --epochs $EPOCHS_GAT `
  --patience $PATIENCE `
  --num_workers $WORKERS `
  --lr 0.001 2>&1 | Tee-Object -FilePath logs\quick_gat.log -Append

"==== $(Get-Date) quick CPU SolidLetters: FoV-BRepFormer lite ====" | Tee-Object -FilePath logs\quick_cpu_pipeline.log -Append
conda run -n pyocc python -u main.py `
  --mode train `
  --data_root $DATA_ROOT `
  --dataset solidletters `
  --graph_path $GRAPH_PATH `
  --backbone fov_brepformer `
  --tf_layers 2 `
  --tf_heads 4 `
  --tf_hidden 64 `
  --lc $LC `
  --batch_size $BATCH `
  --epochs $EPOCHS_BRT `
  --patience $PATIENCE `
  --num_workers $WORKERS `
  --lr 0.001 2>&1 | Tee-Object -FilePath logs\quick_fov_brepformer_lite.log -Append

"==== $(Get-Date) quick CPU pipeline finished ====" | Tee-Object -FilePath logs\quick_cpu_pipeline.log -Append

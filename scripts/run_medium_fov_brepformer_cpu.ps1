$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'

Set-Location 'C:\Users\lenovo\Desktop\RI-BRT\code'
New-Item -ItemType Directory -Force -Path 'logs' | Out-Null

# CPU-friendly threading.  Keep these moderate to avoid oversubscription with
# DataLoader workers.
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:NUMEXPR_NUM_THREADS = '4'

$DATA_ROOT = 'C:\Users\lenovo\Desktop\RI-BRT\formal_data'
$GRAPH_PATH = 'ri_graphs'
$LC = 12000
$BATCH = 64
$WORKERS = 2
$EPOCHS = 30
$PATIENCE = 8
$RUN_STAMP = Get-Date -Format 'yyyyMMdd_HHmmss'

$trainLog = "logs\medium_fov_brepformer_${RUN_STAMP}.log"
$testLog = "logs\test_medium_fov_brepformer_${RUN_STAMP}.log"
$pipeLog = "logs\medium_pipeline_${RUN_STAMP}.log"

"==== $(Get-Date) medium FoV-BRepFormer train start ====" | Tee-Object -FilePath $pipeLog -Append
"Config: lc=$LC batch=$BATCH workers=$WORKERS epochs=$EPOCHS patience=$PATIENCE tf_layers=4 tf_heads=4 tf_hidden=128" | Tee-Object -FilePath $pipeLog -Append

conda run -n pyocc python -u main.py `
  --mode train `
  --data_root $DATA_ROOT `
  --dataset solidletters `
  --graph_path $GRAPH_PATH `
  --backbone fov_brepformer `
  --tf_layers 4 `
  --tf_heads 4 `
  --tf_hidden 128 `
  --lc $LC `
  --batch_size $BATCH `
  --epochs $EPOCHS `
  --patience $PATIENCE `
  --num_workers $WORKERS `
  --lr 0.001 2>&1 | Tee-Object -FilePath $trainLog -Append

"==== $(Get-Date) medium FoV-BRepFormer train finished ====" | Tee-Object -FilePath $pipeLog -Append

$best = Get-ChildItem -LiteralPath 'checkpoints' -Filter 'best.ckpt' -Recurse -File |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1

if (-not $best) {
  "ERROR: no best.ckpt found after training" | Tee-Object -FilePath $pipeLog -Append
  exit 1
}

"==== $(Get-Date) medium FoV-BRepFormer test start ====" | Tee-Object -FilePath $pipeLog -Append
"Using checkpoint: $($best.FullName)" | Tee-Object -FilePath $pipeLog -Append

conda run -n pyocc python -u main.py `
  --mode test `
  --data_root $DATA_ROOT `
  --dataset solidletters `
  --graph_path $GRAPH_PATH `
  --backbone fov_brepformer `
  --tf_layers 4 `
  --tf_heads 4 `
  --tf_hidden 128 `
  --batch_size $BATCH `
  --num_workers $WORKERS `
  --ckpt $best.FullName 2>&1 | Tee-Object -FilePath $testLog -Append

"==== $(Get-Date) medium FoV-BRepFormer pipeline finished ====" | Tee-Object -FilePath $pipeLog -Append

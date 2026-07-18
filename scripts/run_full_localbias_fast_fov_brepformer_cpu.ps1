param()
$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

$env:PYTHONUTF8 = '1'
# Faster CPU profile for i7-12700: 8 compute threads + 6 dataloader workers.
$env:OMP_NUM_THREADS = '8'
$env:MKL_NUM_THREADS = '8'
$env:NUMEXPR_NUM_THREADS = '8'
$env:OPENBLAS_NUM_THREADS = '8'
$env:CONDA_REPORT_ERRORS = 'false'

$ROOT = 'C:\Users\lenovo\Desktop\RI-BRT\code'
$DATA_ROOT = 'C:\Users\lenovo\Desktop\RI-BRT\formal_data'
$GRAPH_PATH = 'ri_graphs'
$INIT_CKPT = 'C:\Users\lenovo\Desktop\RI-BRT\code\checkpoints\0623\0759\best.ckpt'
Set-Location $ROOT
New-Item -ItemType Directory -Force -Path 'logs' | Out-Null
$ts = Get-Date -Format 'yyyyMMdd_HHmmss'
$start = Get-Date
$trainLog = "logs\full_localbias_fast_fov_brepformer_${ts}.log"
$pipeLog = "logs\full_localbias_fast_pipeline_${ts}.log"
$testLog = "logs\test_full_localbias_fast_${ts}.log"

"==== $(Get-Date) FAST FULL local-bias FoV-BRepFormer CPU: solidletters, full train ====" | Tee-Object -FilePath $pipeLog -Append
"Config: backbone=fov_brepformer tf_layers=4 tf_heads=4 tf_hidden=128 relation_bias_init=local graph_pool=max batch=128 epochs=30 patience=6 workers=6 lr=0.001 OMP/MKL=8 NO_LC(full train) init_ckpt=$INIT_CKPT" | Tee-Object -FilePath $pipeLog -Append

conda run -n pyocc python -u main.py `
  --mode train `
  --data_root $DATA_ROOT `
  --dataset solidletters `
  --graph_path $GRAPH_PATH `
  --backbone fov_brepformer `
  --tf_layers 4 `
  --tf_heads 4 `
  --tf_hidden 128 `
  --relation_bias_init local `
  --graph_pool max `
  --batch_size 128 `
  --epochs 30 `
  --patience 6 `
  --num_workers 6 `
  --lr 0.001 `
  --ckpt $INIT_CKPT 2>&1 | Tee-Object -FilePath $trainLog -Append

$trainExit = $LASTEXITCODE
"==== $(Get-Date) train exit code: $trainExit ====" | Tee-Object -FilePath $pipeLog -Append

$ckpt = Get-ChildItem -LiteralPath 'checkpoints' -Recurse -Filter 'best.ckpt' -File -ErrorAction SilentlyContinue |
  Where-Object { $_.LastWriteTime -ge $start.AddMinutes(-2) } |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1

if ($null -ne $ckpt) {
  "==== $(Get-Date) testing checkpoint: $($ckpt.FullName) ====" | Tee-Object -FilePath $pipeLog -Append
  conda run -n pyocc python -u main.py `
    --mode test `
    --data_root $DATA_ROOT `
    --dataset solidletters `
    --graph_path $GRAPH_PATH `
    --backbone fov_brepformer `
    --tf_layers 4 `
    --tf_heads 4 `
    --tf_hidden 128 `
    --relation_bias_init local `
    --graph_pool max `
    --batch_size 128 `
    --num_workers 6 `
    --ckpt $ckpt.FullName 2>&1 | Tee-Object -FilePath $testLog -Append
  "==== $(Get-Date) test exit code: $LASTEXITCODE ====" | Tee-Object -FilePath $pipeLog -Append
} else {
  "==== $(Get-Date) no new best.ckpt found after train; skip auto-test ====" | Tee-Object -FilePath $pipeLog -Append
}

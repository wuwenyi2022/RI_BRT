$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'

Set-Location 'C:\Users\lenovo\Desktop\RI-BRT\code'
New-Item -ItemType Directory -Force -Path 'logs' | Out-Null

# CPU-friendly threading.  The hybrid model is heavier than the pure
# Transformer, so keep threading conservative to avoid oversubscription.
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:NUMEXPR_NUM_THREADS = '4'

$DATA_ROOT = 'C:\Users\lenovo\Desktop\RI-BRT\formal_data'
$GRAPH_PATH = 'ri_graphs'
$LC = 6000
$BATCH = 64
$WORKERS = 2
$EPOCHS = 8
$PATIENCE = 3
$RUN_STAMP = Get-Date -Format 'yyyyMMdd_HHmmss'

$trainLog = "logs\hybrid_diag_fov_brepformer_${RUN_STAMP}.log"
$pipeLog = "logs\hybrid_diag_pipeline_${RUN_STAMP}.log"

"==== $(Get-Date) hybrid diagnostic FoV-BRepFormer train start ====" | Tee-Object -FilePath $pipeLog -Append
"Config: backbone=fov_brepformer_hybrid lc=$LC batch=$BATCH workers=$WORKERS epochs=$EPOCHS patience=$PATIENCE tf_layers=2 tf_heads=4 tf_hidden=64 relation_bias_init=zero graph_pool=max" | Tee-Object -FilePath $pipeLog -Append

conda run -n pyocc python -u main.py `
  --mode train `
  --data_root $DATA_ROOT `
  --dataset solidletters `
  --graph_path $GRAPH_PATH `
  --backbone fov_brepformer_hybrid `
  --tf_layers 2 `
  --tf_heads 4 `
  --tf_hidden 64 `
  --relation_bias_init zero `
  --graph_pool max `
  --lc $LC `
  --batch_size $BATCH `
  --epochs $EPOCHS `
  --patience $PATIENCE `
  --num_workers $WORKERS `
  --lr 0.001 2>&1 | Tee-Object -FilePath $trainLog -Append

"==== $(Get-Date) hybrid diagnostic FoV-BRepFormer pipeline finished ====" | Tee-Object -FilePath $pipeLog -Append

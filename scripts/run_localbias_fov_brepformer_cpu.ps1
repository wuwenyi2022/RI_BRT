$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'

Set-Location 'C:\Users\lenovo\Desktop\RI-BRT\code'
New-Item -ItemType Directory -Force -Path 'logs' | Out-Null

$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:NUMEXPR_NUM_THREADS = '4'

$DATA_ROOT = 'C:\Users\lenovo\Desktop\RI-BRT\formal_data'
$GRAPH_PATH = 'ri_graphs'
$LC = 12000
$BATCH = 64
$WORKERS = 2
$EPOCHS = 12
$PATIENCE = 4
$RUN_STAMP = Get-Date -Format 'yyyyMMdd_HHmmss'

$trainLog = "logs\localbias_fov_brepformer_${RUN_STAMP}.log"
$pipeLog = "logs\localbias_pipeline_${RUN_STAMP}.log"

"==== $(Get-Date) local-bias FoV-BRepFormer train start ====" | Tee-Object -FilePath $pipeLog -Append
"Config: lc=$LC batch=$BATCH workers=$WORKERS epochs=$EPOCHS patience=$PATIENCE tf_layers=4 tf_heads=4 tf_hidden=128 relation_bias_init=local graph_pool=max" | Tee-Object -FilePath $pipeLog -Append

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
  --lc $LC `
  --batch_size $BATCH `
  --epochs $EPOCHS `
  --patience $PATIENCE `
  --num_workers $WORKERS `
  --lr 0.001 2>&1 | Tee-Object -FilePath $trainLog -Append

"==== $(Get-Date) local-bias FoV-BRepFormer pipeline finished ====" | Tee-Object -FilePath $pipeLog -Append

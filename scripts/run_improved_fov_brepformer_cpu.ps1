$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'

Set-Location 'C:\Users\lenovo\Desktop\RI-BRT\code'
New-Item -ItemType Directory -Force -Path 'logs' | Out-Null

# CPU-friendly threading. Keep these moderate to avoid oversubscription with
# DataLoader workers on the i7-12700 CPU-only machine.
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:NUMEXPR_NUM_THREADS = '4'

$DATA_ROOT = 'C:\Users\lenovo\Desktop\RI-BRT\formal_data'
$GRAPH_PATH = 'ri_graphs'
$BACKBONE = 'fov_brepformer'
$LC = 12000
$BATCH = 64
$WORKERS = 2
$EPOCHS = 16
$PATIENCE = 5
$RUN_STAMP = Get-Date -Format 'yyyyMMdd_HHmmss'

$trainLog = "logs\improved_fov_brepformer_${RUN_STAMP}.log"
$pipeLog = "logs\improved_pipeline_${RUN_STAMP}.log"

"==== $(Get-Date) improved FoV-BRepFormer train start ====" | Tee-Object -FilePath $pipeLog -Append
"Config: backbone=$BACKBONE lc=$LC batch=$BATCH workers=$WORKERS epochs=$EPOCHS patience=$PATIENCE tf_layers=4 tf_heads=4 tf_hidden=128 relation_bias_init=local graph_pool=max_avg" | Tee-Object -FilePath $pipeLog -Append

conda run -n pyocc python -u main.py `
  --mode train `
  --data_root $DATA_ROOT `
  --dataset solidletters `
  --graph_path $GRAPH_PATH `
  --backbone $BACKBONE `
  --tf_layers 4 `
  --tf_heads 4 `
  --tf_hidden 128 `
  --relation_bias_init local `
  --graph_pool max_avg `
  --lc $LC `
  --batch_size $BATCH `
  --epochs $EPOCHS `
  --patience $PATIENCE `
  --num_workers $WORKERS `
  --lr 0.001 2>&1 | Tee-Object -FilePath $trainLog -Append

"==== $(Get-Date) improved FoV-BRepFormer pipeline finished ====" | Tee-Object -FilePath $pipeLog -Append

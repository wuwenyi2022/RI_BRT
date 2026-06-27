$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'C:\Users\lenovo\Desktop\RI-BRT\code'
New-Item -ItemType Directory -Force -Path 'logs' | Out-Null

"==== $(Get-Date) prepare full SolidLetters ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append
conda run -n pyocc python scripts\prepare_solidletters_full.py 2>&1 | Tee-Object -FilePath logs\formal_pipeline.log -Append

"==== $(Get-Date) preprocess train/val/test FoV+visibility graphs ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append
conda run -n pyocc python preprocessing\preprocess.py --data_dir 'C:\Users\lenovo\Desktop\RI-BRT\formal_data' --dataset solidletters --folder ri_graphs --all --mesh_rays --uv_samples 10 --az 12 --el 6 --num_processes 8 --skip_existing 2>&1 | Tee-Object -FilePath logs\formal_pipeline.log -Append

"==== $(Get-Date) preprocess rotated test graphs ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append
conda run -n pyocc python preprocessing\preprocess.py --data_dir 'C:\Users\lenovo\Desktop\RI-BRT\formal_data' --dataset solidletters --folder ri_graphs --split test --mesh_rays --rotate --uv_samples 10 --az 12 --el 6 --num_processes 8 --skip_existing 2>&1 | Tee-Object -FilePath logs\formal_pipeline.log -Append

"==== $(Get-Date) train FoV-Net GAT baseline ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append
conda run -n pyocc python main.py --mode train --data_root 'C:\Users\lenovo\Desktop\RI-BRT\formal_data' --dataset solidletters --graph_path ri_graphs --backbone gat --batch_size 64 --epochs 200 --patience 25 --num_workers 4 --lr 0.001 2>&1 | Tee-Object -FilePath logs\formal_gat.log -Append

"==== $(Get-Date) train FoV-BRepFormer full ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append
conda run -n pyocc python main.py --mode train --data_root 'C:\Users\lenovo\Desktop\RI-BRT\formal_data' --dataset solidletters --graph_path ri_graphs --backbone fov_brepformer --tf_layers 4 --tf_heads 4 --tf_hidden 128 --batch_size 64 --epochs 200 --patience 25 --num_workers 4 --lr 0.001 2>&1 | Tee-Object -FilePath logs\formal_fov_brepformer_full.log -Append

"==== $(Get-Date) train FoV-BRepFormer no visibility bias ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append
conda run -n pyocc python main.py --mode train --data_root 'C:\Users\lenovo\Desktop\RI-BRT\formal_data' --dataset solidletters --graph_path ri_graphs --backbone fov_brepformer --no_vis_bias --tf_layers 4 --tf_heads 4 --tf_hidden 128 --batch_size 64 --epochs 200 --patience 25 --num_workers 4 --lr 0.001 2>&1 | Tee-Object -FilePath logs\formal_no_vis.log -Append

"==== $(Get-Date) train vanilla Transformer no topo/no visibility bias ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append
conda run -n pyocc python main.py --mode train --data_root 'C:\Users\lenovo\Desktop\RI-BRT\formal_data' --dataset solidletters --graph_path ri_graphs --backbone fov_brepformer --no_topo_bias --no_vis_bias --tf_layers 4 --tf_heads 4 --tf_hidden 128 --batch_size 64 --epochs 200 --patience 25 --num_workers 4 --lr 0.001 2>&1 | Tee-Object -FilePath logs\formal_vanilla_transformer.log -Append

"==== $(Get-Date) formal pipeline finished ====" | Tee-Object -FilePath logs\formal_pipeline.log -Append

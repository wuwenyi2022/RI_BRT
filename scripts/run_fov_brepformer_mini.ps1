# FoV-BRepFormer smoke/full-mini run.
$env:PYTHONIOENCODING='utf-8'
conda run -n pyocc python main.py --mode train --dataset solidletters --graph_path ri_graphs --backbone fov_brepformer --tf_layers 2 --tf_heads 4 --tf_hidden 64 --batch_size 8 --epochs 3 --patience 3 --num_workers 0 --lr 0.001

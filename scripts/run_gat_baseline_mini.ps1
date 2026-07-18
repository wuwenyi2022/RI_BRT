# FoV-Net GAT baseline on the same mini split.
$env:PYTHONIOENCODING='utf-8'
conda run -n pyocc python main.py --mode train --dataset solidletters --graph_path ri_graphs --backbone gat --batch_size 8 --epochs 3 --patience 3 --num_workers 0 --lr 0.001

# Prepare a small SolidLetters subset from the local archives and preprocess visibility/visibility features.
# Run from C:\Users\lenovo\Desktop\RI-BRT\code in the pyocc conda env.
python prepare_mini_steps.py
python preprocessing/preprocess.py --dataset solidletters --folder ri_graphs --mesh_rays --uv_samples 10 --az 12 --el 6 --num_processes 1 --skip_existing
python preprocessing/preprocess.py --dataset solidletters --folder ri_graphs --mesh_rays --rotate --uv_samples 10 --az 12 --el 6 --num_processes 1 --skip_existing


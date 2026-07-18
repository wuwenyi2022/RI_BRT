# RI-BRT

RI-BRT is a rotation-invariant Boundary Representation Transformer for CAD B-Rep learning.
It combines local-reference-frame surface descriptors, visibility descriptors, compact face attributes, and relation-aware Transformer reasoning over B-Rep topology and visibility relations.

## Repository structure

```text
datasets/          Dataset loaders
ribrt/             RI-BRT model, encoders, and relation-aware Transformer
preprocessing/     STEP-to-DGL preprocessing and geometric feature extraction
scripts/           Training, evaluation, preprocessing, and summarization scripts
visuals/           Visualization utilities
main.py            Main training/evaluation entry point
```

## Quick start

```bash
conda env create -f environment_server.yaml
conda activate ribrt
python main.py --mode train --dataset solidletters --graph_path ri_graphs --backbone ribrt
```

## Main options

- `--backbone ribrt`: relation-aware Transformer backbone.
- `--backbone ribrt_hybrid`: local graph encoder followed by relation-aware Transformer.
- `--no_topo_bias`: disable B-Rep topology relation bias.
- `--no_vis_bias`: disable visibility relation bias.
- `--joint_bias`: add the 20-state topology--visibility interaction bias.
- `--topology_only`: replace face descriptors with a learned constant token for controlled ablation.
- `--no_uv`, `--no_ov`, `--no_iv`, `--no_face_feat`: descriptor ablations.
- `--relation_cache`: load precomputed topology/visibility relation sidecars.

Supported task loaders include SolidLetters, Fusion360 Gallery, MFCAD++, and MFInstSeg.

## Notes

This repository intentionally contains source code only. Datasets, processed graph files, logs, checkpoints, and other generated artifacts are excluded from version control.


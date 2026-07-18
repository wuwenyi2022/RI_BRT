# RI-BRT implementation notes

This document summarizes the RI-BRT-specific components in this repository.

## Core components

- `ribrt/model.py`: multi-stream B-Rep encoder and Lightning module.
- `ribrt/brt_transformer.py`: relation-aware Transformer with factorized topology/visibility biases and their 20-state joint interaction.
- `ribrt/encoders.py`: surface, visibility-grid, and graph encoders.
- `preprocessing/`: STEP-to-graph preprocessing, local-reference-frame surface grids, visibility grids, face attributes, and relation-cache utilities.

## Recommended backbone

Use `--backbone ribrt` for the relation-aware Transformer. Use `--backbone gat` for a graph-propagation baseline with the same descriptor streams.

## Important ablations

- `--no_uv`: remove local-reference-frame UV surface descriptors.
- `--no_vision`: remove visibility descriptors.
- `--no_ov` / `--no_iv`: remove outward / inward visibility descriptors.
- `--no_face_feat`: remove compact face attributes.
- `--no_topo_bias`: remove topology-distance attention bias.
- `--no_vis_bias`: remove visibility-relation attention bias.


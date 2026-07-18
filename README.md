# RI-BRT Reviewer Code

This anonymous archive contains the source code and scripts needed to inspect
and run the method described in the submitted paper. It intentionally contains
no paper source files, datasets, checkpoints, experiment logs, author metadata,
or links to external code and data repositories.

## Contents

- `ribrt/`: the RI-BRT model, rotation-invariant face-token encoders, and
  relation-aware Transformer.
- `datasets/`: dataset loaders for the classification and segmentation tasks.
- `preprocessing/`: STEP-to-DGL preprocessing, local geometric features, and
  ray-casting relations.
- `scripts/`: portable preprocessing, five-seed training, evaluation, ablation,
  data-efficiency, and relation-cache scripts.
- `docs/`: architecture and relation-aware attention illustrations.
- `main.py`: shared training and evaluation entry point.
- `environment.yaml`: tested software environment.

## Environment

The code was tested with Python 3.10, PyTorch 2.4, CUDA 12.1, DGL 2.4,
Lightning 2.5, and pythonocc-core 7.5.1. Create the environment with:

```bash
conda env create -f environment.yaml
conda activate ribrt
```

Package installation uses the configured Conda and pip channels. No separate
project repository is required.

## Data policy and expected layout

Datasets are not redistributed or linked in this reviewer archive. Please use
the dataset citations in the submitted paper and arrange each dataset as:

```text
DATA_ROOT/
  DATASET_DIRECTORY/
    train/
    val/
    test/
```

The default directory names recognized by `main.py` are:

| CLI name | Directory name | Task |
| --- | --- | --- |
| `solidletters` | `solidletters` | classification |
| `traceparts` | `traceparts` | classification |
| `fusion360` | `FUSION360` | face segmentation |
| `mfcad++` | `MFCAD_dataset` | face segmentation |
| `mfinstseg` | `MFInstSeg` | face segmentation |

Preprocessed graphs are expected under
`DATA_ROOT/DATASET_DIRECTORY/{train,val,test,test_rotated}/ri_graphs`.

## Preprocessing

The wrapper below generates the standard train/validation/test graphs and a
separately rotated test set. Its dataset-directory argument is the actual
directory name shown in the table above.

```bash
bash scripts/preprocess_dataset.sh DATA_ROOT DATASET_DIRECTORY
```

For example, use `FUSION360` as the second argument for Fusion360. Optional
environment variables include `GRAPH_PATH`, `WORKERS`, `AZ`, and `EL`.

To cache topological and visibility relations before training:

```bash
python scripts/precompute_relation_cache.py \
  DATA_ROOT/DATASET_DIRECTORY/train/ri_graphs \
  DATA_ROOT/DATASET_DIRECTORY/val/ri_graphs \
  DATA_ROOT/DATASET_DIRECTORY/test/ri_graphs \
  DATA_ROOT/DATASET_DIRECTORY/test_rotated/ri_graphs
```

## Five-seed training

The main paper configuration uses four relation-aware Transformer layers, four
heads, a hidden dimension of 128, topology and ray-visibility biases, their
joint bias, max-average readout, and descriptor regularization. Run seeds 0--4:

```bash
bash scripts/train_5seeds.sh fusion360 DATA_ROOT
```

The first argument accepts any CLI dataset name in the table above. The script
writes only local logs and checkpoints. Important settings can be overridden
through `BATCH_SIZE`, `EPOCHS`, `PATIENCE`, `NUM_WORKERS`, `PRECISION`,
`GRAPH_PATH`, and `OUTPUT_DIR`.

## Evaluation and rotation robustness

Evaluate a checkpoint on the standard test split and, when present, the
preprocessed `test_rotated` split:

```bash
bash scripts/evaluate.sh fusion360 DATA_ROOT CHECKPOINT
```

For a fixed SO(3) rotation supplied at runtime, set a row-major 3-by-3 matrix:

```bash
SO3_ROTATION_MATRIX="r00,r01,r02,r10,r11,r12,r20,r21,r22" \
  bash scripts/evaluate.sh fusion360 DATA_ROOT CHECKPOINT
```

## Ablations

The ablation wrapper evaluates the full method and removes topology bias,
visibility bias, joint bias, both relation biases, or all geometric tokens:

```bash
bash scripts/run_ablation.sh fusion360 DATA_ROOT 0
```

## Data efficiency

Run the proposed method with the paper's training-set sizes and five seeds:

```bash
bash scripts/run_data_efficiency.sh mfcad++ DATA_ROOT
```

Override the defaults with, for example, `SIZES="25 50 100 250"` or
`SEEDS="0"`. The special size `full` disables subsampling.

## Direct command

All wrappers call `main.py`. A representative single-seed command is:

```bash
python main.py --mode train --dataset fusion360 --data_root DATA_ROOT \
  --graph_path ri_graphs --seed 0 --backbone ri_brt \
  --tf_layers 4 --tf_heads 4 --tf_hidden 128 \
  --relation_bias_init local --graph_pool max_avg --joint_bias \
  --view_dropout 0.05 --token_dropout 0.03 --label_smoothing 0.03 \
  --weight_decay 0.0001 --grad_clip 1.0 --bucket_by_nodes \
  --relation_cache
```

Run `python main.py --help` for all options.

## Notes on reproducibility

- Seeds are passed to Python, NumPy, PyTorch, DGL, data-loader workers, and the
  Lightning trainer.
- `--fast_nondeterministic` is available for throughput experiments but is not
  enabled by the reviewer scripts.
- Mixed precision can introduce hardware-dependent numerical variation. Set
  `PRECISION=32-true` for the most conservative evaluation setting.
- Checkpoints, logs, generated graphs, and datasets are intentionally excluded
  from this archive.


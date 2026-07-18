"""
RI-BRT: Rotation-Invariant CAD B-Rep Transformer

Usage:
    python main.py --mode train --dataset solidletters --graph_path graphs
    python main.py --mode test --dataset solidletters --ckpt checkpoints/best.ckpt
    python main.py --mode train --dataset fusion360 --az 24 --el 12
    python main.py --mode train --dataset mfcad++ --no_uv --no_face_feat
    python main.py --mode train --dataset mfcad++ --lc 500
"""

import argparse
import gc
import importlib
import os
import random
import sys
import time

import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Sampler


from ribrt import RIBRTModule

# ── Dataset registry ────────────────────────────────────────────────────────
DATASET_REGISTRY = {
    "solidletters": ("datasets.solidletters", "SolidLetters", "data/solidletters"),
    "traceparts":   ("datasets.traceparts",   "TraceParts",   "data/traceparts"),
    "fusion360":    ("datasets.fusion360",     "Fusion360",    "data/fusion360"),
    "mfcad++":      ("datasets.mfcad",         "MFCAD",        "data/mfcad++"),
    "mfinstseg":     ("datasets.mfinstseg",     "MFInstSeg",    "data/MFInstSeg"),
}

SEGMENTATION_DATASETS = {"fusion360", "mfcad++", "mfinstseg"}


# ── Environment ─────────────────────────────────────────────────────────────
def setup_environment(seed: int, deterministic: bool = True):
    """Configure training environment.

    Deterministic mode is useful for paper-grade reproducibility, but it can
    slow RTX 40-series training.  For hyper-parameter search / speed runs, use
    ``--fast_nondeterministic``; final 3-seed runs can be deterministic again.
    """
    if deterministic:
        os.environ["CUDA_CACHE_DISABLE"] = "1"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        # DGL graphs plus relation-cache tensors can exhaust the default
        # file-descriptor based sharing strategy when many DataLoader workers
        # are used.  file_system is safer for large graph datasets.
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()

    torch.set_float32_matmul_precision("medium")
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    seed_everything(seed, workers=True)


def _seed_worker(_worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


class BucketBatchSampler(Sampler):
    """Length-aware mini-batches for variable-size B-rep graphs.

    The relation-aware Transformer pads each batch to the largest face count in
    that batch and then builds [B, Nmax, Nmax] attention/bias tensors.  Random
    batches containing one large graph waste a lot of compute and memory.  This
    sampler keeps full dataset shuffling at the bucket/batch level while placing
    similarly sized graphs in the same batch.  It normally improves speed with
    negligible effect on accuracy.
    """

    def __init__(
        self, lengths, batch_size, shuffle=True, seed=42, bucket_mult=10,
        drop_last=False, max_batch_tokens=None,
    ):
        self.lengths = np.asarray(lengths)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.bucket_size = max(self.batch_size, int(bucket_mult) * self.batch_size)
        self.drop_last = bool(drop_last)
        self.max_batch_tokens = int(max_batch_tokens) if max_batch_tokens else None
        self.epoch = 0
        self.order = np.argsort(self.lengths)

    def _make_batches(self, rng=None):
        rng = np.random.RandomState(self.seed + self.epoch)
        buckets = [self.order[i:i + self.bucket_size].copy()
                   for i in range(0, len(self.order), self.bucket_size)]
        if self.shuffle:
            for b in buckets:
                rng.shuffle(b)
            rng.shuffle(buckets)
        batches = []
        for b in buckets:
            if not self.max_batch_tokens:
                for i in range(0, len(b), self.batch_size):
                    batch = b[i:i + self.batch_size]
                    if len(batch) == self.batch_size or (len(batch) and not self.drop_last):
                        batches.append(batch.tolist())
            else:
                cur, cur_max = [], 0
                for idx in b:
                    n = int(self.lengths[idx])
                    new_max = max(cur_max, n)
                    would_tokens = (len(cur) + 1) * new_max * new_max
                    if cur and (len(cur) >= self.batch_size or would_tokens > self.max_batch_tokens):
                        if len(cur) == self.batch_size or not self.drop_last:
                            batches.append([int(x) for x in cur])
                        cur, cur_max = [], 0
                    cur.append(int(idx))
                    cur_max = max(cur_max, n)
                if cur and (len(cur) == self.batch_size or not self.drop_last):
                    batches.append([int(x) for x in cur])
        if self.shuffle:
            rng.shuffle(batches)
        # BatchNorm-based graph pooling cannot train on a single graph.  Dynamic
        # token batching can create rare singleton tail batches; merge them into
        # a neighboring batch instead of failing or dropping data.
        if len(batches) >= 2:
            merged = []
            for batch in batches:
                if len(batch) == 1 and merged:
                    merged[-1].extend(batch)
                else:
                    merged.append(batch)
            if len(merged) >= 2 and len(merged[0]) == 1:
                merged[1] = merged[0] + merged[1]
                merged = merged[1:]
            batches = merged
        return batches

    def __iter__(self):
        batches = self._make_batches()
        self.epoch += 1
        return iter(batches)

    def __len__(self):
        if not self.max_batch_tokens:
            n = len(self.lengths)
            return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
        # Approximate with deterministic packing; exact value may change
        # slightly with per-epoch shuffling, which Lightning tolerates.
        return len(BucketBatchSampler(
            self.lengths, self.batch_size, shuffle=False, seed=self.seed,
            bucket_mult=max(1, self.bucket_size // self.batch_size),
            drop_last=self.drop_last, max_batch_tokens=self.max_batch_tokens,
        )._make_batches())


def _node_count_cache_file(ds):
    return Path(ds.path) / ".node_counts.pt"


def _get_node_counts(ds):
    """Get graph face counts, with an on-disk cache to avoid re-scanning."""
    cache_file = _node_count_cache_file(ds)
    fp_names = [p.name for p in ds.file_paths]
    if cache_file.exists():
        try:
            obj = torch.load(cache_file, map_location="cpu")
            if obj.get("files") == fp_names and len(obj.get("counts", [])) == len(fp_names):
                return obj["counts"]
        except Exception as e:
            print(f"[BUCKET] Ignoring stale node-count cache {cache_file}: {e}")

    print(f"[BUCKET] Building node-count cache for {len(ds.file_paths)} graphs in {ds.path} ...")
    counts = []
    if getattr(ds, "_cache", None) is not None:
        counts = [int(s["graph"].num_nodes()) for s in ds._cache]
    else:
        for fp in tqdm(ds.file_paths, desc=f"node-counts:{ds.path.name}", unit="graph"):
            try:
                sample = ds.load_one_graph(fp)
                counts.append(int(sample["graph"].num_nodes()))
            except Exception:
                counts.append(0)
    try:
        torch.save({"files": fp_names, "counts": counts}, cache_file)
    except Exception as e:
        print(f"[BUCKET] Could not save node-count cache {cache_file}: {e}")
    return counts


# ── Data loading ────────────────────────────────────────────────────────────
def _load_dataset_class(name: str):
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(DATASET_REGISTRY)}")
    mod_name, cls_name, _ = DATASET_REGISTRY[name]
    return getattr(importlib.import_module(mod_name), cls_name)


def _make_paths(dataset: str, graph_path: str, data_root: str = None):
    root = DATASET_REGISTRY[dataset][2]
    if data_root:
        # Keep original registry names but allow experiments to point at an
        # external dataset collection, e.g. D:\代码合集\C_key_dataset.
        name_map = {
            "solidletters": "solidletters",
            "traceparts": "traceparts",
            "fusion360": "FUSION360",
            "mfcad++": "MFCAD_dataset",
            "mfinstseg": "MFInstSeg",
        }
        base = Path(data_root)
        preferred = base / name_map.get(dataset, dataset)
        # Local dataset collections often differ only by capitalization
        # (e.g. SolidLetters vs solidletters).  Prefer the canonical name but
        # gracefully fall back to common variants.
        aliases = {
            "solidletters": ["solidletters", "SolidLetters"],
            "traceparts": ["traceparts", "TraceParts"],
            "fusion360": ["FUSION360", "fusion360", "Fusion360"],
            "mfcad++": ["MFCAD_dataset", "MFCAD++", "mfcad++"],
            "mfinstseg": ["MFInstSeg", "mfinstseg", "MFInstseg"],
        }
        root_path = preferred
        if not root_path.exists():
            for a in aliases.get(dataset, [dataset]):
                cand = base / a
                if cand.exists():
                    root_path = cand
                    break
        root = str(root_path)
    return {s: f"{root}/{s}/{graph_path}" for s in ("train", "val", "test", "test_rotated")}


def get_dataloaders(cfg):
    """Create train / val / test / test_rotated dataloaders."""
    Dataset = _load_dataset_class(cfg.DATASET)
    paths = _make_paths(cfg.DATASET, cfg.GRAPH_PATH, getattr(cfg, "DATA_ROOT", None))
    cache = getattr(cfg, "CACHE_GRAPHS", False)
    relation_cache = getattr(cfg, "RELATION_CACHE", False)

    train_ds = Dataset(
        root_dir=paths["train"], random_rotate=cfg.TRAIN_RANDOM_ROTATION,
        cache_graphs=cache, relation_cache=relation_cache,
    )
    char2label = train_ds.char2label
    val_ds = Dataset(
        root_dir=paths["val"], char2label=char2label,
        cache_graphs=cache, relation_cache=relation_cache,
    )

    if cfg.NUM_TRAIN_SAMPLES is not None:
        train_ds = _subsample_train(train_ds, Dataset, paths["train"], char2label, cfg)

    fixed_rotation = bool(os.environ.get("SO3_ROTATION_MATRIX"))
    test_ds = Dataset(
        root_dir=paths["test"], char2label=char2label,
        random_rotate=fixed_rotation,
        cache_graphs=cache, relation_cache=relation_cache,
    )
    test_rot_path = Path(paths["test_rotated"])
    if test_rot_path.exists() and any(test_rot_path.rglob("*.bin")):
        test_rot_ds = Dataset(
            root_dir=paths["test_rotated"], char2label=char2label,
            cache_graphs=cache, relation_cache=relation_cache,
        )
    else:
        print(f"[WARN] test_rotated graphs not found at {test_rot_path}; skipping rotated-test evaluation.")
        test_rot_ds = None

    g = torch.Generator()
    g.manual_seed(cfg.SEED)
    num_workers = 0 if cache else cfg.NUM_WORKERS
    if cache and cfg.NUM_WORKERS > 0:
        print("[CACHE] Forcing num_workers=0 to avoid duplicating cached graphs in worker processes.")
    common = dict(
        num_workers=num_workers, worker_init_fn=_seed_worker, generator=g,
        persistent_workers=num_workers > 0, pin_memory=True,
    )
    if num_workers > 0:
        common["prefetch_factor"] = 4
    collate = train_ds._collate if cfg.SEGMENTATION else train_ds._collate_with_labels

    def loader(ds, shuffle=False, bucket=False):
        if bucket and getattr(cfg, "BUCKET_BY_NODES", False):
            lengths = _get_node_counts(ds)
            batch_sampler = BucketBatchSampler(
                lengths, cfg.BATCH_SIZE, shuffle=shuffle, seed=cfg.SEED,
                bucket_mult=getattr(cfg, "BUCKET_MULT", 50),
                max_batch_tokens=getattr(cfg, "MAX_BATCH_TOKENS", None),
            )
            return DataLoader(ds, batch_sampler=batch_sampler, collate_fn=collate, **common)
        return DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=shuffle, collate_fn=collate, **common)

    test_rot_loader = loader(test_rot_ds) if test_rot_ds is not None else None
    return loader(train_ds, shuffle=True, bucket=True), loader(val_ds), loader(test_ds), test_rot_loader, Dataset


def _subsample_train(train_ds, Dataset, path_train, char2label, cfg):
    """Sub-sample training set for learning-curve experiments."""
    fps = train_ds.file_paths
    n = cfg.NUM_TRAIN_SAMPLES
    if n > len(fps):
        raise ValueError(f"Requested {n} samples but only {len(fps)} available")

    rng = np.random.RandomState(cfg.SEED)

    if cfg.SEGMENTATION or cfg.REGRESSION:
        tag = "random" if cfg.SEGMENTATION else "random - regression"
        print(f"\nLearning curve: {n} samples ({tag})")
        selected = [fps[i] for i in rng.permutation(len(fps))[:n]]
    else:
        print(f"\nLearning curve: {n} samples (stratified)")
        labels = getattr(train_ds, "labels", None)
        if labels is None:
            labels = [char2label.get(p.stem.split("_")[0].lower(), 0) for p in fps]
        selected, _, _, _ = train_test_split(
            fps, labels, train_size=n, stratify=labels, random_state=cfg.SEED
        )

    new_ds = Dataset(
        root_dir=path_train, random_rotate=cfg.TRAIN_RANDOM_ROTATION,
        char2label=char2label, cache_graphs=getattr(cfg, "CACHE_GRAPHS", False),
        relation_cache=getattr(cfg, "RELATION_CACHE", False),
    )
    new_ds.file_paths = selected
    return new_ds


# ── Evaluation ──────────────────────────────────────────────────────────────
def test_model(model, loader, name: str, cfg):
    """Run inference and print metrics."""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Testing {name}", unit="batch"):
            inputs = batch["graph"].to(model.device, non_blocking=True)
            labels = inputs.ndata["y"] if cfg.SEGMENTATION else batch["label"].to(model.device, non_blocking=True)
            logits = model(inputs)
            preds = logits.view(-1) if cfg.REGRESSION else logits.argmax(dim=-1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    preds, targets = np.concatenate(all_preds), np.concatenate(all_targets)
    if preds.size == 0:
        print(f"No predictions for {name}.")
        return

    if cfg.REGRESSION:
        print(f"{name} MSE: {mean_squared_error(targets, preds):.4f}, MAE: {mean_absolute_error(targets, preds):.4f}")
    else:
        print(f"{name} Accuracy: {accuracy_score(targets, preds):.4f}")

    if cfg.SEGMENTATION:
        n_cls = int(max(targets.max(), preds.max()) + 1)
        ious = []
        for c in range(n_cls):
            inter = ((preds == c) & (targets == c)).sum()
            union = ((preds == c) | (targets == c)).sum()
            ious.append(inter / union if union > 0 else float("nan"))
        print(f"{name} Mean IoU: {np.nanmean(ious):.4f}")


# ── CLI ─────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "test"], default="train")
    p.add_argument("--dataset", choices=list(DATASET_REGISTRY), default="solidletters")
    p.add_argument("--graph_path", default="graphs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", type=str, help="Checkpoint for test mode")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--aug", action="store_true", help="Random 3D rotation augmentation")
    p.add_argument("--lc", type=int, help="Learning-curve sample count")
    p.add_argument("--az", type=int, default=12)
    p.add_argument("--el", type=int, default=6)
    p.add_argument("--no_vision", action="store_true")
    p.add_argument("--no_ov", action="store_true", help="Disable outer vision")
    p.add_argument("--no_iv", action="store_true", help="Disable inner vision")
    p.add_argument("--no_uv", action="store_true")
    p.add_argument("--no_face_feat", action="store_true")
    p.add_argument("--global_uv", action="store_true")
    p.add_argument("--topology_only", action="store_true", help="Use a learnable constant node token and remove all face descriptors for topology-only ablation")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--data_root", type=str, default=None,
                   help="Optional external dataset root containing dataset folders")
    p.add_argument("--backbone", choices=[
        "gat", "transformer", "ri_brt", "ribrt", "fov_brepformer",
        "ribrt_hybrid", "hybrid_ribrt", "fov_brepformer_hybrid", "hybrid_fov_brepformer",
    ],
                   default="gat", help="Graph/global encoder backbone")
    p.add_argument("--tf_layers", type=int, default=4)
    p.add_argument("--tf_heads", type=int, default=4)
    p.add_argument("--tf_hidden", type=int, default=128)
    p.add_argument("--max_topo_dist", type=int, default=4)
    p.add_argument("--no_topo_bias", action="store_true",
                   help="Disable topology-distance attention bias in Transformer")
    p.add_argument("--no_vis_bias", action="store_true",
                   help="Disable ray-visibility attention bias in Transformer")
    p.add_argument("--joint_bias", action="store_true",
                   help="Enable joint topology x visibility relative attention bias")
    p.add_argument("--vis_stats_bias", action="store_true",
                   help="Enable continuous ray hit-count / distance visibility attention bias")
    p.add_argument("--relation_bias_init", choices=["zero", "local"], default="zero",
                   help="Initialize relation attention biases with zeros or mild local/FoV priors")
    p.add_argument("--graph_pool", choices=["max", "max_avg"], default="max",
                   help="Graph readout for Transformer backbones")
    p.add_argument("--token_dropout", type=float, default=0.0,
                   help="Drop full face tokens after descriptor fusion during training")
    p.add_argument("--view_dropout", type=float, default=0.0,
                   help="Drop per-face descriptor streams before fusion during training")
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=0.0)
    p.add_argument("--precision", default="32-true",
                   choices=["32-true", "16-mixed", "bf16-mixed"],
                   help="Lightning matmul precision. Use bf16-mixed on RTX4090 for speed.")
    p.add_argument("--fast_nondeterministic", action="store_true",
                   help="Disable deterministic kernels and enable cuDNN benchmark for faster search runs.")
    p.add_argument("--bucket_by_nodes", action="store_true",
                   help="Length-aware train batching to reduce Transformer padding on variable-size B-rep graphs.")
    p.add_argument("--bucket_mult", type=int, default=10,
                   help="Bucket size multiplier for --bucket_by_nodes; larger is more random, smaller is tighter padding.")
    p.add_argument("--max_batch_tokens", type=int, default=None,
                   help="Optional cap on B*Nmax*Nmax for variable-size graph batches to avoid OOM.")
    p.add_argument("--cache_graphs", action="store_true",
                   help="Cache all DGL graphs in RAM. Recommended on 120GB-memory GPU servers.")
    p.add_argument("--relation_cache", action="store_true",
                   help="Load precomputed per-graph topology/visibility relations from *.rel.pt sidecars.")
    p.add_argument("--skip_final_test", action="store_true",
                   help="Skip automatic test after training, useful for speed benchmarks.")
    p.add_argument("--limit_train_batches", default=None,
                   help="Lightning limit_train_batches for quick speed benchmarks, e.g. 100 or 0.1")
    p.add_argument("--limit_val_batches", default=None,
                   help="Lightning limit_val_batches for quick speed benchmarks, e.g. 20 or 0.1")
    return p.parse_args()


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    if args.mode == "test":
        if not args.ckpt:
            sys.exit("Error: --ckpt is required for test mode")
        if not os.path.exists(args.ckpt):
            sys.exit(f"Error: checkpoint not found: {args.ckpt}")

    cfg = argparse.Namespace(
        DATASET=args.dataset, GRAPH_PATH=args.graph_path, SEED=args.seed,
        BATCH_SIZE=args.batch_size, EPOCHS=args.epochs, LEARNING_RATE=args.lr,
        PATIENCE=args.patience, NUM_WORKERS=args.num_workers,
        TRAIN_RANDOM_ROTATION=args.aug, NUM_TRAIN_SAMPLES=args.lc,
        TEST_ONLY=(args.mode == "test"), CKPT_PATH=args.ckpt,
        VISION=not args.no_vision, USE_OV=not args.no_ov, USE_IV=not args.no_iv,
        USE_UV=not args.no_uv, LOCAL_UV=not args.global_uv,
        USE_FACE_FEAT=not args.no_face_feat, VISION_AZ=args.az, VISION_EL=args.el,
        TOPOLOGY_ONLY=args.topology_only,
        WANDB=args.wandb,
        DATA_ROOT=args.data_root,
        BACKBONE=args.backbone,
        TF_LAYERS=args.tf_layers, TF_HEADS=args.tf_heads, TF_HIDDEN=args.tf_hidden,
        USE_TOPO_BIAS=not args.no_topo_bias, USE_VIS_BIAS=not args.no_vis_bias,
        USE_JOINT_BIAS=args.joint_bias, USE_VIS_STATS_BIAS=args.vis_stats_bias,
        MAX_TOPO_DIST=args.max_topo_dist,
        RELATION_BIAS_INIT=args.relation_bias_init,
        GRAPH_POOL=args.graph_pool,
        TOKEN_DROPOUT=args.token_dropout, VIEW_DROPOUT=args.view_dropout,
        LABEL_SMOOTHING=args.label_smoothing, WEIGHT_DECAY=args.weight_decay,
        GRAD_CLIP=args.grad_clip,
        PRECISION=args.precision, CACHE_GRAPHS=args.cache_graphs,
        RELATION_CACHE=args.relation_cache,
        FAST_NONDETERMINISTIC=args.fast_nondeterministic,
        BUCKET_BY_NODES=args.bucket_by_nodes, BUCKET_MULT=args.bucket_mult,
        MAX_BATCH_TOKENS=args.max_batch_tokens,
        SKIP_FINAL_TEST=args.skip_final_test,
        LIMIT_TRAIN_BATCHES=args.limit_train_batches,
        LIMIT_VAL_BATCHES=args.limit_val_batches,
        SEGMENTATION=args.dataset.lower() in SEGMENTATION_DATASETS,
        REGRESSION=False,
    )

    _print_config(cfg)
    setup_environment(cfg.SEED, deterministic=not cfg.FAST_NONDETERMINISTIC)

    train_loader, val_loader, test_loader, test_rot_loader, Dataset = get_dataloaders(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RIBRTModule(
        num_classes=Dataset.num_classes(), lr=cfg.LEARNING_RATE,
        vision=cfg.VISION, vision_az=cfg.VISION_AZ, vision_el=cfg.VISION_EL,
        local_uv=cfg.LOCAL_UV, segmentation=cfg.SEGMENTATION,
        use_face_feat=cfg.USE_FACE_FEAT, use_uv=cfg.USE_UV,
        use_ov=cfg.USE_OV, use_iv=cfg.USE_IV,
        backbone=cfg.BACKBONE, transformer_layers=cfg.TF_LAYERS,
        transformer_heads=cfg.TF_HEADS, transformer_hidden=cfg.TF_HIDDEN,
        use_topo_bias=cfg.USE_TOPO_BIAS, use_vis_bias=cfg.USE_VIS_BIAS,
        use_joint_bias=cfg.USE_JOINT_BIAS, use_vis_stats=cfg.USE_VIS_STATS_BIAS,
        max_topo_dist=cfg.MAX_TOPO_DIST,
        relation_bias_init=cfg.RELATION_BIAS_INIT, graph_pool=cfg.GRAPH_POOL,
        token_dropout=cfg.TOKEN_DROPOUT, view_dropout=cfg.VIEW_DROPOUT,
        topology_only=cfg.TOPOLOGY_ONLY,
        label_smoothing=cfg.LABEL_SMOOTHING, weight_decay=cfg.WEIGHT_DECAY,
    ).to(device)

    if cfg.TEST_ONLY:
        model = RIBRTModule.load_from_checkpoint(cfg.CKPT_PATH, weights_only=True).to(device)
        test_model(model, test_loader, "test", cfg)
        if test_rot_loader is not None:
            test_model(model, test_rot_loader, "test_rotated", cfg)
        return

    if cfg.CKPT_PATH:
        if not os.path.exists(cfg.CKPT_PATH):
            sys.exit(f"Error: checkpoint not found: {cfg.CKPT_PATH}")
        print(f"[INFO] Initializing training weights from checkpoint: {cfg.CKPT_PATH}")
        model = RIBRTModule.load_from_checkpoint(cfg.CKPT_PATH, weights_only=True).to(device)

    # ── Training ────────────────────────────────────────────────────────
    ts = time.strftime("%m%d/%H%M")
    run_path = Path("checkpoints") / ts
    run_path.mkdir(parents=True, exist_ok=True)
    run_name = f"{cfg.DATASET}_{ts.replace('/', '_')}"

    loggers = [TensorBoardLogger("checkpoints", name=run_name)]
    if cfg.WANDB:
        loggers.append(WandbLogger(project="ribrt", name=run_name))

    trainer = Trainer(
        max_epochs=cfg.EPOCHS,
        callbacks=[
            ModelCheckpoint(monitor="val_loss", dirpath=str(run_path), filename="best",
                            save_last=True, save_top_k=1, mode="min"),
            EarlyStopping(monitor="val_loss", patience=cfg.PATIENCE, mode="min", min_delta=0.001),
        ],
        logger=loggers,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1, log_every_n_steps=100,
        deterministic=False if cfg.FAST_NONDETERMINISTIC else "warn",
        gradient_clip_val=cfg.GRAD_CLIP if cfg.GRAD_CLIP > 0 else None,
        precision=cfg.PRECISION,
        limit_train_batches=_parse_limit_batches(cfg.LIMIT_TRAIN_BATCHES),
        limit_val_batches=_parse_limit_batches(cfg.LIMIT_VAL_BATCHES),
        enable_progress_bar=False,
    )
    trainer.fit(model, train_loader, val_loader)

    if cfg.SKIP_FINAL_TEST:
        print("[INFO] Skipping final test because --skip_final_test is set.")
        return

    best = run_path / "best.ckpt"
    if best.exists():
        model = RIBRTModule.load_from_checkpoint(str(best), weights_only=True).to(device)
        test_model(model, test_loader, "test", cfg)
        if test_rot_loader is not None:
            test_model(model, test_rot_loader, "test_rotated", cfg)
    else:
        print(f"Checkpoint {best} not found after training.")


def _print_config(cfg):
    print(f"\n{'='*70}")
    print(f"RI-BRT — {cfg.DATASET} — {'TEST' if cfg.TEST_ONLY else 'TRAIN'}")
    print(f"{'='*70}")
    print(f"  seed={cfg.SEED}  batch={cfg.BATCH_SIZE}  lr={cfg.LEARNING_RATE}  epochs={cfg.EPOCHS}")
    print(f"  vision={cfg.VISION} (az={cfg.VISION_AZ} el={cfg.VISION_EL} ov={cfg.USE_OV} iv={cfg.USE_IV})")
    print(f"  uv={cfg.USE_UV} (local={cfg.LOCAL_UV})  face_feat={cfg.USE_FACE_FEAT} topology_only={cfg.TOPOLOGY_ONLY}")
    print(f"  backbone={cfg.BACKBONE} tf_layers={cfg.TF_LAYERS} tf_heads={cfg.TF_HEADS} "
          f"topo_bias={cfg.USE_TOPO_BIAS} vis_bias={cfg.USE_VIS_BIAS}")
    print(f"  joint_bias={cfg.USE_JOINT_BIAS} vis_stats_bias={cfg.USE_VIS_STATS_BIAS}")
    print(f"  relation_bias_init={cfg.RELATION_BIAS_INIT} graph_pool={cfg.GRAPH_POOL}")
    print(f"  view_dropout={cfg.VIEW_DROPOUT} token_dropout={cfg.TOKEN_DROPOUT} "
          f"label_smoothing={cfg.LABEL_SMOOTHING} weight_decay={cfg.WEIGHT_DECAY}")
    print(f"  precision={cfg.PRECISION} cache_graphs={cfg.CACHE_GRAPHS} relation_cache={cfg.RELATION_CACHE}")
    print(f"  fast_nondeterministic={cfg.FAST_NONDETERMINISTIC} bucket_by_nodes={cfg.BUCKET_BY_NODES} max_batch_tokens={cfg.MAX_BATCH_TOKENS}")
    if cfg.LIMIT_TRAIN_BATCHES or cfg.LIMIT_VAL_BATCHES:
        print(f"  limits: train={cfg.LIMIT_TRAIN_BATCHES} val={cfg.LIMIT_VAL_BATCHES}")
    if cfg.DATA_ROOT:
        print(f"  data_root={cfg.DATA_ROOT}")
    if cfg.NUM_TRAIN_SAMPLES:
        print(f"  learning-curve samples: {cfg.NUM_TRAIN_SAMPLES}")
    print(f"{'='*70}")


def _parse_limit_batches(v):
    if v is None:
        return None
    try:
        if "." in str(v):
            return float(v)
        return int(v)
    except Exception:
        return v


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

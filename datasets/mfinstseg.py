"""MFInstSeg: 25-class machining-feature instance/face segmentation.

The preprocessed MFInstSeg graph bins contain placeholder ``ndata['y']`` values
(-1).  This dataset wrapper overwrites them with the face-level ``seg`` labels
stored in ``labels/<part_id>.json`` so the common segmentation training path can
be reused unchanged.
"""

import json
from pathlib import Path

import torch

from datasets.base import BaseDataset


class MFInstSeg(BaseDataset):
    @staticmethod
    def num_classes():
        return 25

    def __init__(
        self, root_dir, center_and_scale=False, random_rotate=False,
        char2label=None, cache_graphs=False, relation_cache=False,
    ):
        root = Path(root_dir)
        # root_dir is .../MFInstSeg/{split}/ri_graphs, labels live at
        # .../MFInstSeg/labels.
        self.label_dir = root.parent.parent / "labels"
        super().__init__(
            root_dir, center_and_scale, random_rotate, char2label,
            cache_graphs=cache_graphs, relation_cache=relation_cache,
        )
        # Keep only graphs that have labels.  This avoids silent empty labels
        # when partial uploads/preprocessing runs leave unmatched files.
        kept = []
        missing = 0
        for fp in self.file_paths:
            stem = fp.stem.replace("_rotated", "")
            if (self.label_dir / f"{stem}.json").exists():
                kept.append(fp)
            else:
                missing += 1
        if missing:
            print(f"[MFInstSeg] filtered {missing} graphs without JSON labels from {self.path}")
        self.file_paths = kept

    def _read_seg_labels(self, stem):
        base = stem.replace("_rotated", "")
        label_file = self.label_dir / f"{base}.json"
        with open(label_file, "r", encoding="utf-8") as f:
            obj = json.load(f)
        # Canonical format: [[part_id, {"seg": {"0": cls, ...}, ...}]]
        if isinstance(obj, list) and obj and isinstance(obj[0], list):
            seg = obj[0][1]["seg"]
        elif isinstance(obj, dict) and "seg" in obj:
            seg = obj["seg"]
        else:
            raise ValueError(f"Unsupported MFInstSeg label format: {label_file}")
        return seg

    def load_one_graph(self, file_path):
        sample = super().load_one_graph(file_path)
        g = sample["graph"]
        seg = self._read_seg_labels(file_path.stem)
        n = g.number_of_nodes()
        if len(seg) != n:
            raise ValueError(
                f"MFInstSeg label/graph face-count mismatch for {file_path.name}: "
                f"labels={len(seg)} graph_nodes={n}"
            )
        y = torch.empty(n, dtype=torch.long)
        for i in range(n):
            y[i] = int(seg[str(i)])
        g.ndata["y"] = y
        return sample

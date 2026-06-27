#!/usr/bin/env python3
"""Precompute RI-BRepFormer topology/visibility relation sidecars.

For each DGL graph file ``xxx.bin`` this script writes ``xxx.rel.pt`` with:
  - topo_rel: uint8 [N,N], shortest-path bins 0..max_topo_dist
  - vis_rel:  uint8 [N,N], 0 none, 1 OV, 2 IV, 3 both

Training with ``--relation_cache`` then pads these matrices instead of
rebuilding them every batch/epoch.  This is a lossless speed optimization for
the main relation-bias model.
"""

from __future__ import annotations

import argparse
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
from dgl.data.utils import load_graphs
from tqdm import tqdm


def graph_files(root: pathlib.Path):
    return sorted(p for p in root.rglob("*.bin") if p.is_file())


def build_topo_rel(g, max_topo_dist: int) -> torch.Tensor:
    n = int(g.num_nodes())
    rel = torch.full((n, n), max_topo_dist, dtype=torch.uint8)
    if n == 0:
        return rel
    idx = torch.arange(n)
    rel[idx, idx] = 0
    src, dst = g.edges()
    if src.numel() == 0:
        return rel
    src = src.long().cpu()
    dst = dst.long().cpu()
    adj = torch.zeros((n, n), dtype=torch.float32)
    adj[src, dst] = 1.0
    adj[dst, src] = 1.0
    eye = torch.eye(n, dtype=torch.float32)
    reach = eye.clone()
    frontier = eye.clone()
    for dist in range(1, max_topo_dist):
        frontier = (frontier @ adj > 0).float()
        new = (frontier > 0) & (reach == 0)
        rel[new] = dist
        reach = ((reach + frontier) > 0).float()
    return rel


def build_vis_rel(g) -> torch.Tensor:
    n = int(g.num_nodes())
    rel = torch.zeros((n, n), dtype=torch.uint8)
    key = "vision_face_ids" if "vision_face_ids" in g.ndata else (
        "visibility_ids" if "visibility_ids" in g.ndata else None
    )
    if key is None or n == 0:
        return rel
    ids = g.ndata[key].long().cpu()
    flat = ids.reshape(n, -1, ids.shape[-1]) if ids.dim() >= 3 else ids.reshape(n, -1, 2)
    for i in range(n):
        ov = flat[i, :, 0]
        iv = flat[i, :, 1]
        ov_valid = ov[(ov >= 0) & (ov < n)]
        iv_valid = iv[(iv >= 0) & (iv < n)]
        if ov_valid.numel() > 0:
            rel[i, ov_valid.unique()] |= 1
        if iv_valid.numel() > 0:
            rel[i, iv_valid.unique()] |= 2
    return rel


def process_one(path_str: str, max_topo_dist: int, overwrite: bool):
    path = pathlib.Path(path_str)
    out = path.with_suffix(".rel.pt")
    if out.exists() and not overwrite:
        return "skip", str(out)
    g = load_graphs(str(path))[0][0]
    obj = {
        "topo_rel": build_topo_rel(g, max_topo_dist),
        "vis_rel": build_vis_rel(g),
        "num_nodes": int(g.num_nodes()),
        "max_topo_dist": int(max_topo_dist),
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(out)
    return "ok", str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="Graph directories, e.g. .../train/ri_graphs")
    ap.add_argument("--max_topo_dist", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    files = []
    for r in args.roots:
        files.extend(graph_files(pathlib.Path(r)))
    print(f"[REL-CACHE] files={len(files)} workers={args.workers} overwrite={args.overwrite}")

    counts = {"ok": 0, "skip": 0, "err": 0}
    if args.workers <= 1:
        it = (process_one(str(p), args.max_topo_dist, args.overwrite) for p in files)
        for status, _ in tqdm(it, total=len(files), unit="graph"):
            counts[status] = counts.get(status, 0) + 1
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_one, str(p), args.max_topo_dist, args.overwrite) for p in files]
            for fut in tqdm(as_completed(futs), total=len(futs), unit="graph"):
                try:
                    status, _ = fut.result()
                    counts[status] = counts.get(status, 0) + 1
                except Exception as e:
                    counts["err"] += 1
                    print(f"[REL-CACHE][ERR] {e}")
    print(f"[REL-CACHE] done {counts}")
    if counts.get("err", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

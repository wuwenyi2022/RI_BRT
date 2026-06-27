"""Diagnose whether mesh ray-caster face ids match DGL graph node ids.

FoV-BRepFormer uses ``vision_face_ids`` as DGL node ids when building
visibility attention relations.  ``MeshRayCaster`` currently obtains face ids
from OpenCascade ``TopExp_Explorer`` order, while the DGL graph node order
comes from occwl ``face_adjacency``.  If those two orders differ, visibility
biases are assigned to the wrong nodes.

This script compares the two face orderings using simple geometry signatures
(area + centroid) on a small sample of STEP files.  It is intentionally
read-only and safe to run while training.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from OCC.Core.BRepGProp import brepgprop_SurfaceProperties
from OCC.Core.GProp import GProp_GProps
from occwl.compound import Compound
from occwl.graph import face_adjacency
from occwl.solid import Solid

from preprocessing.ray_casting import MeshRayCaster


def _as_topods(entity):
    return entity.topods_shape() if hasattr(entity, "topods_shape") else entity


def face_signature(face) -> Tuple[float, np.ndarray]:
    """Return (area, centroid[3]) for a TopoDS face-like object."""
    props = GProp_GProps()
    brepgprop_SurfaceProperties(_as_topods(face), props)
    c = props.CentreOfMass()
    return float(props.Mass()), np.array([c.X(), c.Y(), c.Z()], dtype=np.float64)


def load_solid(step_path: Path) -> Solid:
    compound = Compound.load_from_step(step_path)
    solids = list(compound.solids())
    if not solids:
        raise ValueError(f"No solids in {step_path}")
    return solids[0] if len(solids) == 1 else Solid(compound.topods_shape(), allow_compound=True)


def nearest_perm(graph_sigs, mesh_sigs):
    """For each graph node, find nearest mesh face by normalized area+centroid."""
    g_area = np.array([s[0] for s in graph_sigs], dtype=np.float64)
    m_area = np.array([s[0] for s in mesh_sigs], dtype=np.float64)
    g_cent = np.stack([s[1] for s in graph_sigs], axis=0)
    m_cent = np.stack([s[1] for s in mesh_sigs], axis=0)
    diag = np.linalg.norm(np.maximum(g_cent.max(0), m_cent.max(0)) - np.minimum(g_cent.min(0), m_cent.min(0)))
    diag = max(float(diag), 1e-9)
    area_scale = max(float(max(g_area.max(initial=0), m_area.max(initial=0))), 1e-9)

    perm = []
    scores = []
    for ga, gc in zip(g_area, g_cent):
        da = np.abs(m_area - ga) / area_scale
        dc = np.linalg.norm(m_cent - gc, axis=1) / diag
        score = da + dc
        j = int(score.argmin())
        perm.append(j)
        scores.append(float(score[j]))
    return perm, scores


def diagnose_one(step_path: Path) -> dict:
    solid = load_solid(step_path)
    graph = face_adjacency(solid)
    node_ids = sorted(graph.nodes)
    graph_faces = [graph.nodes[nid]["face"] for nid in node_ids]
    caster = MeshRayCaster(solid.topods_shape())
    mesh_faces = caster.faces

    n_graph, n_mesh = len(graph_faces), len(mesh_faces)
    result = {
        "file": str(step_path),
        "n_graph": n_graph,
        "n_mesh": n_mesh,
        "same_count": n_graph == n_mesh,
        "identity_matches": 0,
        "identity_ratio": 0.0,
        "unique_nearest": 0,
        "max_nearest_score": math.nan,
        "mean_nearest_score": math.nan,
        "likely_aligned": False,
        "error": "",
    }
    if n_graph == 0 or n_mesh == 0 or n_graph != n_mesh:
        return result

    graph_sigs = [face_signature(f) for f in graph_faces]
    mesh_sigs = [face_signature(f) for f in mesh_faces]
    perm, scores = nearest_perm(graph_sigs, mesh_sigs)
    identity_matches = sum(1 for i, j in enumerate(perm) if i == j)
    result.update(
        identity_matches=identity_matches,
        identity_ratio=identity_matches / n_graph,
        unique_nearest=len(set(perm)),
        max_nearest_score=max(scores) if scores else math.nan,
        mean_nearest_score=float(np.mean(scores)) if scores else math.nan,
    )
    # If every graph node's nearest mesh face is the same index with a tight
    # signature score, then ray-caster face ids can be treated as graph node ids.
    result["likely_aligned"] = (
        result["same_count"]
        and result["identity_matches"] == n_graph
        and result["unique_nearest"] == n_graph
        and result["max_nearest_score"] < 1e-5
    )
    if not result["likely_aligned"]:
        # Store compact examples of the remapping needed: graph_idx->mesh_idx.
        examples = [(i, j, round(scores[i], 8)) for i, j in enumerate(perm[:20]) if i != j]
        result["error"] = f"non_identity_examples={examples[:10]}"
    return result


def iter_steps(root: Path, split: str) -> List[Path]:
    d = root / "solidletters" / split
    files = sorted({p.resolve(): p for pat in ("*.step", "*.stp", "*.STEP", "*.STP") for p in d.glob(pat)}.values())
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=r"C:\Users\lenovo\Desktop\RI-BRT\formal_data")
    ap.add_argument("--split", default="train")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/face_id_alignment_diagnosis.csv")
    args = ap.parse_args()

    files = iter_steps(Path(args.data_root), args.split)
    random.Random(args.seed).shuffle(files)
    files = files[: args.samples]
    rows = []
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}", flush=True)
        try:
            row = diagnose_one(f)
        except Exception as e:
            row = {"file": str(f), "error": repr(e)}
        rows.append(row)
        print(row, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

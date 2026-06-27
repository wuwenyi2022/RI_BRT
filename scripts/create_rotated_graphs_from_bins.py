#!/usr/bin/env python3
from __future__ import annotations
import argparse, pathlib, hashlib, math, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
from dgl.data.utils import load_graphs, save_graphs
from tqdm import tqdm

def rotation_from_name(name: str):
    h = hashlib.sha256(name.encode('utf-8')).digest()
    vals = torch.tensor([int.from_bytes(h[i:i+4], 'little') / 2**32 for i in range(0, 12, 4)], dtype=torch.float64)
    axis = vals[:3] * 2 - 1
    axis = axis / axis.norm().clamp_min(1e-12)
    angle = float(vals[2] * 2 * math.pi)
    x,y,z = axis.tolist(); c=math.cos(angle); s=math.sin(angle); C=1-c
    R = torch.tensor([
        [c+x*x*C, x*y*C-z*s, x*z*C+y*s],
        [y*x*C+z*s, c+y*y*C, y*z*C-x*s],
        [z*x*C-y*s, z*y*C+x*s, c+z*z*C],
    ], dtype=torch.float32)
    return R

def rotate_3d_columns(data, slc, R):
    if data is None: return
    part = data[slc]
    shp = part.shape
    if shp[-1] != 3: return
    data[slc] = (part.reshape(-1,3) @ R.T.to(part.device, part.dtype)).reshape(shp)

def rotate_graph(g, R):
    # Global UV grids: channels 0:3 coordinates, 3:6 normals. x_local is intentionally unchanged.
    if 'x' in g.ndata and g.ndata['x'].dim() >= 4 and g.ndata['x'].shape[-1] >= 6:
        rotate_3d_columns(g.ndata['x'], (..., slice(0,3)), R)
        rotate_3d_columns(g.ndata['x'], (..., slice(3,6)), R)
    # Edge UV grids, if present.
    if 'x' in g.edata and g.edata['x'].dim() >= 3 and g.edata['x'].shape[-1] >= 6:
        rotate_3d_columns(g.edata['x'], (..., slice(0,3)), R)
        rotate_3d_columns(g.edata['x'], (..., slice(3,6)), R)
    # Optional vector face/edge attributes if present; current RI graphs mostly use scalar face_feat.
    return g

def process_one(src_str, src_root_str, dst_root_str, overwrite=False):
    src = pathlib.Path(src_str); src_root=pathlib.Path(src_root_str); dst_root=pathlib.Path(dst_root_str)
    rel = src.relative_to(src_root); dst = dst_root / rel
    if dst.exists() and not overwrite:
        return 'skip', str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    graphs, labels = load_graphs(str(src))
    R = rotation_from_name(src.stem)
    graphs = [rotate_graph(g, R) for g in graphs]
    tmp = dst.with_suffix(dst.suffix + '.tmp')
    save_graphs(str(tmp), graphs, labels)
    tmp.replace(dst)
    return 'ok', str(dst)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    args=ap.parse_args()
    src=pathlib.Path(args.src); dst=pathlib.Path(args.dst)
    files=sorted(src.rglob('*.bin'))
    print(f'[ROT-GRAPH] src={src} dst={dst} files={len(files)} workers={args.workers} overwrite={args.overwrite}')
    counts={'ok':0,'skip':0,'err':0}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs=[ex.submit(process_one, str(p), str(src), str(dst), args.overwrite) for p in files]
        for fut in tqdm(as_completed(futs), total=len(futs), unit='graph'):
            try:
                st,_=fut.result(); counts[st]=counts.get(st,0)+1
            except Exception as e:
                counts['err']+=1; print('[ROT-GRAPH][ERR]', repr(e))
    print('[ROT-GRAPH] done', counts)
    if counts.get('err',0): raise SystemExit(1)
if __name__ == '__main__': main()


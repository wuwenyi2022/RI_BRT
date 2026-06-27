"""Topology/visibility-aware Transformer blocks for RI-BRT / FoV-BRepFormer.

This module keeps FoV-Net's rotation-invariant per-face descriptors, but
replaces the local GAT message passing with a B-rep-aware Transformer.

2026-06 improvement notes:
  * discrete topology and visibility attention biases;
  * optional joint topology-visibility relative bias;
  * optional continuous visibility statistics bias built from ray hit counts
    and hit distances stored in ``vision_grids`` / ``vision_face_ids``.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import nn
from dgl.nn.pytorch.glob import AvgPooling, MaxPooling


def _split_by_counts(x: torch.Tensor, counts: torch.Tensor) -> List[torch.Tensor]:
    counts_l = [int(c) for c in counts.detach().cpu().tolist()]
    return list(torch.split(x, counts_l, dim=0))


def _pad_nodes(x: torch.Tensor, counts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad concatenated node features into [B, Nmax, D] and a valid mask."""
    chunks = _split_by_counts(x, counts)
    b = len(chunks)
    nmax = max((c.shape[0] for c in chunks), default=0)
    d = x.shape[-1]
    padded = x.new_zeros((b, nmax, d))
    mask = torch.zeros((b, nmax), dtype=torch.bool, device=x.device)
    for i, c in enumerate(chunks):
        n = c.shape[0]
        padded[i, :n] = c
        mask[i, :n] = True
    return padded, mask


def _unpad_nodes(x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    outs = []
    for i, n in enumerate([int(c) for c in counts.detach().cpu().tolist()]):
        outs.append(x[i, :n])
    return torch.cat(outs, dim=0) if outs else x.new_zeros((0, x.shape[-1]))


class RelationBiasedSelfAttention(nn.Module):
    """Multi-head self-attention with additive CAD relation biases."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_topo_dist: int = 4,
        use_topo_bias: bool = True,
        use_vis_bias: bool = True,
        use_joint_bias: bool = False,
        use_vis_stats: bool = False,
        relation_bias_init: str = "zero",
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.max_topo_dist = max_topo_dist
        self.use_topo_bias = use_topo_bias
        self.use_vis_bias = use_vis_bias
        self.use_joint_bias = use_joint_bias
        self.use_vis_stats = use_vis_stats
        self.relation_bias_init = relation_bias_init

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.topo_bias = nn.Embedding(max_topo_dist + 1, num_heads)
        self.vis_bias = nn.Embedding(4, num_heads)  # 0 none, 1 OV, 2 IV, 3 both
        self.joint_bias = nn.Embedding((max_topo_dist + 1) * 4, num_heads)
        self.vis_stat_proj = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, num_heads, bias=False),
        )
        self._init_relation_bias()

    def _init_relation_bias(self) -> None:
        nn.init.zeros_(self.topo_bias.weight)
        nn.init.zeros_(self.vis_bias.weight)
        nn.init.zeros_(self.joint_bias.weight)
        nn.init.zeros_(self.vis_stat_proj[-1].weight)
        if self.relation_bias_init == "zero":
            return
        if self.relation_bias_init != "local":
            raise ValueError(f"Unknown relation_bias_init='{self.relation_bias_init}'")

        with torch.no_grad():
            vals = torch.linspace(0.20, -0.20, self.max_topo_dist + 1)
            if self.max_topo_dist >= 1:
                vals[1] = 0.10
            self.topo_bias.weight.copy_(vals[:, None].expand(-1, self.num_heads))
            vis = torch.tensor([-0.05, 0.08, 0.08, 0.14], dtype=self.vis_bias.weight.dtype)
            self.vis_bias.weight.copy_(vis[:, None].expand(-1, self.num_heads))
            for topo in range(self.max_topo_dist + 1):
                for vis_id in range(4):
                    self.joint_bias.weight[topo * 4 + vis_id].fill_(0.25 * (vals[topo].item() + vis[vis_id].item()))

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        topo_rel: Optional[torch.Tensor] = None,
        vis_rel: Optional[torch.Tensor] = None,
        vis_stats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = (q @ k.transpose(-2, -1)) * self.scale
        if self.use_topo_bias and topo_rel is not None:
            scores = scores + self.topo_bias(topo_rel.clamp(0, self.max_topo_dist)).permute(0, 3, 1, 2)
        if self.use_vis_bias and vis_rel is not None:
            scores = scores + self.vis_bias(vis_rel.clamp(0, 3)).permute(0, 3, 1, 2)
        if self.use_joint_bias and topo_rel is not None and vis_rel is not None:
            joint = topo_rel.clamp(0, self.max_topo_dist) * 4 + vis_rel.clamp(0, 3)
            scores = scores + self.joint_bias(joint).permute(0, 3, 1, 2)
        if self.use_vis_stats and vis_stats is not None:
            scores = scores + self.vis_stat_proj(vis_stats.to(dtype=x.dtype)).permute(0, 3, 1, 2)

        key_mask = valid_mask[:, None, None, :]
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        attn = self.attn_drop(scores.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj_drop(self.proj(out)) * valid_mask.unsqueeze(-1)


class RelationBiasedTransformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        max_topo_dist: int = 4,
        use_topo_bias: bool = True,
        use_vis_bias: bool = True,
        use_joint_bias: bool = False,
        use_vis_stats: bool = False,
        relation_bias_init: str = "zero",
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RelationBiasedSelfAttention(
            dim, num_heads, dropout, max_topo_dist, use_topo_bias, use_vis_bias,
            use_joint_bias=use_joint_bias, use_vis_stats=use_vis_stats,
            relation_bias_init=relation_bias_init,
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x, valid_mask, topo_rel=None, vis_rel=None, vis_stats=None):
        x = x + self.attn(self.norm1(x), valid_mask, topo_rel, vis_rel, vis_stats)
        x = x + self.ffn(self.norm2(x)) * valid_mask.unsqueeze(-1)
        return x


class BRepRelationTransformerEncoder(nn.Module):
    """B-rep-aware Transformer graph encoder."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_topo_dist: int = 4,
        use_topo_bias: bool = True,
        use_vis_bias: bool = True,
        use_joint_bias: bool = False,
        use_vis_stats: bool = False,
        use_cls_token: bool = False,
        relation_bias_init: str = "zero",
        graph_pool: str = "max",
    ):
        super().__init__()
        self.max_topo_dist = max_topo_dist
        self.use_topo_bias = use_topo_bias
        self.use_vis_bias = use_vis_bias
        self.use_joint_bias = use_joint_bias
        self.use_vis_stats = use_vis_stats
        self.use_cls_token = use_cls_token
        self.graph_pool = graph_pool
        self.input_proj = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([
            RelationBiasedTransformerLayer(
                hidden, n_heads, dropout=dropout, max_topo_dist=max_topo_dist,
                use_topo_bias=use_topo_bias, use_vis_bias=use_vis_bias,
                use_joint_bias=use_joint_bias, use_vis_stats=use_vis_stats,
                relation_bias_init=relation_bias_init,
            ) for _ in range(n_layers)
        ])
        self.out_proj = nn.Linear(hidden, out_dim)
        self.max_pool = MaxPooling()
        self.avg_pool = AvgPooling()
        if graph_pool == "max":
            self.pool_proj = nn.Identity()
        elif graph_pool == "max_avg":
            self.pool_proj = nn.Sequential(
                nn.Linear(out_dim * 2, out_dim, bias=False), nn.BatchNorm1d(out_dim), nn.ReLU(), nn.Dropout(dropout)
            )
        else:
            raise ValueError(f"Unknown graph_pool='{graph_pool}'. Use 'max' or 'max_avg'.")

    def forward(self, g, h: torch.Tensor):
        counts = g.batch_num_nodes().to(h.device)
        x, valid = _pad_nodes(self.input_proj(h), counts)
        need_vis = self.use_vis_bias or self.use_joint_bias or self.use_vis_stats
        cached_topo, cached_vis = self._relations_from_cache(g, counts, x.shape[1], h.device)
        topo_rel = cached_topo
        if topo_rel is None and (self.use_topo_bias or self.use_joint_bias):
            topo_rel = self._build_topology_relations(g, counts, x.shape[1], h.device)
        vis_rel, vis_stats = cached_vis, None
        if need_vis and vis_rel is None:
            vis_rel, vis_stats = self._build_visibility_relations(
                g, counts, x.shape[1], h.device, return_stats=self.use_vis_stats
            )
        elif self.use_vis_stats:
            # Stats are not cached in the lightweight main-protocol cache.
            _, vis_stats = self._build_visibility_relations(
                g, counts, x.shape[1], h.device, return_stats=True
            )
        for layer in self.layers:
            x = layer(x, valid, topo_rel, vis_rel, vis_stats)
        node_emb = self.out_proj(_unpad_nodes(x, counts))
        if self.graph_pool == "max":
            graph_emb = self.max_pool(g, node_emb)
        else:
            graph_emb = self.pool_proj(torch.cat((self.max_pool(g, node_emb), self.avg_pool(g, node_emb)), dim=1))
        return node_emb, graph_emb

    def _relations_from_cache(self, g, counts, nmax: int, device):
        """Pad precomputed per-graph relation matrices, if attached by Dataset.

        This avoids rebuilding topology/visibility matrices every epoch.  The
        cache stores uint8/long [N,N] tensors per graph; padding is cheap and
        does not change model outputs.
        """
        rels = getattr(g, "_ri_relation_cache", None)
        if not rels or len(rels) != len(counts):
            return None, None
        need_topo = self.use_topo_bias or self.use_joint_bias
        need_vis = self.use_vis_bias or self.use_joint_bias or self.use_vis_stats
        topo = torch.full((len(rels), nmax, nmax), self.max_topo_dist,
                          dtype=torch.long, device=device) if need_topo else None
        vis = torch.zeros((len(rels), nmax, nmax), dtype=torch.long, device=device) if need_vis else None
        for bi, (rel, n_t) in enumerate(zip(rels, counts.detach().cpu().tolist())):
            if rel is None:
                return None, None
            n = int(n_t)
            if need_topo:
                if "topo_rel" not in rel:
                    return None, None
                t = rel["topo_rel"].to(device=device, dtype=torch.long)
                if t.shape[0] >= n and t.shape[1] >= n:
                    topo[bi, :n, :n] = t[:n, :n].clamp(0, self.max_topo_dist)
                else:
                    return None, None
            if need_vis:
                if "vis_rel" not in rel:
                    return None, None
                v = rel["vis_rel"].to(device=device, dtype=torch.long)
                if v.shape[0] >= n and v.shape[1] >= n:
                    vis[bi, :n, :n] = v[:n, :n].clamp(0, 3)
                else:
                    return None, None
        return topo, vis

    def _build_topology_relations(self, g, counts, nmax: int, device) -> torch.Tensor:
        b = len(counts)
        rel = torch.full((b, nmax, nmax), self.max_topo_dist, dtype=torch.long, device=device)
        src_all, dst_all = g.edges()
        src_all, dst_all = src_all.to(device), dst_all.to(device)
        offset = 0
        for bi, n_t in enumerate(counts.detach().cpu().tolist()):
            n = int(n_t)
            if n == 0:
                continue
            rel[bi, :n, :n] = self.max_topo_dist
            rel[bi, torch.arange(n, device=device), torch.arange(n, device=device)] = 0
            m = (src_all >= offset) & (src_all < offset + n) & (dst_all >= offset) & (dst_all < offset + n)
            if m.any():
                s = (src_all[m] - offset).long()
                d = (dst_all[m] - offset).long()
                adj = torch.zeros((n, n), dtype=torch.float32, device=device)
                adj[s, d] = 1.0
                adj[d, s] = 1.0
                eye = torch.eye(n, dtype=torch.float32, device=device)
                reach = eye.clone()
                frontier = eye.clone()
                for dist in range(1, self.max_topo_dist):
                    frontier = (frontier @ adj > 0).float()
                    new = (frontier > 0) & (reach == 0)
                    rel[bi, :n, :n][new] = dist
                    reach = ((reach + frontier) > 0).float()
            offset += n
        return rel

    def _build_visibility_relations(self, g, counts, nmax: int, device, return_stats: bool = False):
        """Build OV/IV relation ids and optional hit-count/distance statistics."""
        key = "vision_face_ids" if "vision_face_ids" in g.ndata else ("visibility_ids" if "visibility_ids" in g.ndata else None)
        rel = torch.zeros((len(counts), nmax, nmax), dtype=torch.long, device=device)
        stats = torch.zeros((len(counts), nmax, nmax, 4), dtype=torch.float32, device=device) if return_stats else None
        if key is None:
            return rel, stats
        ids_all = g.ndata[key].to(device).long()
        vg_all = g.ndata.get("vision_grids", None)
        if vg_all is not None:
            vg_all = vg_all.to(device).float()
        offset = 0
        for bi, n_t in enumerate(counts.detach().cpu().tolist()):
            n = int(n_t)
            ids = ids_all[offset:offset + n]
            flat = ids.reshape(n, -1, ids.shape[-1]) if ids.dim() >= 3 else ids.reshape(n, -1, 2)
            dist_flat = None
            if return_stats and vg_all is not None:
                vg = vg_all[offset:offset + n]
                if vg.dim() == 4 and vg.shape[1] >= 6:  # NCHW after FOVNet.forward permute
                    dist_flat = (vg[:, 1].reshape(n, -1), vg[:, 4].reshape(n, -1))
            rays = max(1, flat.shape[1])
            for i in range(n):
                ov = flat[i, :, 0]
                iv = flat[i, :, 1]
                ov_mask = (ov >= 0) & (ov < n)
                iv_mask = (iv >= 0) & (iv < n)
                ov_valid = ov[ov_mask]
                iv_valid = iv[iv_mask]
                if ov_valid.numel() > 0:
                    rel[bi, i, ov_valid.unique()] |= 1
                if iv_valid.numel() > 0:
                    rel[bi, i, iv_valid.unique()] |= 2
                if return_stats and stats is not None:
                    cnt_ov = torch.zeros(n, dtype=torch.float32, device=device)
                    cnt_iv = torch.zeros(n, dtype=torch.float32, device=device)
                    sum_dist = torch.zeros(n, dtype=torch.float32, device=device)
                    cnt_dist = torch.zeros(n, dtype=torch.float32, device=device)
                    if ov_valid.numel() > 0:
                        cnt_ov.scatter_add_(0, ov_valid, torch.ones_like(ov_valid, dtype=torch.float32))
                        if dist_flat is not None:
                            d = dist_flat[0][i][ov_mask].clamp_min(0)
                            sum_dist.scatter_add_(0, ov_valid, d)
                            cnt_dist.scatter_add_(0, ov_valid, (d > 0).float())
                    if iv_valid.numel() > 0:
                        cnt_iv.scatter_add_(0, iv_valid, torch.ones_like(iv_valid, dtype=torch.float32))
                        if dist_flat is not None:
                            d = dist_flat[1][i][iv_mask].clamp_min(0)
                            sum_dist.scatter_add_(0, iv_valid, d)
                            cnt_dist.scatter_add_(0, iv_valid, (d > 0).float())
                    total = cnt_ov + cnt_iv
                    mean_dist = sum_dist / cnt_dist.clamp_min(1.0)
                    inv_dist = torch.where(cnt_dist > 0, 1.0 / (1.0 + mean_dist), torch.zeros_like(mean_dist))
                    stats[bi, i, :n, 0] = total / (2.0 * rays)
                    stats[bi, i, :n, 1] = cnt_ov / rays
                    stats[bi, i, :n, 2] = cnt_iv / rays
                    stats[bi, i, :n, 3] = inv_dist
            offset += n
        return rel, stats

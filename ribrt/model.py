"""RI-BRT architecture for rotation-invariant B-Rep learning.

Combines vision grids (ray-casting hemispheres), UV-grid surface
parametrizations, and face geometric features for classification
and per-face segmentation.
"""

import torch
import torch.nn.functional as F
from torch import nn
import lightning.pytorch as pl
import torchmetrics
import ribrt.encoders as enc
from ribrt.brt_transformer import BRepRelationTransformerEncoder


class HybridGATBRepFormerEncoder(nn.Module):
    """Local-topology GAT followed by relation-biased global Transformer."""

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
        relation_bias_init: str = "zero",
        graph_pool: str = "max",
    ):
        super().__init__()
        # Explicit local B-rep message passing preserves the strong inductive
        # bias that made the GAT baseline robust, while the following
        # Transformer can still model long-range topology and FoV visibility.
        self.local_gat = enc.GraphEncoder(in_dim, hidden)
        self.global_brt = BRepRelationTransformerEncoder(
            hidden, out_dim,
            hidden=hidden,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            max_topo_dist=max_topo_dist,
            use_topo_bias=use_topo_bias,
            use_vis_bias=use_vis_bias,
            use_joint_bias=use_joint_bias,
            use_vis_stats=use_vis_stats,
            relation_bias_init=relation_bias_init,
            graph_pool=graph_pool,
        )

    def forward(self, g, h):
        local_node_emb, _ = self.local_gat(g, h)
        return self.global_brt(g, local_node_emb)


# ── Classification / segmentation heads ─────────────────────────────────────
class _MLPHead(nn.Module):
    """Three-layer MLP with BN and dropout."""

    def __init__(self, in_dim, num_classes, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128, bias=False),    nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x):
        return self.net(x)


# ── Core model ──────────────────────────────────────────────────────────────
class RIBRT(nn.Module):
    """Multi-representation B-Rep encoder with optional vision, UV, and face features."""

    def __init__(
        self, num_classes, vision=False, vision_az=12, vision_el=6,
        ov_channels=(0, 1, 2), iv_channels=(3, 4, 5), srf_emb_dim=128, 
        vision_emb_dim=128, graph_emb_dim=128, dropout=0.3, local_uv=False,
        input_graph_dim=64, segmentation=False,
        use_face_feat=False, use_uv=True, use_ov=True, use_iv=True,
        backbone="gat", transformer_layers=4, transformer_heads=4,
        transformer_hidden=128, use_topo_bias=True, use_vis_bias=True,
        use_joint_bias=False, use_vis_stats=False,
        max_topo_dist=4, relation_bias_init="zero", graph_pool="max",
        token_dropout=0.0, view_dropout=0.0,
        face_attr_emb_dim=32, face_attr_hidden_dim=64,
        topology_only=False,
    ):
        super().__init__()
        self.topology_only = bool(topology_only)
        if self.topology_only:
            vision = False
            use_uv = False
            use_ov = False
            use_iv = False
            use_face_feat = False
        self.vision = vision
        self.ov_channels = list(ov_channels)
        self.iv_channels = list(iv_channels)
        self.uv_key = "x_local" if local_uv else "x"
        self.segmentation = segmentation
        self.use_face_feat = use_face_feat
        self.use_uv = use_uv
        self.use_ov = use_ov
        self.use_iv = use_iv
        self.backbone = backbone
        self.token_dropout = float(token_dropout)
        self.view_dropout = float(view_dropout)
        self.face_attr_emb_dim = int(face_attr_emb_dim)
        self.face_attr_hidden_dim = int(face_attr_hidden_dim)
        self.use_face_attr_mlp = use_face_feat and backbone != "gat"

        # Build encoders and accumulate feature dimensions
        feat_dims = []
        self.ov_encoder = self.iv_encoder = self.surf_encoder = None
        self.face_attr_encoder = None

        if vision and use_ov:
            self.ov_encoder = enc.VisionGridEncoder(vision_az, vision_el, len(ov_channels), vision_emb_dim)
            feat_dims.append(vision_emb_dim)
        if vision and use_iv:
            self.iv_encoder = enc.VisionGridEncoder(vision_az, vision_el, len(iv_channels), vision_emb_dim)
            feat_dims.append(vision_emb_dim)
        if use_uv:
            self.surf_encoder = enc.SurfaceEncoder(in_channels=7, output_dims=srf_emb_dim)
            feat_dims.append(srf_emb_dim)
        if use_face_feat and self.use_face_attr_mlp:
            self.face_attr_encoder = nn.Sequential(
                nn.LayerNorm(7),
                nn.Linear(7, self.face_attr_hidden_dim),
                nn.GELU(),
                nn.Linear(self.face_attr_hidden_dim, self.face_attr_emb_dim),
            )
            feat_dims.append(self.face_attr_emb_dim)
        elif use_face_feat:
            feat_dims.append(7)

        total_raw = sum(feat_dims)
        if total_raw > 0:
            self.shared_fc = enc.combination_fc(total_raw, input_graph_dim, bias=False)
            self.dummy_node = None
        else:
            # Topology-only ablation: all face descriptors are removed and every
            # face starts from the same learnable token. The model can only
            # exploit graph connectivity and relation/visibility biases.
            self.shared_fc = None
            self.dummy_node = nn.Parameter(torch.zeros(1, input_graph_dim))
        if backbone == "gat":
            self.graph_encoder = enc.GraphEncoder(input_graph_dim, graph_emb_dim)
        elif backbone in {"transformer", "brt", "ri_brt", "ribrt", "fov_brepformer"}:
            self.graph_encoder = BRepRelationTransformerEncoder(
                input_graph_dim, graph_emb_dim,
                hidden=transformer_hidden,
                n_layers=transformer_layers,
                n_heads=transformer_heads,
                dropout=dropout,
                max_topo_dist=max_topo_dist,
                use_topo_bias=use_topo_bias,
                use_vis_bias=use_vis_bias,
                use_joint_bias=use_joint_bias,
                use_vis_stats=use_vis_stats,
                relation_bias_init=relation_bias_init,
                graph_pool=graph_pool,
            )
        elif backbone in {"ribrt_hybrid", "hybrid_ribrt", "fov_brepformer_hybrid", "hybrid_fov_brepformer"}:
            self.graph_encoder = HybridGATBRepFormerEncoder(
                input_graph_dim, graph_emb_dim,
                hidden=transformer_hidden,
                n_layers=transformer_layers,
                n_heads=transformer_heads,
                dropout=dropout,
                max_topo_dist=max_topo_dist,
                use_topo_bias=use_topo_bias,
                use_vis_bias=use_vis_bias,
                use_joint_bias=use_joint_bias,
                use_vis_stats=use_vis_stats,
                relation_bias_init=relation_bias_init,
                graph_pool=graph_pool,
            )
        else:
            raise ValueError(
                f"Unknown backbone '{backbone}'. Use 'gat', 'ribrt', "
                "or 'ribrt_hybrid'."
            )
        self.clf = _MLPHead(graph_emb_dim, num_classes, dropout)
        self.seg = _MLPHead(2 * graph_emb_dim, num_classes, dropout)

    def forward(self, g):
        # Permute to NCHW for conv layers
        if self.use_uv:
            for k in ("x", "x_local"):
                if k in g.ndata:
                    g.ndata[k] = g.ndata[k].permute(0, 3, 1, 2).contiguous()
        if self.vision and "vision_grids" in g.ndata:
            g.ndata["vision_grids"] = g.ndata["vision_grids"].permute(0, 3, 1, 2).contiguous()

        # Drop unneeded features to save memory
        # Keep optional ray-hit face ids for visibility-aware Transformer attention.
        keep = {self.uv_key, "vision_grids", "vision_face_ids", "visibility_ids"} | ({"face_feat"} if self.use_face_feat else set())
        for k in list(g.ndata.keys()):
            if k not in keep:
                g.ndata.pop(k)
        for k in list(g.edata.keys()):
            g.edata.pop(k)

        # Encode each feature stream
        parts = []
        if self.use_uv and self.uv_key in g.ndata:
            parts.append(self.surf_encoder(g.ndata[self.uv_key]))
        vg = g.ndata.get("vision_grids")
        if self.vision and vg is not None:
            # vg shape: (N, 6, H, W) where channels are:
            # 0-2: OV (occupancy, distance, dot), 3-5: IV (occupancy, distance, dot)
            if self.ov_encoder:
                parts.append(self.ov_encoder(vg[:, self.ov_channels]))
            if self.iv_encoder:
                parts.append(self.iv_encoder(vg[:, self.iv_channels]))
        if self.use_face_feat and "face_feat" in g.ndata:
            face_attr = g.ndata["face_feat"][:, :7]
            # Area is computed after unit-box normalization; log1p further
            # compresses its dynamic range before the learned embedding.
            if self.use_face_attr_mlp and face_attr.shape[1] > 5:
                face_attr = face_attr.clone()
                face_attr[:, 5] = torch.log1p(torch.clamp(face_attr[:, 5], min=0.0))
            parts.append(self.face_attr_encoder(face_attr) if self.use_face_attr_mlp and self.face_attr_encoder is not None else face_attr)

        if self.training and self.view_dropout > 0.0 and len(parts) > 1:
            # Descriptor-stream dropout: randomly hides LRF/OV/IV/attr streams
            # per face, encouraging the Transformer to use contextual evidence
            # rather than memorizing one dominant descriptor.
            keep_prob = 1.0 - self.view_dropout
            parts = [
                p * (torch.rand((p.shape[0], 1), device=p.device) < keep_prob).to(p.dtype) / keep_prob
                for p in parts
            ]
        if parts:
            hidden = self.shared_fc(torch.cat(parts, dim=1))
        else:
            hidden = self.dummy_node.expand(g.num_nodes(), -1)
        if self.training and self.token_dropout > 0.0:
            keep_prob = 1.0 - self.token_dropout
            hidden = hidden * (torch.rand((hidden.shape[0], 1), device=hidden.device) < keep_prob).to(hidden.dtype) / keep_prob
        node_emb, graph_emb = self.graph_encoder(g, hidden)

        if self.segmentation:
            expanded = graph_emb.repeat_interleave(g.batch_num_nodes().to(graph_emb.device), dim=0)
            return self.seg(torch.cat((node_emb, expanded), dim=1))
        return self.clf(graph_emb)


# ── Lightning wrapper ──────────────────────────────────────────────────────
class RIBRTModule(pl.LightningModule):

    def __init__(self, **kwargs):
        kwargs.pop("weights_only", None)
        super().__init__()
        self.save_hyperparameters()

        model_kw = {
            k: v for k, v in self.hparams.items()
            if k not in ("lr", "train_random_rotation", "label_smoothing", "weight_decay")
        }
        self.model = RIBRT(**model_kw)

        nc = self.hparams.num_classes
        seg = self.hparams.get("segmentation", False)
        self.metrics = nn.ModuleDict()
        for stage in ("train", "val", "test"):
            m = nn.ModuleDict({"acc": torchmetrics.Accuracy(task="multiclass", num_classes=nc)})
            if seg:
                m["iou"] = torchmetrics.JaccardIndex(task="multiclass", num_classes=nc)
            self.metrics[f"{stage}_metrics"] = m

    def forward(self, g):
        return self.model(g)

    def _step(self, batch, stage):
        g = batch["graph"].to(self.device)
        seg = self.hparams.get("segmentation", False)
        labels = (g.ndata["y"] if seg else batch["label"]).to(self.device).long()
        bs = len(g.batch_num_nodes())

        logits = self(g)
        loss = F.cross_entropy(logits, labels, label_smoothing=self.hparams.get("label_smoothing", 0.0))
        self.log(f"{stage}_loss", loss, on_epoch=True, prog_bar=True, batch_size=bs)

        preds = torch.softmax(logits, -1) if seg else logits.argmax(1)
        for name, metric in self.metrics[f"{stage}_metrics"].items():
            metric(preds, labels)
            self.log(f"{stage}_{name}", metric, on_epoch=True, prog_bar=True, batch_size=bs)
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        self._step(batch, "val")

    def test_step(self, batch, _):
        self._step(batch, "test")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.get("weight_decay", 0.0),
        )

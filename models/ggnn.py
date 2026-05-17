import torch
import torch.nn as nn

CLIP_DIM = 512
H_DIM = 256
GGNN_STEPS = 3


class GGNNNode(nn.Module):
    """
    Gated Graph Neural Network reasoner.

    Treats detected objects as a fully-connected graph.  Each node is
    initialised from concatenated [img_feat | text_feat] (dim=1024), then
    iteratively updated via GRU-based message passing (T=3 steps).  The
    final score is produced from [h0 || hT].  854,529 trainable parameters.

    Args:
        fused  [N, feat_dim]  - concatenated MobileCLIP image + text features
        confs  [N]            - YOLO detection confidences (used as edge weights)

    Returns:
        scores [N]  in (0, 1)
    """

    def __init__(self, feat_dim=CLIP_DIM * 2, h_dim=H_DIM, steps=GGNN_STEPS):
        super().__init__()
        self.steps = steps
        self.init_proj = nn.Sequential(nn.Linear(feat_dim, h_dim), nn.ReLU())
        self.gru = nn.GRUCell(h_dim, h_dim)
        self.agg_layer = nn.Linear(h_dim, h_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(h_dim * 2, h_dim), nn.ReLU(),
            nn.Linear(h_dim, 1), nn.Sigmoid())

    def forward(self, fused, confs):
        N = fused.size(0)
        if N == 0:
            return torch.zeros(0, device=fused.device)
        h = self.init_proj(fused)
        h0 = h.clone()
        for _ in range(self.steps):
            w = h * confs.unsqueeze(1)
            agg = self.agg_layer(w.sum(0, keepdim=True).expand(N, -1) - w)
            h = self.gru(agg, h)
        return self.output_mlp(torch.cat([h0, h], dim=1)).squeeze(1)

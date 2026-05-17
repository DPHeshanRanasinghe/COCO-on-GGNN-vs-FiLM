import torch
import torch.nn as nn

CLIP_DIM = 512
FILM_DIM = 256


class FiLMGenerator(nn.Module):
    def __init__(self, text_dim=CLIP_DIM, film_dim=FILM_DIM, out_dim=CLIP_DIM):
        super().__init__()
        self.gamma_net = nn.Sequential(
            nn.Linear(text_dim, film_dim), nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(text_dim, film_dim), nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )

    def forward(self, text_feat):
        return self.gamma_net(text_feat), self.beta_net(text_feat)


class FiLMScorer(nn.Module):
    """
    Feature-wise Linear Modulation scorer.

    Modulates per-object image features with a text-derived (gamma, beta) pair,
    then scores each object independently.  690,177 trainable parameters.

    Args:
        img_feats  [N, clip_dim]  - L2-normalised MobileCLIP crop embeddings
        text_feat  [clip_dim]     - L2-normalised task text embedding
        det_scores [N]            - raw YOLO detection confidences

    Returns:
        scores [N]  in (0, 1)
    """

    def __init__(self, clip_dim=CLIP_DIM, film_dim=FILM_DIM):
        super().__init__()
        self.film_gen = FiLMGenerator(
            text_dim=clip_dim, film_dim=film_dim, out_dim=clip_dim)
        self.scorer = nn.Sequential(
            nn.Linear(clip_dim, film_dim),    nn.ReLU(),
            nn.Linear(film_dim, film_dim//2), nn.ReLU(),
            nn.Linear(film_dim//2, 1),        nn.Sigmoid(),
        )

    def forward(self, img_feats, text_feat, det_scores):
        N = img_feats.size(0)
        if N == 0:
            return torch.zeros(0, device=img_feats.device)
        gamma, beta = self.film_gen(text_feat)
        modulated = gamma.unsqueeze(0) * img_feats + beta.unsqueeze(0)
        modulated = modulated * det_scores.unsqueeze(1)
        return self.scorer(modulated).squeeze(1)

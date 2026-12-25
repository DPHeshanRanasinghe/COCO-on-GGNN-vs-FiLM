"""Pure PyTorch task-aware scoring heads and unified inference scoring math.

Preserves exact historical parameter names, tensor shapes, and forward math from
`main:FiLM/{train,test}.py` (690,177 params) and `main:GGNN/{train,test}.py`
(854,529 params) with zero downloads or import-time side effects.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .config import ExperimentConfig


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Safely L2-normalize along the last dimension without NaNs on zero vectors."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps!r}")
    norm = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    return x / norm


def _assert_finite(tensor: torch.Tensor, name: str) -> None:
    if tensor.numel() > 0 and not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")


def _assert_valid_confidences(confs: torch.Tensor, name: str = "det_scores") -> None:
    _assert_finite(confs, name)
    if confs.numel() > 0 and (
        bool((confs < 0.0).any()) or bool((confs > 1.0).any())
    ):
        raise ValueError(f"{name} must lie within [0.0, 1.0]")


class FiLMGenerator(nn.Module):
    """Generates FiLM scale (gamma) and shift (beta) vectors from a task text embedding.

    Parameter names match `main:FiLM/Outputs/film_final.pth`:
      - `gamma_net.0.{weight,bias}`, `gamma_net.2.{weight,bias}`
      - `beta_net.0.{weight,bias}`, `beta_net.2.{weight,bias}`
    """

    def __init__(self, text_dim: int = 512, film_dim: int = 256, out_dim: int = 512):
        super().__init__()
        if text_dim <= 0 or film_dim <= 0 or out_dim <= 0:
            raise ValueError("text_dim, film_dim, and out_dim must be positive")
        self.text_dim = int(text_dim)
        self.film_dim = int(film_dim)
        self.out_dim = int(out_dim)
        self.gamma_net = nn.Sequential(
            nn.Linear(self.text_dim, self.film_dim),
            nn.ReLU(),
            nn.Linear(self.film_dim, self.out_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(self.text_dim, self.film_dim),
            nn.ReLU(),
            nn.Linear(self.film_dim, self.out_dim),
        )

    def forward(self, text_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if text_feat.ndim != 1 or text_feat.size(0) != self.text_dim:
            raise ValueError(
                f"Expected text_feat shape ({self.text_dim},), got {tuple(text_feat.shape)}"
            )
        _assert_finite(text_feat, "text_feat")
        return self.gamma_net(text_feat), self.beta_net(text_feat)


class FiLMScorer(nn.Module):
    """FiLM task-conditioned candidate scorer.

    Exact parameter names match `main:FiLM/Outputs/film_final.pth` (690,177 params):
      - `film_gen.*`
      - `scorer.0.{weight,bias}`, `scorer.2.{weight,bias}`, `scorer.4.{weight,bias}`

    Note: Setting `use_sigmoid=False` omits the trailing `nn.Sigmoid()` while keeping
    all `state_dict` keys and tensor shapes identical. Checkpoint metadata contracts
    are therefore mandatory to prevent silent probability/logit mismatches.
    """

    def __init__(
        self,
        clip_dim: int = 512,
        film_dim: int = 256,
        use_sigmoid: bool = True,
        internal_confidence: bool = True,
    ):
        super().__init__()
        if clip_dim <= 0 or film_dim <= 0 or film_dim // 2 <= 0:
            raise ValueError("clip_dim and film_dim must be positive (film_dim >= 2)")
        self.clip_dim = int(clip_dim)
        self.film_dim = int(film_dim)
        self.use_sigmoid = bool(use_sigmoid)
        self.internal_confidence = bool(internal_confidence)

        self.film_gen = FiLMGenerator(
            text_dim=self.clip_dim,
            film_dim=self.film_dim,
            out_dim=self.clip_dim,
        )
        scorer_layers: list[nn.Module] = [
            nn.Linear(self.clip_dim, self.film_dim),
            nn.ReLU(),
            nn.Linear(self.film_dim, self.film_dim // 2),
            nn.ReLU(),
            nn.Linear(self.film_dim // 2, 1),
        ]
        if self.use_sigmoid:
            scorer_layers.append(nn.Sigmoid())
        self.scorer = nn.Sequential(*scorer_layers)

    def forward(
        self,
        img_feats: torch.Tensor,
        text_feat: torch.Tensor,
        det_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if img_feats.ndim != 2 or img_feats.size(1) != self.clip_dim:
            raise ValueError(
                f"Expected img_feats shape (N, {self.clip_dim}), "
                f"got {tuple(img_feats.shape)}"
            )
        if text_feat.ndim != 1 or text_feat.size(0) != self.clip_dim:
            raise ValueError(
                f"Expected text_feat shape ({self.clip_dim},), "
                f"got {tuple(text_feat.shape)}"
            )

        n = img_feats.size(0)
        if det_scores is None:
            if self.internal_confidence:
                raise ValueError(
                    "det_scores is required when FiLMScorer.internal_confidence=True"
                )
        else:
            if det_scores.ndim != 1 or det_scores.shape != (n,):
                raise ValueError(
                    f"Expected det_scores shape ({n},), got {tuple(det_scores.shape)}"
                )

        _assert_finite(img_feats, "img_feats")
        _assert_finite(text_feat, "text_feat")
        if det_scores is not None:
            _assert_valid_confidences(det_scores, "det_scores")

        if n == 0:
            return torch.zeros(0, dtype=img_feats.dtype, device=img_feats.device)

        gamma, beta = self.film_gen(text_feat)
        modulated = gamma.unsqueeze(0) * img_feats + beta.unsqueeze(0)
        if self.internal_confidence:
            assert det_scores is not None
            modulated = modulated * det_scores.unsqueeze(1)
        return self.scorer(modulated).squeeze(1)


class GGNNNode(nn.Module):
    """Complete-graph Gated Graph Neural Network candidate scorer.

    Exact parameter names match `main:GGNN/{train,test}.py` (854,529 params):
      - `init_proj.0.{weight,bias}`
      - `gru.{weight_ih,weight_hh,bias_ih,bias_hh}`
      - `agg_layer.{weight,bias}`
      - `output_mlp.0.{weight,bias}`, `output_mlp.2.{weight,bias}`
    """

    def __init__(
        self,
        feat_dim: int = 1024,
        h_dim: int = 256,
        steps: int = 3,
        use_sigmoid: bool = True,
        internal_confidence: bool = True,
        graph_normalization: str = "none",
    ):
        super().__init__()
        if feat_dim <= 0 or h_dim <= 0 or steps <= 0:
            raise ValueError("feat_dim, h_dim, and steps must be positive")
        if graph_normalization not in ("none", "mean"):
            raise ValueError(
                f"graph_normalization must be 'none' or 'mean', "
                f"got {graph_normalization!r}"
            )

        self.feat_dim = int(feat_dim)
        self.h_dim = int(h_dim)
        self.steps = int(steps)
        self.use_sigmoid = bool(use_sigmoid)
        self.internal_confidence = bool(internal_confidence)
        self.graph_normalization = graph_normalization

        self.init_proj = nn.Sequential(nn.Linear(self.feat_dim, self.h_dim), nn.ReLU())
        self.gru = nn.GRUCell(self.h_dim, self.h_dim)
        self.agg_layer = nn.Linear(self.h_dim, self.h_dim)

        out_layers: list[nn.Module] = [
            nn.Linear(self.h_dim * 2, self.h_dim),
            nn.ReLU(),
            nn.Linear(self.h_dim, 1),
        ]
        if self.use_sigmoid:
            out_layers.append(nn.Sigmoid())
        self.output_mlp = nn.Sequential(*out_layers)

    def forward(
        self,
        fused: torch.Tensor,
        confs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if fused.ndim != 2 or fused.size(1) != self.feat_dim:
            raise ValueError(
                f"Expected fused shape (N, {self.feat_dim}), got {tuple(fused.shape)}"
            )

        n = fused.size(0)
        if confs is None:
            if self.internal_confidence:
                raise ValueError(
                    "confs is required when GGNNNode.internal_confidence=True"
                )
        else:
            if confs.ndim != 1 or confs.shape != (n,):
                raise ValueError(
                    f"Expected confs shape ({n},), got {tuple(confs.shape)}"
                )

        _assert_finite(fused, "fused")
        if confs is not None:
            _assert_valid_confidences(confs, "confs")

        if n == 0:
            return torch.zeros(0, dtype=fused.dtype, device=fused.device)

        h = self.init_proj(fused)
        h0 = h.clone()
        for _ in range(self.steps):
            if self.internal_confidence:
                assert confs is not None
                w = h * confs.unsqueeze(1)
            else:
                w = h
            neighbor_msg = w.sum(0, keepdim=True).expand(n, -1) - w
            if self.graph_normalization == "mean" and n > 1:
                neighbor_msg = neighbor_msg / float(n - 1)
            agg = self.agg_layer(neighbor_msg)
            h = self.gru(agg, h)

        return self.output_mlp(torch.cat([h0, h], dim=1)).squeeze(1)


def fuse_ggnn_features(
    img_feats: torch.Tensor,
    text_feat: torch.Tensor,
) -> torch.Tensor:
    """Concatenate per-object image embeddings with broadcast task text embedding.

    Matches `main:GGNN/test.py`: `[img_feats, text_feat.unsqueeze(0).expand(N, -1)]`.
    Handles `N == 0` cleanly.
    """
    if img_feats.ndim != 2:
        raise ValueError(
            f"Expected 2D img_feats (N, D), got shape {tuple(img_feats.shape)}"
        )
    if text_feat.ndim != 1:
        raise ValueError(
            f"Expected 1D text_feat (D,), got shape {tuple(text_feat.shape)}"
        )
    if img_feats.size(1) != text_feat.size(0):
        raise ValueError(
            f"Feature dim mismatch: img_feats dim={img_feats.size(1)} vs "
            f"text_feat dim={text_feat.size(0)}"
        )

    n = img_feats.size(0)
    if n == 0:
        return torch.zeros(
            (0, img_feats.size(1) + text_feat.size(0)),
            dtype=img_feats.dtype,
            device=img_feats.device,
        )
    return torch.cat([img_feats, text_feat.unsqueeze(0).expand(n, -1)], dim=1)


def build_head(cfg: ExperimentConfig) -> nn.Module:
    """Construct the exact scoring head specified by an ExperimentConfig."""
    if not isinstance(cfg, ExperimentConfig):
        raise ValueError("cfg must be an ExperimentConfig instance")
    cfg.validate()

    use_sigmoid = cfg.score_semantics == "prob_sigmoid_in_head"
    if cfg.head_id in ("film_legacy", "film_ext_conf"):
        return FiLMScorer(
            clip_dim=cfg.feature_dim,
            film_dim=cfg.hidden_dim,
            use_sigmoid=use_sigmoid,
            internal_confidence=cfg.internal_confidence,
        )
    if cfg.head_id == "ggnn_legacy":
        return GGNNNode(
            feat_dim=cfg.feature_dim * 2,
            h_dim=cfg.hidden_dim,
            steps=cfg.ggnn_steps,
            use_sigmoid=use_sigmoid,
            internal_confidence=cfg.internal_confidence,
            graph_normalization=cfg.graph_normalization,
        )
    raise ValueError(f"Unsupported head_id: {cfg.head_id!r}")


def score_candidates(
    head: nn.Module,
    cfg: ExperimentConfig,
    img_feats: torch.Tensor,
    text_feat: torch.Tensor,
    det_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified inference scoring path shared by evaluation and demo code.

    Returns:
        (raw_head_output, suitability_prob, final_ranking_score)
    """
    if not isinstance(cfg, ExperimentConfig):
        raise ValueError("cfg must be an ExperimentConfig instance")
    cfg.validate()

    if img_feats.ndim != 2 or img_feats.size(1) != cfg.feature_dim:
        raise ValueError(
            f"Expected img_feats shape (N, {cfg.feature_dim}), "
            f"got {tuple(img_feats.shape)}"
        )
    if text_feat.ndim != 1 or text_feat.size(0) != cfg.feature_dim:
        raise ValueError(
            f"Expected text_feat shape ({cfg.feature_dim},), "
            f"got {tuple(text_feat.shape)}"
        )
    n = img_feats.size(0)
    if det_scores.ndim != 1 or det_scores.shape != (n,):
        raise ValueError(
            f"Expected det_scores shape ({n},), got {tuple(det_scores.shape)}"
        )

    _assert_finite(img_feats, "img_feats")
    _assert_finite(text_feat, "text_feat")
    _assert_valid_confidences(det_scores, "det_scores")

    expected_use_sigmoid = cfg.score_semantics == "prob_sigmoid_in_head"

    if cfg.head_id in ("film_legacy", "film_ext_conf"):
        if not isinstance(head, FiLMScorer):
            raise ValueError(
                f"Config head_id={cfg.head_id!r} requires FiLMScorer, "
                f"got {type(head).__name__}"
            )
        if (
            head.use_sigmoid != expected_use_sigmoid
            or head.internal_confidence != cfg.internal_confidence
            or head.clip_dim != cfg.feature_dim
            or head.film_dim != cfg.hidden_dim
        ):
            raise ValueError(
                "FiLMScorer configuration does not match ExperimentConfig "
                f"(head use_sigmoid={head.use_sigmoid}, "
                f"internal_confidence={head.internal_confidence}, "
                f"clip_dim={head.clip_dim}, film_dim={head.film_dim})"
            )
        raw_head_output = head(img_feats, text_feat, det_scores)
    elif cfg.head_id == "ggnn_legacy":
        if not isinstance(head, GGNNNode):
            raise ValueError(
                f"Config head_id={cfg.head_id!r} requires GGNNNode, "
                f"got {type(head).__name__}"
            )
        if (
            head.use_sigmoid != expected_use_sigmoid
            or head.internal_confidence != cfg.internal_confidence
            or head.feat_dim != cfg.feature_dim * 2
            or head.h_dim != cfg.hidden_dim
            or head.steps != cfg.ggnn_steps
            or head.graph_normalization != cfg.graph_normalization
        ):
            raise ValueError(
                "GGNNNode configuration does not match ExperimentConfig "
                f"(head use_sigmoid={head.use_sigmoid}, "
                f"internal_confidence={head.internal_confidence}, "
                f"feat_dim={head.feat_dim}, h_dim={head.h_dim}, "
                f"steps={head.steps}, graph_normalization={head.graph_normalization!r})"
            )
        fused = fuse_ggnn_features(img_feats, text_feat)
        raw_head_output = head(fused, det_scores)
    else:
        raise ValueError(f"Unsupported head_id: {cfg.head_id!r}")

    if cfg.score_semantics == "prob_sigmoid_in_head":
        suitability_prob = raw_head_output
    elif cfg.score_semantics == "logits_bce_with_logits":
        suitability_prob = torch.sigmoid(raw_head_output)
    else:
        raise ValueError(f"Unsupported score_semantics: {cfg.score_semantics!r}")

    if cfg.external_confidence:
        final_ranking_score = det_scores * suitability_prob
    else:
        final_ranking_score = suitability_prob

    return raw_head_output, suitability_prob, final_ranking_score

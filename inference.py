"""
inference.py — Task-Aware Object Detection
Unified local inference API: YOLOv8n + MobileCLIP-S1 + FiLM or GGNN.

Quick start:
    from inference import TaskAwareDetector
    det = TaskAwareDetector()                          # loads FiLM by default
    img, preds = det.visualize("photo.jpg", "serve wine", out_path="out.jpg")

For GGNN:
    det = TaskAwareDetector(model_type="ggnn")
    preds = det.predict("photo.jpg", "dig a hole")
"""

import os
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.abspath(__file__))

TASK_PROMPTS = {
    1:  "step on something to reach the top of a shelf",
    2:  "sit comfortably",
    3:  "place flowers in something",
    4:  "get potatoes out of fire",
    5:  "water a plant",
    6:  "get lemon out of tea",
    7:  "dig a hole",
    8:  "open a bottle of beer",
    9:  "open a parcel",
    10: "serve wine",
    11: "pour sugar",
    12: "smear butter",
    13: "extinguish fire",
    14: "pound a carpet",
}

_DEFAULT_WEIGHTS = {
    "film": os.path.join(ROOT, "weights", "film_final.pth"),
    "ggnn": os.path.join(ROOT, "weights", "ggnn_final.pth"),
}

_BOX_COLORS = ["#00FFFF", "#FF6B6B", "#FFE66D", "#A8FF78", "#FF8C42"]


class TaskAwareDetector:
    """
    End-to-end task-aware object detector.

    Pipeline: YOLOv8n → MobileCLIP-S1 crop encoder → FiLM or GGNN reasoner

    The final score for each detected object is:
        final_score = yolo_confidence × reasoning_score

    Args:
        model_type:   'film' (recommended, 0.3015 mAP) or 'ggnn' (0.2680 mAP)
        weights_path: path to .pth file; defaults to FiLM/Outputs/film_final.pth
                      or GGNN/Outputs/ggnn_final.pth
        conf_thresh:  YOLO detection confidence threshold (default 0.2)
        max_crops:    maximum crops to encode with MobileCLIP; 0 = no cap.
                      Setting to 5 gives ~2.1× speedup with minimal accuracy loss.
        device:       torch.device; auto-detected (CUDA > CPU) if None
    """

    def __init__(
        self,
        model_type: str = "film",
        weights_path: str = None,
        conf_thresh: float = 0.2,
        max_crops: int = 0,
        device: torch.device = None,
    ):
        if model_type not in ("film", "ggnn"):
            raise ValueError("model_type must be 'film' or 'ggnn'")

        self.model_type = model_type
        self.conf_thresh = conf_thresh
        self.max_crops = max_crops
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        print(f"[TaskAwareDetector] model={model_type}  device={self.device}")
        self._load_backbone()
        self._load_reasoner(weights_path)
        self._cache_task_features()
        print("[TaskAwareDetector] Ready.")

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_backbone(self):
        try:
            import open_clip
        except ImportError:
            raise ImportError("Run: pip install open-clip-torch")
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Run: pip install ultralytics")

        self.yolo = YOLO("yolov8n.pt")

        self.clip_model, _, self.clip_pre = open_clip.create_model_and_transforms(
            "MobileCLIP-S1", pretrained="datacompdr")
        self.clip_tok = open_clip.get_tokenizer("MobileCLIP-S1")
        self.clip_model.eval().to(self.device)

    def _load_reasoner(self, weights_path):
        wpath = weights_path or _DEFAULT_WEIGHTS[self.model_type]
        if not os.path.exists(wpath):
            raise FileNotFoundError(
                f"Weights not found: {wpath}\n"
                "Train the model first (see FiLM/train.py or GGNN/train.py) "
                "or download pre-trained weights."
            )

        if self.model_type == "film":
            from models.film import FiLMScorer
            self.reasoner = FiLMScorer().to(self.device)
        else:
            from models.ggnn import GGNNNode
            self.reasoner = GGNNNode().to(self.device)

        self.reasoner.load_state_dict(torch.load(wpath, map_location=self.device))
        self.reasoner.eval()
        n_params = sum(p.numel() for p in self.reasoner.parameters())
        print(f"  Loaded {self.model_type.upper()} weights ({n_params:,} params): {wpath}")

    def _cache_task_features(self):
        with torch.no_grad():
            self._task_feats: dict[int, torch.Tensor] = {}
            for tid, prompt in TASK_PROMPTS.items():
                t = self.clip_tok([prompt]).to(self.device)
                f = self.clip_model.encode_text(t)
                self._task_feats[tid] = (f / f.norm(dim=-1, keepdim=True)).squeeze(0)

    # ── Core inference ────────────────────────────────────────────────────────

    @torch.no_grad()
    def _encode_crops(self, image_pil: Image.Image, boxes: list) -> torch.Tensor:
        W, H = image_pil.size
        crops = []
        for box in boxes:
            x1 = max(0, int(box[0])); y1 = max(0, int(box[1]))
            x2 = min(W, int(box[2])); y2 = min(H, int(box[3]))
            if x2 <= x1 or y2 <= y1:
                x1, y1, x2, y2 = 0, 0, W, H
            crops.append(self.clip_pre(image_pil.crop((x1, y1, x2, y2))))
        feats = self.clip_model.encode_image(torch.stack(crops).to(self.device))
        return feats / feats.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def predict(self, image, query) -> list:
        """
        Run the full pipeline on one image.

        Args:
            image: PIL.Image, path string, or os.PathLike
            query: natural-language task string (e.g. "serve wine")
                   OR integer task ID 1-14

        Returns:
            List of (box_xyxy, score, class_name) sorted descending by score.
            box_xyxy is [x1, y1, x2, y2] in pixel coordinates.
        """
        image = _load_image(image)

        # --- Text embedding ---
        if isinstance(query, int):
            text_feat = self._task_feats[query]
        else:
            t = self.clip_tok([str(query)]).to(self.device)
            f = self.clip_model.encode_text(t)
            text_feat = (f / f.norm(dim=-1, keepdim=True)).squeeze(0)

        # --- YOLO ---
        res = self.yolo(image, conf=self.conf_thresh, verbose=False)
        boxes   = res[0].boxes.xyxy.cpu().numpy().tolist()
        confs   = res[0].boxes.conf.cpu().numpy().tolist()
        classes = res[0].boxes.cls.cpu().numpy().tolist()
        names   = res[0].names

        if not boxes:
            return []

        # Sort by confidence, apply optional cap
        order = sorted(range(len(confs)), key=lambda i: confs[i], reverse=True)
        if self.max_crops > 0:
            order = order[:self.max_crops]
        boxes   = [boxes[i]   for i in order]
        confs   = [confs[i]   for i in order]
        classes = [classes[i] for i in order]

        # --- MobileCLIP image encoding ---
        img_feats = self._encode_crops(image, boxes)
        confs_t   = torch.tensor(confs, dtype=torch.float32, device=self.device)

        # --- Reasoning ---
        if self.model_type == "film":
            scores = self.reasoner(img_feats, text_feat, confs_t)
        else:
            text_exp = text_feat.unsqueeze(0).expand(len(boxes), -1)
            fused    = torch.cat([img_feats, text_exp], dim=1)
            scores   = self.reasoner(fused, confs_t)

        scores = scores.cpu().numpy()
        final  = np.array(confs) * scores

        ranked = sorted(
            zip(boxes, final.tolist(), classes),
            key=lambda x: x[1], reverse=True
        )
        return [(b, s, names[int(c)]) for b, s, c in ranked]

    # ── Visualisation ─────────────────────────────────────────────────────────

    def visualize(
        self,
        image,
        query,
        out_path: str = None,
        top_k: int = 5,
    ) -> tuple:
        """
        Run predict and annotate the image with ranked bounding boxes.

        Returns:
            (annotated PIL.Image, predictions list)
        """
        image = _load_image(image)
        preds = self.predict(image, query)
        annotated = _draw_predictions(image, preds, query, top_k)

        if out_path:
            annotated.save(out_path)

        return annotated, preds


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_image(image) -> Image.Image:
    if isinstance(image, (str, os.PathLike)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise TypeError(f"Expected PIL.Image or path, got {type(image)}")


def _draw_predictions(image: Image.Image, preds: list, query, top_k: int) -> Image.Image:
    img  = image.copy()
    draw = ImageDraw.Draw(img, "RGBA")

    for i, (box, score, cls) in enumerate(preds[:top_k]):
        x1, y1, x2, y2 = map(int, box)
        color  = _BOX_COLORS[i % len(_BOX_COLORS)]
        width  = 4 if i == 0 else 2
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

        if i == 0:
            label = f"BEST: {cls}  score={score:.3f}"
            lw    = len(label) * 7
            draw.rectangle([x1, max(0, y1 - 24), x1 + lw, y1],
                           fill=(*_hex_to_rgb(color), 200))
            draw.text((x1 + 3, max(0, y1 - 21)), label, fill="black")
        else:
            draw.text((x1 + 3, y1 + 3), f"#{i+1} {cls}", fill=color)

    # Query banner at the bottom
    query_str = query if isinstance(query, str) else TASK_PROMPTS.get(query, str(query))
    banner_h  = 28
    draw.rectangle(
        [0, img.height - banner_h, img.width, img.height],
        fill=(0, 0, 0, 180)
    )
    draw.text((6, img.height - banner_h + 5),
              f'Task: "{query_str}"', fill="white")

    return img


def _hex_to_rgb(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

"""
train_film.py — Task-Aware Object Detection Training with FiLM
Pipeline: YOLOv8n + MobileCLIP + FiLM (Feature-wise Linear Modulation)

FiLM replaces GGNN:
    output = γ(task_text) * image_features + β(task_text)
    γ, β = small MLP applied to text embedding

Annotation format (confirmed):
    category_id = 1 → preferred
    category_id = 0 → non_preferred
    bbox = [x, y, w, h]  COCO xywh format

Kaggle usage:
    %run /kaggle/input/.../train_film.py
"""

import os, json, random
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import open_clip

# ─── Paths ────────────────────────────────────────────────────────────────────
def _find_dir(sentinel_file, *search_roots, max_depth=6):
    def _walk(dirpath, depth):
        if os.path.exists(os.path.join(dirpath, sentinel_file)):
            return dirpath
        if depth >= max_depth:
            return None
        try:
            subdirs = [e.path for e in os.scandir(dirpath) if e.is_dir(follow_symlinks=False)]
        except PermissionError:
            return None
        for sub in subdirs:
            result = _walk(sub, depth + 1)
            if result:
                return result
        return None
    for root in search_roots:
        result = _walk(root, 0)
        if result:
            return result
    return None

def _find_prefix_file(prefix, *roots, max_depth=6):
    """Find first directory containing any file whose name starts with prefix."""
    def _walk(dirpath, depth):
        subdirs = []
        try:
            with os.scandir(dirpath) as it:
                for e in it:
                    if e.is_file(follow_symlinks=False) and e.name.startswith(prefix):
                        return dirpath
                    if e.is_dir(follow_symlinks=False):
                        subdirs.append(e.path)
        except OSError:
            return None
        if depth == 0:
            return None
        for sub in subdirs:
            result = _walk(sub, depth - 1)
            if result:
                return result
        return None
    for root in roots:
        result = _walk(root, max_depth)
        if result:
            return result
    return None

_ann_dir = _find_dir("task_1_train.json", "/kaggle/input")
if _ann_dir is None:
    raise FileNotFoundError(
        "Cannot find task_1_train.json. "
        "Add 'sasithinduwara/coco-tasks-annotations' via + Add Data.")

# Check for a specific known image, then fall back to any COCO_train2014_ file
_img_dir = _find_dir("COCO_train2014_000000000009.jpg", "/kaggle/input")
if _img_dir is None:
    _img_dir = _find_prefix_file("COCO_train2014_", "/kaggle/input")
if _img_dir is None:
    raise FileNotFoundError(
        "Cannot find COCO train2014 images under /kaggle/input. "
        "Add a dataset containing COCO_train2014_*.jpg images to this notebook.")

TRAIN_IMAGES_DIR = _img_dir
ANNOTATIONS_DIR  = _ann_dir
SAVE_DIR         = "/kaggle/working/checkpoints_film_mclip2s0"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Annotations : {ANNOTATIONS_DIR}")
print(f"Train images: {TRAIN_IMAGES_DIR}")

# ─── Task prompts ─────────────────────────────────────────────────────────────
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
TASK_NUMBERS = list(range(1, 15))

# ─── Config ───────────────────────────────────────────────────────────────────
SEED      = 42
N_EPOCHS  = 8
LR        = 1e-3
CLIP_DIM  = 512     # MobileCLIP2-S0 output dim
FILM_DIM  = 256     # hidden dim inside FiLM
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
print(f"Device: {DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  LOAD MODELS
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading MobileCLIP2-S0 ...")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "MobileCLIP2-S0", pretrained="dfndr2b")
clip_tokenizer = open_clip.get_tokenizer("MobileCLIP2-S0")
clip_model.eval().to(DEVICE)

print("Pre-encoding task prompts ...")
with torch.no_grad():
    task_text_features = {}
    for tid, prompt in TASK_PROMPTS.items():
        t = clip_tokenizer([prompt]).to(DEVICE)
        f = clip_model.encode_text(t)
        f = f / f.norm(dim=-1, keepdim=True)
        task_text_features[tid] = f.squeeze(0).cpu()
print("Models ready ✓")

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  FiLM MODULE
#
#  Architecture:
#
#   text_embedding [512]
#        │
#   FiLMGenerator (MLP)
#        │
#   γ [512],  β [512]
#        │
#   image_features [512]  ──► γ ⊙ image_features + β  →  modulated [512]
#        │
#   Scorer MLP → probability [1]
#
# ═══════════════════════════════════════════════════════════════════════════════
class FiLMGenerator(nn.Module):
    """
    Takes task text embedding → produces scale (γ) and shift (β)
    to modulate image features.
    """
    def __init__(self, text_dim=CLIP_DIM, film_dim=FILM_DIM, out_dim=CLIP_DIM):
        super().__init__()
        self.gamma_net = nn.Sequential(
            nn.Linear(text_dim, film_dim),
            nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(text_dim, film_dim),
            nn.ReLU(),
            nn.Linear(film_dim, out_dim),
        )

    def forward(self, text_feat):
        """
        text_feat : [512]
        Returns   : gamma [512], beta [512]
        """
        return self.gamma_net(text_feat), self.beta_net(text_feat)


class FiLMScorer(nn.Module):
    """
    Full FiLM pipeline:
      1. Generate γ, β from task text
      2. Modulate each object's image features
      3. Score each object with small MLP
    """
    def __init__(self, clip_dim=CLIP_DIM, film_dim=FILM_DIM):
        super().__init__()
        self.film_gen = FiLMGenerator(
            text_dim=clip_dim,
            film_dim=film_dim,
            out_dim=clip_dim
        )
        # Scorer: takes modulated features → raw logit (no Sigmoid — BCEWithLogitsLoss handles it)
        self.scorer = nn.Sequential(
            nn.Linear(clip_dim, film_dim),
            nn.ReLU(),
            nn.Linear(film_dim, film_dim // 2),
            nn.ReLU(),
            nn.Linear(film_dim // 2, 1),
        )

    def forward(self, img_feats, text_feat, det_scores):
        """
        img_feats  : [N, 512]  — MobileCLIP image embeddings per object
        text_feat  : [512]     — MobileCLIP text embedding for task
        det_scores : [N]       — YOLO detection confidences (used for weighting)

        Returns    : [N]       — suitability probability per object
        """
        N = img_feats.size(0)
        if N == 0:
            return torch.zeros(0, device=img_feats.device)

        # ── Step 1: Generate FiLM parameters from task text ───────────────
        gamma, beta = self.film_gen(text_feat)   # [512], [512]

        # ── Step 2: Modulate image features ───────────────────────────────
        # γ ⊙ img_feats + β  (broadcast over N objects)
        modulated = gamma.unsqueeze(0) * img_feats + beta.unsqueeze(0)  # [N, 512]

        # ── Step 3: Weight by detection confidence ─────────────────────────
        # Downweight low-confidence detections (same idea as GGNN weighted agg)
        modulated = modulated * det_scores.unsqueeze(1)   # [N, 512]

        # ── Step 4: Score each object ──────────────────────────────────────
        scores = self.scorer(modulated).squeeze(1)        # [N]
        return scores


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  LOAD ANNOTATIONS
# ═══════════════════════════════════════════════════════════════════════════════
def load_all_samples():
    samples = []
    print("Loading annotations ...")
    for tid in TASK_NUMBERS:
        ann_file = os.path.join(ANNOTATIONS_DIR, f"task_{tid}_train.json")
        if not os.path.exists(ann_file):
            print(f"  WARNING: task_{tid}_train.json not found"); continue

        with open(ann_file) as f:
            data = json.load(f)

        id2file  = {img['id']: img['file_name'] for img in data['images']}
        img_anns = defaultdict(list)
        for ann in data['annotations']:
            img_anns[ann['image_id']].append(ann)

        for img_id, anns in img_anns.items():
            if img_id not in id2file: continue
            img_path = os.path.join(TRAIN_IMAGES_DIR, id2file[img_id])
            if not os.path.exists(img_path): continue

            boxes, labels = [], []
            for ann in anns:
                x, y, w, h = ann['bbox']             # xywh → xyxy
                boxes.append([x, y, x+w, y+h])
                labels.append(1.0 if ann['category_id'] == 1 else 0.0)

            if not boxes or sum(labels) == 0:
                continue

            samples.append({
                "img_path": img_path,
                "task_id":  tid,
                "boxes":    boxes,
                "labels":   labels,
            })

    print(f"  Total samples: {len(samples)}")
    return samples


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  FEATURE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def get_clip_image_feats(image_pil, boxes):
    """Crop each box → MobileCLIP → normalised [N, 512]"""
    W, H  = image_pil.size
    crops = []
    for box in boxes:
        x1 = max(0, int(box[0])); y1 = max(0, int(box[1]))
        x2 = min(W, int(box[2])); y2 = min(H, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, W, H
        crops.append(clip_preprocess(image_pil.crop((x1, y1, x2, y2))))
    f = clip_model.encode_image(torch.stack(crops).to(DEVICE))
    return (f / f.norm(dim=-1, keepdim=True)).cpu()


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════
def train():
    samples = load_all_samples()

    # Class imbalance: typically ~1 preferred vs 4-8 non-preferred per image
    n_pos = sum(sum(s['labels']) for s in samples)
    n_neg = sum(len(s['labels']) - sum(s['labels']) for s in samples)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=DEVICE)
    print(f"  pos/neg counts: {n_pos:.0f}/{n_neg:.0f}  → pos_weight = {pos_weight.item():.2f}")

    film      = FiLMScorer().to(DEVICE)
    optimizer = optim.Adam(film.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    total_p = sum(p.numel() for p in film.parameters())
    print(f"\nFiLM parameters: {total_p:,}")
    print(f"Starting training for {N_EPOCHS} epochs ...")

    LOG_EVERY = max(1, len(samples) // 5)  # print ~5 updates per epoch

    for epoch in range(N_EPOCHS):
        film.train()
        total_loss = 0.0; n = 0
        random.shuffle(samples)
        print(f"\nEpoch {epoch+1}/{N_EPOCHS}")

        for i, s in enumerate(samples):
            try:
                img = Image.open(s['img_path']).convert("RGB")
            except:
                continue

            boxes    = s['boxes']
            labels_t = torch.tensor(s['labels'], dtype=torch.float32).to(DEVICE)
            confs_t  = torch.ones(len(boxes),    dtype=torch.float32).to(DEVICE)

            img_feats = get_clip_image_feats(img, boxes).to(DEVICE)
            text_feat = task_text_features[s['task_id']].to(DEVICE)

            scores = film(img_feats, text_feat, confs_t)

            loss = criterion(scores, labels_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item(); n += 1
            if n % LOG_EVERY == 0:
                print(f"  [{n}/{len(samples)}]  loss: {total_loss/n:.4f}")

        avg = total_loss / max(n, 1)
        print(f"  done — avg loss: {avg:.4f}")

        ckpt = os.path.join(SAVE_DIR, f"film_epoch{epoch+1}.pth")
        torch.save(film.state_dict(), ckpt)
        print(f"  Saved: {ckpt}")

    final = os.path.join(SAVE_DIR, "film_final.pth")
    torch.save(film.state_dict(), final)
    print(f"\nTraining complete! Model saved: {final}")
    return film


if __name__ == "__main__":
    train()

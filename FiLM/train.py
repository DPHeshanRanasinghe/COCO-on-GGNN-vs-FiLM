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

import os, json, random, sys, subprocess
from collections import defaultdict
import numpy as np

# ── GPU / PyTorch compatibility guard ─────────────────────────────────────────
# PyTorch ≥ 2.4 dropped sm_60 (P100/Pascal) support.
# If Kaggle assigns a P100, we must reinstall torch 2.3.x first.
# This check exits with instructions rather than crashing mid-training.
import torch
if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability()
    _sm  = _cap[0] * 10 + _cap[1]
    _supported = {int(x.replace("sm_","")) for x in torch.cuda.get_arch_list()
                  if x.startswith("sm_")}
    if _sm not in _supported:
        print(f"\n{'='*65}")
        print(f"GPU sm_{_sm} ({torch.cuda.get_device_name(0)}) is NOT supported")
        print(f"by this PyTorch (supports: {sorted(_supported)})")
        print("Reinstalling torch 2.3.1 (last release with sm_60/P100 support)...")
        print(f"{'='*65}\n")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "torch==2.3.1", "torchvision==0.18.1",
            "--index-url", "https://download.pytorch.org/whl/cu121", "-q"
        ])
        print("\nDone. RESTART THE KERNEL, then re-run this script.\n")
        sys.exit(0)

import torch.nn as nn
import torch.optim as optim
from PIL import Image
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    # --no-deps prevents upgrading torch/torchvision to a wheel for a
    # different sm_* target; install open_clip's non-torch deps manually.
    os.system("pip install open-clip-torch --no-deps -q")
    os.system("pip install timm huggingface_hub ftfy regex -q")
    import open_clip

try:
    from ultralytics import YOLO
except ImportError:
    os.system("pip install ultralytics -q"); from ultralytics import YOLO

# ─── Paths ────────────────────────────────────────────────────────────────────
TRAIN_IMAGES_DIR = "/kaggle/input/datasets/yashfinulhoque/coco-dataset-2014/train2014/train2014"
ANNOTATIONS_DIR  = "/kaggle/input/datasets/dpheshanranasinghe/coco-tasks-annotations"
SAVE_DIR         = "/kaggle/working/checkpoints_film_mclip2s0"
os.makedirs(SAVE_DIR, exist_ok=True)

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
N_EPOCHS  = 3
LR        = 1e-3
CLIP_DIM  = 512     # MobileCLIP-S1 output dim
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
        # Scorer: takes modulated features → suitability score
        self.scorer = nn.Sequential(
            nn.Linear(clip_dim, film_dim),
            nn.ReLU(),
            nn.Linear(film_dim, film_dim // 2),
            nn.ReLU(),
            nn.Linear(film_dim // 2, 1),
            nn.Sigmoid(),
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
    samples   = load_all_samples()
    film      = FiLMScorer().to(DEVICE)
    optimizer = optim.Adam(film.parameters(), lr=LR)
    criterion = nn.BCELoss()

    total_p = sum(p.numel() for p in film.parameters())
    print(f"\nFiLM parameters: {total_p:,}")
    print(f"Starting training for {N_EPOCHS} epochs ...")

    for epoch in range(N_EPOCHS):
        film.train()
        total_loss = 0.0; n = 0
        random.shuffle(samples)

        pbar = tqdm(samples, desc=f"Epoch {epoch+1}/{N_EPOCHS}")

        for s in pbar:
            try:
                img = Image.open(s['img_path']).convert("RGB")
            except:
                continue

            boxes     = s['boxes']
            labels_t  = torch.tensor(s['labels'],
                                     dtype=torch.float32).to(DEVICE)
            # confidence = 1.0 for GT boxes (same as paper convention)
            confs_t   = torch.ones(len(boxes),
                                   dtype=torch.float32).to(DEVICE)

            # MobileCLIP image features for each box
            img_feats = get_clip_image_feats(img, boxes).to(DEVICE)  # [N,512]

            # Task text embedding (pre-encoded, on CPU → move to DEVICE)
            text_feat = task_text_features[s['task_id']].to(DEVICE)  # [512]

            # FiLM forward
            scores = film(img_feats, text_feat, confs_t)   # [N]

            loss = criterion(scores, labels_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item(); n += 1
            if n % 500 == 0:
                pbar.set_postfix({"loss": f"{total_loss/n:.4f}"})

        avg = total_loss / max(n, 1)
        print(f"  Epoch {epoch+1} — avg loss: {avg:.4f}")

        ckpt = os.path.join(SAVE_DIR, f"film_epoch{epoch+1}.pth")
        torch.save(film.state_dict(), ckpt)
        print(f"  Saved: {ckpt}")

    final = os.path.join(SAVE_DIR, "film_final.pth")
    torch.save(film.state_dict(), final)
    print(f"\nTraining complete! Model saved: {final}")
    return film


if __name__ == "__main__":
    train()

"""
train.py v2 — Task-Aware Object Detection [FIXED]
Pipeline: YOLOv8n + MobileCLIP + GGNN

FIXES from v1:
  - category_id==1 means preferred (not a 'preferred' field)
  - bbox is [x,y,w,h] COCO format → converted to [x1,y1,x2,y2]
  - No IoU matching needed — GT boxes have direct labels
  - Uses GT boxes for training (conf=1.0), same as original paper
"""

import os, json, random
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    os.system("pip install open-clip-torch -q"); import open_clip

try:
    from ultralytics import YOLO
except ImportError:
    os.system("pip install ultralytics -q"); from ultralytics import YOLO

# ─── Paths ────────────────────────────────────────────────────────────────────
TRAIN_IMAGES_DIR = "/kaggle/input/datasets/yashfinulhoque/coco-dataset-2014/train2014/train2014"
ANNOTATIONS_DIR  = "/kaggle/input/datasets/dpheshanranasinghe/coco-tasks-annotations"
SAVE_DIR         = "/kaggle/working/checkpoints"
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
SEED = 42; N_EPOCHS = 3; LR = 1e-3; H_DIM = 256; CLIP_DIM = 512; GGNN_STEPS = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
print(f"Device: {DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading MobileCLIP ...")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "MobileCLIP-S1", pretrained="datacompdr")
clip_tokenizer = open_clip.get_tokenizer("MobileCLIP-S1")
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
# GGNN
# ═══════════════════════════════════════════════════════════════════════════════
class GGNNNode(nn.Module):
    def __init__(self, feat_dim=CLIP_DIM*2, h_dim=H_DIM, steps=GGNN_STEPS):
        super().__init__()
        self.steps      = steps
        self.init_proj  = nn.Sequential(nn.Linear(feat_dim, h_dim), nn.ReLU())
        self.gru        = nn.GRUCell(h_dim, h_dim)
        self.agg_layer  = nn.Linear(h_dim, h_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(h_dim*2, h_dim), nn.ReLU(),
            nn.Linear(h_dim, 1), nn.Sigmoid())

    def forward(self, fused, confs):
        N = fused.size(0)
        if N == 0:
            return torch.zeros(0, device=fused.device)
        h = self.init_proj(fused); h0 = h.clone()
        for _ in range(self.steps):
            w   = h * confs.unsqueeze(1)
            agg = self.agg_layer(w.sum(0, keepdim=True).expand(N,-1) - w)
            h   = self.gru(agg, h)
        return self.output_mlp(torch.cat([h0, h], dim=1)).squeeze(1)

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD ANNOTATIONS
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

        id2file = {img['id']: img['file_name'] for img in data['images']}

        # Group by image
        img_anns = defaultdict(list)
        for ann in data['annotations']:
            img_anns[ann['image_id']].append(ann)

        for img_id, anns in img_anns.items():
            if img_id not in id2file: continue
            img_path = os.path.join(TRAIN_IMAGES_DIR, id2file[img_id])
            if not os.path.exists(img_path): continue

            boxes, labels = [], []
            for ann in anns:
                x, y, w, h = ann['bbox']          # xywh → xyxy
                boxes.append([x, y, x+w, y+h])
                labels.append(1.0 if ann['category_id'] == 1 else 0.0)

            if not boxes or sum(labels) == 0:     # skip if no preferred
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
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def get_clip_feats(image_pil, boxes):
    W, H = image_pil.size
    crops = []
    for box in boxes:
        x1,y1,x2,y2 = max(0,int(box[0])), max(0,int(box[1])), \
                       min(W,int(box[2])), min(H,int(box[3]))
        if x2<=x1 or y2<=y1: x1,y1,x2,y2 = 0,0,W,H
        crops.append(clip_preprocess(image_pil.crop((x1,y1,x2,y2))))
    f = clip_model.encode_image(torch.stack(crops).to(DEVICE))
    return (f / f.norm(dim=-1, keepdim=True)).cpu()

def fuse(img_feats, task_id):
    N = img_feats.size(0)
    return torch.cat([img_feats,
                      task_text_features[task_id].unsqueeze(0).expand(N,-1)], dim=1)

# ═══════════════════════════════════════════════════════════════════════════════
# TRAIN
# ═══════════════════════════════════════════════════════════════════════════════
def train():
    samples   = load_all_samples()
    ggnn      = GGNNNode().to(DEVICE)
    optimizer = optim.Adam(ggnn.parameters(), lr=LR)
    criterion = nn.BCELoss()

    print(f"\nTraining {N_EPOCHS} epochs | {sum(p.numel() for p in ggnn.parameters()):,} params")

    for epoch in range(N_EPOCHS):
        ggnn.train()
        total_loss = 0.0; n = 0
        random.shuffle(samples)

        for s in tqdm(samples, desc=f"Epoch {epoch+1}/{N_EPOCHS}"):
            try:
                img = Image.open(s['img_path']).convert("RGB")
            except: continue

            boxes  = s['boxes']
            labels = torch.tensor(s['labels'], dtype=torch.float32).to(DEVICE)
            confs  = torch.ones(len(boxes), dtype=torch.float32).to(DEVICE)

            img_feats = get_clip_feats(img, boxes)
            fused     = fuse(img_feats, s['task_id']).to(DEVICE)

            scores = ggnn(fused, confs)
            loss   = criterion(scores, labels)

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item(); n += 1

        avg = total_loss / max(n, 1)
        print(f"  Epoch {epoch+1} — loss: {avg:.4f}")
        ckpt = os.path.join(SAVE_DIR, f"ggnn_epoch{epoch+1}.pth")
        torch.save(ggnn.state_dict(), ckpt)
        print(f"  Saved: {ckpt}")

    final = os.path.join(SAVE_DIR, "ggnn_final.pth")
    torch.save(ggnn.state_dict(), final)
    print(f"\nDone! Model saved: {final}")

if __name__ == "__main__":
    train()

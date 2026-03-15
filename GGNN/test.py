"""
test.py v2 — Task-Aware Object Detection Evaluation [FIXED]
Pipeline: YOLOv8n + MobileCLIP + GGNN

FIXES from v1:
  - category_id==1 means preferred
  - bbox [x,y,w,h] → [x1,y1,x2,y2] conversion
  - Correct COCO evaluation using preferred objects as GT
  - Free text demo mode
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict
from PIL import Image, ImageDraw
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    os.system("pip install open-clip-torch -q"); import open_clip
try:
    from ultralytics import YOLO
except ImportError:
    os.system("pip install ultralytics -q"); from ultralytics import YOLO
try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError:
    os.system("pip install pycocotools -q")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

# ─── Paths ────────────────────────────────────────────────────────────────────
VAL_IMAGES_DIR  = "/kaggle/input/datasets/yashfinulhoque/coco-dataset-2014/val2014/val2014"
ANNOTATIONS_DIR = "/kaggle/input/datasets/dpheshanranasinghe/coco-tasks-annotations"
MODEL_PATH      = "/kaggle/working/checkpoints/ggnn_final.pth"
OUTPUT_DIR      = "/kaggle/working/test_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
CLIP_DIM    = 512; H_DIM = 256; GGNN_STEPS = 3; CONF_THRESH = 0.2
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# GGNN (must match train.py)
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
        if N == 0: return torch.zeros(0, device=fused.device)
        h = self.init_proj(fused); h0 = h.clone()
        for _ in range(self.steps):
            w   = h * confs.unsqueeze(1)
            agg = self.agg_layer(w.sum(0, keepdim=True).expand(N,-1) - w)
            h   = self.gru(agg, h)
        return self.output_mlp(torch.cat([h0, h], dim=1)).squeeze(1)

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading YOLO + MobileCLIP ...")
yolo_model = YOLO("yolov8n.pt")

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

print("Loading GGNN weights ...")
ggnn = GGNNNode().to(DEVICE)
ggnn.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
ggnn.eval()
print("All models loaded ✓")

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def get_clip_feats(image_pil, boxes):
    W, H = image_pil.size
    crops = []
    for box in boxes:
        x1,y1,x2,y2 = max(0,int(box[0])), max(0,int(box[1])), \
                       min(W,int(box[2])), min(H,int(box[3]))
        if x2<=x1 or y2<=y1: x1,y1,x2,y2=0,0,W,H
        crops.append(clip_preprocess(image_pil.crop((x1,y1,x2,y2))))
    f = clip_model.encode_image(torch.stack(crops).to(DEVICE))
    return (f / f.norm(dim=-1, keepdim=True)).cpu()

def fuse(img_feats, text_feat):
    N = img_feats.size(0)
    return torch.cat([img_feats, text_feat.unsqueeze(0).expand(N,-1)], dim=1)

@torch.no_grad()
def predict(image_pil, task_id=None, task_text=None):
    """Returns list of (box_xyxy, final_score, class_name) sorted by score."""
    # Get text embedding
    if task_text is not None:
        t = clip_tokenizer([task_text]).to(DEVICE)
        f = clip_model.encode_text(t)
        text_feat = (f / f.norm(dim=-1, keepdim=True)).squeeze(0).cpu()
    else:
        text_feat = task_text_features[task_id]

    # YOLO detect
    res     = yolo_model(image_pil, conf=CONF_THRESH, verbose=False)
    boxes   = res[0].boxes.xyxy.cpu().numpy().tolist()
    confs   = res[0].boxes.conf.cpu().numpy().tolist()
    classes = res[0].boxes.cls.cpu().numpy().tolist()
    names   = res[0].names

    if not boxes: return []

    img_feats = get_clip_feats(image_pil, boxes)
    fused     = fuse(img_feats, text_feat).to(DEVICE)
    confs_t   = torch.tensor(confs, dtype=torch.float32).to(DEVICE)

    scores      = ggnn(fused, confs_t).cpu().numpy()
    final_scores = np.array(confs) * scores   # combine det conf + ggnn score

    ranked = sorted(zip(boxes, final_scores, classes),
                    key=lambda x: x[1], reverse=True)
    return [(b, s, names[int(c)]) for b, s, c in ranked]

# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION — mAP@0.5 on all 14 tasks
# ═══════════════════════════════════════════════════════════════════════════════
def build_gt_coco(ann_file):
    """
    Build a COCO GT object containing ONLY preferred objects (category_id==1)
    mapped to a single category (id=1) for evaluation.
    """
    with open(ann_file) as f:
        data = json.load(f)

    gt = {
        "info": {}, "licenses": [],
        "categories": [{"id": 1, "name": "preferred", "supercategory": "object"}],
        "images": data['images'],
        "annotations": []
    }

    ann_id = 1
    for ann in data['annotations']:
        if ann['category_id'] == 1:          # preferred only
            gt['annotations'].append({
                "id":          ann_id,
                "image_id":    ann['image_id'],
                "category_id": 1,
                "bbox":        ann['bbox'],   # already xywh
                "area":        ann['area'],
                "iscrowd":     0,
                "segmentation": []
            })
            ann_id += 1

    return gt


def evaluate_all_tasks():
    print("\n" + "="*65)
    print("EVALUATING ALL 14 TASKS — mAP@0.5")
    print("="*65)

    all_ap5     = []
    results_tbl = []

    for tid in TASK_NUMBERS:
        ann_file = os.path.join(ANNOTATIONS_DIR, f"task_{tid}_test.json")
        if not os.path.exists(ann_file):
            print(f"Task {tid}: file not found"); continue

        # Build GT COCO with preferred objects only
        gt_dict   = build_gt_coco(ann_file)
        gt_tmp    = os.path.join(OUTPUT_DIR, f"gt_task_{tid}.json")
        with open(gt_tmp, "w") as f: json.dump(gt_dict, f)

        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()):
            coco_gt = COCO(gt_tmp)

        img_ids    = coco_gt.getImgIds()
        detections = []

        # Build image_id → file_name from original annotations
        with open(ann_file) as f:
            raw = json.load(f)
        id2file = {img['id']: img['file_name'] for img in raw['images']}

        for img_id in tqdm(img_ids,
                           desc=f"Task {tid:2d} — {TASK_PROMPTS[tid][:35]}",
                           leave=False):
            fname = id2file.get(img_id)
            if not fname: continue
            img_path = os.path.join(VAL_IMAGES_DIR, fname)
            if not os.path.exists(img_path): continue

            try:
                img_pil = Image.open(img_path).convert("RGB")
            except: continue

            preds = predict(img_pil, task_id=tid)
            for box, score, _ in preds:
                x1,y1,x2,y2 = box
                detections.append({
                    "image_id":    img_id,
                    "category_id": 1,
                    "bbox":        [x1, y1, x2-x1, y2-y1],  # xyxy → xywh
                    "score":       float(score),
                })

        if not detections:
            print(f"  Task {tid}: no detections")
            all_ap5.append(0.0); continue

        det_file = os.path.join(OUTPUT_DIR, f"det_task_{tid}.json")
        with open(det_file, "w") as f: json.dump(detections, f)

        try:
            with redirect_stdout(io.StringIO()):
                coco_dt   = coco_gt.loadRes(det_file)
                coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
                coco_eval.params.catIds = [1]
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()
            ap5 = float(coco_eval.stats[1])   # AP@0.5
        except Exception as e:
            print(f"  Task {tid} eval error: {e}"); ap5 = 0.0

        all_ap5.append(ap5)
        results_tbl.append((tid, TASK_PROMPTS[tid][:40], ap5))
        print(f"  Task {tid:2d}: ap@0.5 = {ap5:.4f}  ({TASK_PROMPTS[tid]})")

    mean_ap5 = float(np.mean(all_ap5)) if all_ap5 else 0.0

    print("\n" + "="*65)
    print("FINAL RESULTS")
    print("="*65)
    print(f"{'Task':<6} {'Prompt':<42} {'ap@0.5':>8}")
    print("-"*65)
    for tid, prompt, ap5 in results_tbl:
        print(f"{tid:<6} {prompt:<42} {ap5:>8.4f}")
    print("-"*65)
    print(f"{'mean':<6} {'':42} {mean_ap5:>8.4f}")
    print("="*65)

    res_path = os.path.join(OUTPUT_DIR, "results_v2.json")
    with open(res_path, "w") as f:
        json.dump({"per_task": {t: a for t,_,a in results_tbl},
                   "mean_ap05": mean_ap5}, f, indent=2)
    print(f"\nResults saved: {res_path}")
    return mean_ap5

# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE IMAGE DEMO — free text input
# ═══════════════════════════════════════════════════════════════════════════════
def demo(image_path, task_text, out_path=None):
    print(f"\nImage: {image_path}")
    print(f"Task:  '{task_text}'")
    print("-"*45)

    img  = Image.open(image_path).convert("RGB")
    pred = predict(img, task_text=task_text)

    if not pred:
        print("No objects detected!"); return

    print(f"Top {min(5,len(pred))} objects:")
    for i,(box,score,cls) in enumerate(pred[:5]):
        print(f"  [{i+1}] {cls:<20} score={score:.4f}"
              + (" ← BEST" if i==0 else ""))

    best_box, best_score, best_cls = pred[0]
    draw = ImageDraw.Draw(img)
    x1,y1,x2,y2 = map(int, best_box)
    draw.rectangle([x1,y1,x2,y2], outline="lime", width=4)
    lbl = f"{best_cls} | {task_text[:25]} | {best_score:.3f}"
    draw.rectangle([x1, y1-26, x1+len(lbl)*7, y1], fill="lime")
    draw.text((x1+3, y1-22), lbl, fill="black")

    if out_path is None:
        out_path = os.path.join(OUTPUT_DIR, "demo_output.jpg")
    img.save(out_path)
    print(f"\nSaved: {out_path}")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Full mAP evaluation
    evaluate_all_tasks()

    # Uncomment for single image demo:
    # demo("/path/to/image.jpg", "serve wine")

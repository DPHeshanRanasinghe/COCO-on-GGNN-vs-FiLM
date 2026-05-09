"""
test_film.py — Task-Aware Object Detection Evaluation with FiLM
Pipeline: YOLOv8n + MobileCLIP + FiLM

Evaluates mAP@0.5 on all 14 tasks.
Also supports free-text single image demo.

Kaggle usage:
    %run /kaggle/input/.../test_film.py
"""

import os, json, io, sys, subprocess
import numpy as np
from collections import defaultdict
from contextlib import redirect_stdout
from PIL import Image, ImageDraw
from tqdm import tqdm

import torch
if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability()
    _sm  = _cap[0] * 10 + _cap[1]
    _supported = {int(x.replace("sm_","")) for x in torch.cuda.get_arch_list()
                  if x.startswith("sm_")}
    if _sm not in _supported:
        print(f"\nGPU sm_{_sm} ({torch.cuda.get_device_name(0)}) not supported.")
        print("Reinstalling torch 2.3.1 (supports sm_60/P100)...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "torch==2.3.1", "torchvision==0.18.1",
            "--index-url", "https://download.pytorch.org/whl/cu121", "-q"
        ])
        print("Done. RESTART THE KERNEL, then re-run.\n")
        sys.exit(0)

import torch.nn as nn

try:
    import open_clip
except ImportError:
    os.system("pip install open-clip-torch --no-deps -q")
    os.system("pip install timm huggingface_hub ftfy regex -q")
    import open_clip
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
MODEL_PATH      = "/kaggle/working/checkpoints_film_mclip2s0/film_final.pth"
OUTPUT_DIR      = "/kaggle/working/test_outputs_film_mclip2s0"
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
CLIP_DIM    = 512
FILM_DIM    = 256
CONF_THRESH = 0.2
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# FiLM MODEL (must exactly match train_film.py)
# ═══════════════════════════════════════════════════════════════════════════════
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
    def __init__(self, clip_dim=CLIP_DIM, film_dim=FILM_DIM):
        super().__init__()
        self.film_gen = FiLMGenerator(
            text_dim=clip_dim, film_dim=film_dim, out_dim=clip_dim)
        self.scorer = nn.Sequential(
            nn.Linear(clip_dim, film_dim),   nn.ReLU(),
            nn.Linear(film_dim, film_dim//2), nn.ReLU(),
            nn.Linear(film_dim//2, 1),        nn.Sigmoid(),
        )

    def forward(self, img_feats, text_feat, det_scores):
        N = img_feats.size(0)
        if N == 0:
            return torch.zeros(0, device=img_feats.device)
        gamma, beta = self.film_gen(text_feat)
        modulated   = gamma.unsqueeze(0) * img_feats + beta.unsqueeze(0)
        modulated   = modulated * det_scores.unsqueeze(1)
        return self.scorer(modulated).squeeze(1)


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading YOLO + MobileCLIP2-S0 ...")
yolo_model = YOLO("yolov8n.pt")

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

print("Loading FiLM weights ...")
film = FiLMScorer().to(DEVICE)
film.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
film.eval()
print("All models loaded ✓")

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def get_clip_image_feats(image_pil, boxes):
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


@torch.no_grad()
def predict(image_pil, task_id=None, task_text=None):
    """
    Run full FiLM pipeline on one image.
    Provide either task_id (1-14) or task_text (free text string).
    Returns: list of (box_xyxy, final_score, class_name) sorted by score.
    """
    # Get text embedding
    if task_text is not None:
        t = clip_tokenizer([task_text]).to(DEVICE)
        f = clip_model.encode_text(t)
        text_feat = (f / f.norm(dim=-1, keepdim=True)).squeeze(0).cpu()
    elif task_id is not None:
        text_feat = task_text_features[task_id]
    else:
        raise ValueError("Provide either task_id or task_text")

    # YOLO detection
    res     = yolo_model(image_pil, conf=CONF_THRESH, verbose=False)
    boxes   = res[0].boxes.xyxy.cpu().numpy().tolist()
    confs   = res[0].boxes.conf.cpu().numpy().tolist()
    classes = res[0].boxes.cls.cpu().numpy().tolist()
    names   = res[0].names

    if not boxes:
        return []

    # MobileCLIP image features
    img_feats = get_clip_image_feats(image_pil, boxes).to(DEVICE)  # [N,512]
    text_feat_d = text_feat.to(DEVICE)                              # [512]
    confs_t     = torch.tensor(confs, dtype=torch.float32).to(DEVICE)

    # FiLM scoring
    scores      = film(img_feats, text_feat_d, confs_t).cpu().numpy()

    # Combine YOLO confidence with FiLM score
    final_scores = np.array(confs) * scores

    ranked = sorted(zip(boxes, final_scores, classes),
                    key=lambda x: x[1], reverse=True)
    return [(b, s, names[int(c)]) for b, s, c in ranked]


# ═══════════════════════════════════════════════════════════════════════════════
# GT BUILDER — preferred objects only
# ═══════════════════════════════════════════════════════════════════════════════
def build_gt_coco(ann_file):
    """Build COCO GT with only preferred objects (category_id==1)."""
    with open(ann_file) as f:
        data = json.load(f)

    gt = {
        "info": {}, "licenses": [],
        "categories": [{"id": 1, "name": "preferred",
                         "supercategory": "object"}],
        "images":      data['images'],
        "annotations": []
    }
    ann_id = 1
    for ann in data['annotations']:
        if ann['category_id'] == 1:
            gt['annotations'].append({
                "id":           ann_id,
                "image_id":     ann['image_id'],
                "category_id":  1,
                "bbox":         ann['bbox'],   # xywh — correct for COCO eval
                "area":         ann['area'],
                "iscrowd":      0,
                "segmentation": []
            })
            ann_id += 1
    return gt


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION — mAP@0.5 on all 14 tasks
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_all_tasks():
    print("\n" + "="*65)
    print("FiLM — EVALUATING ALL 14 TASKS — mAP@0.5")
    print("="*65)

    all_ap5     = []
    results_tbl = []

    for tid in TASK_NUMBERS:
        ann_file = os.path.join(ANNOTATIONS_DIR, f"task_{tid}_test.json")
        if not os.path.exists(ann_file):
            print(f"Task {tid}: file not found"); continue

        # Build GT with preferred objects only
        gt_dict  = build_gt_coco(ann_file)
        gt_tmp   = os.path.join(OUTPUT_DIR, f"gt_task_{tid}.json")
        with open(gt_tmp, "w") as f:
            json.dump(gt_dict, f)

        with redirect_stdout(io.StringIO()):
            coco_gt = COCO(gt_tmp)

        # image_id → file_name
        with open(ann_file) as f:
            raw = json.load(f)
        id2file = {img['id']: img['file_name'] for img in raw['images']}

        img_ids    = coco_gt.getImgIds()
        detections = []

        for img_id in tqdm(img_ids,
                           desc=f"Task {tid:2d} — {TASK_PROMPTS[tid][:35]}",
                           leave=False):
            fname = id2file.get(img_id)
            if not fname: continue
            img_path = os.path.join(VAL_IMAGES_DIR, fname)
            if not os.path.exists(img_path): continue

            try:
                img_pil = Image.open(img_path).convert("RGB")
            except:
                continue

            preds = predict(img_pil, task_id=tid)
            for box, score, _ in preds:
                x1, y1, x2, y2 = box
                detections.append({
                    "image_id":    img_id,
                    "category_id": 1,
                    "bbox":        [x1, y1, x2-x1, y2-y1],  # xyxy→xywh
                    "score":       float(score),
                })

        if not detections:
            print(f"  Task {tid}: no detections")
            all_ap5.append(0.0); continue

        det_file = os.path.join(OUTPUT_DIR, f"det_task_{tid}.json")
        with open(det_file, "w") as f:
            json.dump(detections, f)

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
    print("FiLM — FINAL RESULTS")
    print("="*65)
    print(f"{'Task':<6} {'Prompt':<42} {'ap@0.5':>8}")
    print("-"*65)
    for tid, prompt, ap5 in results_tbl:
        print(f"{tid:<6} {prompt:<42} {ap5:>8.4f}")
    print("-"*65)
    print(f"{'mean':<6} {'':42} {mean_ap5:>8.4f}")
    print("="*65)

    res_path = os.path.join(OUTPUT_DIR, "results_film.json")
    with open(res_path, "w") as f:
        json.dump({"per_task": {str(t): a for t,_,a in results_tbl},
                   "mean_ap05": mean_ap5}, f, indent=2)
    print(f"\nResults saved: {res_path}")
    return mean_ap5


# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE IMAGE DEMO — free text input
# ═══════════════════════════════════════════════════════════════════════════════
def demo(image_path, task_text, out_path=None):
    """
    Run on a single image with any free text task.

    Example:
        demo("/path/to/image.jpg", "serve wine")
        demo("/path/to/kitchen.jpg", "pour sugar")
    """
    print(f"\nImage: {image_path}")
    print(f"Task:  '{task_text}'")
    print("-"*45)

    img  = Image.open(image_path).convert("RGB")
    pred = predict(img, task_text=task_text)

    if not pred:
        print("No objects detected!"); return

    print(f"Top {min(5, len(pred))} objects ranked by FiLM suitability:")
    for i, (box, score, cls) in enumerate(pred[:5]):
        marker = " ← BEST" if i == 0 else ""
        print(f"  [{i+1}] {cls:<20} score={score:.4f}{marker}")

    # Draw best box
    best_box, best_score, best_cls = pred[0]
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = map(int, best_box)
    draw.rectangle([x1, y1, x2, y2], outline="cyan", width=4)
    lbl = f"FiLM: {best_cls} | {task_text[:20]} | {best_score:.3f}"
    draw.rectangle([x1, y1-26, x1+len(lbl)*7, y1], fill="cyan")
    draw.text((x1+3, y1-22), lbl, fill="black")

    if out_path is None:
        out_path = os.path.join(OUTPUT_DIR, "demo_film_output.jpg")
    img.save(out_path)
    print(f"\nSaved: {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Full mAP@0.5 evaluation on all 14 tasks
    evaluate_all_tasks()

    # Uncomment for single image demo:
    # demo("/path/to/image.jpg", "serve wine")

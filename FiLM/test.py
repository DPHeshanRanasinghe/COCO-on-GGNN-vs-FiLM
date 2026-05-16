"""
test_film.py — Task-Aware Object Detection Evaluation with FiLM
Pipeline: YOLOv8n + MobileCLIP + FiLM

Evaluates mAP@0.5 on all 14 tasks.
Also supports free-text single image demo.

Kaggle usage:
    %run /kaggle/input/.../test_film.py
"""

import os, json, io
import numpy as np
from collections import defaultdict
from contextlib import redirect_stdout
from PIL import Image, ImageDraw
from tqdm import tqdm
import torch
import torch.nn as nn
import open_clip
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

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

def _find_prefix_file(prefix, *roots, max_depth=6, suffix=None):
    """Find first directory containing any file whose name starts with prefix (and optionally ends with suffix)."""
    def _walk(dirpath, depth):
        subdirs = []
        try:
            with os.scandir(dirpath) as it:
                for e in it:
                    if e.is_file(follow_symlinks=False) and e.name.startswith(prefix):
                        if suffix is None or e.name.endswith(suffix):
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

_ann_dir = _find_dir("task_1_test.json", "/kaggle/input")
if _ann_dir is None:
    raise FileNotFoundError(
        "Cannot find task_1_test.json. "
        "Add 'sasithinduwara/coco-tasks-annotations' via + Add Data.")

# Check for a specific known image, then fall back to any COCO_val2014_ file
_img_dir = _find_dir("COCO_val2014_000000000042.jpg", "/kaggle/input")
if _img_dir is None:
    _img_dir = _find_prefix_file("COCO_val2014_", "/kaggle/input")
if _img_dir is None:
    raise FileNotFoundError(
        "Cannot find COCO val2014 images under /kaggle/input. "
        "Add a dataset containing COCO_val2014_*.jpg images to this notebook.")

VAL_IMAGES_DIR  = _img_dir
ANNOTATIONS_DIR = _ann_dir
OUTPUT_DIR      = "/kaggle/working/test_outputs_film_mclip2s0"
os.makedirs(OUTPUT_DIR, exist_ok=True)

## Find model checkpoint: prefer film_final.pth, fall back to latest epoch checkpoint
# _model_dir = _find_dir("film_final.pth", "/kaggle/working", "/kaggle/input")
# if _model_dir is None:
#     # Try any epoch checkpoint
#     _model_dir = _find_prefix_file("film_epoch", "/kaggle/working", "/kaggle/input", suffix=".pth")
# if _model_dir is None:
#     raise FileNotFoundError(
#         "Cannot find film_final.pth or film_epochN.pth under /kaggle/working or /kaggle/input. "
#         "Save the training output as a Kaggle dataset and add it to this notebook.")
MODEL_PATH="/kaggle/input/notebooks/sasithinduwara/dvcon-mclip22/checkpoints_film_mclip2s0/film_final.pth"

# _ckpt_name = "film_final.pth" if os.path.exists(os.path.join(_model_dir, "film_final.pth")) \
#              else sorted(f for f in os.listdir(_model_dir) if f.startswith("film_epoch")
#                          and f.endswith(".pth"))[-1]
# MODEL_PATH = os.path.join(_model_dir, _ckpt_name)

print(f"Annotations: {ANNOTATIONS_DIR}")
print(f"Val images : {VAL_IMAGES_DIR}")
print(f"Model      : {MODEL_PATH}")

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
            nn.Linear(film_dim//2, 1),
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
yolo_model = YOLO("yolov8s.pt")
yolo_model.to(DEVICE)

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

    # FiLM scoring — model outputs logits; apply sigmoid to get [0,1] probabilities
    logits       = film(img_feats, text_feat_d, confs_t)
    scores       = torch.sigmoid(logits).cpu().numpy()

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
#
# Two-phase approach to minimise CPU work:
#   Phase 1 — single pass over all UNIQUE val images: YOLO + CLIP (CPU-heavy)
#   Phase 2 — 14 task loops using only FiLM scoring from cache (GPU-only, fast)
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_all_tasks():
    print("\n" + "="*65)
    print("FiLM — EVALUATING ALL 14 TASKS — mAP@0.5")
    print("="*65)

    # ── Collect annotation files and all unique image paths ───────────
    ann_files        = {}
    id2file_per_task = {}
    all_img_paths    = {}

    for tid in TASK_NUMBERS:
        ann_file = os.path.join(ANNOTATIONS_DIR, f"task_{tid}_test.json")
        if not os.path.exists(ann_file):
            continue
        with open(ann_file) as f:
            raw = json.load(f)
        id2file               = {img['id']: img['file_name'] for img in raw['images']}
        ann_files[tid]        = ann_file
        id2file_per_task[tid] = id2file
        for fname in id2file.values():
            p = os.path.join(VAL_IMAGES_DIR, fname)
            if os.path.exists(p):
                all_img_paths[p] = True

    # ── Phase 1: YOLO + CLIP once per unique image ────────────────────
    unique_paths = list(all_img_paths.keys())
    print(f"\nPhase 1 — YOLO + CLIP cache: {len(unique_paths)} unique images ...")
    feat_cache = {}   # img_path → {'boxes','confs','classes','names','clip_feats'} | None

    for img_path in tqdm(unique_paths, desc="YOLO+CLIP", leave=True):
        try:
            img_pil = Image.open(img_path).convert("RGB")
        except:
            continue
        res     = yolo_model(img_pil, conf=CONF_THRESH, verbose=False)
        boxes   = res[0].boxes.xyxy.cpu().numpy().tolist()
        confs   = res[0].boxes.conf.cpu().numpy().tolist()
        classes = res[0].boxes.cls.cpu().numpy().tolist()
        names   = res[0].names
        if not boxes:
            feat_cache[img_path] = None
            continue
        feat_cache[img_path] = {
            'boxes':      boxes,
            'confs':      confs,
            'classes':    classes,
            'names':      names,
            'clip_feats': get_clip_image_feats(img_pil, boxes),  # [N,512] on CPU
        }

    n_cached = sum(1 for v in feat_cache.values() if v is not None)
    print(f"  {n_cached}/{len(unique_paths)} images have detections.\n")

    # ── Phase 2: FiLM scoring per task (GPU only, no image I/O) ──────
    all_ap5     = []
    results_tbl = []

    for tid in TASK_NUMBERS:
        if tid not in ann_files:
            print(f"Task {tid}: annotation file not found"); continue

        gt_dict = build_gt_coco(ann_files[tid])
        gt_tmp  = os.path.join(OUTPUT_DIR, f"gt_task_{tid}.json")
        with open(gt_tmp, "w") as f:
            json.dump(gt_dict, f)
        with redirect_stdout(io.StringIO()):
            coco_gt = COCO(gt_tmp)

        id2file    = id2file_per_task[tid]
        img_ids    = coco_gt.getImgIds()
        text_feat  = task_text_features[tid].to(DEVICE)
        detections = []

        for img_id in img_ids:
            fname    = id2file.get(img_id)
            if not fname: continue
            img_path = os.path.join(VAL_IMAGES_DIR, fname)
            cached   = feat_cache.get(img_path)
            if not cached: continue

            with torch.no_grad():
                img_feats = cached['clip_feats'].to(DEVICE)
                confs_t   = torch.tensor(cached['confs'], dtype=torch.float32, device=DEVICE)
                logits    = film(img_feats, text_feat, confs_t)
                scores    = torch.sigmoid(logits).cpu().numpy()

            final_scores = np.array(cached['confs']) * scores
            ranked = sorted(zip(cached['boxes'], final_scores, cached['classes']),
                            key=lambda x: x[1], reverse=True)

            for box, score, _ in ranked:
                x1, y1, x2, y2 = box
                detections.append({
                    "image_id":    img_id,
                    "category_id": 1,
                    "bbox":        [x1, y1, x2-x1, y2-y1],
                    "score":       float(score),
                })

        if not detections:
            print(f"  Task {tid}: no detections"); all_ap5.append(0.0); continue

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
            ap5 = float(coco_eval.stats[1])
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

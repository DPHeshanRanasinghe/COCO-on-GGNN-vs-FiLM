# User Guide — Task-Aware Object Detection

Given an image and a natural-language task description, this system selects the most suitable object in the scene.

**Pipeline:** YOLOv8n (detector) → MobileCLIP-S1 (vision-language encoder) → FiLM (task reasoner)

---

## Project Structure

```
COCO-on-GGNN-vs-FiLM/
├── models/
│   ├── film.py          # FiLMScorer model class
│   └── ggnn.py          # GGNNNode model class
├── weights/
│   ├── film_final.pth   # trained FiLM weights  ← required for inference
│   └── ggnn_final.pth   # trained GGNN weights  ← optional
├── results/
│   ├── results_film.json # per-task mAP@0.5 for FiLM
│   └── results_ggnn.json # per-task mAP@0.5 for GGNN
├── training/            # Kaggle training scripts (not needed for local inference)
│   ├── film_train.py
│   ├── film_test.py
│   ├── ggnn_train.py
│   └── ggnn_test.py
├── test_images/         # put your own images here
├── inference.py         # Python API  (TaskAwareDetector class)
├── local_test.py        # CLI benchmark with timing breakdown
├── demo.ipynb           # interactive notebook
├── report.md            # two-page technical report
└── README.md
```

---

## 1. Installation

```bash
pip install torch torchvision open-clip-torch ultralytics pillow matplotlib
```

YOLOv8n weights (`yolov8n.pt`) are downloaded automatically on first run.  
MobileCLIP-S1 weights (~85 MB) are downloaded automatically by `open_clip`.

---

## 2. Get Trained Weights

`weights/film_final.pth` must be present for inference to work.

**Option A — pre-trained weights:**  
Download from the project release page and place in `weights/`.

**Option B — train from scratch on Kaggle:**  
See [Training from Scratch](#5-training-from-scratch) below.

---

## 3. Interactive Notebook

Open `demo.ipynb` in Jupyter or VS Code.

```bash
jupyter notebook demo.ipynb
```

Edit the two variables at the top of the configuration cell:

```python
IMAGE_PATH = "test_images/1.jpg"   # path to any image
QUERY      = "serve wine"          # any natural-language task
```

The notebook then walks through:
- Loading models
- Running inference and visualising the result
- Trying multiple queries on the same image
- Batch inference over a folder
- Comparing FiLM vs. GGNN side-by-side

---

## 4. Python API

Import `TaskAwareDetector` from `inference.py` in your own scripts.

### Quick start

```python
from inference import TaskAwareDetector

det = TaskAwareDetector()   # loads FiLM by default
img, preds = det.visualize("photo.jpg", "serve wine", out_path="out.jpg")
```

### `TaskAwareDetector(model_type, weights_path, conf_thresh, max_crops, device)`

| Parameter | Default | Description |
|---|---|---|
| `model_type` | `"film"` | `"film"` or `"ggnn"` |
| `weights_path` | auto | path to `.pth` file; defaults to `weights/film_final.pth` |
| `conf_thresh` | `0.2` | YOLO detection confidence threshold |
| `max_crops` | `0` | max objects sent to MobileCLIP; `0` = no cap; `5` ≈ 2× faster |
| `device` | auto | `torch.device`; CUDA if available, else CPU |

### `.predict(image, query)` → `list`

```python
preds = det.predict("photo.jpg", "pour sugar")
# returns: [(box_xyxy, score, class_name), ...]  sorted descending by score

best_box, best_score, best_class = preds[0]
x1, y1, x2, y2 = best_box   # pixel coordinates
```

`query` accepts:
- A free-text string: `"find something to sit on"`
- An integer task ID 1–14: `det.predict(img, 2)`

### `.visualize(image, query, out_path, top_k)` → `(PIL.Image, list)`

Runs `.predict()` and draws ranked bounding boxes on the image.

```python
annotated, preds = det.visualize("kitchen.jpg", "smear butter", out_path="result.jpg")
```

### Example: process a folder

```python
import os
from inference import TaskAwareDetector

det    = TaskAwareDetector(max_crops=5)   # cap at 5 crops for speed
folder = "test_images"
query  = "water a plant"

for fname in os.listdir(folder):
    if not fname.lower().endswith((".jpg", ".png")):
        continue
    path = os.path.join(folder, fname)
    annotated, preds = det.visualize(path, query, out_path=f"out_{fname}")
    if preds:
        print(f"{fname}: {preds[0][2]}  (score {preds[0][1]:.3f})")
```

---

## 4b. Built-in Tasks

| ID | Task |
|:---:|---|
| 1 | Step on something to reach the top of a shelf |
| 2 | Sit comfortably |
| 3 | Place flowers in something |
| 4 | Get potatoes out of fire |
| 5 | Water a plant |
| 6 | Get lemon out of tea |
| 7 | Dig a hole |
| 8 | Open a bottle of beer |
| 9 | Open a parcel |
| 10 | Serve wine |
| 11 | Pour sugar |
| 12 | Smear butter |
| 13 | Extinguish fire |
| 14 | Pound a carpet |

These match the COCO-Tasks training distribution. Free-text queries work too — they are encoded on the fly by MobileCLIP's text encoder.

---

## 5. CLI Benchmark (`local_test.py`)

Use `local_test.py` to time each pipeline stage and benchmark CPU throughput.

```bash
# FP32 baseline, task 10 (serve wine), all images in test_images/
python local_test.py

# Change task
python local_test.py --task 2

# Run all 14 tasks
python local_test.py --task all

# Limit MobileCLIP to top-5 crops (~2× speedup)
python local_test.py --max_crops 5

# Apply confidence pre-filter before MobileCLIP (~1.65× speedup)
python local_test.py --clip_conf 0.35

# Both combined (~2.4× speedup)
python local_test.py --max_crops 5 --clip_conf 0.35

# Use INT8 quantized MobileCLIP (first run exports and quantizes; cached after)
python local_test.py --clip int8

# Single image
python local_test.py --image photo.jpg --task 5

# More timed runs for stable averages
python local_test.py --runs 10
```

Output includes a per-stage timing table:

```
  Stage                  Mean (ms)    %
  ------------------------------------------
  YOLO detection             29.00    5%
  MobileCLIP image          620.00   95%
  MobileCLIP text             0.80    0%
  FiLM reasoning              0.40    0%
  ------------------------------------------
  TOTAL                     650.20
  FPS                           1.5
```

---

## 6. Training from Scratch (Kaggle)

The training scripts in `training/` are designed to run on Kaggle with a T4 GPU and the COCO 2014 dataset.

**Datasets needed on Kaggle:**
- `yashfinulhoque/coco-dataset-2014` — COCO 2014 train2014 + val2014 images
- `dpheshanranasinghe/coco-tasks-annotations` — COCO-Tasks annotation JSONs

**To train FiLM:**
1. Upload `training/film_train.py` to a Kaggle notebook
2. Run — trains 3 epochs, saves `film_final.pth` to `/kaggle/working/`
3. Download `film_final.pth` and place it in `weights/`

**To train GGNN:**
1. Same flow with `training/ggnn_train.py`
2. Download `ggnn_final.pth` to `weights/`

**To evaluate:**
- `training/film_test.py` — computes mAP@0.5 on all 14 tasks, prints a results table
- `training/ggnn_test.py` — same for GGNN

---

## 7. Troubleshooting

**`FileNotFoundError: weights/film_final.pth`**  
The weights file is missing. Download from the release page or train from scratch (see Section 5).

**YOLO returns no detections**  
Lower the confidence threshold: `TaskAwareDetector(conf_thresh=0.1)`.  
Check that the image is a natural scene — extremely small or blurry images may yield no boxes.

**Out of memory on GPU**  
Set `max_crops=5` to limit the number of crops MobileCLIP processes per image.  
Or force CPU: `TaskAwareDetector(device=torch.device("cpu"))`.

**Slow on CPU**  
Use `max_crops=5` and `conf_thresh=0.35` (2.4× speedup with no retraining).  
See `local_test.py --help` for all benchmark options.

**MobileCLIP download fails**  
`open_clip` downloads from HuggingFace on first use. If the network is restricted, download the checkpoint manually and pass the local path to `open_clip.create_model_and_transforms`.

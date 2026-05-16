# Task-Aware Object Detection — FiLM Pipeline
### YOLOv8n + MobileCLIP2-S0 + FiLM

Given an image and a natural language task description (e.g. *"serve wine"*), the system identifies the most suitable object in the scene for that task.

This extends the reference paper *"What Object Should I Use? — Task Driven Object Detection"* (Sawatzky et al., CVPR 2019) by replacing the heavy ResNet101 + GGNN pipeline with a lightweight, language-aware FiLM architecture.

---

## Repository Structure

```
FiLM/
├── setup.py          # Environment + dataset setup (run once per session)
├── train.py          # Training — FiLM on COCO-Tasks GT annotations
├── test.py           # Evaluation — mAP@0.5 on all 14 tasks
├── Notebook.ipynb    # Kaggle notebook (setup → train → eval → visualize)
└── Outputs/          # Saved checkpoints and evaluation results
```

---

## Dataset

| Dataset | Description |
|---------|-------------|
| COCO 2014 train2014 | Training images (~83K images) |
| COCO 2014 val2014 | Evaluation images (~41K images) |
| COCO-Tasks Annotations | 14 task annotation files × train + test splits |

**Annotation format:**
- `category_id = 1` → preferred object for the task
- `category_id = 0` → non-preferred object
- `bbox = [x, y, w, h]` (COCO xywh format)

**14 Tasks:**

| ID | Task |
|----|------|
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

---

## Pipeline

```
Image ──► YOLOv8n ──► detected boxes + confidences
                            │
              crop each box from image
                            │
         MobileCLIP2-S0 Image Encoder → [N × 512]
                            │
Task text ──► MobileCLIP2-S0 Text Encoder → [512]
                            │
                     FiLM Module
              γ(text) ⊙ img_feats + β(text)
                            │
              Scorer MLP → suitability score [N]
                            │
                 Best box → output
```

**Training uses GT boxes** (no YOLO needed — annotations provide exact box coordinates).  
**Evaluation uses YOLO** to detect candidate boxes on unseen images, then scores them with FiLM.

---

## FiLM Architecture

```
text_embedding [512]
      │
FiLM Generator (MLP)
      │
γ [512],  β [512]
      │
image_features [N, 512] ──► γ ⊙ img_feats + β ──► modulated [N, 512]
                                                           │
                                               Scorer MLP → scores [N]
```

- **FiLM Generator:** `Linear(512→256) → ReLU → Linear(256→512)` (separate for γ and β)
- **Scorer:** `Linear(512→256) → ReLU → Linear(256→128) → ReLU → Linear(128→1) → Sigmoid`
- **Parameters:** 690,177 (FiLM only) | 85.66M total (including MobileCLIP)

MobileCLIP is **frozen** during training — only the FiLM module is updated.

---

## Results — mAP@0.5

| Task | Task Description | Paper (GGNN) | Ours (FiLM) |
|------|-----------------|:---:|:---:|
| 1 | Step on something | 0.3439 | 0.3215 |
| 2 | Sit comfortably | 0.2765 | 0.3125 |
| 3 | Place flowers | 0.3572 | 0.3689 |
| 4 | Get potatoes out of fire | 0.3648 | 0.3475 |
| 5 | Water a plant | 0.3702 | 0.4021 |
| 6 | Get lemon out of tea | 0.1535 | 0.1332 |
| 7 | Dig a hole | 0.4275 | 0.3870 |
| 8 | Open a bottle of beer | 0.1212 | 0.1402 |
| 9 | Open a parcel | 0.1850 | 0.1593 |
| 10 | Serve wine | 0.3765 | 0.4039 |
| 11 | Pour sugar | 0.1910 | 0.1994 |
| 12 | Smear butter | 0.2552 | 0.2140 |
| 13 | Extinguish fire | 0.3664 | 0.4221 |
| 14 | Pound a carpet | 0.3972 | 0.4100 |
| **mean** | | **0.3061** | **0.3015** |

FiLM reaches **98.5% of the paper's mAP** using a lighter backbone, fewer parameters, and free-text task input instead of fixed task IDs.

---

## Key Differences from the Reference Paper

| Aspect | Reference Paper | This Work |
|--------|----------------|-----------|
| Detector | Faster R-CNN | **YOLOv8n** |
| Visual backbone | ResNet-101 (44.5M params) | **MobileCLIP2-S0** (language-aware) |
| Task input | Fixed integer ID (1–14) | **Free text** (any prompt) |
| Reasoning | GGNN | **FiLM** (single forward pass) |
| Language understanding | None | **MobileCLIP text encoder** |

---

## Kaggle Setup

### Step 1 — Add Required Datasets

In your Kaggle notebook, add:
- `sasithinduwara/coco-tasks-annotations` (task annotation JSON files)
- COCO 2014 train images dataset
- COCO 2014 val images dataset
- *(For evaluation only)* Your training notebook output containing `film_final.pth`

### Step 2 — Run Setup

```python
%run setup.py
```

Installs pinned packages (`torch==2.3.1`, `open-clip-torch`, `ultralytics`, `pycocotools`), downloads annotations if missing, and verifies all dataset paths. Safe to re-run.

### Step 3 — Train

```python
%run train.py
```

Trains FiLM for 3 epochs on COCO-Tasks training annotations.  
**~3 hours on Kaggle T4 GPU.** Saves checkpoints to `/kaggle/working/checkpoints_film_mclip2s0/`.

### Step 4 — Evaluate

```python
%run test.py
```

Detects objects with YOLOv8n, scores them with FiLM, and computes mAP@0.5 across all 14 tasks.  
Loads `film_final.pth` automatically from `/kaggle/working` or `/kaggle/input`.

### Single Image Demo (after running test.py)

```python
demo("/path/to/image.jpg", "serve wine")
demo("/path/to/kitchen.jpg", "pour sugar")
```

---

## Training Details

| Setting | Value |
|---------|-------|
| Epochs | 3 |
| Optimizer | Adam, lr=1e-3 |
| Loss | Binary Cross Entropy |
| MobileCLIP | Frozen |
| CLIP dim | 512 |
| FiLM hidden dim | 256 |
| Training samples | 25,561 |
| Device | CUDA (Kaggle T4 GPU) |

---

## Inference Profiling (Kaggle T4, N=10 objects)

| Component | Latency | % of total |
|-----------|--------:|----------:|
| YOLOv8n Detection | 14.95 ms | 14% |
| MobileCLIP Image Encoder | 75.29 ms | **72%** ← bottleneck |
| MobileCLIP Text Encoder | 12.25 ms | 12% |
| FiLM (gen + modulate + score) | 1.47 ms | 1% |
| **Total** | **103.95 ms** | **9.6 FPS** |

---

## Reference

```
Sawatzky J., Souri Y., Grund C., Gall J.
"What Object Should I Use? - Task Driven Object Detection"
CVPR 2019. arXiv:1904.03000
```

---

## Authors

Electronic and Telecommunication Engineering  
University of Moratuwa — Semester 4, 2026

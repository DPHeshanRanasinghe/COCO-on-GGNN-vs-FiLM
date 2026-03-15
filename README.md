# Task-Aware Object Detection
### YOLOv8n + MobileCLIP + GGNN / FiLM

A novel **task-aware object detection pipeline** built on the COCO-Tasks dataset. Given an image and a natural language task description (e.g. *"serve wine"*), the system identifies and highlights the most suitable object in the scene for that task.

This work extends the reference paper *"What Object Should I Use? — Task Driven Object Detection"* (Sawatzky et al., 2019) by replacing the heavy ResNet101 + fixed-task GGNN pipeline with a lightweight, language-aware architecture suitable for edge deployment.

---

## Repository Structure

```
├── GGNN/
│   ├── train.py          # Training script — YOLOv8n + MobileCLIP + GGNN
│   ├── test.py           # Evaluation script — mAP@0.5 on all 14 tasks
│   └── Notebook.ipynb    # Kaggle notebook with full run
│
├── FiLM/
│   ├── train.py          # Training script — YOLOv8n + MobileCLIP + FiLM
│   ├── test.py           # Evaluation script — mAP@0.5 on all 14 tasks
│   ├── Notebook.ipynb    # Kaggle notebook with full run
│   └── Outputs/
│       └── task_visualizations.png   # Detection results on all 14 tasks
│
└── README.md
```

---

## Dataset

| Dataset | Description |
|---------|-------------|
| COCO 2014 (train2014, val2014) | Base images — ~330K images, 80 categories |
| COCO-Tasks Annotations | 14 task-specific annotation files (train + test per task) |

**Annotation format:**
- `category_id = 1` → preferred object for the task
- `category_id = 0` → non-preferred object
- `bbox = [x, y, w, h]` (COCO xywh format)

**14 Tasks defined in the dataset:**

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

## Pipeline Overview

Both GGNN and FiLM variants share the same first two stages and differ only in the reasoning module:

```
┌─────────────────────────────────────────────────────┐
│                  SHARED PIPELINE                    │
│                                                     │
│  Image ──► YOLOv8n ──► Detected object boxes        │
│                              │                      │
│                    Crop each object                 │
│                              │                      │
│               MobileCLIP Image Encoder              │
│               image features [N × 512]              │
│                              │                      │
│  Task Text ──► MobileCLIP Text Encoder              │
│                text embedding [512]                 │
│                                                     │
└──────────────────────┬──────────────────────────────┘
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
   ┌─────────────┐           ┌─────────────┐
   │    GGNN     │           │    FiLM     │
   │  (graph     │           │  (feature   │
   │  reasoning) │           │  modulation)│
   └──────┬──────┘           └──────┬──────┘
          │                         │
          └────────────┬────────────┘
                       ▼
            Suitability score per object
                       │
            Best object → Bounding box
```

---

## GGNN Architecture

**Gated Graph Neural Network** — reasons about all objects in the scene collectively. Each object is a graph node; information flows between all nodes through GRU-based message passing.

```
Input: fused features [N, 1024]  (image_feat ‖ text_feat per object)
       detection confidences [N]

Step 1 — Init projection:
    h⁰ = ReLU(Linear(1024 → 256))        [N, 256]

Step 2 — Message passing (T=3 iterations):
    For each step t:
        weighted = h^t × det_conf         [N, 256]
        agg      = Linear(Σ weighted - self_weighted)
        h^(t+1) = GRUCell(agg, h^t)

Step 3 — Output:
    scores = Sigmoid(MLP([h⁰ ‖ h^T]))    [N]
```

**Key property:** GGNN explicitly models *scene context* — the score of each object depends on what other objects are present. If both a wine glass and a cup are detected, GGNN learns to prefer the wine glass for "serve wine."

**Parameters:** ~854,529

---

## FiLM Architecture

**Feature-wise Linear Modulation** — conditions image features on the task text using learned scale (γ) and shift (β) parameters. No graph, no iterations — a single forward pass.

```
Input: image features [N, 512]
       text embedding [512]
       detection confidences [N]

Step 1 — FiLM Generator (text → γ, β):
    γ = Linear(512→256) → ReLU → Linear(256→512)
    β = Linear(512→256) → ReLU → Linear(256→512)

Step 2 — Feature Modulation:
    modulated = γ ⊙ image_features + β    [N, 512]
    modulated = modulated × det_conf       (confidence weighting)

Step 3 — Scoring MLP:
    scores = Sigmoid(Linear → ReLU → Linear → ReLU → Linear)  [N]
```

**Key property:** FiLM leverages MobileCLIP's pre-trained vision-language alignment. The γ and β parameters directly warp the visual feature space towards the task semantics — no task-specific training data needed for language understanding.

**Parameters:** ~690,177

---

## Key Differences from Reference Paper

| Aspect | Reference Paper | This Work |
|--------|----------------|-----------|
| Detector | Faster R-CNN | **YOLOv8n** (faster, lighter) |
| Visual backbone | ResNet-101 (44.5M params) | **MobileCLIP-S1** (language-aware) |
| Task input | Fixed integer ID (1–14) | **Free text sentence** (any prompt) |
| Reasoning | GGNN (ResNet features only) | **GGNN / FiLM** (vision + language fused) |
| Language understanding | None | **MobileCLIP text encoder** |
| Edge compatibility | ❌ Heavy | ✅ Lightweight |

---

## Results

### mAP@0.5 — All 14 Tasks

| Task | Task Description | Paper GGNN | Our GGNN | Our FiLM |
|------|-----------------|-----------|---------|---------|
| 1 | Step on something | 0.3439 | 0.3099 | 0.3215 |
| 2 | Sit comfortably | 0.2765 | 0.3128 | 0.3125 |
| 3 | Place flowers | 0.3572 | 0.3197 | 0.3689 |
| 4 | Get potatoes out of fire | 0.3648 | 0.3209 | 0.3475 |
| 5 | Water a plant | 0.3702 | 0.3723 | 0.4021 |
| 6 | Get lemon out of tea | 0.1535 | 0.1125 | 0.1332 |
| 7 | Dig a hole | 0.4275 | 0.3841 | 0.3870 |
| 8 | Open a bottle of beer | 0.1212 | 0.0644 | 0.1402 |
| 9 | Open a parcel | 0.1850 | 0.1052 | 0.1593 |
| 10 | Serve wine | 0.3765 | 0.3553 | 0.4039 |
| 11 | Pour sugar | 0.1910 | 0.1919 | 0.1994 |
| 12 | Smear butter | 0.2552 | 0.1149 | 0.2140 |
| 13 | Extinguish fire | 0.3664 | 0.3848 | 0.4221 |
| 14 | Pound a carpet | 0.3972 | 0.4026 | 0.4100 |
| **mean** | | **0.3061** | **0.2680** | **0.3015** |

### Key Observations

- **FiLM outperforms GGNN in 13 out of 14 tasks**
- **FiLM achieves 0.3015 mean ap@0.5 — within 0.5% of the original paper's 0.3061**
- FiLM does this with **fewer parameters** (690K vs 854K) and **no iterative computation**
- Both models use **free text input** instead of fixed task IDs — a capability the original paper does not have

### Why FiLM Wins Here

The original paper's GGNN used ResNet101 features with no language understanding. Our FiLM leverages MobileCLIP's pre-trained vision-language alignment — the γ and β modulation is extremely effective because CLIP already encodes semantic relationships between task descriptions and visual concepts, reducing the burden on the task-specific reasoning module.

---

## Model Comparison

| Property | Our GGNN | Our FiLM |
|----------|---------|---------|
| mean ap@0.5 | 0.2680 | **0.3015** |
| Reasoning parameters | 854,529 | **690,177** |
| Total parameters | 85.82M | **85.66M** |
| Total latency (GPU) | 100.08 ms | 103.95 ms |
| FPS (GPU) | 10.0 | 9.6 |
| Reasoning latency | 2.28 ms | **1.47 ms** |
| Iterations at inference | 3 (GRU steps) | **1** (single pass) |
| Scene context | ✅ Explicit (graph) | ✅ Implicit (via CLIP) |
| FPGA friendliness | ⚠️ GRU state machine | ✅ Pure GEMM + element-wise |
| Free text input | ✅ | ✅ |
| GPU memory peak | 813.6 MB | 813.8 MB |

---

## Inference Profiling (Kaggle T4 GPU, N=10 objects)

### Latency Breakdown

| Component | GGNN Mean (ms) | FiLM Mean (ms) | Winner |
|-----------|---------------|---------------|--------|
| YOLOv8n Detection | 14.33 | 14.95 | ≈ Tie |
| MobileCLIP Image Encoder | 70.98 | 75.29 | ≈ Tie |
| MobileCLIP Text Encoder | 12.49 | 12.25 | ≈ Tie |
| Reasoning (GGNN/FiLM) | **2.28** | **1.47** | ✅ FiLM (35% faster) |
| **TOTAL** | **100.08 ms** | **103.95 ms** | ≈ Tie |
| **FPS** | **10.0** | **9.6** | ≈ Tie |

### Parameter Count

| Component | GGNN | FiLM |
|-----------|------|------|
| MobileCLIP (shared) | 84.97M | 84.97M |
| Reasoning module | 0.85M | **0.69M** |
| **Total** | **85.82M** | **85.66M** |
| Reasoning size (MB) | 3.26 MB | **2.63 MB** |

### GPU Memory During Inference

| Metric | GGNN | FiLM |
|--------|------|------|
| Before forward | 691.1 MB | 691.3 MB |
| Peak | 813.6 MB | 813.8 MB |
| Activations | 122.5 MB | 122.5 MB |

### Key Insight from Profiling

```
MobileCLIP Image Encoder = BOTTLENECK (≈71% of total latency)
YOLOv8n                  = 14%
Reasoning (GGNN or FiLM) = only 1-2%

→ Accelerating MobileCLIP on FPGA gives the biggest speedup
→ FiLM's simpler reasoning is a bonus — 35% faster than GGNN
→ Both pipelines have near-identical total latency on GPU
```

**FPGA acceleration target:**

| Priority | Component | Current latency | Strategy |
|----------|-----------|----------------|----------|
| 1 (highest) | MobileCLIP (72%) | ~75 ms | INT8 Systolic Array |
| 2 | YOLOv8n (14%) | ~15 ms | INT8 Systolic Array |
| 3 | FiLM reasoning (1.5%) | ~1.5 ms | Already fast, trivial GEMM |

Expected combined speedup on FPGA: **~7-10x** → target latency ~10-15 ms

---

## Qualitative Results

The `FiLM/Outputs/task_visualizations.png` shows detection results for all 14 tasks:

- 🟩 **Green solid box** — Ground truth preferred object
- 🔵 **Cyan dashed box** — FiLM top-1 prediction

Notable successes include task 10 (serve wine), task 13 (extinguish fire), and task 14 (pound a carpet). Failures are primarily in tasks requiring very specific object categories (task 8: beer bottle, task 9: parcel tools) where the upstream YOLOv8n detector misses the target.

---

## Kaggle Setup

### Prerequisites

```python
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
!pip install boltons pycocotools open-clip-torch ultralytics -q
```

### Required Datasets (Kaggle Inputs)

```
/kaggle/input/datasets/yashfinulhoque/coco-dataset-2014/train2014/train2014/
/kaggle/input/datasets/yashfinulhoque/coco-dataset-2014/val2014/val2014/
/kaggle/input/datasets/dpheshanranasinghe/coco-tasks-annotations/
```

### Run GGNN

```python
# Train
%run GGNN/train.py

# Test — prints mAP@0.5 for all 14 tasks
%run GGNN/test.py
```

### Run FiLM

```python
# Train
%run FiLM/train.py

# Test — prints mAP@0.5 for all 14 tasks
%run FiLM/test.py
```

### Single Image Demo (Free Text)

```python
# After running test.py, models are in memory
from FiLM.test import demo

demo("/path/to/image.jpg", "serve wine")
demo("/path/to/kitchen.jpg", "pour sugar")
demo("/path/to/room.jpg", "sit comfortably")
```

---

## Training Details

| Setting | Value |
|---------|-------|
| Epochs | 3 |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| MobileCLIP | MobileCLIP-S1 (frozen) |
| CLIP dim | 512 |
| GGNN hidden dim | 256 |
| FiLM hidden dim | 256 |
| GGNN steps T | 3 |
| Loss | Binary Cross Entropy |
| Training samples | 25,561 (images with ≥1 preferred object) |
| Device | CUDA (Kaggle T4 GPU) |

**Training time (Kaggle T4 GPU):**
- GGNN: ~52 min/epoch → ~2.6 hrs total
- FiLM: ~55 min/epoch → ~2.75 hrs total

---

## Hardware Deployment (Proposed)

FiLM is the preferred candidate for FPGA deployment on the Genesys-2 board with VEGA processor because all operations reduce to GEMM:

```
YOLOv8n convolutions  ──► Systolic Array (INT8)
MobileCLIP encoders   ──► Systolic Array (INT8)
FiLM γ, β generators  ──► Systolic Array (tiny MLP)
FiLM modulation       ──► Element-wise multiply unit (trivial)
FiLM scorer MLP       ──► Systolic Array
```

This directly extends the seniors' Systolic Array Matrix Multiplication IP (originally built for Gemma LLM inference) to a multimodal vision-language pipeline.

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
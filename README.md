# Task-Aware Object Detection on COCO-Tasks

### Legacy FiLM and GGNN Architectures Reproduced Under a Controlled Train/Dev Protocol

This repository provides a reproducible, contract-verified benchmark of the legacy **FiLM** (`690,177` parameters) and **GGNN** (`854,529` parameters) task-conditioned scoring heads paired with a frozen **MobileCLIP-S1** (`datacompdr`) visual-text encoder and pinned **YOLOv8n** (`ultralytics==8.3.100`) proposals on **COCO-Tasks**.

> **Framing Note:** This is a controlled architectural reproduction under a leakage-free train/dev split, pinned dependencies, and verified `float32` feature caches — **not** an exact reproduction of earlier historical scores (which were trained on all `30,304` official training images and evaluated directly on official test without archived provenance). Single-factor FiLM research ablations (Variant B negative-pair retention and Variant C external-only confidence) are preserved separately on branch `research/film-ggnn-ablation-bc`.

---

## Supported Task Interface

This benchmark supports and evaluates **only the 14 COCO-Tasks benchmark prompts** (`supported_task_interface: "14_coco_tasks_benchmark_prompts_only"`), listed in [docs/PROTOCOL.md](docs/PROTOCOL.md):
1. *step on something to reach the top of a shelf*
2. *sit comfortably*
3. *place flowers in something*
4. *get potatoes out of fire*
5. *water a plant*
6. *get lemon out of tea*
7. *dig a hole*
8. *open a bottle of beer*
9. *open a parcel*
10. *serve wine*
11. *pour sugar*
12. *smear butter*
13. *extinguish fire*
14. *pound a carpet*

Although MobileCLIP accepts arbitrary text strings at the API level, **arbitrary free-form natural language instructions have NOT been validated** in this benchmark and no open-vocabulary generalization claims are made.

---

## Split Roles & Provenance

All controlled experiments use the deterministic image-ID-grouped 80/20 partition of the official COCO-Tasks training set ([manifests/grouped_split_seed42.json](manifests/grouped_split_seed42.json), `split_fingerprint=e5648f4c...`, `dataset_fingerprint=0f6f03f3...`):

| Split Role | Source Images | Unique Images | Task-Image Pairs | Purpose & Policy |
|---|---|---|---|---|
| **Fit** | COCO `train2014` | `24,243` | `40,434` declared (`20,445` positive) | Legacy heads train strictly on the `20,445` positive fit pairs (`retain_negative_pairs=false`). |
| **Dev** | COCO `train2014` | `6,061` | `9,966` (`5,116` pos / `4,826` neg-only / `24` ann-free) | Model comparison & best-epoch selection (`dev_detector_macro_ap50`); zero image-ID overlap with fit or official test. |
| **Official Test** | COCO `val2014` | `9,505` | `12,600` | Untouched during training/selection; locked for one-shot fixed-protocol evaluation ([manifests/official_test_protocol.json](manifests/official_test_protocol.json)). |

> **Important:** The verified Stage-3B checkpoints (`legacy_s1_film` and `legacy_s1_ggnn`) were trained on the **`24,243`-image fit subset** (`fit_subset_24243_images_not_full_official_train`), **not** on the full `30,304`-image official training set.

---

## Results

All results are strictly separated by evaluation split and provenance class. Full machine-readable dev evidence lives in [manifests/legacy_baseline_evidence.json](manifests/legacy_baseline_evidence.json).

### 1. Controlled Dev Results (Verified — Primary Comparison)

Matched-population (`positive_only_fit_pairs`), 3 epochs (`Adam`, `lr=1e-3`, `seed=42`), frozen `MobileCLIP-S1`/`datacompdr` (`746742d3...`), pinned `yolov8n.pt` (`f59b3d83...`, `ultralytics==8.3.100`, `conf=0.2, iou=0.7, imgsz=640, max_det=300`), `float32` parity-verified caches, `abstain_below = None` (zero threshold tuning). Both models selected **Epoch 3** on `dev_detector_macro_ap50`.

| Model | Params | Selected Epoch | Det AP@0.5 | Det AP_COCO | CondSel Acc | Top-1 Pos | Neg FSR (`abstain=None`) | GT-Box Dev AP@0.5 *(separate diagnostic)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`legacy_s1_film`** | `690,177` | 3 | **0.3086** | **0.2219** | 0.7668 | 0.5496 | 0.9909 | **0.5632** |
| **`legacy_s1_ggnn`** | `854,529` | 3 | 0.2745 | 0.1916 | **0.7837** | **0.5618** | 0.9909 | 0.5123 |
| *Max-IoU Oracle (diagnostic ref)* | — | — | *0.5262*\* | *0.3973*\* | *1.0000* | *0.7168*\*\* | *0.0000* | — |

- \* **Max-IoU Oracle AP is a diagnostic reference**, not a proven mathematical AP upper bound (COCO AP depends on global cross-image score ranking and PR-curve shaping).
- \*\* **`preferred_proposal_image_recall = 0.7168`** (oracle `top1_success_positive` with `conditional_selection_accuracy = 1.0`) is the relevant top-1 **selection ceiling** for the fixed YOLOv8n proposal set.
- **Controlled FiLM vs. GGNN delta (same training population):** FiLM leads GGNN on detector `AP@0.5` by **`+0.0341`** (`+0.0304` `AP_COCO`), winning 14/14 tasks on `AP@0.5`, while GGNN achieves higher conditional top-1 selection accuracy (`0.7837` vs `0.7668`) and `top1_success_positive` (`0.5618` vs `0.5496`); differences in cross-image score calibration versus within-image ranking are one possible explanation (a hypothesis, not an established cause). Convergence is not claimed from 3 epochs alone.

### 2. Official Test Results (Verified — Locked One-Shot Evaluation)

Evaluates the locked Stage-3B fit-trained Epoch-3 `best_dev.pt` checkpoints **once** on the untouched official COCO-Tasks test split (`9,505` COCO `val2014` images, `12,600` task-image pairs, `0` train/dev overlap) with zero retraining, zero test-based checkpoint selection, and zero threshold tuning (`abstain_below = None`), governed by [manifests/official_test_protocol.json](manifests/official_test_protocol.json). Full machine-readable official-test evidence, parity anchors (`parity_test_detector.json`, `max_abs_feature_diff = 0.0`, `max_abs_score_diff = 0.0`), and excluded external archive hashes live in [manifests/official_test_evidence.json](manifests/official_test_evidence.json).

> **Split Provenance Reminder:** Both evaluated checkpoints were trained strictly on the **`24,243`-image fit subset** (`fit_subset_24243_images_not_full_official_train`), **not** on the full `30,304`-image official training set, under pinned `MobileCLIP-S1`/`datacompdr` (`746742d3...`), pinned `yolov8n.pt` (`f59b3d83...`, `ultralytics==8.3.100`), `open-clip-torch==4.3.0`, `pycocotools==2.0.11`, and `float32` parity-verified test caches.

| Model | Locked Stage-3B `best_dev.pt` SHA-256 | Det AP@0.5 | Det AP_COCO | CondSel Acc | Top-1 Pos | Neg FSR (`abstain=None`) |
|---|---|---:|---:|---:|---:|---:|
| **`legacy_s1_film`** | `db625f023f69...1b970c1f0` | **0.2969** | **0.2115** | 0.7873 | 0.5631 | 0.9947 |
| **`legacy_s1_ggnn`** | `7e1f236bece2...cb893ec` | 0.2628 | 0.1814 | **0.8023** | **0.5738** | 0.9947 |
| *Max-IoU Oracle (diagnostic ref)* | — | *0.5122*\* | *0.3851*\* | *1.0000* | *0.7152*\*\* | *0.0000* |

- \* **Max-IoU Oracle AP (`0.5122` AP@0.5 / `0.3851` AP_COCO) is a diagnostic reference**, not a proven mathematical AP upper bound (COCO AP depends on global cross-image score ranking and PR-curve shaping).
- \*\* **`preferred_proposal_image_recall = 0.7152`** (`4,415 / 6,173` positive pairs, `conditional_selection_accuracy = 1.0`, `oracle_preferred_instance_recall = 0.5375`) is the relevant top-1 **selection ceiling** for the fixed YOLOv8n proposal set on official test.
- **Official-Test FiLM vs. GGNN delta (same fit-trained population):** FiLM leads GGNN on detector `AP@0.5` by **`+0.0341`** (`0.2969` vs `0.2628`, `+0.0301` `AP_COCO`), winning **13/14 tasks** on `AP@0.5` (GGNN leads Task 11 *pour sugar* by `+0.0006`), closely matching the controlled dev delta (`+0.0341` `AP@0.5`). GGNN again leads on within-image conditional selection accuracy (`0.8023` vs `0.7873`, `+0.0149`) and `top1_success_positive` (`0.5738` vs `0.5631`, `+0.0107`).

<details>
<summary><strong>Per-Task Official-Test Detector AP@0.5 & AP_COCO Breakdown (All 14 Tasks)</strong></summary>

| Task | COCO-Tasks Benchmark Prompt | FiLM AP@0.5 | GGNN AP@0.5 | Δ (GGNN − FiLM) | Oracle Ref AP@0.5\* | FiLM AP_COCO | GGNN AP_COCO |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | step on something to reach the top of a shelf | **0.3230** | 0.3019 | -0.0210 | *0.5384* | 0.2199 | 0.2017 |
| 2 | sit comfortably | **0.3263** | 0.3079 | -0.0184 | *0.4691* | 0.2240 | 0.2080 |
| 3 | place flowers in something | **0.3402** | 0.2989 | -0.0413 | *0.6027* | 0.2651 | 0.2283 |
| 4 | get potatoes out of fire | **0.3452** | 0.3305 | -0.0147 | *0.5233* | 0.2287 | 0.2128 |
| 5 | water a plant | **0.3888** | 0.3532 | -0.0355 | *0.6441* | 0.2965 | 0.2625 |
| 6 | get lemon out of tea | **0.1289** | 0.1125 | -0.0164 | *0.3460* | 0.0953 | 0.0776 |
| 7 | dig a hole | **0.3895** | 0.3680 | -0.0215 | *0.5451* | 0.2486 | 0.2307 |
| 8 | open a bottle of beer | **0.1249** | 0.0604 | -0.0645 | *0.5146* | 0.0937 | 0.0438 |
| 9 | open a parcel | **0.1571** | 0.0931 | -0.0639 | *0.3206* | 0.1154 | 0.0635 |
| 10 | serve wine | **0.3798** | 0.3499 | -0.0300 | *0.5283* | 0.2860 | 0.2554 |
| 11 | pour sugar | 0.1974 | **0.1980** | +0.0006 | *0.4597* | 0.1421 | 0.1381 |
| 12 | smear butter | **0.2159** | 0.1733 | -0.0426 | *0.3963* | 0.1633 | 0.1250 |
| 13 | extinguish fire | **0.4235** | 0.3315 | -0.0920 | *0.7137* | 0.3226 | 0.2466 |
| 14 | pound a carpet | **0.4163** | 0.3994 | -0.0169 | *0.5683* | 0.2604 | 0.2458 |
| **Mean** | **14-Task Macro Average** | **0.2969** | **0.2628** | **-0.0341** | ***0.5122*** | **0.2115** | **0.1814** |

</details>

### 3. Historical Reported Scores (Separately Labelled — Not Directly Comparable)

Retained historical JSON outputs from `main` (`8879d26`, recorded in [manifests/historical_artifacts.json](manifests/historical_artifacts.json)):

| Source | Reported Mean AP@0.5 | Evaluation Split & Provenance Status |
|---|---:|---|
| [FiLM/Outputs/results_film.json](FiLM/Outputs/results_film.json) | `0.3015` | Historical reported (`unverified` checkpoint-to-prediction linkage; trained on full `30,304` train images, evaluated on official test). |
| [GGNN/Outputs/results_v2.json](GGNN/Outputs/results_v2.json) | `0.2680` | Historical reported (`unverified` checkpoint-to-prediction linkage; trained on full `30,304` train images, evaluated on official test). |

**Why these are not directly comparable to Table 1:** (a) trained on the full `30,304`-image official training set rather than the `24,243`-image fit subset, (b) evaluated on official test (`val2014`) rather than the `6,061`-image dev split, (c) run with unpinned dependencies and unpinned detector weights, and (d) original notebooks invoked external script paths without archived prediction JSONs or run manifests. Several material implementation issues observed in the historical scripts are documented in [docs/PROTOCOL.md](docs/PROTOCOL.md) (without implying that they necessarily caused or distorted those historical scores).

**Corrected Sawatzky et al. (CVPR 2019) Reference Paper Baselines:** The legacy `main` README printed an internally inconsistent `"Paper GGNN"` column whose 14 entries averaged `0.2990`, not the printed `0.3061`. Direct verification of Sawatzky et al. (CVPR 2019) confirms the published 3-seed mean AP@0.5 rows are:
- **Table 2 (`proposed + fusion`, AP@0.5):** Faster R-CNN **`0.326`**, YOLOv2 **`0.332`**, GT boxes **`0.742`**.
- **Table 3 (`proposed` without fusion, AP@0.5):** Faster R-CNN **`0.318`**, GT boxes **`0.771`**.

---

## Compact Qualitative Gallery (Verified Official Test)

Deterministic 5-example subset from the verified **14-task official-test gallery** ([docs/GALLERY.md](docs/GALLERY.md), [docs/gallery/gallery_manifest.json](docs/gallery/gallery_manifest.json)), rendered directly from actual COCO `val2014` JPEGs and saved official-test predictions (`generated_from_saved_predictions_only: true`, `do_not_tune_on_gallery: true`, `unavailable_categories: []`).

**Visual Legend:** **Green solid** = GT preferred (`category_id == 1`); **Thick (`5 px`) solid cyan** = Top-1 hit (`IoU >= 0.5`); **Thick (`5 px`) solid orange-red** = Top-1 miss or negative false selection (`abstain_below = None`); **Thin (`2 px`) dashed amber** = runner-up proposals (`#2`, `#3`). Every label separates the final task-conditioned score (`score = det * suit`) from upstream YOLOv8n detector confidence (`det`).

**Task 1 ("step on something to reach the top of a shelf") — `both_hit`** (`image_id=262347`, GT preferred=`1`)

![Task 1 both_hit image 262347](docs/gallery/t01_img000000262347_both_hit.png)

- FiLM: **HIT** (`score=0.826`, `det=0.876`, `suit=0.943`, `IoU=0.967`) | GGNN: **HIT** (`score=0.876`, `det=0.876`, `suit=1.000`, `IoU=0.967`)

**Task 12 ("smear butter") — `film_only_hit`** (`image_id=208649`, GT preferred=`2`)

![Task 12 film_only_hit image 208649](docs/gallery/t12_img000000208649_film_only_hit.png)

- FiLM: **HIT** (`score=0.675`, `det=0.862`, `suit=0.783`, `IoU=0.841`) | GGNN: **MISS** (`score=0.114`, `det=0.480`, `suit=0.238`, `IoU=0.000`)

**Task 13 ("extinguish fire") — `ggnn_only_hit`** (`image_id=498100`, GT preferred=`1`)

![Task 13 ggnn_only_hit image 498100](docs/gallery/t13_img000000498100_ggnn_only_hit.png)

- FiLM: **MISS** (`score=0.247`, `det=0.424`, `suit=0.582`, `IoU=0.084`) | GGNN: **HIT** (`score=0.536`, `det=0.910`, `suit=0.589`, `IoU=0.926`)

**Task 4 ("get potatoes out of fire") — `both_miss`** (`image_id=529670`, GT preferred=`1`)

![Task 4 both_miss image 529670](docs/gallery/t04_img000000529670_both_miss.png)

- FiLM: **MISS** (`score=0.952`, `det=0.953`, `suit=1.000`, `IoU=0.000`) | GGNN: **MISS** (`score=0.942`, `det=0.953`, `suit=0.989`, `IoU=0.000`)

**Task 10 ("serve wine") — `negative_pair`** (`image_id=218988`, GT preferred=`0`)

![Task 10 negative_pair image 218988](docs/gallery/t10_img000000218988_negative_pair.png)

- FiLM: **FP** (`score=0.000`, `det=0.954`, `suit=0.000`) | GGNN: **FP** (`score=0.950`, `det=0.954`, `suit=0.996`)

See [docs/GALLERY.md](docs/GALLERY.md) for all **14 tasks**, full provenance hashes, and category coverage (`both_hit: 3`, `film_only_hit: 3`, `ggnn_only_hit: 3`, `both_miss: 3`, `negative_pair: 2`; `unavailable_categories: []`). *Qualitative overlays use COCO 2014 (`val2014`) and COCO-Tasks (CVPR 2019) annotations strictly for post-hoc inspection (`do_not_tune_on_gallery: true`).*

---

## Repository Layout

```text
├── configs/
│   ├── cvpr2019_lfs_manifest.json        # Official COCO-Tasks CVPR 2019 SHA-256 manifest
│   ├── legacy_s1_film.json               # Legacy FiLM head contract (690,177 params)
│   └── legacy_s1_ggnn.json               # Legacy GGNN head contract (854,529 params)
├── docs/
│   ├── PROTOCOL.md                       # Complete protocol, equations, pins & historical audit
│   ├── GALLERY.md                        # Verified 14-task official-test qualitative gallery
│   └── gallery/                          # 14 verified val2014 PNG overlays + gallery_manifest.json
├── manifests/
│   ├── grouped_split_seed42.json         # Verified 80/20 image-ID-grouped fit/dev split
│   ├── legacy_baseline_evidence.json     # Distilled preflight, Stage-3A & Stage-3B legacy evidence
│   ├── official_test_protocol.json       # Locked immutable pre-registered official-test protocol
│   ├── official_test_evidence.json       # Verified official-test metrics, parity & archive hashes
│   └── historical_artifacts.json         # Historical main artifact hashes & inspection record
├── notebooks/
│   ├── 00_kaggle_preflight.ipynb         # CPU/I/O data validation & split preflight
│   ├── 03_kaggle_build_dev_and_gt_caches.ipynb  # Stage-3A float32 feature/YOLO caches + parity
│   ├── 04_kaggle_train_3epoch_baselines.ipynb   # Stage-3B 3-epoch legacy FiLM & GGNN training
│   └── 05_kaggle_official_test_and_gallery.ipynb # Locked official-test eval + 14-task gallery
├── FiLM/
│   ├── Notebook.ipynb                    # Clean fit/dev reproduction notebook (via taskbench)
│   └── Outputs/results_film.json         # Historical reported FiLM scores (unverified)
├── GGNN/
│   ├── Notebook.ipynb                    # Clean fit/dev reproduction notebook (via taskbench)
│   └── Outputs/results_v2.json           # Historical reported GGNN scores (unverified)
├── taskbench/                            # Shared modular benchmark, cache, eval & viz package
└── tests/                                # Offline unit, contract, parity, eval & viz tests
```

---

## Reproduction Guide

1. **Run offline verification tests locally:**
   ```bash
   python -m unittest discover -s tests -v
   ```
2. **Kaggle Preflight (CPU):** Run [notebooks/00_kaggle_preflight.ipynb](notebooks/00_kaggle_preflight.ipynb) against COCO 2014 + COCO-Tasks CVPR 2019 annotations.
3. **Stage-3A `float32` Caches & Parity (GPU):** Run [notebooks/03_kaggle_build_dev_and_gt_caches.ipynb](notebooks/03_kaggle_build_dev_and_gt_caches.ipynb) to build sharded fit/dev GT features, pinned YOLOv8n dev candidates, dev detector features, and mandatory `parity_*.json` reports.
4. **Stage-3B 3-Epoch Legacy Training (GPU):** Run [notebooks/04_kaggle_train_3epoch_baselines.ipynb](notebooks/04_kaggle_train_3epoch_baselines.ipynb) (or [FiLM/Notebook.ipynb](FiLM/Notebook.ipynb) / [GGNN/Notebook.ipynb](GGNN/Notebook.ipynb) individually).
5. **Locked Official-Test Evaluation & Gallery (GPU):** Run [notebooks/05_kaggle_official_test_and_gallery.ipynb](notebooks/05_kaggle_official_test_and_gallery.ipynb) with the locked Stage-3B `best_dev.pt` checkpoints and COCO `val2014` images.

---

## Dataset Attribution & References

- **COCO 2014:** Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, C. Lawrence Zitnick. *"Microsoft COCO: Common Objects in Context"*, ECCV 2014. ([cocodataset.org](https://cocodataset.org/))
- **COCO-Tasks:** Johann Sawatzky, Yaser Souri, Christian Grund, Juergen Gall. *"What Object Should I Use? — Task Driven Object Detection"*, CVPR 2019. ([arXiv:1904.03000](https://arxiv.org/abs/1904.03000))

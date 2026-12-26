# Qualitative 14-Task Comparison Gallery — Official Test (`val2014`)

> **Status: Verified Official-Test Gallery** — Rendered directly from actual COCO `val2014` JPEGs and saved official-test prediction JSONs (`generated_from_saved_predictions_only: true`, `do_not_tune_on_gallery: true`). Strictly read-only diagnostic visualization — do not tune thresholds, prompts, or hyperparameters on gallery examples.

---

## Provenance & Visualization Settings

| Field | Verified Value |
|---|---|
| **Split** | `official_test` (`9,505` unique COCO `val2014` images, `12,600` task-image pairs) |
| **Supported Task Interface** | `14_coco_tasks_benchmark_prompts_only` (`14/14` tasks covered) |
| **Training Provenance** | `fit_subset_24243_images_not_full_official_train` (Stage-3B Epoch-3 `best_dev.pt`, zero retraining/selection/tuning) |
| **Legacy FiLM `best_dev.pt` SHA-256** | `db625f023f69ff45bbecd414a538fed2a152ec8e3b6e399eefd791e1b970c1f0` |
| **Legacy GGNN `best_dev.pt` SHA-256** | `7e1f236bece2e6024afc29c4e68779dae34e3d61f3c516a3186e69fb7cb893ec` |
| **Dataset Fingerprint** | `0f6f03f350bd62b2a5c302c58e148ec6ab5d1fef441f37882bc3a6d34aab2def` |
| **Split Fingerprint** | `e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc` |
| **Gallery Manifest** | [gallery/gallery_manifest.json](gallery/gallery_manifest.json) |
| **Official Test Evidence** | [manifests/official_test_evidence.json](../manifests/official_test_evidence.json) |
| **Visualization Settings** | `iou_threshold=0.5`, `abstain_below=None`, `detector_conf_thresh=0.2`, `max_extra_candidates=2`, `panel_height=360`, `top1_line_width=5`, `extra_line_width=2` |
| **Policy Flags** | `generated_from_saved_predictions_only=true`, `do_not_tune_on_gallery=true`, `uses_randomness=false` |

### Category Coverage Summary

| Outcome Category | Description | Eligible Official-Test Pairs | Gallery Examples Selected |
|---|---|---:|---:|
| `both_hit` | Positive pair where both Legacy FiLM and Legacy GGNN Top-1 achieve `IoU >= 0.5`. | `3,285` | `3` |
| `film_only_hit` | Positive pair where Legacy FiLM Top-1 hits (`IoU >= 0.5`) and Legacy GGNN Top-1 misses. | `191` | `3` |
| `ggnn_only_hit` | Positive pair where Legacy GGNN Top-1 hits (`IoU >= 0.5`) and Legacy FiLM Top-1 misses. | `257` | `3` |
| `both_miss` | Positive pair where both models' Top-1 predictions miss (`IoU < 0.5`). | `2,440` | `3` |
| `negative_pair` | Task-image pair with `0` preferred GT objects (`abstain_below = None`). | `6,427` | `2` |

- **Total evaluated pairs:** `12,600` | **Total gallery examples:** `14` (`14/14` tasks covered).
- **Unavailable categories:** `none` (`unavailable_categories: []`) | **Category shortfalls:** `none` (`category_shortfalls: {}`).

### Visual Legend

- **Panel 1 — Ground Truth:** Solid green boxes (`GT preferred`) mark preferred GT objects (`category_id == 1`). Negative pairs display an explicit banner (`0 preferred GT objects`).
- **Panels 2 & 3 — Legacy FiLM & Legacy GGNN:**
  - **Top-1 selection:** Thick (`5 px`) solid box — **cyan** for `IoU >= 0.5` hit, **orange-red** for miss or negative false selection — labeled `TOP-1: score=<final> | det=<yolo_conf>`.
  - **Runner-up proposals (`#2`, `#3`):** Thin (`2 px`) dashed muted amber boxes labeled `#k: score=<final> | det=<yolo_conf>`.
  - **`score` vs `det` separation:** `score` is the final task-conditioned ranking score (`det * suit`), shown explicitly alongside upstream YOLOv8n detector confidence (`det`).

---

## 14-Task Side-by-Side Comparison

### Task 1: "step on something to reach the top of a shelf" — `both_hit` (`image_id=262347`)

![Task 1 both_hit image 262347](gallery/t01_img000000262347_both_hit.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `1` / `1`
- **Legacy FiLM Top-1**: **HIT** (`score=0.826`, `det=0.876`, `suit=0.943`, `IoU=0.967`)
- **Legacy GGNN Top-1**: **HIT** (`score=0.876`, `det=0.876`, `suit=1.000`, `IoU=0.967`)

### Task 2: "sit comfortably" — `film_only_hit` (`image_id=543090`)

![Task 2 film_only_hit image 543090](gallery/t02_img000000543090_film_only_hit.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `16` / `16`
- **Legacy FiLM Top-1**: **HIT** (`score=0.800`, `det=0.855`, `suit=0.936`, `IoU=0.934`)
- **Legacy GGNN Top-1**: **MISS** (`score=0.567`, `det=0.667`, `suit=0.849`, `IoU=0.000`)

### Task 3: "place flowers in something" — `ggnn_only_hit` (`image_id=269089`)

![Task 3 ggnn_only_hit image 269089](gallery/t03_img000000269089_ggnn_only_hit.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `13` / `13`
- **Legacy FiLM Top-1**: **MISS** (`score=0.394`, `det=0.765`, `suit=0.514`, `IoU=0.000`)
- **Legacy GGNN Top-1**: **HIT** (`score=0.577`, `det=0.919`, `suit=0.629`, `IoU=0.982`)

### Task 4: "get potatoes out of fire" — `both_miss` (`image_id=529670`)

![Task 4 both_miss image 529670](gallery/t04_img000000529670_both_miss.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `3` / `3`
- **Legacy FiLM Top-1**: **MISS** (`score=0.952`, `det=0.953`, `suit=1.000`, `IoU=0.000`)
- **Legacy GGNN Top-1**: **MISS** (`score=0.942`, `det=0.953`, `suit=0.989`, `IoU=0.000`)

### Task 5: "water a plant" — `negative_pair` (`image_id=287171`)

![Task 5 negative_pair image 287171](gallery/t05_img000000287171_negative_pair.png)

- **GT preferred objects:** `0` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `1` / `1`
- **Legacy FiLM Top-1**: **FP** (`score=0.483`, `det=0.938`, `suit=0.515`)
- **Legacy GGNN Top-1**: **FP** (`score=0.938`, `det=0.938`, `suit=1.000`)

### Task 6: "get lemon out of tea" — `both_hit` (`image_id=170038`)

![Task 6 both_hit image 170038](gallery/t06_img000000170038_both_hit.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `5` / `5`
- **Legacy FiLM Top-1**: **HIT** (`score=0.862`, `det=0.905`, `suit=0.952`, `IoU=0.899`)
- **Legacy GGNN Top-1**: **HIT** (`score=0.828`, `det=0.905`, `suit=0.915`, `IoU=0.899`)

### Task 7: "dig a hole" — `film_only_hit` (`image_id=27517`)

![Task 7 film_only_hit image 27517](gallery/t07_img000000027517_film_only_hit.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `6` / `6`
- **Legacy FiLM Top-1**: **HIT** (`score=0.461`, `det=0.789`, `suit=0.585`, `IoU=0.859`)
- **Legacy GGNN Top-1**: **MISS** (`score=0.175`, `det=0.230`, `suit=0.761`, `IoU=0.018`)

### Task 8: "open a bottle of beer" — `ggnn_only_hit` (`image_id=306486`)

![Task 8 ggnn_only_hit image 306486](gallery/t08_img000000306486_ggnn_only_hit.png)

- **GT preferred objects:** `5` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `6` / `6`
- **Legacy FiLM Top-1**: **MISS** (`score=0.708`, `det=0.906`, `suit=0.782`, `IoU=0.003`)
- **Legacy GGNN Top-1**: **HIT** (`score=0.273`, `det=0.729`, `suit=0.374`, `IoU=0.595`)

### Task 9: "open a parcel" — `both_miss` (`image_id=173371`)

![Task 9 both_miss image 173371](gallery/t09_img000000173371_both_miss.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `11` / `11`
- **Legacy FiLM Top-1**: **MISS** (`score=0.693`, `det=0.908`, `suit=0.763`, `IoU=0.000`)
- **Legacy GGNN Top-1**: **MISS** (`score=0.508`, `det=0.908`, `suit=0.559`, `IoU=0.000`)

### Task 10: "serve wine" — `negative_pair` (`image_id=218988`)

![Task 10 negative_pair image 218988](gallery/t10_img000000218988_negative_pair.png)

- **GT preferred objects:** `0` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `1` / `1`
- **Legacy FiLM Top-1**: **FP** (`score=0.000`, `det=0.954`, `suit=0.000`)
- **Legacy GGNN Top-1**: **FP** (`score=0.950`, `det=0.954`, `suit=0.996`)

### Task 11: "pour sugar" — `both_hit` (`image_id=132415`)

![Task 11 both_hit image 132415](gallery/t11_img000000132415_both_hit.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `5` / `5`
- **Legacy FiLM Top-1**: **HIT** (`score=0.729`, `det=0.866`, `suit=0.842`, `IoU=0.938`)
- **Legacy GGNN Top-1**: **HIT** (`score=0.742`, `det=0.866`, `suit=0.857`, `IoU=0.938`)

### Task 12: "smear butter" — `film_only_hit` (`image_id=208649`)

![Task 12 film_only_hit image 208649](gallery/t12_img000000208649_film_only_hit.png)

- **GT preferred objects:** `2` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `8` / `8`
- **Legacy FiLM Top-1**: **HIT** (`score=0.675`, `det=0.862`, `suit=0.783`, `IoU=0.841`)
- **Legacy GGNN Top-1**: **MISS** (`score=0.114`, `det=0.480`, `suit=0.238`, `IoU=0.000`)

### Task 13: "extinguish fire" — `ggnn_only_hit` (`image_id=498100`)

![Task 13 ggnn_only_hit image 498100](gallery/t13_img000000498100_ggnn_only_hit.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `3` / `3`
- **Legacy FiLM Top-1**: **MISS** (`score=0.247`, `det=0.424`, `suit=0.582`, `IoU=0.084`)
- **Legacy GGNN Top-1**: **HIT** (`score=0.536`, `det=0.910`, `suit=0.589`, `IoU=0.926`)

### Task 14: "pound a carpet" — `both_miss` (`image_id=141779`)

![Task 14 both_miss image 141779](gallery/t14_img000000141779_both_miss.png)

- **GT preferred objects:** `1` | **Selection phase:** `phase1_task_coverage` | **Candidates (FiLM / GGNN):** `13` / `13`
- **Legacy FiLM Top-1**: **MISS** (`score=0.944`, `det=0.951`, `suit=0.992`, `IoU=0.000`)
- **Legacy GGNN Top-1**: **MISS** (`score=0.942`, `det=0.951`, `suit=0.990`, `IoU=0.000`)

---

## Dataset Attribution

- **COCO 2014:** Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, C. Lawrence Zitnick. *"Microsoft COCO: Common Objects in Context"*, ECCV 2014 ([cocodataset.org](https://cocodataset.org/)).
- **COCO-Tasks:** Johann Sawatzky, Yaser Souri, Christian Grund, Juergen Gall. *"What Object Should I Use? — Task Driven Object Detection"*, CVPR 2019 ([arXiv:1904.03000](https://arxiv.org/abs/1904.03000)).
- All qualitative overlays are rendered directly from external COCO 2014 `val2014` JPEGs and COCO-Tasks annotations using saved model predictions only (`do_not_tune_on_gallery: true`).

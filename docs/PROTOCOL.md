# Controlled Experimental Protocol & Reproducibility Specification

This document specifies the exact dataset split, model equations, frozen backbones, pinned detector settings, caching and parity gates, evaluation rules, locked official-test protocol, and historical-script audit for the clean legacy FiLM vs. GGNN baseline branch (`clean/legacy-film-ggnn-baseline`).

---

## 1. Dataset, Supported Task Interface & Grouped Split

- **Datasets:** COCO 2014 (`train2014`, `val2014`; Lin et al., ECCV 2014) and COCO-Tasks CVPR 2019 annotations (`28` JSON files, `task_{1..14}_{train,test}.json`, release identity `00d48feea999f109901fa74e5d4554f2fce9455a`, `dataset_fingerprint=0f6f03f350bd62b2a5c302c58e148ec6ab5d1fef441f37882bc3a6d34aab2def`, verified in [configs/cvpr2019_lfs_manifest.json](../configs/cvpr2019_lfs_manifest.json)).
- **Supported task interface (`14_coco_tasks_benchmark_prompts_only`):** Exact 14 COCO-Tasks prompts (`task_prompts_fingerprint=a154a113877bcf92cd8e74f80e6d54dc833e0892bfdd16cec5cbbeceb66a9036`):
  1. `"step on something to reach the top of a shelf"`
  2. `"sit comfortably"`
  3. `"place flowers in something"`
  4. `"get potatoes out of fire"`
  5. `"water a plant"`
  6. `"get lemon out of tea"`
  7. `"dig a hole"`
  8. `"open a bottle of beer"`
  9. `"open a parcel"`
  10. `"serve wine"`
  11. `"pour sugar"`
  12. `"smear butter"`
  13. `"extinguish fire"`
  14. `"pound a carpet"`
  Arbitrary natural language prompts outside these 14 strings have **not** been validated.
- **Deterministic image-ID-grouped split ([manifests/grouped_split_seed42.json](../manifests/grouped_split_seed42.json)):**
  - `seed = 42`, `dev_fraction = 0.2`, `split_fingerprint = e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc`.
  - Drawn strictly from official `train` image IDs (`30,304` unique images): **`24,243` fit** unique images (`40,434` declared pairs) and **`6,061` dev** unique images (`9,966` pairs: `5,116` positive, `4,826` negative-only, `24` annotation-free).
  - Zero image-ID overlap between `fit` and `dev`, and zero overlap between `fit U dev` and the `9,505` official `test` (`val2014`) images (`12,600` pairs).
  - Preflight image decode check verified `0` missing images, `0` corrupt images, and `1` logged degenerate non-preferred box (`task_8_test.json` annotation `id=918`, `h=0.0`).
- **Eligible training population (`positive_only_fit_pairs`):**
  - Both legacy configs (`configs/legacy_s1_film.json`, `configs/legacy_s1_ggnn.json`) set `retain_negative_pairs = false`, matching the legacy training population rule: retain fit task-image pairs with at least one preferred object (`category_id == 1`), yielding **`20,445` positive fit pairs** across `13,544` unique fit images (`226,900` GT boxes, `42,494` preferred; `19,918` negative-only pairs dropped; `71` annotation-free pairs skipped).
  - Consequently, Stage-3B checkpoints were trained on **`fit_subset_24243_images_not_full_official_train`** (not the full `30,304`-image official training set).

---

## 2. Frozen Encoder, Pinned Detector & Crop Policy

- **Frozen Vision-Language Encoder:**
  - `MobileCLIP-S1` (`pretrained="datacompdr"`, OpenCLIP, `feature_dim = 512`, L2-normalized image and text features, HF repo `apple/MobileCLIP-S1-OpenCLIP` commit `59d35241939f6942255489b83c9068e48ebf57f8`).
  - Verified immutable weights SHA-256 before and after caching: `746742d3efe1d17f7dd157d8d2e9f3b171df5173ac891a60f0b9f76e638cc7b9`.
- **Pinned Proposal Detector:**
  - `YOLOv8n` (`yolov8n.pt`, `6,549,796` B, pinned SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`), `ultralytics==8.3.100`.
  - Fixed inference settings: `conf = 0.2`, `iou = 0.7`, `imgsz = 640`, `max_det = 300`, `agnostic_nms = false`, `half = false`, `classes = null`.
  - Exact 80-class YOLO (`0..79`) to COCO category ID (`1..90`, excluding the 10 unused IDs) mapping (`coco_category_mapping_fingerprint = b0b7d445dab10a35e4c69e173360a9d97a918c88bcbdc940e4f324edc6fc4f9a`), deterministic candidate ordering, and explicit preservation of empty-candidate images (`candidates: []`, `44` images on dev).
- **Explicit Crop Policy (`crop_xywh_clamped_no_whole_image_fallback_hard_fail_preferred`):**
  - Boxes are clamped to image bounds; degenerate preferred boxes (`category_id == 1` with `w <= 0` or `h <= 0` or empty clamped crop) **hard-fail with `ValueError`**.
  - Degenerate non-preferred boxes (`category_id == 0`) or degenerate detector boxes are **visibly skipped and logged** (`silent_whole_image_fallback_used = false`); they are never silently replaced with a whole-image `(0, 0, W, H)` crop.

---

## 3. Exact Legacy Head Architectures & Training Setup

Both heads train for **3 epochs** using `Adam` (`lr = 1e-3`, `seed = 42`), `BCELoss` on ground-truth box features with `det_scores = 1.0`, one task-image sample per optimizer step, and `float32` compute.

### Legacy FiLM (`configs/legacy_s1_film.json`, `690,177` parameters, 14 tensors)

Given L2-normalized object visual embeddings $V \in \mathbb{R}^{N \times 512}$, L2-normalized task prompt embedding $t \in \mathbb{R}^{512}$, and detector confidences $c \in [0, 1]^N$:
1. $\gamma = \mathrm{Linear}_{256 \to 512}(\mathrm{ReLU}(\mathrm{Linear}_{512 \to 256}(t)))$, $\quad \beta = \mathrm{Linear}_{256 \to 512}(\mathrm{ReLU}(\mathrm{Linear}_{512 \to 256}(t)))$.
2. $M_i = c_i \cdot (\gamma \odot V_i + \beta) \in \mathbb{R}^{512}$ *(internal confidence modulation)*.
3. $p_i = \sigma(\mathrm{Linear}_{128 \to 1}(\mathrm{ReLU}(\mathrm{Linear}_{256 \to 128}(\mathrm{ReLU}(\mathrm{Linear}_{512 \to 256}(M_i))))))$.
4. Final inference ranking score: $s_i = c_i \cdot p_i$ *(external confidence scaling)*.

### Legacy GGNN (`configs/legacy_s1_ggnn.json`, `854,529` parameters, 12 tensors)

Given fused embeddings $F_i = [V_i \,\|\, t] \in \mathbb{R}^{1024}$ and detector confidences $c \in [0, 1]^N$:
1. $h_i^{(0)} = \mathrm{ReLU}(\mathrm{Linear}_{1024 \to 256}(F_i))$.
2. For $k = 0, \dots, T-1$ with $T = 3$ and `graph_normalization = "none"`:
   - $w_i^{(k)} = c_i \cdot h_i^{(k)}$,
   - $a_i^{(k)} = \mathrm{Linear}_{256 \to 256}\!\left(\sum_{j=1}^N w_j^{(k)} - w_i^{(k)}\right)$,
   - $h_i^{(k+1)} = \mathrm{GRUCell}_{256}(a_i^{(k)}, h_i^{(k)})$.
3. $p_i = \sigma(\mathrm{Linear}_{256 \to 1}(\mathrm{ReLU}(\mathrm{Linear}_{512 \to 256}([h_i^{(0)} \,\|\, h_i^{(T)}]))))$.
4. Final inference ranking score: $s_i = c_i \cdot p_i$.

---

## 4. `float32` Feature Caches & Mandatory Parity Gates

- **Default precision:** `storage_dtype = "float32"`, `compute_dtype = "float32"` across all sharded caches (`fit_gt_features`, `dev_gt_features`, `dev_yolo_candidates`, `dev_detector_features`).
- **Mandatory cryptographic parity gate:** Training (`taskbench.baseline_train`) unconditionally verifies matching, passed, fresh underlying parity reports on disk (`parity_fit_gt.json`, `parity_dev_detector.json`, and `parity_dev_gt.json` when present) anchored by `feature_cache_manifest_sha256`, `feature_cache_shards_fingerprint`, and (for detector crops) `candidate_cache_manifest_sha256`.
- **Verified Stage-3A parity results (`manifests/legacy_baseline_evidence.json`):** All 3 parity checks passed with `max_abs_feature_diff = 0.0` and `max_abs_score_diff = 0.0` (`16` sampled images per cache; `152` fit GT crops, `128` dev GT crops, `124` dev detector crops including `2` empty-candidate images).

---

## 5. Evaluation Rules, Selection Rule & Oracle Framing

- **Evaluation settings:** Strict 14-task macro COCO evaluation via `pycocotools` (`category_id = 1` preferred objects only; all declared task images retained including negative-only and annotation-free images; `iscrowd` preserved; empty predictions evaluated cleanly without calling `loadRes([])`).
- **Zero threshold tuning:** `abstain_below = None` is fixed across all dev and official-test evaluations (`threshold_tuning_performed = false`). Because every non-empty candidate image emits a top-1 prediction, `negative_false_selection_rate` equals the fraction of negative pairs with at least one detector box (`4,806 / 4,850 = 0.9909` on dev).
- **Best-dev checkpoint selection:** `best_dev.pt` is selected strictly by `dev_detector_macro_ap50` with deterministic tie-breaking (`higher_macro_ap_coco_then_lower_epoch`). GT-box dev evaluation is reported strictly as a separate diagnostic.
- **Oracle wording:** Max-IoU oracle COCO AP (`0.5262` AP@0.5 / `0.3973` AP_COCO on dev) is reported strictly as a **diagnostic reference**, **not** a proven mathematical AP upper bound, because COCO AP depends on global cross-image score ranking and precision-recall curve shaping. For the fixed proposal set, **`preferred_proposal_image_recall = 0.7168`** (oracle `top1_success_positive` at `conditional_selection_accuracy = 1.0`) is the relevant top-1 **selection ceiling**.
- **Convergence caution:** Both legacy models selected Epoch 3 while training loss was still decreasing (`legacy_s1_ggnn` in particular showed accelerating E2→E3 dev gains alongside growing unnormalized graph gradient norms up to `579.6`). Convergence is not claimed from 3 epochs alone.

---

## 6. Pre-Registered Official-Test Lock

Official-test evaluation is governed by [manifests/official_test_protocol.json](../manifests/official_test_protocol.json) and enforced by `taskbench.official_test_eval`:
- Requires **both** `--allow-official-test-eval` and `--confirm-fixed-protocol-no-tuning` (default is hard-fail).
- Verifies exact Stage-3B `best_dev.pt` SHA-256 hashes (`legacy_s1_film`: `db625f02...`, `legacy_s1_ggnn`: `7e1f236b...`) and exact `config_to_contract` match under `weights_only=True`.
- Verifies `0` image-ID overlap between `task_{1..14}_test.json` (`9,505` `val2014` images) and `fit_image_ids U dev_image_ids`.
- Enforces frozen `MobileCLIP-S1` (`746742d3...`), pinned `yolov8n.pt` (`f59b3d83...`, `ultralytics==8.3.100`), `float32` test caches, and mandatory `parity_test_detector.json` before scoring.
- Zero retraining, zero checkpoint selection on test, zero threshold tuning (`abstain_below = None`).

---

## 7. Material Issues Observed in Historical Scripts

Direct inspection of the archived historical scripts from `main` (`8879d26`, preserved on branch `research/film-ggnn-ablation-bc` and `local_archive/pre_clean_6e15944/`) identified the following methodological and engineering issues. They are documented here for transparency **without implying that they necessarily affected the historical reported scores** in `FiLM/Outputs/results_film.json` (`0.3015`) or `GGNN/Outputs/results_v2.json` (`0.2680`):

1. **Unverified artifact provenance:** The original notebooks invoked external Kaggle script paths, raw `.pth` checkpoints carried zero embedded metadata (`collections.OrderedDict` state dicts only), and no prediction JSONs or run manifests linked saved checkpoints to `results_film.json` or `results_v2.json`.
2. **Unpinned runtime dependencies and weights:** Historical scripts ran unpinned `os.system("pip install ...")` calls at import time and loaded `YOLO("yolov8n.pt")` without version or SHA-256 pinning, alongside hardcoded personal Kaggle paths.
3. **Silent whole-image fallback on invalid crops:** Invalid/degenerate bounding boxes (`x2 <= x1` or `y2 <= y1`) were silently replaced with the full image `(0, 0, W, H)` rather than raising on preferred boxes or skipping/logging non-preferred boxes.
4. **Silent exception swallowing:** Image-open failures used bare `except: continue`, missing annotation files were skipped with a warning, and COCOeval exceptions were caught and silently replaced with `ap5 = 0.0`.
5. **Hardcoded `iscrowd = 0` & no train/dev split:** Evaluation hardcoded `"iscrowd": 0` (harmless on official `cvpr2019` where all 642,665 annotations have `iscrowd == 0`, but unsafe in general), and training used all official `train` images without a held-out dev split.
6. **Reference paper table arithmetic error:** The original `main` `README.md` reported a `"Paper GGNN"` mean of `0.3061` whose 14 listed rows actually averaged `0.2990` and did not match any published row of Sawatzky et al. (CVPR 2019) Tables 2–3.

# Stage-3B Full 3-Epoch Dev Baseline Comparison (`b16ac6f`)

> **Scope:** Full fit/dev controlled 3-epoch baselines on verified `float32` Stage-3A caches (`dataset_fingerprint=0f6f03f3...`, `split_fingerprint=e5648f4c...`, frozen `MobileCLIP-S1`/`datacompdr` `746742d3...`, pinned `yolov8n.pt` `f59b3d83...`, `ultralytics==8.3.100`, `conf=0.2`). **Official test NOT evaluated** (`official_test_evaluated=false`, `official_test_excluded=true`). **No threshold tuning** (`threshold_tuning_performed=false`, `abstain_below=null`). **No historical checkpoint contamination** (`historical_checkpoints_excluded=true`).

## 1. Per-Model 3-Epoch Training & Dev Detector-Candidate Trajectory

Checkpoint selection rule: highest `dev_detector_macro_ap50` (deterministic tie-break: `higher_macro_ap_coco_then_lower_epoch`). All 4 models selected **Epoch 3** (`best_dev.pt` verified bitwise identical to `epoch_03.pt`). Across all 4 models and all 3 epochs, detector `negative_false_selection_rate = 0.990928` (`4,806/4,850`; `44` abstentions are empty-candidate negative pairs) because `abstain_below = null`.

| Model | Training Population | Epoch | Train Mean Loss | Train Max Grad | Dev Det AP50 | Dev Det AP_COCO | Dev Det Cond Sel Acc | Dev Det Top1 Pos | Dev GT AP50 (Diag) | Selected |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `legacy_s1_film` | `positive_only_fit_pairs` | 1 | 0.336660 | 15.734 | 0.295546 | 0.213877 | 0.760022 | 0.544762 | 0.538748 |  |
| `legacy_s1_film` | `positive_only_fit_pairs` | 2 | 0.291674 | 27.329 | 0.307853 | 0.221535 | 0.762476 | 0.546521 | 0.564068 |  |
| `legacy_s1_film` | `positive_only_fit_pairs` | 3 | 0.267480 | 21.762 | 0.308599 | 0.221942 | 0.766839 | 0.549648 | 0.563201 | **YES** |
| `legacy_s1_ggnn` | `positive_only_fit_pairs` | 1 | 0.337852 | 219.750 | 0.252500 | 0.177591 | 0.754568 | 0.540852 | 0.500960 |  |
| `legacy_s1_ggnn` | `positive_only_fit_pairs` | 2 | 0.308461 | 338.502 | 0.257878 | 0.182851 | 0.761113 | 0.545543 | 0.490620 |  |
| `legacy_s1_ggnn` | `positive_only_fit_pairs` | 3 | 0.302637 | 579.626 | 0.274502 | 0.191561 | 0.783747 | 0.561767 | 0.512348 | **YES** |
| `variant_b_s1_film_retain_neg` | `positive_and_negative_fit_pairs` | 1 | 0.214560 | 29.314 | 0.322690 | 0.230852 | 0.758113 | 0.543393 | 0.576113 |  |
| `variant_b_s1_film_retain_neg` | `positive_and_negative_fit_pairs` | 2 | 0.186966 | 55.048 | 0.326948 | 0.233997 | 0.769839 | 0.551798 | 0.589689 |  |
| `variant_b_s1_film_retain_neg` | `positive_and_negative_fit_pairs` | 3 | 0.174249 | 59.627 | 0.329918 | 0.236219 | 0.769839 | 0.551798 | 0.595755 | **YES** |
| `variant_c_s1_film_ext_conf` | `positive_and_negative_fit_pairs` | 1 | 0.215370 | 33.130 | 0.327006 | 0.232411 | 0.776384 | 0.556489 | 0.576899 |  |
| `variant_c_s1_film_ext_conf` | `positive_and_negative_fit_pairs` | 2 | 0.187127 | 58.632 | 0.332260 | 0.237218 | 0.787292 | 0.564308 | 0.593195 |  |
| `variant_c_s1_film_ext_conf` | `positive_and_negative_fit_pairs` | 3 | 0.175303 | 97.957 | 0.334643 | 0.238481 | 0.790564 | 0.566654 | 0.590718 | **YES** |

**Epoch-3 Trajectory Note (No Convergence Claimed):** All 4 models still had decreasing training loss at Epoch 3 and selected Epoch 3 as best dev checkpoint; **convergence cannot be claimed from 3 epochs alone**. `legacy_s1_ggnn` shows the strongest case for extending training (accelerating E2→E3 dev detector AP50 `+0.016624` and cond sel `+0.022634`, with rising grad norms up to `579.63`). `variant_b_s1_film_retain_neg` (`+0.002969` Det AP50, `+0.006066` GT AP50) and `variant_c_s1_film_ext_conf` (`+0.002382` Det AP50, `-0.002477` GT AP50, `max_grad_norm=97.96`) show moderate continued detector gains. `legacy_s1_film` shows the smallest marginal E2→E3 gain (`+0.000746` Det AP50, `-0.000866` GT AP50) under constant `lr=1e-3`, though still not proven converged.

## 2. Best-Epoch Evaluation: Detector-Candidate Dev Eval vs. GT-Box Dev Diagnostics (Strictly Separated)

### 2A. Primary Dev Evaluation — Shared YOLOv8n Detector Candidates (`6,061` unique dev images / `9,966` task-image pairs)

Shared dev candidate pool: `5,116` positive pairs, `4,850` negative pairs (`4,826` negative-only + `24` annotation-free), `84,318` total candidates (`8.4606`/pair), `58` empty-candidate pairs (`14` positive, `44` negative across `44` unique images). Fixed-proposal recall: `preferred_proposal_image_recall = 0.716771` (`3,667/5,116`), `oracle_preferred_instance_recall = 0.545273` (`5,745/10,536`).

| Model / Reference | Training Population | Params | Sel Epoch | Det AP50 | Det AP_COCO | Oracle Ref Diff (AP50) | Cond Sel Acc (of 3,667) | Top1 Pos (of 5,116) | Neg FSR (of 4,850) | Per-Task AP50 Range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `legacy_s1_film` | `positive_only_fit_pairs` | 690,177 | 3 | 0.308599 | 0.221942 | 0.217615 | 0.766839 (2,812) | 0.549648 (2,812) | 0.990928 (4,806) | T06 `0.1273` .. T10 `0.4631` |
| `legacy_s1_ggnn` | `positive_only_fit_pairs` | 854,529 | 3 | 0.274502 | 0.191561 | 0.251712 | 0.783747 (2,874) | 0.561767 (2,874) | 0.990928 (4,806) | T08 `0.0862` .. T10 `0.4347` |
| `variant_b_s1_film_retain_neg` | `positive_and_negative_fit_pairs` | 690,177 | 3 | 0.329918 | 0.236219 | 0.196296 | 0.769839 (2,823) | 0.551798 (2,823) | 0.990928 (4,806) | T06 `0.1540` .. T10 `0.5091` |
| `variant_c_s1_film_ext_conf` | `positive_and_negative_fit_pairs` | 690,177 | 3 | 0.334643 | 0.238481 | 0.191571 | 0.790564 (2,899) | 0.566654 (2,899) | 0.990928 (4,806) | T06 `0.1603` .. T10 `0.5062` |
| **Max-IoU Oracle (Diagnostic Reference)** | *(proposal-limited oracle)* | — | — | 0.526214 | 0.397345 | 0.000000 | 1.000000 (3,667) | 0.716771 (3,667) | 0.000000 (0) | T09 `0.3244` .. T05 `0.7023` |

> **Oracle Interpretation Note:** Max-IoU oracle COCO AP (`AP50 = 0.526214`, `AP_COCO = 0.397345`) is a **diagnostic reference** (`is_proven_mathematical_ap_upper_bound = false`), **NOT** a proven mathematical AP upper bound, because COCO AP depends on global cross-image score ranking and precision-recall curve shaping. For the fixed YOLOv8n proposal set, **`preferred_proposal_image_recall = 0.716771`** (`3,667/5,116`) / oracle **`top1_success_positive = 0.716771`** (`conditional_selection_accuracy = 1.0`) is the relevant top-1 **selection ceiling**.

### 2B. Separate GT-Box Dev Diagnostics (`eval_mode = "gt_boxes"`, `det_scores = 1.0` — NOT Detector-Pipeline Performance)

GT-box diagnostics isolate head ranking/scoring quality when ground-truth boxes are supplied (`preferred_proposal_image_recall = 1.0`, `oracle_preferred_instance_recall = 1.0`, `negative_false_selection_rate = 0.995052` [`4,826/4,850`; `24` abstentions are annotation-free pairs]). Never mix these numbers with Section 2A detector-candidate metrics.

| Model | Training Population | Sel Epoch | GT Dev AP50 | GT Dev AP_COCO | GT Top1 Pos (of 5,116) | GT Neg FSR (of 4,850) | GT Per-Task AP50 Range |
|---|---|---:|---:|---:|---:|---:|---|
| `legacy_s1_film` | `positive_only_fit_pairs` | 3 | 0.563201 | 0.561699 | 0.773651 (3,958) | 0.995052 (4,826) | T08 `0.2746` .. T14 `0.7986` |
| `legacy_s1_ggnn` | `positive_only_fit_pairs` | 3 | 0.512348 | 0.510859 | 0.766224 (3,920) | 0.995052 (4,826) | T08 `0.1736` .. T14 `0.7679` |
| `variant_b_s1_film_retain_neg` | `positive_and_negative_fit_pairs` | 3 | 0.595755 | 0.594502 | 0.775997 (3,970) | 0.995052 (4,826) | T08 `0.2597` .. T14 `0.8370` |
| `variant_c_s1_film_ext_conf` | `positive_and_negative_fit_pairs` | 3 | 0.590718 | 0.589530 | 0.776583 (3,973) | 0.995052 (4,826) | T08 `0.2670` .. T14 `0.8353` |

## 3. Controlled Pairwise Comparisons (Detector-Candidate Dev, Delta = B - A)

| Pair (A vs B) | Comparison Type | Factor(s) Changed | `changes_training_population` | `confounded_if_attributed_to_architecture_alone` | Δ AP50 | Δ AP_COCO | Δ Cond Sel Acc | Δ Top1 Pos | Attribution / Warning |
|---|---|---|:---:|:---:|---:|---:|---:|---:|---|
| `legacy_s1_film` vs `legacy_s1_ggnn` | `matched_population_architecture` | `head_architecture` | `false` | `false` | -0.034097 | -0.030380 | +0.016908 | +0.012119 | Valid matched-population (`positive_only_fit_pairs`) architecture comparison: FiLM > GGNN on AP50 across all 14 tasks; GGNN > FiLM on cond sel. |
| `legacy_s1_film` vs `variant_b_s1_film_retain_neg` | `single_factor_negative_retention` | `retain_negative_pairs` | `true` | `true` | +0.021319 | +0.014277 | +0.003000 | +0.002150 | **Training-population effect**, NOT architecture: retaining 19,918 negative-only fit pairs improves FiLM Det AP50 by +0.021319. |
| `legacy_s1_film` vs `variant_c_s1_film_ext_conf` | `cross_population_confounded` | `retain_negative_pairs, internal_confidence` | `true` | `true` | +0.026044 | +0.016539 | +0.023725 | +0.017005 | **CONFOUNDED**: changes training population (`retain_negative_pairs`) and other factor(s); **DO NOT** attribute delta to architecture alone. |
| `legacy_s1_ggnn` vs `variant_b_s1_film_retain_neg` | `cross_population_confounded` | `head_architecture, retain_negative_pairs` | `true` | `true` | +0.055416 | +0.044657 | -0.013908 | -0.009969 | **CONFOUNDED**: changes training population (`retain_negative_pairs`) and other factor(s); **DO NOT** attribute delta to architecture alone. |
| `legacy_s1_ggnn` vs `variant_c_s1_film_ext_conf` | `cross_population_confounded` | `head_architecture, retain_negative_pairs, internal_confidence` | `true` | `true` | +0.060141 | +0.046919 | +0.006818 | +0.004887 | **CONFOUNDED**: changes training population (`retain_negative_pairs`) and other factor(s); **DO NOT** attribute delta to architecture alone. |
| `variant_b_s1_film_retain_neg` vs `variant_c_s1_film_ext_conf` | `single_factor_external_confidence` | `internal_confidence` | `false` | `false` | +0.004725 | +0.002262 | +0.020725 | +0.014855 | Valid matched-population (`positive_and_negative_fit_pairs`) single-factor external-only confidence comparison (`internal_confidence=false`). |

## 4. External Checkpoint & Heavy Artifact Inventory (Kept Strictly Outside Git)

All 16 `.pt` checkpoints (`140,955,936` B), 4 full-dev `dev_predictions_best.json` files (`157,063,859` B, ~39.2–39.3 MB each), 2 outer-only runtime files (`49,012` B), nested `baseline_3epoch_results.zip` (`126,449,926` B), and outer `kaggle_outputs/stage3b_baselines_b16ac6f/results.zip` (`289,694,566` B) are kept strictly outside Git and cryptographically anchored in `STAGE3B_BASELINE_EVIDENCE.json`.

### 4A. Excluded `.pt` Checkpoints (`16` files, `140,955,936` B, all `taskbench_checkpoint_v1`, `float32`, `weights_only=True` verified)

| Config | Checkpoint | Archive Path (in `results.zip` & `baseline_3epoch_results.zip`) | Size (B) | SHA256 |
|---|---|---|---:|---|
| `legacy_s1_film` | `best_dev.pt` | `baseline_3epoch/legacy_s1_film/checkpoints/best_dev.pt` | 8,317,056 | `db625f023f69ff45bbecd414a538fed2a152ec8e3b6e399eefd791e1b970c1f0` |
| `legacy_s1_film` | `epoch_01.pt` | `baseline_3epoch/legacy_s1_film/checkpoints/epoch_01.pt` | 8,317,440 | `a5d9f123697c27f729ab17419e186f804bb87ffd195ef0442184ca5e1d3004b1` |
| `legacy_s1_film` | `epoch_02.pt` | `baseline_3epoch/legacy_s1_film/checkpoints/epoch_02.pt` | 8,317,440 | `7f41a9556a6c682ac5cc97210b897c674e282971bb608203c2c90f79b01e2fb1` |
| `legacy_s1_film` | `epoch_03.pt` | `baseline_3epoch/legacy_s1_film/checkpoints/epoch_03.pt` | 8,317,440 | `d72d251ba1cace20b8ca63e2c668ef87ede4114915a28ce570ae4fbfa0d74c4e` |
| `legacy_s1_ggnn` | `best_dev.pt` | `baseline_3epoch/legacy_s1_ggnn/checkpoints/best_dev.pt` | 10,286,568 | `7e1f236bece2e6024afc29c4e68779dae34e3d61f3c516a3186e69fb7cb893ec` |
| `legacy_s1_ggnn` | `epoch_01.pt` | `baseline_3epoch/legacy_s1_ggnn/checkpoints/epoch_01.pt` | 10,287,016 | `895547c66df2aa92d1143c5f1171d02d8cb465c9e503723bd4c14bbf5e76e3e3` |
| `legacy_s1_ggnn` | `epoch_02.pt` | `baseline_3epoch/legacy_s1_ggnn/checkpoints/epoch_02.pt` | 10,287,016 | `84797ace41480442243f4f04803aaf897b36b7ad348446eb9554b6ccdcdbd6df` |
| `legacy_s1_ggnn` | `epoch_03.pt` | `baseline_3epoch/legacy_s1_ggnn/checkpoints/epoch_03.pt` | 10,287,016 | `a3731ae109e904a37bcf7abf4defa376c2230556bc1bc65ac31b7bf587160bd7` |
| `variant_b_s1_film_retain_neg` | `best_dev.pt` | `baseline_3epoch/variant_b_s1_film_retain_neg/checkpoints/best_dev.pt` | 8,317,056 | `7de6fb62390eb11e1ac4f4ff9fa0504ac95dad6e5293db0a38f67c5e6442c83e` |
| `variant_b_s1_film_retain_neg` | `epoch_01.pt` | `baseline_3epoch/variant_b_s1_film_retain_neg/checkpoints/epoch_01.pt` | 8,317,504 | `76d1f3282598bb1f1124dec7e9a10d954d7b59d336e956915aabe2e3a5057b47` |
| `variant_b_s1_film_retain_neg` | `epoch_02.pt` | `baseline_3epoch/variant_b_s1_film_retain_neg/checkpoints/epoch_02.pt` | 8,317,504 | `3bc7d1949dcc9c7dd489ceb2356c83e021b8ba324254e51d6c14f914e51d1612` |
| `variant_b_s1_film_retain_neg` | `epoch_03.pt` | `baseline_3epoch/variant_b_s1_film_retain_neg/checkpoints/epoch_03.pt` | 8,317,504 | `7a26bfde52c785b003d374f751575410c2e475adb19a188522e2ecbaf01def9e` |
| `variant_c_s1_film_ext_conf` | `best_dev.pt` | `baseline_3epoch/variant_c_s1_film_ext_conf/checkpoints/best_dev.pt` | 8,317,056 | `1fa13c852e08949a417a430c9fbf9aa156e452b7f37e5fb47065e0f737a31348` |
| `variant_c_s1_film_ext_conf` | `epoch_01.pt` | `baseline_3epoch/variant_c_s1_film_ext_conf/checkpoints/epoch_01.pt` | 8,317,440 | `4f2c70862483206a44fb7514ad24de714173fb1f0374adecda378a009a41257e` |
| `variant_c_s1_film_ext_conf` | `epoch_02.pt` | `baseline_3epoch/variant_c_s1_film_ext_conf/checkpoints/epoch_02.pt` | 8,317,440 | `b045f51c7116b0ebc81e51aad08d98d0570e4c3aba91cf13d8594b56c4a4154f` |
| `variant_c_s1_film_ext_conf` | `epoch_03.pt` | `baseline_3epoch/variant_c_s1_film_ext_conf/checkpoints/epoch_03.pt` | 8,317,440 | `31977723006160200d625ccaf488dc45c1c23d02bd12b205643040b9671dd50e` |

### 4B. Excluded Full-Dev Prediction Exports & Archives

| Artifact | Archive Path | Size (B) | SHA256 |
|---|---|---:|---|
| `legacy_s1_film/dev_predictions_best.json` | `baseline_3epoch/legacy_s1_film/dev_predictions_best.json` | 39,214,795 | `0f1fa569ea0f49538bd61f69963aea19d44551bc312f0e9960ee8268f727a96a` |
| `legacy_s1_ggnn/dev_predictions_best.json` | `baseline_3epoch/legacy_s1_ggnn/dev_predictions_best.json` | 39,296,604 | `3d8c3e32959ac8a3b9a27a26d0e532399df6ac2959e4c2ed80eb917404932d36` |
| `variant_b_s1_film_retain_neg/dev_predictions_best.json` | `baseline_3epoch/variant_b_s1_film_retain_neg/dev_predictions_best.json` | 39,233,798 | `1bb82ab4d41358832f3b19e5c95c920aa98f75e6d51692491469ad26bf3af0cd` |
| `variant_c_s1_film_ext_conf/dev_predictions_best.json` | `baseline_3epoch/variant_c_s1_film_ext_conf/dev_predictions_best.json` | 39,318,662 | `0c2c36b22a99700bdbdc8d3886069a5ec4a4b5c96416cd50652e50b3d868370a` |
| Nested Kaggle Results ZIP | `baseline_3epoch_results.zip` | 126,449,926 | `1d335cb1bb7989c6432ab54e550c3f24ca8366efad3c3044371c3fce0494edfe` |
| Outer Local Results ZIP | `kaggle_outputs/stage3b_baselines_b16ac6f/results.zip` | 289,694,566 | `fc56a61dc188b03dd0c68d888d36e3e7d7e1b85a6ff9fb6f842472e652f08f4f` |

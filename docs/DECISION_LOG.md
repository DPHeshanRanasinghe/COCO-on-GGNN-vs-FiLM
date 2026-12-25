# Reproducibility Foundation Decision Log

**Branch:** `repro/foundation-2026-12-25`  
**Base Commit:** `main` (`8879d26de62e8abbc4e92889c92b5b2fcc0fd80d`)  
**Date:** 2026-12-25  
**Scope:** Reconciles differences between the external evidence audit/handoff (`D:/hrana/task_aware_detection_audit_2026-12-25.md` and `AGY_reproducibility_handoff/`) and direct local repository, binary artifact, and primary-source verification.

---

## D1. Branch Base (`main` `8879d26` vs. `feat/mobileclip2-s0` `24721e6`)

- **Decision:** Branch `repro/foundation-2026-12-25` directly from `main` (`8879d26de62e8abbc4e92889c92b5b2fcc0fd80d`) rather than `feat/mobileclip2-s0` (`24721e6cea37e63f75666cb5dabd7398e00e2b94`).
- **Evidence & Rationale:**
  1. **Historical artifact preservation & GGNN parity:** `24721e6` deleted the entire `GGNN/` directory (`GGNN/Outputs/results_v2.json`, `GGNN/train.py`, `GGNN/test.py`, `GGNN/Notebook.ipynb`). Starting from `24721e6` breaks direct access to historical GGNN artifacts and prevents controlled legacy FiLM-vs-GGNN parity checks.
  2. **Confounded unverified feature changes:** `24721e6` simultaneously changed six experimental variables without a verified evaluation run (encoder swap to MobileCLIP2-S0, 8 epochs, weighted BCE, cosine LR schedule, hardcoded Kaggle paths, `local_test.py` confidence-modulation drift, and unsupported FPGA/hardware claims in `dvcon_findings_report.md`).
  3. **Patch applicability failure:** `git apply --check` of `AGY_reproducibility_handoff/reproducibility.patch` fails on **both** `main` and `24721e6`. Specifically, `24721e6:README.md` is 6,635 bytes / 224 lines while the bundle's `README` baseline is 6,636 bytes / 225 lines (an extra trailing newline), compounded by Windows `core.autocrlf=true`.

## D2. Selective Integration vs. Blind Patch Application

- **Decision:** Selectively integrate reviewed foundation components rather than applying `reproducibility.patch` verbatim.
- **What was integrated:** `taskbench/protocol.py`, `taskbench/validate_data.py`, `configs/cvpr2019_lfs_manifest.json`, `tests/test_protocol.py`, and a locally verified `manifests/historical_artifacts.json`.
- **What was excluded:** `BUNDLE_README.md` and the `24721e6`-specific `README.md` replacement.
- **Historical preservation rule:** All existing historical files on `main` (`FiLM/*`, `GGNN/*`, and `README.md`) remain byte-for-byte untouched so historical provenance is never conflated with new foundation code.

## D3. Unified Package Namespace (`taskbench/` vs. `src/taskdet/`)

- **Decision:** Consolidate all reusable code under a single root package `taskbench/`.
- **Rationale:** Keeping one namespace at repository root allows `python -m taskbench.*` invocations to run identically on local Windows checkouts and in Kaggle notebook runtimes without editable-install (`pip install -e .`) or `PYTHONPATH=src` hacks, avoiding split namespaces between `taskbench/` and `src/taskdet/`.

## D4. Legacy Mathematics vs. One-Factor Experimental Progression (A → B → C)

- **Decision:** Separate exact historical reproduction configurations from controlled experimental ablations using explicit config contracts (keeping `MobileCLIP-S1` fixed with zero new architectures or encoder swaps in this foundation pass). Changing both `retain_negative_pairs` and `internal_confidence` simultaneously is **not** a single-factor ablation; instead, we define an explicit one-factor progression **A → B → C** for FiLM (alongside `configs/legacy_s1_ggnn.json` for legacy GGNN parity):
  - **A (`configs/legacy_s1_film.json`) — Historical-equivalent baseline:** Preserves exact `main` mathematics (`variant_kind="legacy"`, `head_id="film_legacy"`, `score_semantics="prob_sigmoid_in_head"`, `internal_confidence=true`, `external_confidence=true`, `loss_type="bce"`, `retain_negative_pairs=false`). `configs/legacy_s1_ggnn.json` preserves exact historical GGNN parity (`head_id="ggnn_legacy"`, `ggnn_steps=3`, `graph_normalization="none"`).
  - **B (`configs/variant_b_s1_film_retain_neg.json`) — Single-factor negative-pair retention:** Identical to A in head, loss, and confidence handling, changing **only** `retain_negative_pairs=true` (`variant_kind="experimental_variant"`, `head_id="film_legacy"`, `score_semantics="prob_sigmoid_in_head"`, `internal_confidence=true`, `external_confidence=true`, `loss_type="bce"`).
  - **C (`configs/variant_c_s1_film_ext_conf.json`) — Single-factor external-only confidence:** Identical to B (`retain_negative_pairs=true`), removing internal confidence modulation (`internal_confidence=false`, `head_id="film_ext_conf"`, `score_semantics="logits_bce_with_logits"`, `loss_type="bce_with_logits"`). Switching from `Sigmoid + BCELoss` to raw logits `+ BCEWithLogitsLoss` is mathematically equivalent (not a second experimental factor) and is verified by an explicit numerical parity unit test in `tests/test_foundation.py` checking forward probabilities, loss values, parameter gradients, and inference ranking scores for identical weights and inputs.
  - **Training equivalence of B and C:** Variants B and C are training-equivalent when trained on ground-truth boxes with `det_scores = 1.0` (apart from the parity-verified `Sigmoid+BCE` vs. `logits+BCEWithLogits` numerical formulation); their intended distinction is detector-confidence handling (`confs < 1.0`) at inference time.

## D5. Deterministic Grouped Fit/Dev Split & Untouched Official Test Set

- **Decision:** Partition official training data using a single deterministic 80/20 image-ID-grouped split (`seed=42`, `fraction=0.2`) derived strictly from official training image IDs (`taskbench.validate_data.grouped_split`).
- **Invariants:**
  - Repeated images across the 14 COCO-Tasks tasks are kept in the same partition (zero image-ID leakage between fit and dev).
  - Official test image IDs are verified disjoint from fit/dev and remain strictly untouched during training, hyperparameter selection, threshold tuning, and checkpoint selection.

## D6. Local Binary Checkpoint & Notebook Inspection Reconciliation

- **External Audit Limitation:** The external Linux audit could not fetch the four binary `.pth` checkpoints or the two ~9 MB `main` notebooks (`FiLM/Notebook.ipynb`: 8,896,768 B; `GGNN/Notebook.ipynb`: 8,910,025 B) through the GitHub connector.
- **Local Verification:** Direct inspection on the local Windows checkout of `main` (`8879d26`) verified:
  - All four `.pth` files (`film_epoch1.pth`, `film_epoch2.pth`, `film_epoch3.pth`, `film_final.pth`) are raw `collections.OrderedDict` state dicts containing exactly 14 `torch.float32` tensors totaling `690,177` parameters, with zero embedded metadata (no encoder ID, prompt list, optimizer state, or scoring contract).
  - `film_epoch3.pth` (`2,766,601` B) and `film_final.pth` (`2,766,581` B) have bitwise identical tensors across all 14 keys (`torch.equal == True` for every key); the 20-byte file size difference is solely the PyTorch zip internal archive prefix (`film_epoch3/` vs `film_final/`).
  - All 6 historical artifact hashes (`sha256` and `git_blob_sha1`) and exact sizes are recorded in `manifests/historical_artifacts.json`.
- **Reconciled Status:** Despite full binary inspection, checkpoint-to-prediction-to-metric provenance remains `historical_reported` (unverified) because the committed `main` notebooks invoked external Kaggle script paths without archived prediction JSONs or run manifests.

## D7. `iscrowd` Handling in Evaluation

- **Audit Discrepancy:** Local code review flagged `build_gt_coco` hardcoding `"iscrowd": 0` as a potential COCOeval penalty risk, whereas direct dataset payload inspection of all 28 official `cvpr2019` JSONs verified `iscrowd == 0` for all `642,665` annotations.
- **Decision:** `taskbench/evaluation.py` preserves `ann.get("iscrowd", 0)` defensively. This introduces zero numerical regression on official `cvpr2019` payloads while preventing silent distortion if crowd annotations exist in original COCO completeness audits or future datasets.

## D8. Reference Paper Baseline (`0.3061` vs. Sawatzky et al., CVPR 2019)

- **Reconciled Finding:** Both the external audit and local primary-source verification agree that `main:README.md` (lines 172–193) is internally inconsistent: its 14 entries labeled `"Paper GGNN"` average `0.299007` (`4.1861 / 14`), not the printed `0.3061` (`+0.007093` error).
- **Supplemental PDF Verification:** Direct inspection of Sawatzky et al. CVPR 2019 (Main Paper Tables 2–3 and 10-page Supplementary Material Tables 2–5) confirmed that **no published row** matches `main:README.md`'s 4-decimal numbers (all published AP@0.5 values are 3-decimal 3-seed means):
  - **Table 2 (`proposed + fusion`, AP@0.5):** Faster R-CNN `0.326`, YOLOv2 `0.332`, GT boxes `0.742`.
  - **Table 3 (`proposed` without fusion, AP@0.5):** Faster R-CNN `0.318`, GT boxes `0.771`.
- **Decision:** Treat `main:README.md`'s `"Paper GGNN"` column as historical/unverified (left untouched on `main` per D2) and cite exact verified CVPR 2019 table rows in all new documentation and benchmark reports.

## D9. Local Environment Limitations & Verification Scope

- **Observed Local Environment (Windows, Python 3.13.5):**
  - Installed: `torch 2.8.0+cpu`, `numpy 2.2.6`, `PIL 11.3.0`, `scipy 1.16.2`, `sklearn 1.7.2`.
  - Unavailable locally: `pycocotools`, `open_clip`, `ultralytics`, CUDA GPU (`torch.cuda.is_available() == False`), COCO 2014 images, and COCO-Tasks Git-LFS JSON payloads.
- **Decision:** Local test suites (`tests/test_protocol.py` and foundation tests) verify unit, synthetic, contract, split, and mathematical parity logic **only**. Zero real-dataset validation, training convergence, or benchmark accuracy claims are made from local runs (`manifests/historical_artifacts.json` retains `"new_measured_results": []`). Full data validation, training, and COCOeval scoring require a Kaggle/GPU runtime with pinned dependencies and verified official datasets.

## D10. Official `cvpr2019` Schema Findings & Deviations from Supplied `proposed-files`

- **Independent Review Findings (Verified Against Live Official `coco-tasks/dataset@cvpr2019`):**
  1. **String `"info"` field across official JSONs:** Official `cvpr2019` annotation files store `"info": "COCO-Tasks Dataset."` (a plain string rather than a COCO mapping). Calling `dict(raw_task_data.get("info", {}))` crashes on all 28 official files.
  2. **Zero-height non-preferred annotation in `task_8_test.json`:** Official `task_8_test.json` contains real annotation `id=918` (`image_id=200365`, `category_id=0` non-preferred, `COCO_category_id=58`) with `bbox = [296.65, 388.33, 1.03, 0.0]` (`h = 0.0`). Calling `checked_box(a["bbox"])` unconditionally — as done in the supplied `proposed-files/taskbench/validate_data.py` — would fail validation on the genuine official `cvpr2019` release and block Kaggle preflight split generation.
- **Decision:** Improve upon `proposed-files/taskbench/validate_data.py` and harden `taskbench/evaluation.py` rather than copying the supplied validator verbatim:
  - `taskbench/evaluation.py` (`build_gt_coco`) safely normalizes non-mapping `info` (e.g., `"COCO-Tasks Dataset."` → `{"description": "COCO-Tasks Dataset."}`), skips non-preferred annotations (`category_id == 0`) after checking 4 finite non-negative box values (`w >= 0, h >= 0`), and enforces strict `checked_box` (`w > 0, h > 0`) on all preferred annotations (`category_id == 1`).
  - `taskbench/validate_data.py` (`validate`) strictly hard-fails on preferred (`category_id == 1`) boxes with `w <= 0` or `h <= 0` and on any annotation with non-finite or negative dimensions, while visibly recording zero-width/zero-height non-preferred (`category_id == 0`) boxes in each task row (`degenerate_nonpreferred_boxes` and `degenerate_nonpreferred_annotation_ids`) without failing `status`.

## D11. Portable Kaggle Source Bundle, Real `pycocotools` Integration Tests, and Preflight UX

- **Portable Kaggle Source Bundle (`taskbench/bundle.py` & `taskbench/manifest.py`):**
  - Uploading a raw repository directory or ZIP to Kaggle typically omits `.git/` and wastes ~26 MB on large non-test historical artifacts (`FiLM/Notebook.ipynb` ~8.9 MB, `GGNN/Notebook.ipynb` ~8.9 MB, and `film_epoch{1,2,3}.pth` ~8.3 MB total).
  - `taskbench/bundle.py` builds a deterministic ZIP containing only portable source, configs, docs, manifests, notebooks, tests, and minimal test-required historical files (`FiLM/{train,test}.py`, `GGNN/{train,test}.py`, `FiLM/Outputs/film_final.pth`, `FiLM/Outputs/results_film.json`, `GGNN/Outputs/results_v2.json`), while embedding a root `BUNDLE_PROVENANCE.json` recording source git commit/branch/dirty status, SHA256/size for every included file, and SHA256/size/reason for every excluded historical artifact.
  - `taskbench/manifest.py` (`collect_git_state`) falls back to `BUNDLE_PROVENANCE.json` (`source="bundle_provenance"`, `git_repo_present=False`) when `.git` is absent so Kaggle runs retain verifiable commit and bundle provenance without fabricating git state.
- **Real `pycocotools` Integration Tests (`tests/test_pycocotools_integration.py`):**
  - Mocked `COCO`/`COCOeval` tests cannot prove runtime compatibility with upstream `pycocotools` Cython/NumPy internals (such as `loadRes([])` crashes or 101-point precision-recall interpolation on negative images).
  - `tests/test_pycocotools_integration.py` exercises actual `pycocotools.coco.COCO` and `pycocotools.cocoeval.COCOeval` across six concrete scenarios (perfect prediction, wrong prediction, negative-image FP penalty, multi-preferred AP vs. selection metrics, empty predictions via `create_empty_coco_dt`, and `cvpr2019` string `"info"` + non-preferred `h=0.0` box). It skips cleanly locally where `pycocotools` is absent and runs strictly inside `notebooks/00_kaggle_preflight.ipynb` when `pycocotools` is installed (explicitly logging `"skipped_missing_pycocotools"` otherwise).
- **Preflight CPU/I/O Clarity & Per-Task Coverage Reporting (`notebooks/00_kaggle_preflight.ipynb` & `taskbench/validate_data.py`):**
  - Full image decoding and 28-file data validation are CPU/I/O-bound and do **not** require GPU acceleration; the preflight notebook states this explicitly so users can conserve Kaggle GPU quota while still recording hardware metadata when present.
  - Preflight outputs categorized dependency readiness (`preflight_required`, `foundation_tests_required`, `coco_eval_required`, `training_pipeline_required`) and a 14-row per-task fit/dev positive, negative-only, annotation-free, and preferred-object coverage table flagging any zero-count partitions.

## D12. Preserved Kaggle Preflight Evidence & Bounded GPU Smoke Pipeline Contracts

- **Verified Kaggle CPU Preflight Evidence (`manifests/preflight_150a540/`):**
  - Preserved all four verified Kaggle CPU preflight outputs from `coco_tasks_preflight_150a540.zip` (`sha256=cedcd792...`, run on commit `150a5406edb6f7afd8a34fe5f5c737d2d21c4da7`) alongside `PREFLIGHT_EVIDENCE.json`: `preflight_manifest.json`, `preflight_env_manifest.json`, `grouped_split_seed42.json`, and `data_validation.json` (all SHA256s cross-checked against `preflight_manifest.json`).
  - Verified facts: `dataset_fingerprint=0f6f03f3...`, `split_fingerprint=e5648f4c...` (`24,243` fit / `6,061` dev unique train IDs, zero overlap with `9,505` official test IDs), full image `decode` check (`30,304` train + `9,505` test images, `0` missing, `0` corrupt, `1` logged degenerate non-preferred box), `pycocotools_integration="passed"`, and `evaluation_readiness_gate="passed"`.
  - **Scope boundary:** This is strictly **preflight data and environment evidence only** (`contains_model_performance_results: false`). Zero training or model accuracy claims are made, and `annotation_completeness_vs_original_coco` remains `"not_checked"`.
- **Bounded GPU Smoke Pipeline Design Contracts (`taskbench/encoders.py`, `taskbench/smoke.py`, `notebooks/01_kaggle_gpu_smoke.ipynb`):**
  - **Split & scope lock:** Reuses the verified `grouped_split_seed42.json` (`e5648f4c...`), selecting a deterministic coverage-first smoke subset (~64 unique fit IDs, ~32 unique dev IDs) drawn strictly from official `train` JSONs (`task_*_test.json` is never opened; official test evaluation stays disabled). Runs 100 optimizer steps on frozen `MobileCLIP-S1`/`datacompdr` + shared legacy FiLM head (`configs/legacy_s1_film.json`) with zero architecture or encoder changes.
  - **Explicit data & crop policy:** Honors `config.retain_negative_pairs` on fit while preserving all declared dev pairs (positive, negative-only, and annotation-free) with full ledger counts. Degenerate preferred boxes (`category_id == 1` with zero/negative width/height or empty clamped crop) **hard-fail with `ValueError`**; degenerate non-preferred boxes (`category_id == 0`) are **visibly skipped and logged** — never silently substituted with a whole-image `(0, 0, W, H)` crop.
  - **Runtime verification gates:** Verifies frozen encoder weight immutability (`compute_module_weights_sha256` before/after + `assert_module_frozen`), finite loss/gradients, strict contract-enforced checkpoint reload parity (plus contract-drift rejection), and interrupted/resumed step-50→100 training parity (`capture_rng_state`/`restore_rng_state` under `weights_only=True`).
  - **Dev-only diagnostic evaluation & dependency safety:** Evaluates the reloaded head on smoke dev GT boxes (`confs=1.0`) via shared `taskbench.evaluation.evaluate_all_tasks` (explicitly tagged `diagnostic_smoke_only: true`, `official_test_evaluated: false`). `notebooks/01_kaggle_gpu_smoke.ipynb` pins preinstalled Kaggle CUDA `torch`/`torchvision` via a generated `torch_constraints.txt` so installing missing `open-clip-torch`/`pycocotools` never silently overwrites the CUDA PyTorch build.

## D13. Verified Kaggle GPU Smoke Evidence (`manifests/gpu_smoke_685cb68/`)

- **Archived Verified Smoke Evidence (`manifests/gpu_smoke_685cb68/`):**
  - Preserved all 8 lightweight verified outputs from external archive `kaggle_outputs/gpu_smoke_685cb68/results.zip` (`14,823,893` B, `sha256=6f3f78e6...`, run on commit `685cb688dacc3facde7d124c3dc994e62803c60e`, `is_dirty=false`, `bundle_provenance_sha256=219d6f61...`) alongside `SMOKE_EVIDENCE.json`: `smoke_run_manifest.json`, `smoke_env_manifest.json`, `smoke_config.json`, `smoke_subset.json`, `smoke_step_log.json`, `smoke_dev_eval.json`, `smoke_subprocess.log`, and `torch_constraints.txt`.
  - Excluded heavy binary smoke checkpoints (`smoke_checkpoint_step50.pt`: `8,315,330` B, `sha256=b38b1913...`; `smoke_checkpoint_final.pt`: `8,315,265` B, `sha256=841d2066...`) and `__huggingface_repos__.json` (`180` B, `sha256=3de7aedb...`) from git while recording their verified SHA256 hashes, sizes, and HF commit (`apple/MobileCLIP-S1-OpenCLIP@59d35241...`) in `SMOKE_EVIDENCE.json`. Historical files (`README.md`, `manifests/historical_artifacts.json`, `manifests/preflight_150a540/*`, `FiLM/*`, `GGNN/*`) remain untouched per D2.
- **Verified GPU Execution & Continuity Findings:**
  - **Runtime, duration scope & Kaggle provenance:** Ran on Kaggle CUDA `13.0` (`cuda:0`, 2x `Tesla T4` attached) with `torch 2.11.0+cu130`, `torchvision 0.26.0+cu130` preserved intact via `torch_constraints.txt`, `open_clip 4.3.0`, and `pycocotools 2.0.11`. Recorded `pipeline_duration_seconds=69.862 s` (`smoke_env_manifest.created_utc` `2026-12-25T11:23:24Z` → `smoke_run_manifest.created_utc` `11:24:33Z`) covers the smoke pipeline execution only (excluding Kaggle notebook startup, pip installs, and pre-subprocess setup); `total_kaggle_runtime_seconds="unknown"`. Raw archived files evidence only Kaggle paths (`/kaggle/input/datasets/dpheshanranasinghe/coco-tasks-repro-code/coco_tasks_repro_685cb68`, `/kaggle/working/gpu_smoke`); Kaggle notebook name/slug and version are not evidenced and recorded as `"unknown"`.
  - **Preflight continuity & strict split isolation:** Matches `manifests/preflight_150a540/` `dataset_fingerprint=0f6f03f3...` and `split_fingerprint=e5648f4c...`; deterministic smoke subset `48a39ec1...` covers 14/14 tasks (`64` unique fit IDs → `57` retained positive pairs / `67` negative-only dropped / `1` annotation-free skipped under `legacy_s1_film`; `32` unique dev IDs → `78` declared & retained task-image pairs; `0` skipped degenerate boxes; `silent_whole_image_fallback_used=false`).
  - **Training & parity gates (all passed):** Frozen `MobileCLIP-S1`/`datacompdr` weights verified unchanged (`weights_sha256_before == weights_sha256_after == 746742d3...`); 100 optimizer steps with all losses and gradients finite (`first_loss=0.671133` → `final_loss=0.458908`, `max_param_delta_from_init=0.087540`); checkpoint reload parity exact (`max_abs_param_diff=0.0`, `max_abs_probe_diff=0.0`, `mutated_contract_rejected=true`); step-50→100 resume parity exact (`max_abs_step_loss_diff=0.0`, `max_abs_final_param_diff=0.0`).
  - **Diagnostic dev GT-box eval & scope boundary:** 14/14 tasks complete across **78 task-image pairs across 32 unique dev images** (`703` detections, `macro_ap50=0.341871`, `macro_ap_coco=0.341871`, `top1_success_positive=0.375` [15/40], `negative_false_selection_rate=0.9737` [37/38] with `abstain_below=null`). Diagnostic model metrics are present (`contains_diagnostic_model_metrics: true`, `diagnostic_smoke_only: true`), whereas benchmark and official-test results are strictly absent (`contains_benchmark_results: false`, `contains_official_test_results: false`, `official_test_evaluated: false`): only `legacy_s1_film` was exercised (GGNN and variants B/C not yet run), and zero benchmark or official-test accuracy claims are made.

## D14. Bounded Stage-2 Multi-Config Parity, Pinned YOLOv8n Smoke-Dev Cache & Shared Detector/Oracle Evaluation

- **Scope & Continuity Lock:**
  - Extends bounded GPU smoke verification without full training, full-data caching, architecture changes, or official-test evaluation (`official_test_evaluated: false`; `task_*_test.json` is never opened).
  - Reuses the exact verified 64-fit / 32-dev subset (`manifests/gpu_smoke_685cb68/smoke_subset.json`, fingerprint `48a39ec15c4efda43a5d843eb87f656bfde839e145d8423c4560f52f3b80436a`), verified against `manifests/preflight_150a540/grouped_split_seed42.json` (`e5648f4c...`) and `official_test_excluded == true`.
- **Multi-Config Smoke Parity (`taskbench/smoke_stage2.py`):**
  - Runs the three remaining shipped configs (`configs/legacy_s1_ggnn.json`, `configs/variant_b_s1_film_retain_neg.json`, `configs/variant_c_s1_film_ext_conf.json`) for `100` optimizer steps each (`resume_check_step=50`) sharing ONE frozen `MobileCLIP-S1`/`datacompdr` encoder and GT crop cache, asserting `weights_sha256_before == weights_sha256_after` before and after every config and detector-crop stage.
  - Explicitly audits negative-pair retention (`legacy_s1_ggnn` drops negative-only fit pairs and takes `0` steps on them; Variants B and C retain all negative-only fit pairs with `dropped_negative_only_pairs == 0` and `steps_on_negative_only_pairs > 0`).
  - Verifies Variant B vs Variant C **GT-confidence equivalence** (`det_scores == 1.0`): exact identical initialization (`max_abs_init_param_diff == 0.0`), step-by-step loss parity (`<= 1e-5`), mean parameter parity (`<= 1e-5`; single-weight max tolerance `1e-3` to allow benign Adam `1/(sqrt(v)+1e-8)` 1-ULP amplification at ReLU boundaries), GT-dev score parity (`<= 1e-5`), and identical-weights GT-dev forward parity (`<= 1e-6`).
  - Verifies Variant B vs Variant C **non-unit detector confidence divergence** (`confs < 1.0`) both across trained heads and under identical weights, confirming B (internal+external conf) and C (external-only conf) diverge as designed when `confs < 1.0`.
- **Pinned YOLOv8n Smoke-Dev Candidate Cache (`taskbench/detectors.py`):**
  - Pure stdlib at import time (lazy `ultralytics`/`torch`/`PIL`/`numpy`), exporting the complete 80-class YOLO (`0..79`) → original COCO category ID (`1..90`, excluding the 10 unused IDs) mapping with a deterministic `coco_category_mapping_fingerprint`.
  - Runs pinned YOLOv8n (`yolov8n.pt`, `conf=0.2`, `iou=0.7`, `imgsz=640`, `max_det=300`) once per unique image restricted strictly to the 32 smoke-dev images (hard anti-full-data guard), clamping boxes with explicit degenerate-box skip logging (never silent whole-image fallback), deterministic candidate sorting, empty-candidate preservation (`candidates: []`), and verifiable `cache_fingerprint`.
- **Shared Detector-Box & Oracle Selection Evaluation (`taskbench/evaluation.py`):**
  - Extends `evaluate_all_tasks` backward-compatibly with `total_task_image_pairs`, `unique_expected_images`, and `unique_processed_images` so task-image pairs and unique images are never conflated.
  - Adds `build_candidate_and_negative_audit`, `evaluate_detector_box_all_tasks`, and `evaluate_oracle_selection_all_tasks` wired directly through `evaluate_all_tasks`, explicitly auditing empty-candidate images, negative-only pairs, annotation-free pairs, proposal recall (`preferred_proposal_image_recall`, `oracle_preferred_instance_recall`), `conditional_selection_accuracy`, `negative_false_selection_rate`, and proposal-limited oracle COCO AP@0.5 ceiling (`conditional_selection_accuracy == 1.0`, `negative_false_selection_rate == 0.0`).
- **Historical Checkpoint Quarantine & Runnable Kaggle Stage-2 Notebook (`notebooks/02_kaggle_gpu_smoke_stage2.ipynb`):**
  - Controlled Stage-2 checks use **fit-only smoke-trained heads exclusively**. Historical `FiLM/Outputs/film_final.pth` predates `grouped_split_seed42.json` (potential dev leakage) and is **OFF by default**; if explicitly opted in via `--historical-compat-checkpoint`, it is non-destructively migrated into the runtime output dir and strictly quarantined (`clean_dev_baseline: false`, `potential_dev_leakage_pre_grouped_split: true`, `compatibility_diagnostic_only: true`, never mixed into controlled baseline tables).
  - `notebooks/02_kaggle_gpu_smoke_stage2.ipynb` pins Kaggle's preinstalled CUDA `torch`/`torchvision` via `torch_constraints.txt`, enforces exact `ultralytics==8.3.100` (checking installed version metadata rather than presence alone, verifying all pins in a fresh subprocess, and passing `--expected-ultralytics-version 8.3.100`), launches `python -m taskbench.smoke_stage2` from a writable runtime `cwd` (`RUNTIME_DIR`, `DETECTOR_WEIGHTS_DIR`, `ULTRALYTICS_CONFIG_DIR`, `HF_HOME`, `TORCH_HOME`, `MPLCONFIGDIR`, `PYTHONDONTWRITEBYTECODE=1`) so zero files are ever written into read-only `/kaggle/input`, strictly validates all exported JSONs (`parse_constant` rejecting `NaN`/`Inf`), and packages outputs (excluding `runtime/` caches) to `/kaggle/working/stage2_smoke_results.zip`. All outputs are strictly diagnostic smoke only (`contains_benchmark_results: false`).






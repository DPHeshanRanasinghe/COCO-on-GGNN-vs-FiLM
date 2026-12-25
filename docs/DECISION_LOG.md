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

## D4. Legacy Mathematics vs. Experimental Variants

- **Decision:** Separate exact historical reproduction configurations from controlled experimental ablations using explicit config contracts (no new architectures or encoder swaps in this foundation pass).
- **Details:**
  - `configs/legacy_s1_film.json` and `configs/legacy_s1_ggnn.json` preserve exact historical `main` mathematics: `internal_confidence=True`, `Sigmoid` inside the scoring head, external `confs * scores` ranking product, and `retain_negative_pairs=False`.
  - `configs/variant_s1_film_ext_conf.json` isolates the single-factor corrected variant: external-only confidence (`internal_confidence=False`), raw logit outputs (`BCEWithLogitsLoss`), and retained negative-only pairs (`retain_negative_pairs=True`).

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


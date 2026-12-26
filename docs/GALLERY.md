# Qualitative 14-Task Comparison Gallery Specification

> **Status: Pending Execution** — Official-test qualitative overlays have not yet been generated. No placeholder PNGs or broken image links are committed. After running [notebooks/05_kaggle_official_test_and_gallery.ipynb](../notebooks/05_kaggle_official_test_and_gallery.ipynb) (or `python -m taskbench.visualize` below) on actual COCO `val2014` images and saved official-test prediction JSONs, the rendered gallery PNGs and manifest populate this view cleanly.

---

## Scope & Scientific Guardrails

- **Supported task interface:** Covers **only the 14 COCO-Tasks benchmark prompts** (`supported_task_interface: "14_coco_tasks_benchmark_prompts_only"`).
- **Saved predictions + real COCO JPEGs only:** `taskbench.visualize` never runs model inference and never fabricates images; it loads saved prediction JSONs and actual COCO JPEGs from disk (hard-failing if an image is missing) and binds checkpoint/split provenance from verified manifests (`do_not_tune_on_gallery: true`).
- **No tuning on gallery examples:** Gallery outputs are strictly for qualitative inspection after locked evaluation. Do not adjust thresholds, prompts, or hyperparameters based on gallery examples.

---

## Deterministic Selection Rule (Zero Randomness)

`taskbench.visualize.select_gallery_examples` uses a deterministic, zero-RNG two-phase selection rule over all evaluated `(task_id, image_id)` pairs for `legacy_s1_film` and `legacy_s1_ggnn` (`iou_threshold = 0.5` against non-crowd preferred GT annotations `category_id == 1, iscrowd == 0`, using exact `protocol.selection_metrics` `(score, -original_index)` tie-breaking):

1. **Five explicit outcome categories:**
   - `both_hit` — positive pair where both Legacy FiLM and Legacy GGNN Top-1 achieve `IoU >= 0.5` with a preferred GT box.
   - `film_only_hit` — positive pair where Legacy FiLM Top-1 hits and Legacy GGNN Top-1 misses.
   - `ggnn_only_hit` — positive pair where Legacy GGNN Top-1 hits and Legacy FiLM Top-1 misses.
   - `both_miss` — positive pair where both models' Top-1 predictions miss `IoU >= 0.5`.
   - `negative_pair` — task-image pair with `0` preferred GT objects (illustrating false selection under `abstain_below = None` or empty-candidate abstention).
2. **Two-phase coverage:**
   - **Phase 1 (14-task coverage):** Selects 1 representative pair for each task `1..14`, rotating deterministically across all 5 categories using canonical score/margin contrast tie-broken by `(image_id, task_id)`.
   - **Phase 2 (category completeness):** Adds non-duplicate pairs so every one of the 5 categories has at least `min_per_category` (default `2`) examples when available in the dataset.
3. **Honest unavailable-category reporting:** If any category has `0` (or fewer than requested) eligible pairs in the evaluated split, `unavailable_categories` and `category_shortfalls` are recorded explicitly in `gallery_manifest.json` and the generated `GALLERY.md` — examples are never fabricated or mislabelled.

---

## Visual Layout & Legend

Each rendered PNG is a crisp 3-panel side-by-side comparison (`Ground Truth (Suitable Objects)` | `Legacy FiLM` | `Legacy GGNN`) with a header banner displaying the exact COCO-Tasks prompt, `image_id`, `split`, and outcome category:

- **Panel 1 — Ground Truth:** All preferred GT boxes (`category_id == 1`) in solid green (`GT preferred`). Negative pairs display an explicit banner: *"Negative task-image pair (0 preferred GT objects)"*.
- **Panels 2 & 3 — Legacy FiLM & Legacy GGNN:**
  - **Top-1 selected object:** Thick (`5 px`) solid high-contrast box — **cyan/blue** when `IoU >= 0.5` hit, **orange-red** when miss or negative false selection — with a solid badge reading `TOP-1: score=<s:.3f> | det=<d:.3f>`.
  - **Runner-up candidates (`#2`, `#3`, up to `max_extra_candidates = 2`):** Thin (`2 px`) dashed muted amber boxes with lighter badges `#2: score=<s:.3f> | det=<d:.3f>`, clearly separated from Top-1.
  - **Explicit score separation:** Every drawn candidate separately displays **final task-conditioned score (`score=`)** and **upstream YOLOv8n detector confidence (`det=`)**.
  - **Empty candidates:** Images with `0` YOLOv8n detections (`conf >= 0.2`) display an explicit *"No YOLO candidates (conf >= 0.2)"* banner.

---

## Generation Command

Run via [notebooks/05_kaggle_official_test_and_gallery.ipynb](../notebooks/05_kaggle_official_test_and_gallery.ipynb) on Kaggle, or invoke directly once official-test predictions and COCO `val2014` images are available:

```bash
python -m taskbench.visualize \
    --annotations /path/to/coco-tasks-annotations \
    --images /path/to/coco/val2014 \
    --split-name official_test \
    --annotation-split test \
    --film-predictions /path/to/official_test_predictions_legacy_s1_film.json \
    --ggnn-predictions /path/to/official_test_predictions_legacy_s1_ggnn.json \
    --evidence-manifest manifests/legacy_baseline_evidence.json \
    --film-config-name legacy_s1_film \
    --ggnn-config-name legacy_s1_ggnn \
    --output-dir /path/to/output/gallery \
    --gallery-md /path/to/output/gallery/GALLERY.md \
    --readme-snippet /path/to/output/gallery/readme_gallery_snippet.md \
    --max-extra-candidates 2 \
    --min-per-category 2
```

---

## Dataset Attribution

- **COCO 2014:** Tsung-Yi Lin et al., *"Microsoft COCO: Common Objects in Context"*, ECCV 2014 ([cocodataset.org](https://cocodataset.org/)).
- **COCO-Tasks:** Johann Sawatzky, Yaser Souri, Christian Grund, Juergen Gall, *"What Object Should I Use? — Task Driven Object Detection"*, CVPR 2019 ([arXiv:1904.03000](https://arxiv.org/abs/1904.03000)).

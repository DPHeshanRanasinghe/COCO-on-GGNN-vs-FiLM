import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from taskbench.baseline_train import (
    BASELINE_SCHEMA_VERSION,
    DEFAULT_BASELINE_CONFIGS,
    POPULATION_POSITIVE_AND_NEGATIVE,
    POPULATION_POSITIVE_ONLY,
    SELECTION_METRIC_NAME,
    _resolve_cli_cache_paths,
    _select_best_epoch,
    build_arg_parser,
    compare_baseline_runs,
    main as baseline_cli_main,
    run_baseline_suite,
    run_baseline_training,
    training_population_for_config,
)
from taskbench.checkpoints import load_checkpoint
from taskbench.config import (
    ExperimentConfig,
    TASK_NUMBERS,
    TASK_PROMPTS,
    config_to_contract,
    load_config,
    task_prompts_fingerprint,
)
from taskbench.detectors import CallableDetectorAdapter, DetectorConfig
from taskbench.encoders import DeterministicStubEncoder
from taskbench.feature_cache import (
    build_all_baseline_caches,
    compute_cache_binding_fingerprint,
)
from taskbench.models import build_head
from taskbench.validate_data import compute_split_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_non_finite(token: str):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _load_strict_json(path: Path) -> dict:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite,
    )


class _FakeCOCO:
    def __init__(self):
        self.dataset = {}
        self.indexed = False

    def createIndex(self):
        self.indexed = True

    def loadRes(self, detections):
        if not detections:
            raise AssertionError("loadRes must NEVER be called with empty detections")
        dt = _FakeCOCO()
        dt.dataset = {
            "images": list(self.dataset.get("images", [])),
            "categories": list(self.dataset.get("categories", [])),
            "annotations": list(detections),
        }
        dt.createIndex()
        return dt


class _FakeParams:
    def __init__(self):
        self.catIds = [np.int64(1)]
        self.iouThrs = np.array([0.5, 0.75], dtype=np.float64)
        self.maxDets = [np.int64(1), np.int64(10), np.int64(100)]
        self.areaRngLbl = ["all", "small", "medium", "large"]


class _FakeCOCOeval:
    """Deterministic score-sensitive fake COCOeval that rewards higher scores on preferred boxes."""

    def __init__(self, coco_gt, coco_dt, iou_type):
        self.coco_gt = coco_gt
        self.coco_dt = coco_dt
        self.iou_type = iou_type
        self.params = _FakeParams()
        self.stats = None

    def evaluate(self):
        pass

    def accumulate(self):
        pass

    def summarize(self):
        dts = self.coco_dt.dataset.get("annotations", [])
        if not dts:
            self.stats = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            return
        gt_by_img = {}
        for ann in self.coco_gt.dataset.get("annotations", []):
            gt_by_img.setdefault(ann["image_id"], []).append(ann["bbox"])

        # Score-sensitive AP proxy: average top-1 score margin on positive images
        pos_hits = 0.0
        pos_total = 0
        dt_by_img = {}
        for det in dts:
            dt_by_img.setdefault(det["image_id"], []).append(det)

        for img_id, gts in gt_by_img.items():
            pos_total += 1
            cands = sorted(
                dt_by_img.get(img_id, []), key=lambda d: -float(d["score"])
            )
            if not cands:
                continue
            top_box = cands[0]["bbox"]
            top_score = max(0.0, min(1.0, float(cands[0]["score"])))
            # Simple match if top-left corner within 10px of any GT box
            matched = any(
                abs(top_box[0] - g[0]) <= 10.0 and abs(top_box[1] - g[1]) <= 10.0
                for g in gts
            )
            if matched:
                pos_hits += 0.5 + 0.5 * top_score
            else:
                pos_hits += 0.1 * top_score

        ap50 = round(min(1.0, max(0.0, pos_hits / max(1, pos_total))), 6)
        ap_coco = round(ap50 * 0.8, 6)
        ap75 = round(ap50 * 0.9, 6)
        self.stats = np.array([ap_coco, ap50, ap75], dtype=np.float64)


def _make_epoch_peaking_cocoeval(ap50_sequence: list[float]):
    """Build a FakeCOCOeval subclass returning scripted per-epoch AP50 values."""
    state = {"call_count": 0}

    class _ScriptedCOCOeval(_FakeCOCOeval):
        def summarize(self):
            # 14 tasks per epoch evaluation
            idx = state["call_count"] // 14
            state["call_count"] += 1
            val = ap50_sequence[min(idx, len(ap50_sequence) - 1)]
            self.stats = np.array(
                [round(val * 0.8, 6), round(val, 6), round(val * 0.9, 6)],
                dtype=np.float64,
            )

    return _ScriptedCOCOeval


def _build_synthetic_dataset_and_caches(root: Path, *, feature_dim: int = 512) -> dict:
    """Create a 14-task train-only synthetic dataset + full sharded caches & parity reports."""
    ann_dir = root / "anns"
    img_dir = root / "train2014"
    cache_root = root / "caches"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    # 4 fit images + 4 dev images (strictly disjoint; ZERO task_*_test.json files)
    # fit: 101 (pos), 102 (pos), 103 (neg-only), 104 (ann-free)
    # dev: 201 (pos with non-unit detector boxes),
    #      202 (neg-only with non-unit detector box),
    #      203 (ann-free with non-unit detector box),
    #      204 (pos on odd tasks, neg-only on even tasks, EMPTY detector candidates!)
    fit_ids = [101, 102, 103, 104]
    dev_ids = [201, 202, 203, 204]
    all_ids = fit_ids + dev_ids

    for idx, img_id in enumerate(all_ids):
        color = ((idx * 43 + 19) % 255, (idx * 71 + 31) % 255, (idx * 103 + 59) % 255)
        img = Image.new("RGB", (320, 320), color=color)
        for x in range(20, 85):
            for y in range(20, 85):
                img.putpixel((x, y), (255 - color[0], (color[1] + 55) % 255, color[2]))
        for x in range(140, 205):
            for y in range(140, 205):
                img.putpixel((x, y), (color[0], 255 - color[1], (color[2] + 85) % 255))
        img.save(img_dir / f"{img_id}.jpg", format="JPEG")

    for task_id in TASK_NUMBERS:
        images = [
            {"id": img_id, "file_name": f"{img_id}.jpg", "width": 320, "height": 320}
            for img_id in all_ids
        ]
        anns = [
            {
                "id": task_id * 100 + 1,
                "image_id": 101,
                "category_id": 1,
                "COCO_category_id": 1,
                "bbox": [20.0, 20.0, 60.0, 60.0],
                "area": 3600.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 2,
                "image_id": 101,
                "category_id": 0,
                "COCO_category_id": 2,
                "bbox": [140.0, 140.0, 55.0, 55.0],
                "area": 3025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 3,
                "image_id": 102,
                "category_id": 1,
                "COCO_category_id": 1,
                "bbox": [30.0, 35.0, 55.0, 50.0],
                "area": 2750.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 4,
                "image_id": 103,
                "category_id": 0,
                "COCO_category_id": 3,
                "bbox": [150.0, 150.0, 45.0, 45.0],
                "area": 2025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 5,
                "image_id": 201,
                "category_id": 1,
                "COCO_category_id": 1,
                "bbox": [22.0, 22.0, 60.0, 60.0],
                "area": 3600.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 6,
                "image_id": 201,
                "category_id": 0,
                "COCO_category_id": 2,
                "bbox": [142.0, 142.0, 55.0, 55.0],
                "area": 3025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 7,
                "image_id": 202,
                "category_id": 0,
                "COCO_category_id": 4,
                "bbox": [190.0, 190.0, 45.0, 45.0],
                "area": 2025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 8,
                "image_id": 204,
                "category_id": 1 if (task_id % 2 == 1) else 0,
                "COCO_category_id": 1,
                "bbox": [28.0, 28.0, 50.0, 50.0],
                "area": 2500.0,
                "iscrowd": 0,
            },
        ]
        if task_id == 8:
            # Real cvpr2019 degenerate non-preferred h=0.0 box on fit and dev
            anns.append(
                {
                    "id": 918,
                    "image_id": 101,
                    "category_id": 0,
                    "COCO_category_id": 58,
                    "bbox": [220.0, 220.0, 1.03, 0.0],
                    "area": 0.0,
                    "iscrowd": 0,
                }
            )
            anns.append(
                {
                    "id": 919,
                    "image_id": 202,
                    "category_id": 0,
                    "COCO_category_id": 58,
                    "bbox": [220.0, 220.0, 1.03, 0.0],
                    "area": 0.0,
                    "iscrowd": 0,
                }
            )
        (ann_dir / f"task_{task_id}_train.json").write_text(
            json.dumps(
                {"info": "COCO-Tasks Dataset.", "images": images, "annotations": anns}
            ),
            encoding="utf-8",
        )

    dataset_fp = "a" * 64
    split_fp = compute_split_fingerprint(fit_ids, dev_ids)
    split_path = root / "grouped_split_seed42.json"
    split_path.write_text(
        json.dumps(
            {
                "seed": 42,
                "fraction": 0.2,
                "dataset_fingerprint": dataset_fp,
                "split_fingerprint": split_fp,
                "train_only_policy": {
                    "drawn_from": "official_train_only",
                    "official_test_excluded": True,
                    "fit_dev_disjoint": True,
                    "test_overlap_count": 0,
                },
                "fit_image_ids": fit_ids,
                "dev_image_ids": dev_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    encoder = DeterministicStubEncoder(
        feature_dim=feature_dim,
        device="cpu",
        model_name="MobileCLIP-S1",
        pretrained="datacompdr",
    )
    weights_sha = "b" * 64

    def _detect_fn(image_pil, image_id):
        stem = int(image_id)
        if stem == 201:
            return [
                {"bbox": [22.0, 22.0, 82.0, 82.0], "score": 0.88, "yolo_class_id": 0},
                {"bbox": [142.0, 142.0, 197.0, 197.0], "score": 0.62, "yolo_class_id": 1},
            ]
        if stem == 202:
            return [
                {"bbox": [190.0, 190.0, 235.0, 235.0], "score": 0.55, "yolo_class_id": 3},
            ]
        if stem == 203:
            return [
                {"bbox": [40.0, 40.0, 95.0, 95.0], "score": 0.41, "yolo_class_id": 2},
            ]
        if stem == 204:
            # Explicit empty-candidate dev image!
            return []
        raise AssertionError(f"Detector unexpectedly called on non-dev image: {stem}")

    det_cfg = DetectorConfig(weights_name="yolov8n.pt", conf=0.2, device="cpu")
    detector = CallableDetectorAdapter(
        _detect_fn,
        config=det_cfg,
        weights_sha256=weights_sha,
    )

    build_summary = build_all_baseline_caches(
        annotations_dir=ann_dir,
        train_images_dir=img_dir,
        split_path=split_path,
        output_dir=cache_root,
        encoder=encoder,
        encoder_model="MobileCLIP-S1",
        encoder_pretrained="datacompdr",
        feature_dim=feature_dim,
        detector=detector,
        storage_dtype="float32",
        shard_size=2,
        batch_size=8,
        resume=False,
        sample_images=4,
        seed=42,
        device="cpu",
        expected_fit_count=4,
        expected_dev_count=4,
        repo_root=REPO_ROOT,
    )

    return {
        "root": root,
        "annotations_dir": ann_dir,
        "train_images_dir": img_dir,
        "split_path": split_path,
        "cache_root": cache_root,
        "fit_gt_cache_dir": cache_root / "fit_gt_features",
        "dev_gt_cache_dir": cache_root / "dev_gt_features",
        "dev_yolo_cache_dir": cache_root / "dev_yolo_candidates",
        "dev_det_feature_cache_dir": cache_root / "dev_detector_features",
        "parity_fit_gt": cache_root / "parity_fit_gt.json",
        "parity_dev_gt": cache_root / "parity_dev_gt.json",
        "parity_dev_det": cache_root / "parity_dev_detector.json",
        "cache_build_summary": cache_root / "cache_build_summary.json",
        "build_summary": build_summary,
    }


def _max_state_dict_diff(sd_a: dict, sd_b: dict) -> float:
    assert set(sd_a.keys()) == set(sd_b.keys())
    max_diff = 0.0
    for k in sd_a:
        d = float(torch.max(torch.abs(sd_a[k].cpu().float() - sd_b[k].cpu().float())).item())
        if d > max_diff:
            max_diff = d
    return max_diff


class TestBaselineTrainModuleHygiene(unittest.TestCase):
    def test_pure_stdlib_at_import_time(self):
        code = (
            "import sys, taskbench.baseline_train; "
            "heavy = ['torch', 'numpy', 'PIL', 'pycocotools', 'open_clip', 'ultralytics']; "
            "loaded = [m for m in heavy if m in sys.modules]; "
            "assert not loaded, f'Heavy modules eagerly imported: {loaded}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_training_population_labels_for_all_four_configs(self):
        expected = {
            "configs/legacy_s1_film.json": POPULATION_POSITIVE_ONLY,
            "configs/legacy_s1_ggnn.json": POPULATION_POSITIVE_ONLY,
            "configs/variant_b_s1_film_retain_neg.json": POPULATION_POSITIVE_AND_NEGATIVE,
            "configs/variant_c_s1_film_ext_conf.json": POPULATION_POSITIVE_AND_NEGATIVE,
        }
        for rel_path, expected_pop in expected.items():
            cfg = load_config(REPO_ROOT / rel_path)
            self.assertEqual(training_population_for_config(cfg), expected_pop)

    def test_select_best_epoch_deterministic_tie_break(self):
        records = [
            {"epoch": 1, "dev_detector": {"macro_ap50": 0.40, "macro_ap_coco": 0.30}},
            {"epoch": 2, "dev_detector": {"macro_ap50": 0.45, "macro_ap_coco": 0.31}},
            {"epoch": 3, "dev_detector": {"macro_ap50": 0.45, "macro_ap_coco": 0.35}},
        ]
        # Higher macro_ap_coco breaks macro_ap50 tie -> epoch 3
        self.assertEqual(_select_best_epoch(records)["epoch"], 3)

        # Full tie on both metrics -> lower epoch wins -> epoch 1
        tied = [
            {"epoch": 3, "dev_detector": {"macro_ap50": 0.50, "macro_ap_coco": 0.40}},
            {"epoch": 1, "dev_detector": {"macro_ap50": 0.50, "macro_ap_coco": 0.40}},
            {"epoch": 2, "dev_detector": {"macro_ap50": 0.50, "macro_ap_coco": 0.40}},
        ]
        self.assertEqual(_select_best_epoch(tied)["epoch"], 1)


class TestBaselineTrainPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.fixture = _build_synthetic_dataset_and_caches(Path(cls._tmpdir.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_full_4config_suite_exports_and_controlled_comparison(self):
        with tempfile.TemporaryDirectory() as out_tmp:
            out_dir = Path(out_tmp) / "suite_out"
            result = run_baseline_suite(
                configs=DEFAULT_BASELINE_CONFIGS,
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                dev_gt_cache_dir=self.fixture["dev_gt_cache_dir"],
                parity_report_path=[
                    self.fixture["parity_fit_gt"],
                    self.fixture["parity_dev_gt"],
                    self.fixture["parity_dev_det"],
                    self.fixture["cache_build_summary"],
                ],
                output_dir=out_dir,
                epochs=3,
                resume=False,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )

            suite_manifest = _load_strict_json(out_dir / "baseline_suite_manifest.json")
            self.assertFalse(suite_manifest["official_test_evaluated"])
            self.assertFalse(suite_manifest["contains_official_test_results"])
            self.assertFalse(suite_manifest["threshold_tuning_performed"])
            self.assertIsNone(suite_manifest["abstain_below"])
            self.assertEqual(
                suite_manifest["configs_run"],
                [
                    "legacy_s1_film",
                    "legacy_s1_ggnn",
                    "variant_b_s1_film_retain_neg",
                    "variant_c_s1_film_ext_conf",
                ],
            )

            expected_populations = {
                "legacy_s1_film": POPULATION_POSITIVE_ONLY,
                "legacy_s1_ggnn": POPULATION_POSITIVE_ONLY,
                "variant_b_s1_film_retain_neg": POPULATION_POSITIVE_AND_NEGATIVE,
                "variant_c_s1_film_ext_conf": POPULATION_POSITIVE_AND_NEGATIVE,
            }

            for cfg_name, expected_pop in expected_populations.items():
                run_dir = out_dir / cfg_name
                manifest = _load_strict_json(run_dir / "baseline_run_manifest.json")
                dev_eval = _load_strict_json(run_dir / "dev_eval_best.json")
                dev_preds = _load_strict_json(run_dir / "dev_predictions_best.json")
                oracle_eval = _load_strict_json(run_dir / "oracle_dev_eval.json")
                dev_gt_eval = _load_strict_json(run_dir / "dev_gt_eval_best.json")
                epoch_hist = _load_strict_json(run_dir / "epoch_history.json")

                # Hard scope & provenance checks
                self.assertEqual(manifest["training_population"], expected_pop)
                self.assertFalse(manifest["official_test_evaluated"])
                self.assertFalse(manifest["threshold_tuning_performed"])
                self.assertFalse(manifest["contains_official_test_results"])
                self.assertIsNone(manifest["abstain_below"])
                self.assertTrue(manifest["clean_dev_baseline"])
                self.assertFalse(manifest["is_historical_checkpoint"])
                self.assertTrue(manifest["parity_verification"]["verified"])
                self.assertEqual(manifest["parity_verification"]["reports_checked"], 4)

                # Fit sample ledger negative-pair retention check
                ledger = manifest["fit_sample_ledger"]
                self.assertEqual(ledger["training_population"], expected_pop)
                self.assertEqual(ledger["skipped_degenerate_boxes_count"], 1)
                if expected_pop == POPULATION_POSITIVE_ONLY:
                    self.assertGreater(ledger["dropped_negative_only_pairs"], 0)
                    self.assertEqual(ledger["retained_negative_only_pairs"], 0)
                    for ep in epoch_hist["epochs"]:
                        self.assertEqual(ep["train"]["steps_on_negative_only_pairs"], 0)
                else:
                    self.assertEqual(ledger["dropped_negative_only_pairs"], 0)
                    self.assertGreater(ledger["retained_negative_only_pairs"], 0)
                    for ep in epoch_hist["epochs"]:
                        self.assertGreater(ep["train"]["steps_on_negative_only_pairs"], 0)

                # Checkpoints & best_dev.pt metadata
                self.assertEqual(len(epoch_hist["epochs"]), 3)
                sel_epoch = manifest["selection_summary"]["selected_epoch"]
                self.assertIn(sel_epoch, (1, 2, 3))
                best_ckpt = torch.load(
                    run_dir / "checkpoints" / "best_dev.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                self.assertEqual(best_ckpt["extra"]["selection_metric"], SELECTION_METRIC_NAME)
                self.assertEqual(best_ckpt["extra"]["selected_epoch"], sel_epoch)
                self.assertFalse(best_ckpt["extra"]["official_test_evaluated"])

                # Predictions export completeness (preserves empty-candidate image 204 & neg images)
                self.assertEqual(dev_preds["unique_dev_images"], 4)
                self.assertEqual(dev_preds["total_task_image_pairs"], 56)
                for tid in TASK_NUMBERS:
                    t_pred = dev_preds["per_task"][str(tid)]
                    self.assertEqual(t_pred["processed_image_ids"], [201, 202, 203, 204])
                    self.assertGreater(len(t_pred["detections"]), 0)
                    for det in t_pred["detections"]:
                        for req_k in (
                            "image_id",
                            "category_id",
                            "bbox",
                            "score",
                            "yolo_class_id",
                            "coco_category_id",
                            "candidate_index",
                        ):
                            self.assertIn(req_k, det)
                        self.assertEqual(det["category_id"], 1)
                        # Image 204 has empty candidates so never appears in detections
                        self.assertNotEqual(det["image_id"], 204)

                # Dev eval, oracle eval, GT dev eval
                self.assertEqual(dev_eval["unique_dev_images"], 4)
                self.assertEqual(dev_eval["total_task_image_pairs"], 56)
                self.assertFalse(dev_eval["diagnostic_smoke_only"])
                self.assertEqual(
                    dev_eval["candidate_and_negative_audit"]["pooled"][
                        "empty_candidate_unique_images"
                    ],
                    1,
                )
                self.assertEqual(
                    oracle_eval["proposal_and_selection_summary"][
                        "conditional_selection_accuracy"
                    ],
                    1.0,
                )
                self.assertEqual(
                    oracle_eval["proposal_and_selection_summary"][
                        "negative_false_selection_rate"
                    ],
                    0.0,
                )
                self.assertEqual(dev_gt_eval["eval_mode"], "gt_boxes")

                # Timing & storage breakdowns
                timing = manifest["timing"]
                self.assertIn("cache_load_seconds", timing)
                self.assertEqual(set(timing["per_epoch_train_seconds"].keys()), {"1", "2", "3"})
                self.assertEqual(set(timing["per_epoch_dev_eval_seconds"].keys()), {"1", "2", "3"})
                self.assertIn("oracle_eval_seconds", timing)
                self.assertGreater(timing["total_wall_clock_seconds"], 0.0)

                storage = manifest["storage_usage"]
                self.assertGreater(storage["checkpoints_bytes"], 0)
                self.assertGreater(storage["predictions_bytes"], 0)
                self.assertGreater(storage["eval_artifacts_bytes"], 0)
                self.assertGreater(storage["referenced_cache_bytes"], 0)
                self.assertEqual(
                    storage["total_output_bytes"],
                    storage["checkpoints_bytes"]
                    + storage["predictions_bytes"]
                    + storage["eval_artifacts_bytes"]
                    + storage["manifest_bytes"],
                )

            # Verify controlled comparison report (Req 7)
            comp = _load_strict_json(out_dir / "baseline_comparison.json")
            self.assertFalse(comp["official_test_evaluated"])
            self.assertFalse(comp["threshold_tuning_performed"])
            self.assertTrue(comp["historical_checkpoints_excluded"])
            self.assertEqual(len(comp["pairwise_comparisons"]), 6)

            by_pair = {p["pair_id"]: p for p in comp["pairwise_comparisons"]}

            # 1. legacy_s1_film vs legacy_s1_ggnn: matched-population architecture
            p_arch = by_pair["legacy_s1_film__vs__legacy_s1_ggnn"]
            self.assertEqual(p_arch["comparison_type"], "matched_population_architecture")
            self.assertFalse(p_arch["changes_training_population"])
            self.assertEqual(p_arch["shared_training_population"], POPULATION_POSITIVE_ONLY)
            self.assertTrue(p_arch["architecture_attribution_valid"])
            self.assertFalse(p_arch["confounded_if_attributed_to_architecture_alone"])
            self.assertIsNone(p_arch["warning"])

            # 2. legacy_s1_film vs variant_b: single-factor negative retention
            p_neg = by_pair["legacy_s1_film__vs__variant_b_s1_film_retain_neg"]
            self.assertEqual(p_neg["comparison_type"], "single_factor_negative_retention")
            self.assertTrue(p_neg["changes_training_population"])
            self.assertIsNone(p_neg["shared_training_population"])
            self.assertEqual(p_neg["factor_changed"], "retain_negative_pairs")
            self.assertFalse(p_neg["architecture_only_attribution_valid"])
            self.assertIn("training population", p_neg["explanation"].lower())

            # 3. variant_b vs variant_c: single-factor external confidence
            p_ext = by_pair["variant_b_s1_film_retain_neg__vs__variant_c_s1_film_ext_conf"]
            self.assertEqual(p_ext["comparison_type"], "single_factor_external_confidence")
            self.assertFalse(p_ext["changes_training_population"])
            self.assertEqual(
                p_ext["shared_training_population"], POPULATION_POSITIVE_AND_NEGATIVE
            )
            self.assertEqual(p_ext["factor_changed"], "internal_confidence")
            self.assertFalse(p_ext["architecture_only_attribution_valid"])
            self.assertIsNone(p_ext["warning"])

            # 4. Cross-population confounded pairs MUST carry explicit warnings!
            for confounded_pair_id in (
                "legacy_s1_ggnn__vs__variant_b_s1_film_retain_neg",
                "legacy_s1_ggnn__vs__variant_c_s1_film_ext_conf",
                "legacy_s1_film__vs__variant_c_s1_film_ext_conf",
            ):
                pc = by_pair[confounded_pair_id]
                self.assertEqual(pc["comparison_type"], "cross_population_confounded")
                self.assertTrue(pc["changes_training_population"])
                self.assertTrue(pc["confounded_if_attributed_to_architecture_alone"])
                self.assertFalse(pc["architecture_only_attribution_valid"])
                self.assertIsInstance(pc["warning"], str)
                self.assertIn("CONFOUNDED", pc["warning"])

            # Verify exact metric delta arithmetic
            run_a = comp["runs"]["legacy_s1_film"]["metrics"]
            run_b = comp["runs"]["legacy_s1_ggnn"]["metrics"]
            self.assertAlmostEqual(
                p_arch["deltas_b_minus_a"]["macro_ap50"],
                run_b["macro_ap50"] - run_a["macro_ap50"],
                places=12,
            )
            self.assertEqual(len(p_arch["deltas_b_minus_a"]["per_task_ap50"]), 14)

            # Verify CLI compare subcommand produces equivalent output
            cli_comp_path = out_dir / "cli_comparison.json"
            rc = baseline_cli_main(
                [
                    "compare",
                    "--run-dirs",
                    str(out_dir / "legacy_s1_film"),
                    str(out_dir / "legacy_s1_ggnn"),
                    "--output",
                    str(cli_comp_path),
                    "--repo-root",
                    str(REPO_ROOT),
                ]
            )
            self.assertEqual(rc, 0)
            cli_comp = _load_strict_json(cli_comp_path)
            self.assertEqual(len(cli_comp["pairwise_comparisons"]), 1)

    def test_deterministic_3epoch_resume_parity(self):
        cfg_path = REPO_ROOT / "configs" / "variant_b_s1_film_retain_neg.json"
        cfg = load_config(cfg_path)

        with tempfile.TemporaryDirectory() as tmp:
            uninterrupted_dir = Path(tmp) / "uninterrupted"
            resumed_dir = Path(tmp) / "resumed"

            m_full = run_baseline_training(
                config=cfg,
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                dev_gt_cache_dir=self.fixture["dev_gt_cache_dir"],
                output_dir=uninterrupted_dir,
                epochs=3,
                resume=False,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )

            # Phase 1: train only epoch 1 (simulating interruption after epoch 1)
            m_ep1 = run_baseline_training(
                config=cfg,
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                dev_gt_cache_dir=self.fixture["dev_gt_cache_dir"],
                output_dir=resumed_dir,
                epochs=1,
                resume=False,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(m_ep1["resume_info"]["resumed_from_epoch"], 0)

            # Phase 2: resume from epoch 1 -> finish epoch 2 & 3
            m_resumed = run_baseline_training(
                config=cfg,
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                dev_gt_cache_dir=self.fixture["dev_gt_cache_dir"],
                output_dir=resumed_dir,
                epochs=3,
                resume=True,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(m_resumed["resume_info"]["resumed_from_epoch"], 1)

            # Exact 0.0 bitwise parameter parity on epoch_01, epoch_02, epoch_03, and best_dev
            for ckpt_name in ("epoch_01.pt", "epoch_02.pt", "epoch_03.pt", "best_dev.pt"):
                p_full = torch.load(
                    uninterrupted_dir / "checkpoints" / ckpt_name,
                    map_location="cpu",
                    weights_only=True,
                )
                p_res = torch.load(
                    resumed_dir / "checkpoints" / ckpt_name,
                    map_location="cpu",
                    weights_only=True,
                )
                self.assertEqual(
                    _max_state_dict_diff(p_full["state_dict"], p_res["state_dict"]),
                    0.0,
                    msg=f"Resume parameter mismatch in {ckpt_name}",
                )

            # Exact epoch loss, dev AP50, selected epoch, and prediction parity
            h_full = _load_strict_json(uninterrupted_dir / "epoch_history.json")
            h_res = _load_strict_json(resumed_dir / "epoch_history.json")
            self.assertEqual(h_full["selected_epoch"], h_res["selected_epoch"])
            for ep_a, ep_b in zip(h_full["epochs"], h_res["epochs"]):
                self.assertEqual(ep_a["train"], ep_b["train"])
                self.assertEqual(ep_a["dev_detector"], ep_b["dev_detector"])

            pred_full = _load_strict_json(uninterrupted_dir / "dev_predictions_best.json")
            pred_res = _load_strict_json(resumed_dir / "dev_predictions_best.json")
            self.assertEqual(pred_full["per_task"], pred_res["per_task"])
            self.assertEqual(
                m_full["selection_summary"]["best_dev_macro_ap50"],
                m_resumed["selection_summary"]["best_dev_macro_ap50"],
            )

            # Phase 3: idempotent re-run when all 3 epochs already exist
            m_idem = run_baseline_training(
                config=cfg,
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                output_dir=resumed_dir,
                epochs=3,
                resume=True,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(m_idem["resume_info"]["resumed_from_epoch"], 3)

            # Deleting epoch_01.pt while epoch_02.pt remains must fail cleanly on resume=True
            (resumed_dir / "checkpoints" / "epoch_01.pt").unlink()
            with self.assertRaises(ValueError):
                run_baseline_training(
                    config=cfg,
                    annotations_dir=self.fixture["annotations_dir"],
                    split_path=self.fixture["split_path"],
                    fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                    dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                    dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                    output_dir=resumed_dir,
                    epochs=3,
                    resume=True,
                    device="cpu",
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                    repo_root=REPO_ROOT,
                )

    def test_best_dev_checkpoint_selection_picks_peak_epoch(self):
        cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        # Epoch 1 -> 0.35, Epoch 2 -> 0.72 (peak!), Epoch 3 -> 0.51, Oracle -> 0.85
        scripted_eval = _make_epoch_peaking_cocoeval([0.35, 0.72, 0.51, 0.85])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "peak_ep2"
            manifest = run_baseline_training(
                config=cfg,
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                output_dir=out_dir,
                epochs=3,
                resume=False,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=scripted_eval,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(manifest["selection_summary"]["selected_epoch"], 2)
            self.assertAlmostEqual(
                manifest["selection_summary"]["best_dev_macro_ap50"], 0.72, places=6
            )
            ep2 = torch.load(
                out_dir / "checkpoints" / "epoch_02.pt",
                map_location="cpu",
                weights_only=True,
            )
            ep3 = torch.load(
                out_dir / "checkpoints" / "epoch_03.pt",
                map_location="cpu",
                weights_only=True,
            )
            best = torch.load(
                out_dir / "checkpoints" / "best_dev.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(_max_state_dict_diff(ep2["state_dict"], best["state_dict"]), 0.0)
            self.assertGreater(_max_state_dict_diff(ep3["state_dict"], best["state_dict"]), 0.0)

    def test_cache_binding_and_parity_mismatch_rejections(self):
        cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Failed parity report (passed=False) must hard-fail
            bad_parity = _load_strict_json(self.fixture["parity_fit_gt"])
            bad_parity["passed"] = False
            bad_parity_path = tmp_path / "bad_parity.json"
            bad_parity_path.write_text(json.dumps(bad_parity), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_baseline_training(
                    config=cfg,
                    annotations_dir=self.fixture["annotations_dir"],
                    split_path=self.fixture["split_path"],
                    fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                    dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                    dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                    parity_report_path=bad_parity_path,
                    output_dir=tmp_path / "out_bad_parity",
                    epochs=1,
                    device="cpu",
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                )

            # 2. Mismatched encoder_weights_sha256 in dev_detector_features cache must hard-fail
            tampered_det_cache = tmp_path / "tampered_dev_det"
            shutil.copytree(self.fixture["dev_det_feature_cache_dir"], tampered_det_cache)
            det_manifest_path = tampered_det_cache / "cache_manifest.json"
            det_manifest = _load_strict_json(det_manifest_path)
            det_manifest["binding_contract"]["encoder_weights_sha256"] = "f" * 64
            det_manifest["binding_fingerprint"] = compute_cache_binding_fingerprint(
                det_manifest["binding_contract"]
            )
            det_manifest_path.write_text(json.dumps(det_manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_baseline_training(
                    config=cfg,
                    annotations_dir=self.fixture["annotations_dir"],
                    split_path=self.fixture["split_path"],
                    fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                    dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                    dev_det_feature_cache_dir=tampered_det_cache,
                    output_dir=tmp_path / "out_tampered_enc",
                    epochs=1,
                    device="cpu",
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                )

            # 3. Mismatched split_fingerprint in fit_gt_cache must hard-fail
            tampered_fit_cache = tmp_path / "tampered_fit_gt"
            shutil.copytree(self.fixture["fit_gt_cache_dir"], tampered_fit_cache)
            fit_manifest_path = tampered_fit_cache / "cache_manifest.json"
            fit_manifest = _load_strict_json(fit_manifest_path)
            fit_manifest["binding_contract"]["split_fingerprint"] = "9" * 64
            fit_manifest["binding_fingerprint"] = compute_cache_binding_fingerprint(
                fit_manifest["binding_contract"]
            )
            fit_manifest_path.write_text(json.dumps(fit_manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_baseline_training(
                    config=cfg,
                    annotations_dir=self.fixture["annotations_dir"],
                    split_path=self.fixture["split_path"],
                    fit_gt_cache_dir=tampered_fit_cache,
                    dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                    dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                    output_dir=tmp_path / "out_tampered_split",
                    epochs=1,
                    device="cpu",
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                )

            # 4. Mismatched config contract on resume (trying to resume legacy_s1_film dir with variant_c)
            run_dir = tmp_path / "resume_mismatch"
            run_baseline_training(
                config=cfg,
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                output_dir=run_dir,
                epochs=1,
                resume=False,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
            )
            other_cfg = load_config(REPO_ROOT / "configs" / "variant_c_s1_film_ext_conf.json")
            with self.assertRaises(ValueError):
                run_baseline_training(
                    config=other_cfg,
                    annotations_dir=self.fixture["annotations_dir"],
                    split_path=self.fixture["split_path"],
                    fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                    dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                    dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                    output_dir=run_dir,
                    epochs=3,
                    resume=True,
                    device="cpu",
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                )

    def test_compare_refuses_historical_and_mismatched_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_a = tmp_path / "legacy_s1_film"
            run_b = tmp_path / "legacy_s1_ggnn"

            run_baseline_training(
                config=REPO_ROOT / "configs" / "legacy_s1_film.json",
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                output_dir=run_a,
                epochs=1,
                resume=False,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
            )
            run_baseline_training(
                config=REPO_ROOT / "configs" / "legacy_s1_ggnn.json",
                annotations_dir=self.fixture["annotations_dir"],
                split_path=self.fixture["split_path"],
                fit_gt_cache_dir=self.fixture["fit_gt_cache_dir"],
                dev_yolo_cache_dir=self.fixture["dev_yolo_cache_dir"],
                dev_det_feature_cache_dir=self.fixture["dev_det_feature_cache_dir"],
                output_dir=run_b,
                epochs=1,
                resume=False,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
            )

            # 1. Refuses historical checkpoint flag
            hist_dir = tmp_path / "hist_run"
            shutil.copytree(run_b, hist_dir)
            hm = _load_strict_json(hist_dir / "baseline_run_manifest.json")
            hm["is_historical_checkpoint"] = True
            (hist_dir / "baseline_run_manifest.json").write_text(
                json.dumps(hm), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                compare_baseline_runs([run_a, hist_dir])

            # 2. Refuses threshold_tuning_performed=True
            tuned_dir = tmp_path / "tuned_run"
            shutil.copytree(run_b, tuned_dir)
            tm = _load_strict_json(tuned_dir / "baseline_run_manifest.json")
            tm["threshold_tuning_performed"] = True
            (tuned_dir / "baseline_run_manifest.json").write_text(
                json.dumps(tm), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                compare_baseline_runs([run_a, tuned_dir])

            # 3. Refuses official_test_evaluated=True
            test_dir = tmp_path / "official_test_run"
            shutil.copytree(run_b, test_dir)
            om = _load_strict_json(test_dir / "baseline_run_manifest.json")
            om["official_test_evaluated"] = True
            (test_dir / "baseline_run_manifest.json").write_text(
                json.dumps(om), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                compare_baseline_runs([run_a, test_dir])

            # 4. Refuses mismatched dev_yolo_cache_fingerprint
            diff_cache_dir = tmp_path / "diff_cache_run"
            shutil.copytree(run_b, diff_cache_dir)
            dm = _load_strict_json(diff_cache_dir / "baseline_run_manifest.json")
            dm["cache_binding_fingerprints"]["dev_yolo_cache_fingerprint"] = "0" * 64
            (diff_cache_dir / "baseline_run_manifest.json").write_text(
                json.dumps(dm), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                compare_baseline_runs([run_a, diff_cache_dir])

    def test_cli_cache_root_resolution(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "train-suite",
                "--annotations",
                str(self.fixture["annotations_dir"]),
                "--split",
                str(self.fixture["split_path"]),
                "--cache-root",
                str(self.fixture["cache_root"]),
                "--output",
                str(self.fixture["root"] / "dummy_out"),
            ]
        )
        resolved = _resolve_cli_cache_paths(args)
        self.assertEqual(
            Path(resolved["fit_gt_cache_dir"]), self.fixture["fit_gt_cache_dir"]
        )
        self.assertEqual(
            Path(resolved["dev_yolo_cache_dir"]), self.fixture["dev_yolo_cache_dir"]
        )
        self.assertEqual(
            Path(resolved["dev_det_feature_cache_dir"]),
            self.fixture["dev_det_feature_cache_dir"],
        )
        self.assertEqual(
            Path(resolved["dev_gt_cache_dir"]), self.fixture["dev_gt_cache_dir"]
        )
        self.assertEqual(len(resolved["parity_report_path"]), 3)


if __name__ == "__main__":
    unittest.main()

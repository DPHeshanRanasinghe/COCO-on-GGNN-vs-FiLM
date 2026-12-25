import ast
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from taskbench.bundle import build_portable_bundle
from taskbench.detectors import CallableDetectorAdapter, DetectorConfig
from taskbench.encoders import DeterministicStubEncoder
from taskbench.manifest import sha256_file
from taskbench.smoke_stage2 import (
    DEFAULT_SAVED_SPLIT_PATH,
    DEFAULT_SAVED_SUBSET_FINGERPRINT,
    DEFAULT_SAVED_SUBSET_PATH,
    DEFAULT_STAGE2_CONFIGS,
    load_verified_smoke_subset,
    run_stage2_smoke_pipeline,
)
from taskbench.validate_data import compute_split_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE2_NOTEBOOK = REPO_ROOT / "notebooks" / "02_kaggle_gpu_smoke_stage2.ipynb"
HISTORICAL_FILM_CKPT = REPO_ROOT / "FiLM" / "Outputs" / "film_final.pth"
PREFLIGHT_EVIDENCE_PATH = (
    REPO_ROOT / "manifests" / "preflight_150a540" / "PREFLIGHT_EVIDENCE.json"
)
STAGE1_EVIDENCE_PATH = (
    REPO_ROOT / "manifests" / "gpu_smoke_685cb68" / "SMOKE_EVIDENCE.json"
)
STAGE2_EVIDENCE_DIR = REPO_ROOT / "manifests" / "stage2_smoke_93dafbe"
STAGE2_EVIDENCE_PATH = STAGE2_EVIDENCE_DIR / "STAGE2_SMOKE_EVIDENCE.json"


def _reject_non_finite(token: str):
    raise ValueError(f"Non-finite JSON constant: {token}")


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
        else:
            # Score slightly higher when detections are cleaner/fewer FPs to exercise ordering.
            gt_count = max(1, len(self.coco_gt.dataset.get("annotations", [])))
            precision_proxy = min(1.0, gt_count / float(len(dts)))
            ap50 = round(0.4 + 0.5 * precision_proxy, 6)
            self.stats = np.array(
                [round(ap50 * 0.8, 6), ap50, round(ap50 * 0.9, 6)],
                dtype=np.float64,
            )


def _make_stage2_synthetic_fixture(root: Path):
    """Build a 14-task train-only synthetic fixture with positive, negative-only,
    annotation-free, and empty-candidate dev images (zero task_*_test.json files)."""
    ann_dir = root / "anns"
    img_dir = root / "train2014"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    # 4 fit images + 4 dev images (strictly disjoint):
    # fit: 101 (pos), 102 (pos), 103 (neg-only), 104 (ann-free)
    # dev: 201 (pos with non-unit detector boxes),
    #      202 (neg-only with non-unit detector box),
    #      203 (ann-free with non-unit detector box),
    #      204 (pos on odd tasks, neg-only on even tasks, EMPTY detector candidates!)
    fit_ids = [101, 102, 103, 104]
    dev_ids = [201, 202, 203, 204]
    all_ids = fit_ids + dev_ids

    for idx, img_id in enumerate(all_ids):
        color = ((idx * 41 + 17) % 255, (idx * 79 + 29) % 255, (idx * 107 + 53) % 255)
        img = Image.new("RGB", (400, 420), color=color)
        for x in range(20, 90):
            for y in range(20, 90):
                img.putpixel((x, y), (255 - color[0], (color[1] + 60) % 255, color[2]))
        for x in range(140, 210):
            for y in range(140, 210):
                img.putpixel((x, y), (color[0], 255 - color[1], (color[2] + 90) % 255))
        img.save(img_dir / f"{img_id}.jpg", format="JPEG")

    for task_id in range(1, 15):
        images = [
            {"id": img_id, "file_name": f"{img_id}.jpg", "width": 400, "height": 420}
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
                "bbox": [30.0, 40.0, 70.0, 50.0],
                "area": 3500.0,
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
                "bbox": [25.0, 25.0, 60.0, 60.0],
                "area": 3600.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 6,
                "image_id": 201,
                "category_id": 0,
                "COCO_category_id": 2,
                "bbox": [145.0, 145.0, 55.0, 55.0],
                "area": 3025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 7,
                "image_id": 202,
                "category_id": 0,
                "COCO_category_id": 4,
                "bbox": [200.0, 200.0, 45.0, 45.0],
                "area": 2025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 8,
                "image_id": 204,
                "category_id": 1 if (task_id % 2 == 1) else 0,
                "COCO_category_id": 1,
                "bbox": [30.0, 30.0, 50.0, 50.0],
                "area": 2500.0,
                "iscrowd": 0,
            },
        ]
        if task_id == 8:
            # Real cvpr2019 degenerate non-preferred h=0.0 box on fit and dev.
            anns.append(
                {
                    "id": 918,
                    "image_id": 101,
                    "category_id": 0,
                    "COCO_category_id": 58,
                    "bbox": [296.65, 388.33, 1.03, 0.0],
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
                    "bbox": [296.65, 388.33, 1.03, 0.0],
                    "area": 0.0,
                    "iscrowd": 0,
                }
            )

        payload = {
            "info": "COCO-Tasks Dataset.",
            "images": images,
            "annotations": anns,
        }
        (ann_dir / f"task_{task_id}_train.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    split_fp = compute_split_fingerprint(fit_ids, dev_ids)
    split_path = root / "grouped_split_seed42.json"
    split_payload = {
        "seed": 42,
        "fraction": 0.2,
        "dataset_fingerprint": "e" * 64,
        "split_fingerprint": split_fp,
        "train_only_policy": {
            "drawn_from": "official_train_only",
            "official_test_excluded": True,
            "fit_dev_disjoint": True,
            "test_overlap_count": 0,
        },
        "fit_image_ids": fit_ids,
        "dev_image_ids": dev_ids,
        "per_task": {},
    }
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    subset_path = root / "smoke_subset.json"
    subset_payload = {
        "seed": 42,
        "target_fit_ids": len(fit_ids),
        "target_dev_ids": len(dev_ids),
        "official_test_excluded": True,
        "smoke_subset_fingerprint": split_fp,
        "fit_image_ids": fit_ids,
        "dev_image_ids": dev_ids,
    }
    subset_path.write_text(json.dumps(subset_payload, indent=2), encoding="utf-8")

    return ann_dir, img_dir, split_path, subset_path, fit_ids, dev_ids


def _make_stub_detector():
    """Deterministic stub detector returning non-unit confidences + an empty-candidate image (204)."""

    def _predict(_img_pil, image_id):
        if image_id == 201:
            return [
                # High IoU match with preferred box [25, 25, 60, 60] (xyxy [25, 25, 85, 85])
                {"bbox": [27.0, 26.0, 84.0, 84.0], "score": 0.72, "yolo_class_id": 0},
                # Non-preferred distractor near [145, 145, 55, 55]
                {"bbox": [146.0, 144.0, 199.0, 198.0], "score": 0.41, "yolo_class_id": 41},
                # Degenerate zero-height box (must be skipped & logged, never whole-image fallback)
                {"bbox": [10.0, 10.0, 50.0, 10.0], "score": 0.33, "yolo_class_id": 39},
            ]
        if image_id == 202:
            return [
                {"bbox": [198.0, 200.0, 245.0, 244.0], "score": 0.55, "yolo_class_id": 56},
            ]
        if image_id == 203:
            # Annotation-free image that still receives a detector proposal (exercises false selection).
            return [
                {"bbox": [50.0, 60.0, 120.0, 130.0], "score": 0.63, "yolo_class_id": 62},
            ]
        if image_id == 204:
            # Explicit empty-candidate image (positive on odd tasks, negative on even tasks).
            return []
        raise AssertionError(f"Detector called on unexpected image_id: {image_id}")

    return CallableDetectorAdapter(
        _predict,
        config=DetectorConfig(
            detector_id="yolov8n",
            weights_name="yolov8n.pt",
            conf=0.2,
            device="cpu",
        ),
    )


class Stage2ImportAndSubsetTests(unittest.TestCase):
    def test_smoke_stage2_import_has_zero_heavy_dependencies(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                str(REPO_ROOT)
                if not existing_pp
                else f"{REPO_ROOT}{os.pathsep}{existing_pp}"
            )
            code = (
                "import json, sys\n"
                "import taskbench.smoke_stage2\n"
                "forbidden = ['torch', 'open_clip', 'numpy', 'PIL', 'ultralytics', 'pycocotools']\n"
                "loaded = [m for m in forbidden if m in sys.modules]\n"
                "print(json.dumps({'loaded': loaded}))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
            self.assertEqual(json.loads(proc.stdout.strip())["loaded"], [])

    def test_saved_stage1_smoke_subset_verifies_against_grouped_split(self):
        subset = load_verified_smoke_subset(
            REPO_ROOT / DEFAULT_SAVED_SUBSET_PATH,
            REPO_ROOT / DEFAULT_SAVED_SPLIT_PATH,
            expected_fingerprint=DEFAULT_SAVED_SUBSET_FINGERPRINT,
        )
        self.assertEqual(len(subset["fit_image_ids"]), 64)
        self.assertEqual(len(subset["dev_image_ids"]), 32)
        self.assertTrue(subset["official_test_excluded"])
        self.assertEqual(
            subset["smoke_subset_fingerprint"], DEFAULT_SAVED_SUBSET_FINGERPRINT
        )

    def test_load_verified_smoke_subset_rejects_tampered_or_escaped_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, _, split_path, subset_path, fit_ids, dev_ids = (
                _make_stage2_synthetic_fixture(root)
            )
            raw_sub = json.loads(subset_path.read_text(encoding="utf-8"))

            # Tampered fingerprint rejected.
            bad_fp = dict(raw_sub, smoke_subset_fingerprint="0" * 64)
            with self.assertRaises(ValueError):
                load_verified_smoke_subset(bad_fp, split_path)

            # official_test_excluded == False rejected.
            bad_test = dict(raw_sub, official_test_excluded=False)
            with self.assertRaises(ValueError):
                load_verified_smoke_subset(bad_test, split_path)

            # Escaped dev ID not in split dev pool rejected.
            escaped_dev = dev_ids[:-1] + [999999]
            bad_esc = dict(
                raw_sub,
                dev_image_ids=escaped_dev,
                smoke_subset_fingerprint=compute_split_fingerprint(fit_ids, escaped_dev),
            )
            with self.assertRaises(ValueError):
                load_verified_smoke_subset(bad_esc, split_path)


class Stage2EndToEndPipelineTests(unittest.TestCase):
    def test_offline_stage2_end_to_end_controlled_matrix_and_detector_eval(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ann_dir, img_dir, split_path, subset_path, _, dev_ids = (
                _make_stage2_synthetic_fixture(root)
            )
            self.assertEqual(list(ann_dir.glob("task_*_test.json")), [])

            out_dir = root / "stage2_out"
            enc = DeterministicStubEncoder(feature_dim=512, device="cpu", seed=42)
            det = _make_stub_detector()

            res = run_stage2_smoke_pipeline(
                annotations_dir=ann_dir,
                train_images_dir=img_dir,
                split_path=split_path,
                subset_path=subset_path,
                output_dir=out_dir,
                configs=DEFAULT_STAGE2_CONFIGS,
                encoder=enc,
                detector=det,
                max_steps=16,
                resume_check_step=8,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )

            matrix = res["matrix_summary"]
            manifest = res["manifest"]
            cache = res["candidate_cache"]
            oracle = res["oracle_eval"]

            # Hard scientific scope flags.
            self.assertTrue(matrix["diagnostic_smoke_only"])
            self.assertTrue(matrix["contains_diagnostic_model_metrics"])
            self.assertFalse(matrix["contains_benchmark_results"])
            self.assertFalse(matrix["contains_official_test_results"])
            self.assertFalse(matrix["official_test_evaluated"])
            self.assertIsNone(matrix["historical_compatibility_diagnostic"])
            self.assertFalse((out_dir / "historical_compatibility_diagnostic.json").exists())

            # Frozen encoder immutability across ALL 3 configs + detector crop caching.
            self.assertTrue(matrix["encoder"]["encoder_frozen_verified"])
            self.assertEqual(
                matrix["encoder"]["weights_sha256_before"],
                matrix["encoder"]["weights_sha256_after"],
            )
            self.assertFalse(matrix["crop_audit_ledger"]["silent_whole_image_fallback_used"])

            # Common detector cache executed ONCE per unique smoke-dev image (4 images).
            self.assertEqual(det.call_count, len(dev_ids))
            self.assertEqual(sorted(det.called_image_ids), sorted(dev_ids))
            self.assertEqual(cache["summary"]["num_empty_candidate_images"], 1)
            self.assertEqual(cache["summary"]["empty_candidate_images"], [204])
            self.assertEqual(cache["summary"]["total_skipped_degenerate_boxes"], 1)

            # Controlled fit-only matrix covers exactly the 3 target configs.
            controlled = matrix["controlled_fit_only_configs"]
            self.assertEqual(
                set(controlled.keys()),
                {
                    "legacy_s1_ggnn",
                    "variant_b_s1_film_retain_neg",
                    "variant_c_s1_film_ext_conf",
                },
            )

            # Negative-pair retention checks.
            ggnn = controlled["legacy_s1_ggnn"]
            var_b = controlled["variant_b_s1_film_retain_neg"]
            var_c = controlled["variant_c_s1_film_ext_conf"]

            self.assertEqual(ggnn["param_count"], 854529)
            self.assertFalse(ggnn["retain_negative_pairs"])
            self.assertGreater(
                ggnn["negative_pair_retention_audit"]["fit_dropped_negative_only_pairs"], 0
            )
            self.assertEqual(
                ggnn["negative_pair_retention_audit"]["steps_on_negative_only_pairs"], 0
            )

            for v_info in (var_b, var_c):
                self.assertEqual(v_info["param_count"], 690177)
                self.assertTrue(v_info["retain_negative_pairs"])
                self.assertEqual(
                    v_info["negative_pair_retention_audit"]["fit_dropped_negative_only_pairs"],
                    0,
                )
                self.assertGreater(
                    v_info["negative_pair_retention_audit"]["steps_on_negative_only_pairs"],
                    0,
                )

            # Reload & resume parity passed for all 3 configs.
            for cfg_name, info in controlled.items():
                self.assertTrue(info["clean_fit_only_smoke_head"], msg=cfg_name)
                self.assertTrue(info["training"]["all_losses_finite"], msg=cfg_name)
                self.assertTrue(info["training"]["all_grads_finite"], msg=cfg_name)
                self.assertGreater(info["training"]["max_param_delta_from_init"], 0.0)
                self.assertTrue(info["reload_parity"]["reload_parity_passed"])
                self.assertEqual(info["reload_parity"]["max_abs_param_diff"], 0.0)
                self.assertEqual(info["reload_parity"]["max_abs_probe_diff"], 0.0)
                self.assertTrue(info["reload_parity"]["mutated_contract_rejected"])
                self.assertTrue(info["resume_parity"]["resume_parity_passed"])
                self.assertEqual(info["resume_parity"]["max_abs_step_loss_diff"], 0.0)
                self.assertEqual(info["resume_parity"]["max_abs_final_param_diff"], 0.0)

            # B vs C GT-confidence equivalence PASSED.
            bc_gt = matrix["bc_gt_equivalence"]
            self.assertTrue(bc_gt["bc_gt_equivalence_passed"])
            self.assertEqual(bc_gt["max_abs_init_param_diff"], 0.0)
            self.assertLessEqual(bc_gt["max_abs_step_loss_diff"], 1e-5)
            self.assertLessEqual(bc_gt["max_abs_gt_dev_score_diff"], 1e-5)
            self.assertLessEqual(bc_gt["identical_weights_max_abs_gt_dev_score_diff"], 1e-6)

            # B vs C non-unit detector confidence divergence OBSERVED.
            bc_det = matrix["bc_detector_divergence"]
            self.assertTrue(bc_det["bc_detector_divergence_observed"])
            self.assertGreater(bc_det["num_non_unit_conf_candidates"], 0)
            self.assertGreater(bc_det["max_abs_detector_score_diff"], 1e-6)
            self.assertGreater(bc_det["identical_weights_max_abs_detector_score_diff"], 1e-6)

            # Oracle selection invariants & empty-candidate / negative-image audit.
            oracle_ps = oracle["pooled_selection"]
            self.assertEqual(oracle_ps["conditional_selection_accuracy"], 1.0)
            self.assertEqual(oracle_ps["negative_false_selection_rate"], 0.0)
            self.assertEqual(
                oracle_ps["top1_success_positive"],
                oracle_ps["preferred_proposal_image_recall"],
            )
            audit_p = oracle["candidate_and_negative_audit"]["pooled"]
            self.assertEqual(audit_p["unique_images"], 4)
            self.assertEqual(audit_p["total_task_image_pairs"], 56)
            self.assertEqual(audit_p["empty_candidate_unique_images"], 1)
            self.assertEqual(audit_p["empty_candidate_pairs"], 14)
            self.assertEqual(audit_p["empty_candidate_positive_pairs"], 7)
            self.assertEqual(audit_p["empty_candidate_negative_pairs"], 7)
            self.assertEqual(audit_p["annotation_free_pairs"], 14)
            self.assertEqual(audit_p["negative_only_pairs"], 21)

            # Strict JSON parse check across every exported JSON artifact + manifest SHA256s.
            exported_jsons = list(out_dir.rglob("*.json"))
            self.assertGreaterEqual(len(exported_jsons), 13)
            for jf in exported_jsons:
                json.loads(jf.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)

            for name, meta in manifest["artifacts"].items():
                self.assertTrue(meta["exists"], msg=f"Missing manifest artifact: {name}")
                self.assertEqual(meta["sha256"], sha256_file(meta["path"]))

    def test_optional_historical_compat_checkpoint_is_strictly_quarantined(self):
        self.assertTrue(
            HISTORICAL_FILM_CKPT.is_file(),
            msg="Historical FiLM/Outputs/film_final.pth required for quarantine test",
        )
        orig_sha = sha256_file(HISTORICAL_FILM_CKPT)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ann_dir, img_dir, split_path, subset_path, _, _ = (
                _make_stage2_synthetic_fixture(root)
            )
            out_dir = root / "stage2_hist_out"
            enc = DeterministicStubEncoder(feature_dim=512, device="cpu", seed=42)
            det = _make_stub_detector()

            res = run_stage2_smoke_pipeline(
                annotations_dir=ann_dir,
                train_images_dir=img_dir,
                split_path=split_path,
                subset_path=subset_path,
                output_dir=out_dir,
                configs=("configs/variant_b_s1_film_retain_neg.json",),
                encoder=enc,
                detector=det,
                max_steps=8,
                resume_check_step=4,
                device="cpu",
                historical_compat_checkpoint=HISTORICAL_FILM_CKPT,
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )

            # Historical checkpoint file must NEVER be modified.
            self.assertEqual(sha256_file(HISTORICAL_FILM_CKPT), orig_sha)

            matrix = res["matrix_summary"]
            # Must NEVER appear inside controlled_fit_only_configs!
            self.assertEqual(
                list(matrix["controlled_fit_only_configs"].keys()),
                ["variant_b_s1_film_retain_neg"],
            )

            hist = matrix["historical_compatibility_diagnostic"]
            self.assertIsNotNone(hist)
            self.assertTrue(hist["enabled"])
            self.assertFalse(hist["clean_dev_baseline"])
            self.assertTrue(hist["potential_dev_leakage_pre_grouped_split"])
            self.assertTrue(hist["compatibility_diagnostic_only"])
            self.assertTrue(hist["diagnostic_smoke_only"])
            self.assertFalse(hist["official_test_evaluated"])
            self.assertEqual(hist["source_checkpoint_sha256"], orig_sha)

            diag_file = out_dir / "historical_compatibility_diagnostic.json"
            self.assertTrue(diag_file.is_file())
            diag_data = json.loads(
                diag_file.read_text(encoding="utf-8"),
                parse_constant=_reject_non_finite,
            )
            self.assertFalse(diag_data["clean_dev_baseline"])
            self.assertTrue(diag_data["potential_dev_leakage_pre_grouped_split"])
            self.assertTrue(diag_data["compatibility_diagnostic_only"])
            self.assertTrue(diag_data["source_checkpoint_unmodified_verified"])
            self.assertFalse(diag_data["contains_benchmark_results"])
            self.assertFalse(diag_data["official_test_evaluated"])

    def test_readonly_source_tree_and_writable_runtime_dirs_zero_source_writes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ann_dir, img_dir, split_path, subset_path, _, _ = (
                _make_stage2_synthetic_fixture(root)
            )
            ro_src = root / "readonly_repo"
            shutil.copytree(
                REPO_ROOT / "taskbench",
                ro_src / "taskbench",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
            shutil.copytree(REPO_ROOT / "configs", ro_src / "configs")

            # Snapshot source tree before run and mark all files/dirs read-only.
            def _snapshot(base: Path):
                entries = []
                for p in sorted(base.rglob("*")):
                    rel = p.relative_to(base).as_posix()
                    st = p.stat()
                    entries.append((rel, p.is_dir(), st.st_size if p.is_file() else 0))
                return entries

            before_snap = _snapshot(ro_src)
            ro_paths = sorted(ro_src.rglob("*"), reverse=True) + [ro_src]
            for p in ro_paths:
                os.chmod(p, stat.S_IREAD | (stat.S_IEXEC if p.is_dir() else 0))

            out_dir = root / "writable_out"
            runtime_dir = out_dir / "custom_runtime"
            weights_dir = runtime_dir / "custom_weights"

            try:
                # Run in a fresh subprocess with PYTHONDONTWRITEBYTECODE=1, cwd=runtime_dir,
                # PYTHONPATH=ro_src, exercising real YOLOv8nDetectorAdapter weights_dir writing
                # via a fake YOLO class that writes weights into the target path.
                runtime_dir.mkdir(parents=True, exist_ok=True)
                runner_script = (
                    "import json, sys\n"
                    "from pathlib import Path\n"
                    "import numpy as np\n"
                    "from taskbench.detectors import DetectorConfig, YOLOv8nDetectorAdapter, YOLO_CLASS_NAMES\n"
                    "from taskbench.encoders import DeterministicStubEncoder\n"
                    "from taskbench.smoke_stage2 import run_stage2_smoke_pipeline\n"
                    "class _FakeCOCO:\n"
                    "    def __init__(self): self.dataset = {}\n"
                    "    def createIndex(self): pass\n"
                    "    def loadRes(self, dets):\n"
                    "        dt = _FakeCOCO()\n"
                    "        dt.dataset = {'images': list(self.dataset.get('images', [])), 'categories': list(self.dataset.get('categories', [])), 'annotations': list(dets)}\n"
                    "        return dt\n"
                    "class _FakeParams:\n"
                    "    def __init__(self):\n"
                    "        self.catIds = [np.int64(1)]\n"
                    "        self.iouThrs = np.array([0.5, 0.75], dtype=np.float64)\n"
                    "        self.maxDets = [np.int64(1), np.int64(10), np.int64(100)]\n"
                    "        self.areaRngLbl = ['all']\n"
                    "class _FakeCOCOeval:\n"
                    "    def __init__(self, gt, dt, t): self.coco_dt = dt; self.params = _FakeParams(); self.stats = None\n"
                    "    def evaluate(self): pass\n"
                    "    def accumulate(self): pass\n"
                    "    def summarize(self):\n"
                    "        self.stats = np.array([0.5, 0.7, 0.6] if self.coco_dt.dataset.get('annotations') else [0.0, 0.0, 0.0], dtype=np.float64)\n"
                    "class _FakeBoxes:\n"
                    "    def __init__(self, xyxy, conf, cls):\n"
                    "        self.xyxy, self.conf, self.cls = xyxy, conf, cls\n"
                    "    def __len__(self): return len(self.xyxy)\n"
                    "class _FakeResult:\n"
                    "    def __init__(self, boxes):\n"
                    "        self.boxes = boxes\n"
                    "        self.names = {i: n for i, n in enumerate(YOLO_CLASS_NAMES)}\n"
                    "class _MockYOLO:\n"
                    "    def __init__(self, model_source):\n"
                    "        p = Path(model_source)\n"
                    "        p.parent.mkdir(parents=True, exist_ok=True)\n"
                    "        p.write_bytes(b'mock-yolov8n-weights-payload')\n"
                    "        self.ckpt_path = str(p)\n"
                    "        self.names = {i: n for i, n in enumerate(YOLO_CLASS_NAMES)}\n"
                    "    def predict(self, img_pil, **kwargs):\n"
                    "        assert kwargs.get('save') is False\n"
                    "        return [_FakeResult(_FakeBoxes([[27.0, 26.0, 84.0, 84.0]], [0.72], [0]))]\n"
                    "weights_dir = Path(sys.argv[1])\n"
                    "runtime_dir = Path(sys.argv[2])\n"
                    "det = YOLOv8nDetectorAdapter(\n"
                    "    DetectorConfig(device='cpu', expected_ultralytics_version='8.3.100'),\n"
                    "    weights_dir=weights_dir,\n"
                    "    runtime_dir=runtime_dir,\n"
                    "    yolo_cls=_MockYOLO,\n"
                    "    ultralytics_version='8.3.100',\n"
                    ")\n"
                    "enc = DeterministicStubEncoder(feature_dim=512, device='cpu', seed=42)\n"
                    "res = run_stage2_smoke_pipeline(\n"
                    "    annotations_dir=sys.argv[3],\n"
                    "    train_images_dir=sys.argv[4],\n"
                    "    split_path=sys.argv[5],\n"
                    "    subset_path=sys.argv[6],\n"
                    "    output_dir=sys.argv[7],\n"
                    "    configs=('configs/variant_b_s1_film_retain_neg.json',),\n"
                    "    encoder=enc,\n"
                    "    detector=det,\n"
                    "    max_steps=6,\n"
                    "    resume_check_step=3,\n"
                    "    device='cpu',\n"
                    "    runtime_dir=runtime_dir,\n"
                    "    detector_weights_dir=weights_dir,\n"
                    "    expected_ultralytics_version='8.3.100',\n"
                    "    coco_cls=_FakeCOCO,\n"
                    "    cocoeval_cls=_FakeCOCOeval,\n"
                    "    repo_root=sys.argv[8],\n"
                    ")\n"
                    "print(json.dumps({\n"
                    "    'weights_path': res['candidate_cache']['detector']['weights_path'],\n"
                    "    'ultralytics_pin_ok': res['candidate_cache']['detector']['ultralytics_version_pin_verified'],\n"
                    "    'runtime_dir': res['manifest']['extra']['runtime_dir'],\n"
                    "    'detector_weights_dir': res['manifest']['extra']['detector_weights_dir'],\n"
                    "}))\n"
                )
                env = {
                    **os.environ,
                    "PYTHONPATH": str(ro_src),
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        runner_script,
                        str(weights_dir),
                        str(runtime_dir),
                        str(ann_dir),
                        str(img_dir),
                        str(split_path),
                        str(subset_path),
                        str(out_dir),
                        str(ro_src),
                    ],
                    cwd=str(runtime_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                info = json.loads(proc.stdout.strip().splitlines()[-1])
                self.assertTrue(info["ultralytics_pin_ok"])
                self.assertTrue(
                    Path(info["weights_path"]).resolve().is_relative_to(weights_dir.resolve())
                )
                self.assertEqual(
                    Path(info["runtime_dir"]).resolve(), runtime_dir.resolve()
                )
                self.assertEqual(
                    Path(info["detector_weights_dir"]).resolve(), weights_dir.resolve()
                )
                self.assertTrue((weights_dir / "yolov8n.pt").is_file())

                # Verify env manifest also recorded runtime_dir and detector_weights_dir.
                env_manifest = json.loads(
                    (out_dir / "stage2_env_manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(
                    Path(env_manifest["extra"]["runtime_dir"]).resolve(),
                    runtime_dir.resolve(),
                )
                self.assertEqual(
                    Path(env_manifest["extra"]["detector_weights_dir"]).resolve(),
                    weights_dir.resolve(),
                )

                # ZERO files/directories/bytecode written into read-only source tree!
                after_snap = _snapshot(ro_src)
                self.assertEqual(before_snap, after_snap)
                self.assertEqual(list(ro_src.rglob("__pycache__")), [])
            finally:
                # Restore write permission so TemporaryDirectory cleanup succeeds on Windows.
                for p in ro_paths:
                    if p.exists():
                        os.chmod(p, stat.S_IWRITE | stat.S_IREAD | (stat.S_IEXEC if p.is_dir() else 0))

    def test_expected_ultralytics_version_mismatch_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ann_dir, img_dir, split_path, subset_path, _, _ = (
                _make_stage2_synthetic_fixture(root)
            )
            enc = DeterministicStubEncoder(feature_dim=512, device="cpu", seed=42)
            det = _make_stub_detector()  # ultralytics_version == "stub_callable"

            with self.assertRaises(ValueError):
                run_stage2_smoke_pipeline(
                    annotations_dir=ann_dir,
                    train_images_dir=img_dir,
                    split_path=split_path,
                    subset_path=subset_path,
                    output_dir=root / "stage2_mismatch_out",
                    configs=("configs/variant_b_s1_film_retain_neg.json",),
                    encoder=enc,
                    detector=det,
                    max_steps=6,
                    resume_check_step=3,
                    device="cpu",
                    expected_ultralytics_version="8.3.100",
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                    repo_root=REPO_ROOT,
                )

            # Matching version succeeds cleanly.
            ok = run_stage2_smoke_pipeline(
                annotations_dir=ann_dir,
                train_images_dir=img_dir,
                split_path=split_path,
                subset_path=subset_path,
                output_dir=root / "stage2_match_out",
                configs=("configs/variant_b_s1_film_retain_neg.json",),
                encoder=enc,
                detector=det,
                max_steps=6,
                resume_check_step=3,
                device="cpu",
                expected_ultralytics_version="stub_callable",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(
                ok["manifest"]["extra"]["expected_ultralytics_version"], "stub_callable"
            )


class Stage2NotebookAndBundleTests(unittest.TestCase):
    def test_stage2_notebook_json_ast_and_hygiene(self):
        self.assertTrue(STAGE2_NOTEBOOK.is_file())
        raw_text = STAGE2_NOTEBOOK.read_text(encoding="utf-8")
        nb = json.loads(raw_text, parse_constant=_reject_non_finite)
        self.assertEqual(nb.get("nbformat"), 4)

        code_sources = []
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell.get("source", []))
            if cell.get("cell_type") == "code":
                self.assertEqual(
                    cell.get("outputs", []), [], msg=f"Cell {idx} has saved outputs"
                )
                self.assertIsNone(
                    cell.get("execution_count"),
                    msg=f"Cell {idx} has non-null execution_count",
                )
                ast.parse(src)
                code_sources.append(src)

        combined_code = "\n".join(code_sources)
        for required in (
            "configs/legacy_s1_ggnn.json",
            "configs/variant_b_s1_film_retain_neg.json",
            "configs/variant_c_s1_film_ext_conf.json",
            "grouped_split_seed42.json",
            "smoke_subset.json",
            DEFAULT_SAVED_SUBSET_FINGERPRINT,
            "torch_constraints.txt",
            'PINNED_ULTRALYTICS_VERSION = "8.3.100"',
            "INSTALL_MISSING_DEPS = True",
            'importlib.metadata.version("ultralytics")',
            "--constraint",
            "taskbench.smoke_stage2",
            "--runtime-dir",
            "--detector-weights-dir",
            "--expected-ultralytics-version",
            "cwd=str(RUNTIME_DIR)",
            '"PYTHONPATH"',
            '"PYTHONDONTWRITEBYTECODE": "1"',
            '"YOLO_CONFIG_DIR"',
            '"ULTRALYTICS_CONFIG_DIR"',
            '"HF_HOME"',
            '"TORCH_HOME"',
            '"MPLCONFIGDIR"',
            "stage2_subprocess.log",
            "stage2_smoke_results.zip",
            "parse_constant",
            "DIAGNOSTIC SMOKE ONLY",
            "official_test_evaluated",
            "subprocess.Popen",
            "PYTHONUNBUFFERED",
        ):
            self.assertIn(required, combined_code)
        self.assertNotIn("cwd=str(REPO_PATH)", combined_code)

        # Official test paths must NEVER appear in the Stage-2 smoke notebook.
        self.assertNotIn("COCO_VAL_IMAGES_DIR", combined_code)
        self.assertNotIn("task_1_test.json", combined_code)

        for forbidden in (
            "yashfinulhoque",
            "sasithinduwara",
            "dpheshanranasinghe",
            "ghp_",
            "github_pat_",
        ):
            self.assertNotIn(forbidden, raw_text.lower())

    def test_portable_bundle_includes_stage2_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zp = Path(tmpdir) / "stage2_bundle.zip"
            build_portable_bundle(REPO_ROOT, zp)
            with zipfile.ZipFile(zp, "r") as zf:
                names = set(zf.namelist())
            for req in (
                "taskbench/detectors.py",
                "taskbench/evaluation.py",
                "taskbench/smoke_stage2.py",
                "notebooks/02_kaggle_gpu_smoke_stage2.ipynb",
                "tests/test_detectors.py",
                "tests/test_detector_eval.py",
                "tests/test_smoke_stage2.py",
                "manifests/preflight_150a540/grouped_split_seed42.json",
                "manifests/gpu_smoke_685cb68/smoke_subset.json",
                "manifests/gpu_smoke_685cb68/SMOKE_EVIDENCE.json",
                "manifests/stage2_smoke_93dafbe/STAGE2_SMOKE_EVIDENCE.json",
                "manifests/stage2_smoke_93dafbe/stage2_run_manifest.json",
                "manifests/stage2_smoke_93dafbe/stage2_matrix_summary.json",
                "manifests/stage2_smoke_93dafbe/oracle_detector_dev_eval.json",
            ):
                self.assertIn(req, names, msg=f"Portable bundle missing {req}")
            self.assertNotIn(
                "manifests/stage2_smoke_93dafbe/smoke_dev_yolov8n_cache.json", names
            )
            self.assertFalse(any(n.endswith(".pt") for n in names))

    def test_saved_stage2_smoke_evidence_integrity_and_continuity(self):
        self.assertTrue(STAGE2_EVIDENCE_PATH.is_file())
        ev = json.loads(
            STAGE2_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
        preflight_ev = json.loads(
            PREFLIGHT_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
        stage1_ev = json.loads(
            STAGE1_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )

        # Scope flags & provenance invariants.
        self.assertEqual(
            ev["evidence_type"], "bounded_stage2_gpu_smoke_diagnostic_only"
        )
        self.assertTrue(ev["diagnostic_smoke_only"])
        self.assertTrue(ev["contains_diagnostic_model_metrics"])
        self.assertFalse(ev["contains_benchmark_results"])
        self.assertFalse(ev["contains_official_test_results"])
        self.assertFalse(ev["official_test_evaluated"])
        self.assertFalse(ev["historical_compat_checkpoint_enabled"])
        self.assertIsNone(ev["historical_compatibility_diagnostic"])
        self.assertEqual(
            ev["source_commit"], "93dafbe9c53f16ae74051d3194eeb87b755f4dd4"
        )
        self.assertFalse(ev["source_git_dirty"])
        self.assertTrue(ev["nested_matches_outer_entries"])
        self.assertEqual(ev["kaggle_provenance"]["kaggle_notebook"], "unknown")
        self.assertEqual(ev["kaggle_provenance"]["kaggle_notebook_version"], "unknown")
        self.assertIsInstance(ev["pipeline_duration_seconds"], float)
        self.assertIn("stage2_smoke_pipeline_only", ev["duration_scope"])
        self.assertEqual(ev["total_kaggle_runtime_seconds"], "unknown")
        self.assertTrue(ev["packages"]["ultralytics_version_pin_verified"])
        self.assertEqual(ev["packages"]["ultralytics"], "8.3.100")

        # Preflight & Stage-1 continuity.
        self.assertEqual(
            ev["dataset_fingerprint"], preflight_ev["dataset_fingerprint"]
        )
        self.assertEqual(ev["split_fingerprint"], preflight_ev["split_fingerprint"])
        self.assertEqual(
            ev["smoke_subset_fingerprint"], stage1_ev["smoke_subset_fingerprint"]
        )
        self.assertEqual(ev["subset_counts"]["unique_dev_images"], 32)
        self.assertEqual(ev["subset_counts"]["total_task_image_pairs"], 78)
        self.assertTrue(ev["encoder"]["encoder_frozen_verified"])
        self.assertEqual(
            ev["encoder"]["weights_sha256_before"],
            ev["encoder"]["weights_sha256_after"],
        )
        self.assertEqual(
            ev["encoder"]["weights_sha256_before"],
            stage1_ev["encoder"]["weights_sha256_before"],
        )

        # Controlled configs, B-vs-C equivalence/divergence, and oracle invariants.
        controlled = ev["controlled_fit_only_configs"]
        self.assertEqual(
            set(controlled.keys()),
            {
                "legacy_s1_ggnn",
                "variant_b_s1_film_retain_neg",
                "variant_c_s1_film_ext_conf",
            },
        )
        for cfg_name, info in controlled.items():
            self.assertTrue(info["clean_fit_only_smoke_head"], msg=cfg_name)
            self.assertTrue(info["diagnostic_smoke_only"], msg=cfg_name)
            self.assertTrue(info["training"]["all_losses_finite"], msg=cfg_name)
            self.assertTrue(info["training"]["all_grads_finite"], msg=cfg_name)
            self.assertTrue(info["reload_parity"]["reload_parity_passed"], msg=cfg_name)
            self.assertTrue(info["resume_parity"]["resume_parity_passed"], msg=cfg_name)
            self.assertEqual(info["gt_dev_diagnostic_eval"]["unique_dev_images"], 32)
            self.assertEqual(info["gt_dev_diagnostic_eval"]["total_task_image_pairs"], 78)
            self.assertEqual(info["detector_dev_diagnostic_eval"]["unique_dev_images"], 32)
            self.assertEqual(
                info["detector_dev_diagnostic_eval"]["total_task_image_pairs"], 78
            )

        self.assertTrue(ev["bc_gt_equivalence"]["bc_gt_equivalence_passed"])
        self.assertTrue(ev["bc_detector_divergence"]["bc_detector_divergence_observed"])

        oracle = ev["oracle_detector_dev_diagnostic"]
        self.assertTrue(oracle["diagnostic_smoke_only"])
        self.assertFalse(oracle["official_test_evaluated"])
        self.assertEqual(oracle["unique_dev_images"], 32)
        self.assertEqual(oracle["total_task_image_pairs"], 78)
        self.assertEqual(oracle["conditional_selection_accuracy"], 1.0)
        self.assertEqual(oracle["negative_false_selection_rate"], 0.0)
        self.assertEqual(
            oracle["top1_success_positive"], oracle["preferred_proposal_image_recall"]
        )

        # Zero heavy binaries, checkpoints, zips, or detector cache in manifests/stage2_smoke_93dafbe/.
        for p in STAGE2_EVIDENCE_DIR.rglob("*"):
            if p.is_file():
                self.assertNotIn(
                    p.suffix.lower(),
                    {".pt", ".pth", ".zip", ".safetensors"},
                    msg=f"Unexpected binary artifact in Stage-2 evidence dir: {p}",
                )
                self.assertNotEqual(
                    p.name,
                    "smoke_dev_yolov8n_cache.json",
                    msg="Detector cache must stay outside git",
                )

        run_manifest = json.loads(
            (STAGE2_EVIDENCE_DIR / "stage2_run_manifest.json").read_text(
                encoding="utf-8"
            ),
            parse_constant=_reject_non_finite,
        )
        self.assertEqual(run_manifest["git"]["commit_sha"], ev["source_commit"])

        # Verify all 18 archived files match exact sizes, SHA256s, strict JSON, and run manifest.
        self.assertEqual(len(ev["files"]), 18)
        for rel, meta in ev["files"].items():
            fp = STAGE2_EVIDENCE_DIR / rel
            self.assertTrue(fp.is_file(), msg=f"Missing archived Stage-2 file: {rel}")
            self.assertEqual(fp.stat().st_size, meta["size_bytes"])
            self.assertEqual(sha256_file(fp), meta["sha256"])
            if fp.suffix == ".json":
                json.loads(
                    fp.read_text(encoding="utf-8"),
                    parse_constant=_reject_non_finite,
                )
            if meta.get("verified_against_stage2_run_manifest"):
                art = run_manifest["artifacts"][meta["manifest_artifact_key"]]
                self.assertEqual(art["size_bytes"], meta["size_bytes"])
                self.assertEqual(art["sha256"], meta["sha256"])

        # Verify excluded 6 checkpoints + detector cache are absent from repo and match run manifest.
        excluded_tracked = (
            "configs/legacy_s1_ggnn/checkpoint_step50.pt",
            "configs/legacy_s1_ggnn/checkpoint_final.pt",
            "configs/variant_b_s1_film_retain_neg/checkpoint_step50.pt",
            "configs/variant_b_s1_film_retain_neg/checkpoint_final.pt",
            "configs/variant_c_s1_film_ext_conf/checkpoint_step50.pt",
            "configs/variant_c_s1_film_ext_conf/checkpoint_final.pt",
            "smoke_dev_yolov8n_cache.json",
        )
        for rel in excluded_tracked:
            self.assertFalse((STAGE2_EVIDENCE_DIR / rel).exists())
            meta = ev["excluded_artifacts"][rel]
            art = run_manifest["artifacts"][meta["manifest_artifact_key"]]
            self.assertEqual(art["size_bytes"], meta["size_bytes"])
            self.assertEqual(art["sha256"], meta["sha256"])


if __name__ == "__main__":
    unittest.main()

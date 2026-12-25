import ast
import json
import os
import random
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
from taskbench.checkpoints import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from taskbench.config import config_to_contract, load_config
from taskbench.encoders import (
    DeterministicStubEncoder,
    assert_module_frozen,
    compute_module_weights_sha256,
)
from taskbench.manifest import sha256_file
from taskbench.models import build_head
from taskbench.smoke import (
    build_smoke_samples,
    crop_box_xywh,
    load_verified_grouped_split,
    run_smoke_pipeline,
    select_smoke_subset,
)
from taskbench.validate_data import compute_split_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_DIR = REPO_ROOT / "manifests" / "preflight_150a540"
SAVED_SPLIT_PATH = PREFLIGHT_DIR / "grouped_split_seed42.json"
PREFLIGHT_EVIDENCE_PATH = PREFLIGHT_DIR / "PREFLIGHT_EVIDENCE.json"
SMOKE_EVIDENCE_DIR = REPO_ROOT / "manifests" / "gpu_smoke_685cb68"
SMOKE_EVIDENCE_PATH = SMOKE_EVIDENCE_DIR / "SMOKE_EVIDENCE.json"
GPU_SMOKE_NOTEBOOK = REPO_ROOT / "notebooks" / "01_kaggle_gpu_smoke.ipynb"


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
        # Mirror real pycocotools NumPy scalar/array types to catch JSON serialization bugs.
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
        if not self.coco_dt.dataset.get("annotations"):
            self.stats = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        else:
            self.stats = np.array([0.40, 0.70, 0.50], dtype=np.float64)


def _make_synthetic_smoke_fixture(root: Path):
    """Build a compact 14-task train-only synthetic fixture (zero task_*_test.json files)."""
    ann_dir = root / "anns"
    img_dir = root / "train2014"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    # 4 fit images + 3 dev images (strictly disjoint).
    fit_ids = [101, 102, 103, 104]
    dev_ids = [201, 202, 203]
    all_ids = fit_ids + dev_ids

    for idx, img_id in enumerate(all_ids):
        color = ((idx * 37) % 255, (idx * 73) % 255, (idx * 113) % 255)
        img = Image.new("RGB", (400, 420), color=color)
        # Paint distinct quadrant so crops differ from full image.
        for x in range(20, 80):
            for y in range(20, 80):
                img.putpixel((x, y), (255 - color[0], (color[1] + 50) % 255, color[2]))
        img.save(img_dir / f"{img_id}.jpg", format="JPEG")

    for task_id in range(1, 15):
        images = [
            {"id": img_id, "file_name": f"{img_id}.jpg", "width": 400, "height": 420}
            for img_id in all_ids
        ]
        # 101, 102: positive fit; 103: negative-only fit (+ degenerate h=0.0 box on task 8);
        # 104: annotation-free fit.
        # 201: positive dev; 202: negative-only dev (+ degenerate h=0.0 box on task 8);
        # 203: annotation-free dev.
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
                "bbox": [120.0, 120.0, 50.0, 50.0],
                "area": 2500.0,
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
                "bbox": [150.0, 150.0, 40.0, 40.0],
                "area": 1600.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 5,
                "image_id": 201,
                "category_id": 1,
                "COCO_category_id": 1,
                "bbox": [25.0, 25.0, 55.0, 55.0],
                "area": 3025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 6,
                "image_id": 201,
                "category_id": 0,
                "COCO_category_id": 2,
                "bbox": [140.0, 140.0, 45.0, 45.0],
                "area": 2025.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 7,
                "image_id": 202,
                "category_id": 0,
                "COCO_category_id": 4,
                "bbox": [200.0, 200.0, 40.0, 40.0],
                "area": 1600.0,
                "iscrowd": 0,
            },
        ]
        if task_id == 8:
            # Real cvpr2019 pattern: degenerate non-preferred h=0.0 box on fit & dev.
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

    split_path = root / "grouped_split_seed42.json"
    split_payload = {
        "seed": 42,
        "fraction": 0.2,
        "dataset_fingerprint": "f" * 64,
        "split_fingerprint": compute_split_fingerprint(fit_ids, dev_ids),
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
    return ann_dir, img_dir, split_path, fit_ids, dev_ids


class SmokeImportSideEffectsTests(unittest.TestCase):
    def test_encoders_and_smoke_imports_have_zero_heavy_dependencies(self):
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
                "import taskbench.encoders\n"
                "import taskbench.smoke\n"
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
            self.assertEqual(list(Path(tmpdir).iterdir()), [])


class PreflightEvidenceAndSplitTests(unittest.TestCase):
    def test_saved_preflight_split_and_evidence_integrity(self):
        split = load_verified_grouped_split(SAVED_SPLIT_PATH)
        self.assertEqual(
            split["split_fingerprint"],
            "e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc",
        )
        self.assertEqual(len(split["fit_image_ids"]), 24243)
        self.assertEqual(len(split["dev_image_ids"]), 6061)
        self.assertEqual(
            split["train_only_policy"]["drawn_from"], "official_train_only"
        )
        self.assertTrue(split["train_only_policy"]["official_test_excluded"])

        ev = json.loads(PREFLIGHT_EVIDENCE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(ev["evidence_type"], "preflight_data_and_environment_only")
        self.assertFalse(ev["contains_model_performance_results"])
        self.assertEqual(ev["annotation_completeness_vs_original_coco"], "not_checked")
        self.assertEqual(ev["evaluation_readiness_gate"], "passed")
        self.assertEqual(ev["pycocotools_integration"], "passed")
        for fn, meta in ev["files"].items():
            fp = PREFLIGHT_DIR / fn
            self.assertTrue(fp.is_file())
            self.assertEqual(fp.stat().st_size, meta["size_bytes"])
            self.assertEqual(sha256_file(fp), meta["sha256"])

    def test_saved_gpu_smoke_evidence_integrity_and_continuity(self):
        def _reject_non_finite(token: str):
            raise ValueError(f"Non-finite JSON constant: {token}")

        self.assertTrue(SMOKE_EVIDENCE_PATH.is_file())
        ev = json.loads(
            SMOKE_EVIDENCE_PATH.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
        preflight_ev = json.loads(PREFLIGHT_EVIDENCE_PATH.read_text(encoding="utf-8"))

        self.assertEqual(ev["evidence_type"], "bounded_gpu_smoke_diagnostic_only")
        self.assertTrue(ev["contains_diagnostic_model_metrics"])
        self.assertFalse(ev["contains_benchmark_results"])
        self.assertFalse(ev["contains_official_test_results"])
        self.assertTrue(ev["diagnostic_smoke_only"])
        self.assertFalse(ev["official_test_evaluated"])
        self.assertEqual(ev["dev_gt_diagnostic_eval"]["unique_dev_images"], 32)
        self.assertEqual(ev["dev_gt_diagnostic_eval"]["total_task_image_pairs"], 78)
        self.assertEqual(ev["kaggle_provenance"]["kaggle_notebook"], "unknown")
        self.assertEqual(ev["kaggle_provenance"]["kaggle_notebook_version"], "unknown")
        self.assertIsInstance(ev["pipeline_duration_seconds"], float)
        self.assertEqual(ev["total_kaggle_runtime_seconds"], "unknown")
        self.assertIn("smoke_pipeline_only", ev["duration_scope"])
        self.assertEqual(
            ev["source_commit"], "685cb688dacc3facde7d124c3dc994e62803c60e"
        )
        self.assertFalse(ev["source_git_dirty"])
        self.assertEqual(
            ev["dataset_fingerprint"], preflight_ev["dataset_fingerprint"]
        )
        self.assertEqual(ev["split_fingerprint"], preflight_ev["split_fingerprint"])
        self.assertTrue(ev["encoder"]["encoder_frozen_verified"])
        self.assertEqual(
            ev["encoder"]["weights_sha256_before"],
            ev["encoder"]["weights_sha256_after"],
        )
        self.assertTrue(ev["training"]["all_losses_finite"])
        self.assertTrue(ev["training"]["all_grads_finite"])
        self.assertTrue(ev["reload_parity"]["reload_parity_passed"])
        self.assertTrue(ev["resume_parity"]["resume_parity_passed"])

        # Ensure zero heavy binary weights/archives are checked into manifests/gpu_smoke_685cb68/.
        for p in SMOKE_EVIDENCE_DIR.rglob("*"):
            if p.is_file():
                self.assertNotIn(
                    p.suffix.lower(),
                    {".pt", ".pth", ".zip", ".safetensors"},
                    msg=f"Unexpected heavy binary artifact in smoke evidence dir: {p}",
                )

        run_manifest = json.loads(
            (SMOKE_EVIDENCE_DIR / "smoke_run_manifest.json").read_text(
                encoding="utf-8"
            ),
            parse_constant=_reject_non_finite,
        )
        self.assertEqual(
            run_manifest["git"]["commit_sha"], ev["source_commit"]
        )
        self.assertEqual(
            run_manifest["dataset_fingerprint"], ev["dataset_fingerprint"]
        )
        self.assertEqual(run_manifest["split_fingerprint"], ev["split_fingerprint"])

        # Verify every archived file matches exact size, SHA256, strict JSON, and run manifest.
        for fn, meta in ev["files"].items():
            fp = SMOKE_EVIDENCE_DIR / fn
            self.assertTrue(fp.is_file(), msg=f"Missing archived smoke file: {fn}")
            self.assertEqual(fp.stat().st_size, meta["size_bytes"])
            self.assertEqual(sha256_file(fp), meta["sha256"])
            if fp.suffix == ".json":
                json.loads(
                    fp.read_text(encoding="utf-8"),
                    parse_constant=_reject_non_finite,
                )
            if meta.get("verified_against_smoke_run_manifest"):
                art = run_manifest["artifacts"][meta["manifest_artifact_key"]]
                self.assertEqual(art["size_bytes"], meta["size_bytes"])
                self.assertEqual(art["sha256"], meta["sha256"])

        # Verify excluded checkpoints are absent from repo and match run manifest hashes.
        for fn in ("smoke_checkpoint_step50.pt", "smoke_checkpoint_final.pt"):
            self.assertFalse((SMOKE_EVIDENCE_DIR / fn).exists())
            meta = ev["excluded_artifacts"][fn]
            art = run_manifest["artifacts"][meta["manifest_artifact_key"]]
            self.assertEqual(art["size_bytes"], meta["size_bytes"])
            self.assertEqual(art["sha256"], meta["sha256"])

    def test_load_verified_grouped_split_rejects_tampered_fingerprint_or_overlap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            valid = {
                "seed": 42,
                "fraction": 0.2,
                "dataset_fingerprint": "a" * 64,
                "split_fingerprint": compute_split_fingerprint([1, 2], [3, 4]),
                "train_only_policy": {
                    "drawn_from": "official_train_only",
                    "official_test_excluded": True,
                    "fit_dev_disjoint": True,
                    "test_overlap_count": 0,
                },
                "fit_image_ids": [1, 2],
                "dev_image_ids": [3, 4],
            }

            bad_fp = dict(valid, split_fingerprint="0" * 64)
            p_bad_fp = tmp / "bad_fp.json"
            p_bad_fp.write_text(json.dumps(bad_fp), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verified_grouped_split(p_bad_fp)

            overlap = dict(
                valid,
                fit_image_ids=[1, 2, 3],
                dev_image_ids=[3, 4],
                split_fingerprint=compute_split_fingerprint([1, 2, 3], [3, 4]),
            )
            p_overlap = tmp / "overlap.json"
            p_overlap.write_text(json.dumps(overlap), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verified_grouped_split(p_overlap)


class CropAndNegativePolicyTests(unittest.TestCase):
    def test_crop_box_xywh_explicit_policy_never_substitutes_whole_image(self):
        img = Image.new("RGB", (400, 420), color=(10, 20, 30))
        for x in range(10, 41):
            for y in range(20, 61):
                img.putpixel((x, y), (200, 150, 100))

        # Valid box crops exact floor/ceil pixels (NOT whole image).
        crop, skip = crop_box_xywh(
            img, [10.2, 20.4, 30.5, 40.3], category_id=1, task_id=1, image_id=1
        )
        self.assertIsNone(skip)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.size, (31, 41))
        self.assertEqual(crop.getpixel((5, 5)), (200, 150, 100))

        # Degenerate non-preferred box returns (None, skip_record) — NEVER whole image!
        crop_deg, skip_deg = crop_box_xywh(
            img,
            [296.65, 388.33, 1.03, 0.0],
            category_id=0,
            task_id=8,
            image_id=200365,
            annotation_id=918,
        )
        self.assertIsNone(crop_deg)
        self.assertIsNotNone(skip_deg)
        self.assertEqual(skip_deg["reason"], "non_positive_bbox_dimensions")
        self.assertEqual(skip_deg["annotation_id"], 918)

        # Degenerate preferred box MUST hard-fail with ValueError.
        with self.assertRaises(ValueError):
            crop_box_xywh(img, [296.65, 388.33, 1.03, 0.0], category_id=1)
        with self.assertRaises(ValueError):
            crop_box_xywh(img, [500.0, 500.0, 20.0, 20.0], category_id=1)

    def test_build_smoke_samples_negative_policy_dev_retention_and_missing_image(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ann_dir, img_dir, _, fit_ids, dev_ids = _make_synthetic_smoke_fixture(root)

            # Fit with retain_negative_pairs=False (Config A) drops negative-only & skips annotation-free.
            fit_a = build_smoke_samples(
                ann_dir, img_dir, fit_ids, split_role="fit", retain_negative_pairs=False
            )
            self.assertEqual(fit_a["ledger"]["dropped_negative_only_pairs"], 14)
            self.assertEqual(fit_a["ledger"]["skipped_annotation_free_pairs"], 14)
            self.assertEqual(fit_a["ledger"]["retained_pairs"], 28)
            self.assertEqual(fit_a["ledger"]["skipped_degenerate_boxes_count"], 1)

            # Fit with retain_negative_pairs=True (Config B) retains negative-only pairs.
            fit_b = build_smoke_samples(
                ann_dir, img_dir, fit_ids, split_role="fit", retain_negative_pairs=True
            )
            self.assertEqual(fit_b["ledger"]["dropped_negative_only_pairs"], 0)
            self.assertEqual(fit_b["ledger"]["skipped_annotation_free_pairs"], 14)
            self.assertEqual(fit_b["ledger"]["retained_pairs"], 42)

            # Dev ALWAYS retains ALL declared dev images (positive, negative-only, annotation-free).
            dev = build_smoke_samples(
                ann_dir, img_dir, dev_ids, split_role="dev", retain_negative_pairs=False
            )
            self.assertEqual(dev["ledger"]["total_declared_pairs"], 42)
            self.assertEqual(dev["ledger"]["retained_pairs"], 42)
            self.assertEqual(dev["ledger"]["annotation_free_pairs"], 14)
            self.assertEqual(dev["ledger"]["skipped_degenerate_boxes_count"], 1)

            # Missing image file must raise FileNotFoundError visibly.
            (img_dir / "101.jpg").unlink()
            with self.assertRaises(FileNotFoundError):
                build_smoke_samples(
                    ann_dir,
                    img_dir,
                    fit_ids,
                    split_role="fit",
                    retain_negative_pairs=False,
                )


class ResumableRNGAndFrozenEncoderTests(unittest.TestCase):
    def test_rng_state_roundtrip_via_weights_only_checkpoint(self):
        cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        model = build_head(cfg)
        contract = config_to_contract(
            cfg, encoder_weights_sha256="a" * 64, dataset_fingerprint="b" * 64
        )

        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99)
        # Advance streams before capture.
        _ = random.random(), np.random.rand(3), torch.randn(3)

        rng_state = capture_rng_state()
        expected_py = [random.random() for _ in range(5)]
        expected_np = np.random.rand(5).tolist()
        expected_torch = torch.randn(5)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "rng_ckpt.pt"
            save_checkpoint(
                ckpt,
                model,
                contract,
                epoch=1,
                global_step=50,
                rng_state=rng_state,
                sample_cursor=50,
            )
            # Scramble global RNG states before restoring.
            random.seed(12345)
            np.random.seed(12345)
            torch.manual_seed(12345)

            loaded = load_checkpoint(ckpt, build_head(cfg), contract)
            self.assertEqual(loaded["sample_cursor"], 50)
            restore_rng_state(loaded["rng_state"])

            self.assertEqual([random.random() for _ in range(5)], expected_py)
            self.assertEqual(np.random.rand(5).tolist(), expected_np)
            self.assertTrue(torch.equal(torch.randn(5), expected_torch))

    def test_stub_encoder_immutability_and_frozen_guard(self):
        enc = DeterministicStubEncoder(feature_dim=512, device="cpu", seed=7)
        assert_module_frozen(enc.module)
        h_before = compute_module_weights_sha256(enc.module)
        self.assertEqual(h_before, enc.weights_sha256)

        empty = enc.encode_crops([])
        self.assertEqual(tuple(empty.shape), (0, 512))

        im_a = Image.new("RGB", (32, 32), color=(255, 0, 0))
        im_b = Image.new("RGB", (32, 32), color=(0, 0, 255))
        feats = enc.encode_crops([im_a, im_b])
        self.assertEqual(tuple(feats.shape), (2, 512))
        self.assertFalse(torch.allclose(feats[0], feats[1]))
        self.assertEqual(compute_module_weights_sha256(enc.module), h_before)

        # Unfreezing a parameter must trigger RuntimeError in assert_module_frozen.
        first_param = next(enc.module.parameters())
        first_param.requires_grad = True
        with self.assertRaises(RuntimeError):
            assert_module_frozen(enc.module)


class EndToEndSmokePipelineTests(unittest.TestCase):
    def test_offline_cpu_smoke_pipeline_end_to_end(self):
        cfg = load_config(REPO_ROOT / "configs" / "legacy_s1_film.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ann_dir, img_dir, split_path, fit_ids, dev_ids = (
                _make_synthetic_smoke_fixture(root)
            )
            # Confirm zero official test annotation files exist on disk.
            self.assertEqual(list(ann_dir.glob("task_*_test.json")), [])

            out_dir = root / "smoke_out"
            enc = DeterministicStubEncoder(feature_dim=512, device="cpu", seed=42)

            res = run_smoke_pipeline(
                config=cfg,
                annotations_dir=ann_dir,
                train_images_dir=img_dir,
                split_path=split_path,
                output_dir=out_dir,
                encoder=enc,
                target_fit_ids=len(fit_ids),
                target_dev_ids=len(dev_ids),
                max_steps=10,
                resume_check_step=5,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                repo_root=REPO_ROOT,
            )

            manifest = res["manifest"]
            extra = manifest["extra"]
            dev_eval = res["dev_eval"]

            self.assertTrue(extra["diagnostic_smoke_only"])
            self.assertFalse(extra["official_test_evaluated"])
            self.assertTrue(extra["training"]["all_losses_finite"])
            self.assertTrue(extra["training"]["all_grads_finite"])
            self.assertGreater(extra["training"]["max_param_delta_from_init"], 0.0)

            self.assertTrue(extra["encoder"]["encoder_frozen_verified"])
            self.assertEqual(
                extra["encoder"]["weights_sha256_before"],
                extra["encoder"]["weights_sha256_after"],
            )

            self.assertTrue(extra["reload_parity"]["reload_parity_passed"])
            self.assertEqual(extra["reload_parity"]["max_abs_param_diff"], 0.0)
            self.assertEqual(extra["reload_parity"]["max_abs_probe_diff"], 0.0)
            self.assertTrue(extra["reload_parity"]["mutated_contract_rejected"])

            self.assertTrue(extra["resume_parity"]["resume_parity_passed"])
            self.assertLessEqual(
                extra["resume_parity"]["max_abs_step_loss_diff"], 1e-6
            )
            self.assertLessEqual(
                extra["resume_parity"]["max_abs_final_param_diff"], 1e-6
            )

            self.assertTrue(dev_eval["diagnostic_smoke_only"])
            self.assertFalse(dev_eval["official_test_evaluated"])
            self.assertTrue(dev_eval["coverage"]["all_complete"])
            self.assertEqual(dev_eval["coverage"]["tasks_evaluated"], 14)
            self.assertEqual(dev_eval["coverage"]["total_processed_images"], 42)

            self.assertGreaterEqual(
                extra["crop_audit_ledger"]["total_skipped_degenerate_boxes"], 2
            )
            self.assertFalse(
                extra["crop_audit_ledger"]["silent_whole_image_fallback_used"]
            )

            # Verify all 8 exported artifacts exist and manifest SHA256s match disk.
            expected_files = (
                "smoke_config.json",
                "smoke_env_manifest.json",
                "smoke_subset.json",
                "smoke_step_log.json",
                "smoke_checkpoint_step5.pt",
                "smoke_checkpoint_final.pt",
                "smoke_dev_eval.json",
                "smoke_run_manifest.json",
            )
            for fn in expected_files:
                self.assertTrue((out_dir / fn).is_file(), msg=f"Missing {fn}")

            for name, meta in manifest["artifacts"].items():
                self.assertTrue(meta["exists"], msg=f"Artifact missing: {name}")
                self.assertEqual(meta["sha256"], sha256_file(meta["path"]))

            # Verify reloaded smoke_dev_eval.json has exact native int/float types (not np.int64/str).
            reloaded_eval = json.loads(
                (out_dir / "smoke_dev_eval.json").read_text(encoding="utf-8")
            )
            cat_ids = reloaded_eval["per_task"]["1"]["coco"]["coco_eval_params"]["catIds"]
            self.assertEqual(cat_ids, [1])
            self.assertTrue(all(type(x) is int for x in cat_ids))
            self.assertIs(type(reloaded_eval["macro_ap50"]), float)


class GPUSmokeNotebookAndBundleTests(unittest.TestCase):
    def test_gpu_smoke_notebook_contract_and_hygiene(self):
        self.assertTrue(GPU_SMOKE_NOTEBOOK.is_file())
        raw_text = GPU_SMOKE_NOTEBOOK.read_text(encoding="utf-8")
        nb = json.loads(raw_text)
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
            "configs/legacy_s1_film.json",
            "grouped_split_seed42.json",
            "torch_constraints.txt",
            "taskbench.smoke",
            "REQUIRE_CUDA",
            "os.scandir",
            "official_test_evaluated",
            "subprocess.Popen",
            "PYTHONUNBUFFERED",
            "smoke_subprocess.log",
        ):
            self.assertIn(required, combined_code)

        # Official test paths must NEVER be configured in the smoke notebook.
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

    def test_portable_bundle_includes_preflight_evidence_and_smoke_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zp = Path(tmpdir) / "smoke_bundle.zip"
            build_portable_bundle(REPO_ROOT, zp)
            with zipfile.ZipFile(zp, "r") as zf:
                names = set(zf.namelist())
            for req in (
                "manifests/preflight_150a540/grouped_split_seed42.json",
                "manifests/preflight_150a540/PREFLIGHT_EVIDENCE.json",
                "manifests/preflight_150a540/preflight_manifest.json",
                "manifests/gpu_smoke_685cb68/SMOKE_EVIDENCE.json",
                "manifests/gpu_smoke_685cb68/smoke_run_manifest.json",
                "manifests/gpu_smoke_685cb68/smoke_dev_eval.json",
                "notebooks/01_kaggle_gpu_smoke.ipynb",
                "taskbench/encoders.py",
                "taskbench/smoke.py",
                "tests/test_smoke.py",
            ):
                self.assertIn(req, names, msg=f"Bundle missing {req}")


if __name__ == "__main__":
    unittest.main()

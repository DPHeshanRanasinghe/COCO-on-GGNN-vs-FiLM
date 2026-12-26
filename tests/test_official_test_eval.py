"""Comprehensive offline CPU tests for data_utils, lock-gated official-test caches,
official_test_protocol.json, and taskbench.official_test_eval.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from taskbench.checkpoints import save_checkpoint
from taskbench.config import (
    TASK_NUMBERS,
    TASK_PROMPTS,
    config_to_contract,
    load_config,
    task_prompts_fingerprint,
)
import taskbench.data_utils as du
from taskbench.detectors import CallableDetectorAdapter, DetectorConfig
from taskbench.encoders import DeterministicStubEncoder, compute_module_weights_sha256
import taskbench.feature_cache as fc
from taskbench.manifest import sha256_file
from taskbench.models import build_head
import taskbench.official_test_eval as ote
from taskbench.validate_data import compute_split_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "manifests" / "official_test_protocol.json"
FILM_CONFIG_PATH = REPO_ROOT / "configs" / "legacy_s1_film.json"
GGNN_CONFIG_PATH = REPO_ROOT / "configs" / "legacy_s1_ggnn.json"


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant forbidden: {token!r}")


def _read_strict_json(path: Path) -> dict:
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
    """Deterministic score-sensitive fake COCOeval for fast offline CPU tests."""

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
        dt_by_img = {}
        for det in dts:
            dt_by_img.setdefault(det["image_id"], []).append(det)

        pos_hits = 0.0
        pos_total = 0
        for img_id, gts in gt_by_img.items():
            pos_total += 1
            cands = sorted(dt_by_img.get(img_id, []), key=lambda d: -float(d["score"]))
            if not cands:
                continue
            top_box = cands[0]["bbox"]
            top_score = max(0.0, min(1.0, float(cands[0]["score"])))
            matched = any(
                abs(top_box[0] - g[0]) <= 12.0 and abs(top_box[1] - g[1]) <= 12.0
                for g in gts
            )
            pos_hits += (0.5 + 0.5 * top_score) if matched else (0.1 * top_score)

        ap50 = round(min(1.0, max(0.0, pos_hits / max(1, pos_total))), 6)
        ap_coco = round(ap50 * 0.8, 6)
        ap75 = round(ap50 * 0.9, 6)
        self.stats = np.array([ap_coco, ap50, ap75], dtype=np.float64)


def _make_stub_detector(empty_image_ids: set[int]) -> CallableDetectorAdapter:
    def _predict(image_pil, image_id):
        if image_id in empty_image_ids:
            return []
        return [
            {"bbox": [12.0, 14.0, 52.0, 44.0], "score": 0.86, "yolo_class_id": 0},    # person -> COCO 1
            {"bbox": [60.0, 48.0, 108.0, 88.0], "score": 0.55, "yolo_class_id": 39},  # bottle -> COCO 44
            {"bbox": [12.0, 14.0, 52.0, 44.0], "score": 0.41, "yolo_class_id": 56},   # chair -> COCO 62 (dup box)
            {"bbox": [25.0, 25.0, 25.0, 40.0], "score": 0.30, "yolo_class_id": 1},    # degenerate -> skipped
        ]

    cfg = DetectorConfig(
        detector_id="yolov8n",
        weights_name="yolov8n.pt",
        conf=0.2,
        iou=0.7,
        imgsz=640,
        max_det=300,
        device="cpu",
        expected_weights_sha256=fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256,
        expected_ultralytics_version="8.3.100",
    )
    return CallableDetectorAdapter(
        _predict,
        config=cfg,
        weights_sha256=fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256,
        ultralytics_version="8.3.100",
        box_format="xyxy",
    )


def _create_synthetic_official_test_fixture(
    base_dir: Path,
    *,
    overlap_with_fit: bool = False,
    overlap_with_dev: bool = False,
) -> dict:
    """Create a complete synthetic 14-task official-test fixture + locked FiLM & GGNN checkpoints."""
    ann_dir = base_dir / "annotations"
    test_img_dir = base_dir / "val2014"
    ckpt_dir = base_dir / "checkpoints"
    ann_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fit_ids = [101, 102, 103, 104]
    dev_ids = [201, 202, 203]
    test_ids = [9001, 9002, 9003, 9004, 9005]
    if overlap_with_fit:
        test_ids = [fit_ids[0]] + test_ids[1:]
    if overlap_with_dev:
        test_ids = [dev_ids[0]] + test_ids[1:]

    # 9001, 9002: positive; 9003: negative-only; 9004: annotation-free in task 1; 9005: empty YOLO candidates
    empty_image_ids = {test_ids[-1]}

    for idx, img_id in enumerate(test_ids):
        fname = f"COCO_val2014_{img_id:012d}.jpg"
        img = Image.new(
            "RGB",
            (120, 96),
            color=((idx * 41 + 13) % 255, (idx * 67 + 29) % 255, (idx * 23 + 71) % 255),
        )
        for x in range(12, 52):
            for y in range(14, 44):
                img.putpixel((x, y), ((img_id * 11 + x) % 255, (y * 7) % 255, 210))
        for x in range(60, 108):
            for y in range(48, 88):
                img.putpixel((x, y), (200, (img_id * 5 + y) % 255, (x * 9) % 255))
        img.save(test_img_dir / fname, format="JPEG")

    ann_id = 1
    for task_id in TASK_NUMBERS:
        images = [
            {
                "id": img_id,
                "file_name": f"COCO_val2014_{img_id:012d}.jpg",
                "width": 120,
                "height": 96,
            }
            for img_id in test_ids
        ]
        annotations = []
        for idx, img_id in enumerate(test_ids):
            # Make 4th image annotation-free in task 1
            if task_id == 1 and idx == 3:
                continue
            # Make 3rd image negative-only across all tasks
            is_neg_only = idx == 2
            if not is_neg_only:
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": [12.0, 14.0, 40.0, 30.0],
                        "area": 1200.0,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": [60.0, 48.0, 48.0, 40.0],
                    "area": 1920.0,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        (ann_dir / f"task_{task_id}_test.json").write_text(
            json.dumps({"info": "COCO-Tasks Test", "images": images, "annotations": annotations}),
            encoding="utf-8",
        )

    dataset_fp = "a" * 64
    split_fp = compute_split_fingerprint(fit_ids, dev_ids)
    split_payload = {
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
    }
    split_path = base_dir / "grouped_split_seed42.json"
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    encoder = DeterministicStubEncoder(
        feature_dim=512,
        seed=42,
        model_name="MobileCLIP-S1",
        pretrained="datacompdr",
    )
    enc_sha = compute_module_weights_sha256(encoder.module)
    prompts_fp = task_prompts_fingerprint(TASK_PROMPTS)

    film_cfg = load_config(FILM_CONFIG_PATH)
    ggnn_cfg = load_config(GGNN_CONFIG_PATH)

    torch.manual_seed(42)
    film_head = build_head(film_cfg)
    torch.manual_seed(142)
    ggnn_head = build_head(ggnn_cfg)

    film_contract = config_to_contract(
        film_cfg,
        encoder_weights_sha256=enc_sha,
        dataset_fingerprint=dataset_fp,
        task_prompts_fingerprint=prompts_fp,
    )
    ggnn_contract = config_to_contract(
        ggnn_cfg,
        encoder_weights_sha256=enc_sha,
        dataset_fingerprint=dataset_fp,
        task_prompts_fingerprint=prompts_fp,
    )

    film_ckpt_path = ckpt_dir / "film_best_dev.pt"
    ggnn_ckpt_path = ckpt_dir / "ggnn_best_dev.pt"
    save_checkpoint(film_ckpt_path, film_head, film_contract, epoch=3, global_step=100)
    save_checkpoint(ggnn_ckpt_path, ggnn_head, ggnn_contract, epoch=3, global_step=100)

    film_sha = sha256_file(film_ckpt_path)
    ggnn_sha = sha256_file(ggnn_ckpt_path)

    # Matching synthetic protocol JSON (mirrors manifests/official_test_protocol.json schema)
    proto = _read_strict_json(PROTOCOL_PATH)
    proto["training_provenance"]["dataset_fingerprint"] = dataset_fp
    proto["training_provenance"]["split_fingerprint"] = split_fp
    proto["training_provenance"]["fit_unique_images"] = len(fit_ids)
    proto["training_provenance"]["dev_unique_images"] = len(dev_ids)
    proto["training_provenance"]["official_test_unique_images"] = len(test_ids)
    proto["locked_checkpoints"]["legacy_s1_film"]["sha256"] = film_sha
    proto["locked_checkpoints"]["legacy_s1_film"]["size_bytes"] = int(
        film_ckpt_path.stat().st_size
    )
    proto["locked_checkpoints"]["legacy_s1_ggnn"]["sha256"] = ggnn_sha
    proto["locked_checkpoints"]["legacy_s1_ggnn"]["size_bytes"] = int(
        ggnn_ckpt_path.stat().st_size
    )
    proto["frozen_dependencies_and_weights"]["encoder_weights_sha256"] = enc_sha

    synth_protocol_path = base_dir / "official_test_protocol.json"
    synth_protocol_path.write_text(
        json.dumps(proto, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    return {
        "annotations_dir": ann_dir,
        "test_images_dir": test_img_dir,
        "split_path": split_path,
        "split_data": split_payload,
        "film_ckpt_path": film_ckpt_path,
        "ggnn_ckpt_path": ggnn_ckpt_path,
        "film_sha": film_sha,
        "ggnn_sha": ggnn_sha,
        "protocol_path": synth_protocol_path,
        "encoder": encoder,
        "detector": _make_stub_detector(empty_image_ids),
        "test_ids": test_ids,
        "empty_image_ids": empty_image_ids,
    }


class TestImportsDataUtilsAndProtocol(unittest.TestCase):
    def test_pure_stdlib_at_import_time(self):
        code = (
            "import sys\n"
            "import taskbench.data_utils as du\n"
            "import taskbench.detectors as det\n"
            "import taskbench.feature_cache as fc\n"
            "import taskbench.official_test_eval as ote\n"
            "forbidden = [m for m in ('torch', 'PIL', 'numpy', 'open_clip', 'ultralytics', 'pycocotools') if m in sys.modules]\n"
            "assert not forbidden, f'Heavy modules eagerly imported: {forbidden}'\n"
            "assert fc.DEFAULT_SAVED_SPLIT_PATH == 'manifests/grouped_split_seed42.json'\n"
            "assert du.set_deterministic_seeds is du._set_deterministic_seeds\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Import-time stdlib check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_data_utils_crop_and_box_guards(self):
        img = Image.new("RGB", (64, 48), color=(10, 20, 30))
        crop, skip = du.crop_box_xywh(img, [5.0, 6.0, 20.0, 15.0], category_id=1)
        self.assertIsNone(skip)
        self.assertEqual(crop.size, (20, 15))

        # Non-preferred degenerate box -> explicit skip record, NEVER whole-image fallback
        crop_deg, skip_deg = du.crop_box_xywh(
            img, [10.0, 10.0, 0.0, 5.0], category_id=0, task_id=1, image_id=99, annotation_id=7
        )
        self.assertIsNone(crop_deg)
        self.assertEqual(skip_deg["reason"], "non_positive_bbox_dimensions")

        # Preferred degenerate box -> hard ValueError
        with self.assertRaises(ValueError):
            du.crop_box_xywh(img, [10.0, 10.0, 0.0, 5.0], category_id=1)

        # Non-finite box coords -> hard ValueError
        with self.assertRaises(ValueError):
            du._checked_finite_box_coords([1.0, float("nan"), 10.0, 10.0])

    def test_official_test_protocol_manifest_integrity(self):
        self.assertTrue(PROTOCOL_PATH.is_file(), f"Missing {PROTOCOL_PATH}")
        proto = _read_strict_json(PROTOCOL_PATH)
        validated = ote.load_official_test_protocol(PROTOCOL_PATH, repo_root=REPO_ROOT)
        self.assertEqual(proto, validated)

        self.assertEqual(proto["protocol_status"], "locked_pending_execution")
        self.assertIs(proto["retraining_performed"], False)
        self.assertIs(proto["test_based_checkpoint_selection"], False)
        self.assertIs(proto["threshold_tuning_performed"], False)
        self.assertIsNone(proto["abstain_below"])
        self.assertIs(proto["architecture_changes"], False)
        self.assertEqual(
            proto["supported_task_interface"], "14_coco_tasks_benchmark_prompts_only"
        )

        prov = proto["training_provenance"]
        self.assertEqual(
            prov["trained_on_split"],
            "fit_subset_24243_images_not_full_official_train",
        )
        self.assertEqual(prov["split_file"], "manifests/grouped_split_seed42.json")
        self.assertEqual(
            prov["split_fingerprint"],
            "e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc",
        )
        self.assertEqual(
            prov["dataset_fingerprint"],
            "0f6f03f350bd62b2a5c302c58e148ec6ab5d1fef441f37882bc3a6d34aab2def",
        )
        self.assertEqual(prov["fit_unique_images"], 24243)
        self.assertEqual(prov["dev_unique_images"], 6061)
        self.assertEqual(prov["official_test_unique_images"], 9505)
        self.assertEqual(prov["epochs"], 3)

        film = proto["locked_checkpoints"]["legacy_s1_film"]
        ggnn = proto["locked_checkpoints"]["legacy_s1_ggnn"]
        self.assertEqual(film["config_path"], "configs/legacy_s1_film.json")
        self.assertEqual(film["selected_epoch"], 3)
        self.assertEqual(film["size_bytes"], 8317056)
        self.assertEqual(
            film["sha256"],
            "db625f023f69ff45bbecd414a538fed2a152ec8e3b6e399eefd791e1b970c1f0",
        )
        self.assertEqual(ggnn["config_path"], "configs/legacy_s1_ggnn.json")
        self.assertEqual(ggnn["selected_epoch"], 3)
        self.assertEqual(ggnn["size_bytes"], 10286568)
        self.assertEqual(
            ggnn["sha256"],
            "7e1f236bece2e6024afc29c4e68779dae34e3d61f3c516a3186e69fb7cb893ec",
        )

        deps = proto["frozen_dependencies_and_weights"]
        self.assertEqual(deps["encoder_model"], "MobileCLIP-S1")
        self.assertEqual(deps["encoder_pretrained"], "datacompdr")
        self.assertEqual(
            deps["encoder_weights_sha256"],
            "746742d3efe1d17f7dd157d8d2e9f3b171df5173ac891a60f0b9f76e638cc7b9",
        )
        self.assertEqual(deps["detector_model"], "yolov8n.pt")
        self.assertEqual(
            deps["detector_weights_sha256"],
            "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
        )
        self.assertEqual(deps["ultralytics_version"], "8.3.100")
        self.assertEqual(deps["storage_dtype"], "float32")
        self.assertEqual(
            deps["detector_settings"],
            {
                "conf": 0.2,
                "iou": 0.7,
                "imgsz": 640,
                "max_det": 300,
                "agnostic_nms": False,
                "half": False,
                "classes": None,
            },
        )


class TestOfficialTestLocksAndGuards(unittest.TestCase):
    def test_default_off_locks_reject_all_test_cache_and_eval_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _create_synthetic_official_test_fixture(root)

            # 1. Test YOLO candidate cache builder locked by default
            with self.assertRaises(ValueError):
                fc.build_sharded_test_yolo_candidate_cache(
                    annotations_dir=fx["annotations_dir"],
                    test_images_dir=fx["test_images_dir"],
                    split_path=fx["split_path"],
                    output_dir=root / "test_yolo",
                    detector=fx["detector"],
                )
            # Truthy non-bool also rejected
            with self.assertRaises(ValueError):
                fc.build_sharded_test_yolo_candidate_cache(
                    annotations_dir=fx["annotations_dir"],
                    test_images_dir=fx["test_images_dir"],
                    split_path=fx["split_path"],
                    output_dir=root / "test_yolo",
                    detector=fx["detector"],
                    allow_official_test_eval=1,  # type: ignore[arg-type]
                )

            # 2. Test detector crop feature cache builder locked by default
            with self.assertRaises(ValueError):
                fc.build_sharded_test_detector_crop_feature_cache(
                    candidate_cache_dir=root / "test_yolo",
                    test_images_dir=fx["test_images_dir"],
                    split_path=fx["split_path"],
                    output_dir=root / "test_det",
                    encoder=fx["encoder"],
                )

            # 3. run_official_test_evaluation rejects unless BOTH lock flags are True
            for allow_flag, confirm_flag in (
                (False, False),
                (True, False),
                (False, True),
            ):
                with self.assertRaises(ValueError):
                    ote.run_official_test_evaluation(
                        annotations_dir=fx["annotations_dir"],
                        test_images_dir=fx["test_images_dir"],
                        split_path=fx["split_path"],
                        film_checkpoint_path=fx["film_ckpt_path"],
                        ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                        output_dir=root / "out",
                        protocol_path=fx["protocol_path"],
                        encoder=fx["encoder"],
                        detector=fx["detector"],
                        coco_cls=_FakeCOCO,
                        cocoeval_cls=_FakeCOCOeval,
                        allow_official_test_eval=allow_flag,
                        confirm_fixed_protocol_no_tuning=confirm_flag,
                        repo_root=REPO_ROOT,
                    )

            # 4. CLI rejects missing lock flags
            with self.assertRaises(ValueError):
                ote.main(
                    [
                        "--annotations",
                        str(fx["annotations_dir"]),
                        "--test-images",
                        str(fx["test_images_dir"]),
                        "--split",
                        str(fx["split_path"]),
                        "--film-checkpoint",
                        str(fx["film_ckpt_path"]),
                        "--ggnn-checkpoint",
                        str(fx["ggnn_ckpt_path"]),
                        "--output",
                        str(root / "cli_out"),
                        "--protocol",
                        str(fx["protocol_path"]),
                        "--allow-official-test-eval",
                    ]
                )

    def test_readers_and_parity_reject_official_test_cache_without_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _create_synthetic_official_test_fixture(root)
            yolo_dir = root / "test_yolo"
            det_dir = root / "test_det"

            fc.build_sharded_test_yolo_candidate_cache(
                annotations_dir=fx["annotations_dir"],
                test_images_dir=fx["test_images_dir"],
                split_path=fx["split_path"],
                output_dir=yolo_dir,
                allow_official_test_eval=True,
                detector=fx["detector"],
                shard_size=2,
                repo_root=REPO_ROOT,
            )
            fc.build_sharded_test_detector_crop_feature_cache(
                candidate_cache_dir=yolo_dir,
                test_images_dir=fx["test_images_dir"],
                split_path=fx["split_path"],
                output_dir=det_dir,
                allow_official_test_eval=True,
                encoder=fx["encoder"],
                shard_size=2,
                batch_size=4,
                repo_root=REPO_ROOT,
            )

            # Readers MUST reject by default (allow_official_test_eval=False)
            with self.assertRaises(ValueError):
                fc.ShardedCandidateCacheReader(yolo_dir)
            with self.assertRaises(ValueError):
                fc.ShardedFeatureCacheReader(det_dir)
            with self.assertRaises(ValueError):
                fc.verify_online_vs_cached_parity(
                    feature_cache_dir=det_dir,
                    candidate_cache_dir=yolo_dir,
                    annotations_dir=fx["annotations_dir"],
                    test_images_dir=fx["test_images_dir"],
                    split_path=fx["split_path"],
                    encoder=fx["encoder"],
                    sample_images=4,
                )

            # Readers & parity SUCCEED when allow_official_test_eval=True
            cand_reader = fc.ShardedCandidateCacheReader(
                yolo_dir, allow_official_test_eval=True
            )
            feat_reader = fc.ShardedFeatureCacheReader(
                det_dir, allow_official_test_eval=True
            )
            self.assertEqual(cand_reader.split_role, "official_test")
            self.assertEqual(feat_reader.split_role, "official_test")
            self.assertEqual(cand_reader.verify_all_shards()["cache_kind"], "test_yolo_candidates")
            self.assertEqual(feat_reader.verify_all_shards()["cache_kind"], "test_detector_crop_features")

            parity = fc.verify_online_vs_cached_parity(
                feature_cache_dir=det_dir,
                candidate_cache_dir=yolo_dir,
                annotations_dir=fx["annotations_dir"],
                test_images_dir=fx["test_images_dir"],
                split_path=fx["split_path"],
                encoder=fx["encoder"],
                output_path=root / "parity_test_detector.json",
                sample_images=4,
                allow_official_test_eval=True,
            )
            self.assertTrue(parity["passed"])
            self.assertFalse(parity["official_test_excluded"])
            self.assertTrue(parity["evaluation_only_locked"])
            self.assertEqual(parity["cache_kind"], "test_detector_crop_features")
            self.assertGreater(parity["sampled_images"], 0)
            self.assertGreater(parity["verified_crops"], 0)

    def test_wrong_checkpoint_sha256_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _create_synthetic_official_test_fixture(root)

            # Using real protocol_path (has real Stage-3B hashes != synthetic ckpt hashes)
            with self.assertRaises(ValueError) as ctx:
                ote.run_official_test_evaluation(
                    annotations_dir=fx["annotations_dir"],
                    test_images_dir=fx["test_images_dir"],
                    split_path=fx["split_path"],
                    film_checkpoint_path=fx["film_ckpt_path"],
                    ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                    output_dir=root / "out",
                    protocol_path=PROTOCOL_PATH,
                    encoder=fx["encoder"],
                    detector=fx["detector"],
                    verify_checkpoint_hashes=True,
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                    allow_official_test_eval=True,
                    confirm_fixed_protocol_no_tuning=True,
                    repo_root=REPO_ROOT,
                )
            self.assertIn("SHA256 mismatch", str(ctx.exception))

            # Tamper only GGNN hash in synthetic protocol
            bad_proto = _read_strict_json(fx["protocol_path"])
            bad_proto["locked_checkpoints"]["legacy_s1_ggnn"]["sha256"] = "0" * 64
            bad_proto_path = root / "bad_ggnn_proto.json"
            bad_proto_path.write_text(json.dumps(bad_proto, indent=2), encoding="utf-8")

            with self.assertRaises(ValueError) as ctx2:
                ote.run_official_test_evaluation(
                    annotations_dir=fx["annotations_dir"],
                    test_images_dir=fx["test_images_dir"],
                    split_path=fx["split_path"],
                    film_checkpoint_path=fx["film_ckpt_path"],
                    ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                    output_dir=root / "out2",
                    protocol_path=bad_proto_path,
                    encoder=fx["encoder"],
                    detector=fx["detector"],
                    verify_checkpoint_hashes=True,
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                    allow_official_test_eval=True,
                    confirm_fixed_protocol_no_tuning=True,
                    repo_root=REPO_ROOT,
                )
            self.assertIn("legacy_s1_ggnn", str(ctx2.exception))

    def test_checkpoint_contract_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _create_synthetic_official_test_fixture(root)

            # Swap FiLM and GGNN checkpoints with verify_checkpoint_hashes=False -> contract mismatch!
            with self.assertRaises(ValueError):
                ote.run_official_test_evaluation(
                    annotations_dir=fx["annotations_dir"],
                    test_images_dir=fx["test_images_dir"],
                    split_path=fx["split_path"],
                    film_checkpoint_path=fx["ggnn_ckpt_path"],
                    ggnn_checkpoint_path=fx["film_ckpt_path"],
                    output_dir=root / "out_swapped",
                    protocol_path=fx["protocol_path"],
                    encoder=fx["encoder"],
                    detector=fx["detector"],
                    verify_checkpoint_hashes=False,
                    coco_cls=_FakeCOCO,
                    cocoeval_cls=_FakeCOCOeval,
                    allow_official_test_eval=True,
                    confirm_fixed_protocol_no_tuning=True,
                    repo_root=REPO_ROOT,
                )

    def test_train_test_image_overlap_rejected(self):
        for kw in ({"overlap_with_fit": True}, {"overlap_with_dev": True}):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fx = _create_synthetic_official_test_fixture(root, **kw)

                with self.assertRaises(ValueError) as ctx:
                    fc.build_sharded_test_yolo_candidate_cache(
                        annotations_dir=fx["annotations_dir"],
                        test_images_dir=fx["test_images_dir"],
                        split_path=fx["split_path"],
                        output_dir=root / "test_yolo",
                        allow_official_test_eval=True,
                        detector=fx["detector"],
                        repo_root=REPO_ROOT,
                    )
                self.assertIn("overlap", str(ctx.exception).lower())

                with self.assertRaises(ValueError) as ctx2:
                    ote.run_official_test_evaluation(
                        annotations_dir=fx["annotations_dir"],
                        test_images_dir=fx["test_images_dir"],
                        split_path=fx["split_path"],
                        film_checkpoint_path=fx["film_ckpt_path"],
                        ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                        output_dir=root / "out",
                        protocol_path=fx["protocol_path"],
                        encoder=fx["encoder"],
                        detector=fx["detector"],
                        verify_checkpoint_hashes=True,
                        coco_cls=_FakeCOCO,
                        cocoeval_cls=_FakeCOCOeval,
                        allow_official_test_eval=True,
                        confirm_fixed_protocol_no_tuning=True,
                        repo_root=REPO_ROOT,
                    )
                self.assertIn("overlap", str(ctx2.exception).lower())

    def test_mandatory_test_parity_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _create_synthetic_official_test_fixture(root)
            cache_dir = root / "test_cache"
            out_dir = root / "out"

            # First build clean run so caches + valid parity exist
            ote.run_official_test_evaluation(
                annotations_dir=fx["annotations_dir"],
                test_images_dir=fx["test_images_dir"],
                split_path=fx["split_path"],
                film_checkpoint_path=fx["film_ckpt_path"],
                ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                output_dir=out_dir,
                test_cache_dir=cache_dir,
                protocol_path=fx["protocol_path"],
                encoder=fx["encoder"],
                detector=fx["detector"],
                verify_checkpoint_hashes=True,
                shard_size=2,
                batch_size=4,
                parity_sample_images=4,
                resume=True,
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                allow_official_test_eval=True,
                confirm_fixed_protocol_no_tuning=True,
                repo_root=REPO_ROOT,
            )

            parity_path = cache_dir / "parity_test_detector.json"
            orig_parity = _read_strict_json(parity_path)

            # Mutate each critical parity anchor and confirm hard ValueError on resume=True
            mutations = [
                ("passed", False),
                ("feature_cache_manifest_sha256", "0" * 64),
                ("candidate_cache_manifest_sha256", "1" * 64),
                ("feature_cache_shards_fingerprint", "2" * 64),
            ]
            for field, bad_val in mutations:
                mutated = copy.deepcopy(orig_parity)
                mutated[field] = bad_val
                parity_path.write_text(json.dumps(mutated, indent=2), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Tampered parity {field} must fail"):
                    ote.run_official_test_evaluation(
                        annotations_dir=fx["annotations_dir"],
                        test_images_dir=fx["test_images_dir"],
                        split_path=fx["split_path"],
                        film_checkpoint_path=fx["film_ckpt_path"],
                        ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                        output_dir=root / f"out_{field}",
                        test_cache_dir=cache_dir,
                        protocol_path=fx["protocol_path"],
                        encoder=fx["encoder"],
                        detector=fx["detector"],
                        verify_checkpoint_hashes=True,
                        shard_size=2,
                        batch_size=4,
                        parity_sample_images=4,
                        resume=True,
                        coco_cls=_FakeCOCO,
                        cocoeval_cls=_FakeCOCOeval,
                        allow_official_test_eval=True,
                        confirm_fixed_protocol_no_tuning=True,
                        repo_root=REPO_ROOT,
                    )


class TestEndToEndOfficialTestEvaluation(unittest.TestCase):
    def test_end_to_end_film_ggnn_oracle_predictions_and_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _create_synthetic_official_test_fixture(root)
            out_dir = root / "official_test_out"
            cache_dir = root / "official_test_cache"

            manifest = ote.run_official_test_evaluation(
                annotations_dir=fx["annotations_dir"],
                test_images_dir=fx["test_images_dir"],
                split_path=fx["split_path"],
                film_checkpoint_path=fx["film_ckpt_path"],
                ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                output_dir=out_dir,
                test_cache_dir=cache_dir,
                protocol_path=fx["protocol_path"],
                encoder=fx["encoder"],
                detector=fx["detector"],
                verify_checkpoint_hashes=True,
                shard_size=2,
                batch_size=4,
                parity_sample_images=4,
                resume=True,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                allow_official_test_eval=True,
                confirm_fixed_protocol_no_tuning=True,
                repo_root=REPO_ROOT,
            )

            expected_files = [
                "official_test_predictions_legacy_s1_film.json",
                "official_test_predictions_legacy_s1_ggnn.json",
                "official_test_eval_legacy_s1_film.json",
                "official_test_eval_legacy_s1_ggnn.json",
                "official_test_oracle_eval.json",
                "official_test_comparison.json",
                "official_test_run_manifest.json",
                "parity_test_detector.json",
            ]
            for fname in expected_files:
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing exported artifact: {fname}")
                # Strict JSON check (rejects NaN/Infinity)
                _read_strict_json(fpath)

            # Verify manifest metadata and exact SHA256s of all exported artifacts
            self.assertEqual(manifest["split"], "official_test")
            self.assertTrue(manifest["official_test_evaluated"])
            self.assertTrue(manifest["contains_official_test_results"])
            self.assertEqual(
                manifest["trained_on_split"],
                "fit_subset_24243_images_not_full_official_train",
            )
            self.assertFalse(manifest["retraining_performed"])
            self.assertFalse(manifest["test_based_checkpoint_selection"])
            self.assertFalse(manifest["threshold_tuning_performed"])
            self.assertIsNone(manifest["abstain_below"])
            self.assertEqual(manifest["fit_dev_test_overlap_count"], 0)
            self.assertEqual(manifest["unique_test_images"], len(fx["test_ids"]))
            self.assertEqual(manifest["total_task_image_pairs"], len(fx["test_ids"]) * 14)
            self.assertTrue(manifest["encoder_frozen_verified"])
            self.assertEqual(
                manifest["encoder_weights_sha256_before"],
                manifest["encoder_weights_sha256_after"],
            )
            self.assertTrue(manifest["parity_verification"]["passed"])
            self.assertEqual(
                manifest["test_cache_manifests"]["test_detector_features"]["storage_dtype"],
                "float32",
            )

            for key, rec in manifest["exported_artifacts"].items():
                art_path = Path(rec["path"])
                self.assertEqual(sha256_file(art_path), rec["sha256"], f"SHA mismatch for {key}")
                self.assertEqual(art_path.stat().st_size, rec["size_bytes"])

            # Verify exact prediction schema for BOTH FiLM and GGNN
            for model_name, expected_sha in (
                ("legacy_s1_film", fx["film_sha"]),
                ("legacy_s1_ggnn", fx["ggnn_sha"]),
            ):
                preds = _read_strict_json(
                    out_dir / f"official_test_predictions_{model_name}.json"
                )
                self.assertEqual(preds["config_name"], model_name)
                self.assertEqual(preds["split"], "official_test")
                self.assertTrue(preds["official_test_evaluated"])
                self.assertEqual(preds["best_checkpoint_sha256"], expected_sha)
                self.assertEqual(
                    preds["trained_on_split"],
                    "fit_subset_24243_images_not_full_official_train",
                )
                self.assertIsNone(preds["abstain_below"])
                self.assertEqual(set(preds["per_task"].keys()), {str(t) for t in TASK_NUMBERS})

                for t in TASK_NUMBERS:
                    t_rec = preds["per_task"][str(t)]
                    # All 5 test images (including empty-candidate 9005, neg-only 9003, ann-free 9004) preserved
                    self.assertEqual(sorted(t_rec["processed_image_ids"]), sorted(fx["test_ids"]))
                    self.assertEqual(t_rec["num_processed_images"], len(fx["test_ids"]))
                    dets = t_rec["detections"]
                    self.assertEqual(t_rec["num_detections"], len(dets))
                    # 4 non-empty images * 3 valid candidates each = 12 detections per task
                    self.assertEqual(len(dets), 12)
                    # Empty-candidate image has 0 detections
                    empty_id = next(iter(fx["empty_image_ids"]))
                    self.assertTrue(all(d["image_id"] != empty_id for d in dets))
                    for d in dets:
                        self.assertEqual(
                            set(d.keys()),
                            {
                                "image_id",
                                "category_id",
                                "bbox",
                                "score",
                                "suitability_prob",
                                "det_conf",
                                "yolo_class_id",
                                "coco_category_id",
                                "candidate_index",
                            },
                        )
                        self.assertEqual(d["category_id"], 1)
                        self.assertEqual(len(d["bbox"]), 4)

            # Verify oracle eval interpretation & selection ceiling
            oracle = _read_strict_json(out_dir / "official_test_oracle_eval.json")
            self.assertEqual(oracle["split"], "official_test")
            self.assertTrue(oracle["official_test_evaluated"])
            self.assertIs(oracle["is_proven_mathematical_ap_upper_bound"], False)
            self.assertIn("diagnostic reference", oracle["oracle_ap_interpretation"].lower())
            self.assertIn(
                "preferred_proposal_image_recall", oracle["selection_ceiling"]
            )
            self.assertEqual(
                oracle["selection_ceiling"]["conditional_selection_accuracy"], 1.0
            )

            # Verify matched-population comparison schema
            comp = _read_strict_json(out_dir / "official_test_comparison.json")
            self.assertEqual(comp["split"], "official_test")
            self.assertTrue(comp["official_test_evaluated"])
            self.assertTrue(comp["matched_population"])
            self.assertEqual(comp["comparison_type"], "matched_population_architecture")
            self.assertTrue(comp["architecture_attribution_valid"])
            self.assertFalse(comp["changes_training_population"])
            self.assertEqual(comp["run_order"], ["legacy_s1_film", "legacy_s1_ggnn"])
            self.assertEqual(comp["fit_dev_test_overlap_count"], 0)
            pw = comp["pairwise_comparison"]
            self.assertEqual(pw["pair_id"], "legacy_s1_film__vs__legacy_s1_ggnn")
            self.assertEqual(
                set(pw["deltas_ggnn_minus_film"]["per_task_ap50"].keys()),
                {str(t) for t in TASK_NUMBERS},
            )

            # Verify clean resume reuses test caches & produces identical AP50
            out_dir_resume = root / "official_test_out_resume"
            manifest_resume = ote.run_official_test_evaluation(
                annotations_dir=fx["annotations_dir"],
                test_images_dir=fx["test_images_dir"],
                split_path=fx["split_path"],
                film_checkpoint_path=fx["film_ckpt_path"],
                ggnn_checkpoint_path=fx["ggnn_ckpt_path"],
                output_dir=out_dir_resume,
                test_cache_dir=cache_dir,
                protocol_path=fx["protocol_path"],
                encoder=fx["encoder"],
                detector=fx["detector"],
                verify_checkpoint_hashes=True,
                shard_size=2,
                batch_size=4,
                parity_sample_images=4,
                resume=True,
                device="cpu",
                coco_cls=_FakeCOCO,
                cocoeval_cls=_FakeCOCOeval,
                allow_official_test_eval=True,
                confirm_fixed_protocol_no_tuning=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(
                manifest_resume["results_summary"]["legacy_s1_film"]["macro_ap50"],
                manifest["results_summary"]["legacy_s1_film"]["macro_ap50"],
            )
            self.assertEqual(
                manifest_resume["results_summary"]["legacy_s1_ggnn"]["macro_ap50"],
                manifest["results_summary"]["legacy_s1_ggnn"]["macro_ap50"],
            )


if __name__ == "__main__":
    unittest.main()

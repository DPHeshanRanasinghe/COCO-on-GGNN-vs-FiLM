"""Unit tests for taskbench.detectors (YOLO->COCO mapping, pinned adapter, smoke-dev cache)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from taskbench.detectors import (
    CANDIDATE_CACHE_SCHEMA_VERSION,
    CANDIDATE_ORDERING_RULE,
    COCO_CATEGORY_ID_TO_NAME,
    COCO_CATEGORY_ID_TO_YOLO_CLASS,
    DEFAULT_SMOKE_DEV_COUNT,
    HARD_MAX_SMOKE_DEV_IMAGES,
    SMOKE_DEV_SCOPE,
    UNUSED_COCO_CATEGORY_IDS,
    YOLO_CLASS_NAMES,
    YOLO_CLASS_TO_COCO_CATEGORY_ID,
    CallableDetectorAdapter,
    DetectorConfig,
    YOLOv8nDetectorAdapter,
    build_smoke_dev_candidate_cache,
    coco_category_mapping_fingerprint,
    compute_candidate_cache_fingerprint,
    load_candidate_cache,
    map_yolo_class_to_coco_category_id,
    normalize_and_sort_candidates,
    save_candidate_cache,
    verify_candidate_cache,
)
from taskbench.manifest import sha256_file
from taskbench.validate_data import compute_split_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[1]
SAVED_SPLIT_PATH = REPO_ROOT / "manifests" / "grouped_split_seed42.json"


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)

    def __len__(self):
        return len(self.conf)


class _FakeYOLOResult:
    def __init__(self, boxes, names=None):
        self.boxes = boxes
        self.names = (
            names
            if names is not None
            else {idx: name for idx, name in enumerate(YOLO_CLASS_NAMES)}
        )


class _FakeYOLO:
    """Minimal Ultralytics YOLO stand-in for offline adapter tests."""

    last_init_source = None
    last_predict_kwargs = None
    next_results = None
    override_names = None

    def __init__(self, source):
        type(self).last_init_source = source
        self.ckpt_path = source
        self.model_name = source
        if type(self).override_names is not None:
            self.names = type(self).override_names
        else:
            self.names = {idx: name for idx, name in enumerate(YOLO_CLASS_NAMES)}

    def predict(self, source, **kwargs):
        type(self).last_predict_kwargs = dict(kwargs)
        if type(self).next_results is not None:
            return type(self).next_results
        return [_FakeYOLOResult(boxes=_FakeBoxes([], [], []), names=self.names)]


def _make_synthetic_train_only_fixture(
    root: Path,
    *,
    fit_ids: list[int],
    dev_ids: list[int],
    image_size: tuple[int, int] = (200, 150),
    dataset_fingerprint: str = "a" * 64,
):
    """Create a 14-task train-only annotation & image fixture (NO task_*_test.json)."""
    ann_dir = root / "anns"
    img_dir = root / "train2014"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    all_ids = sorted(set(fit_ids) | set(dev_ids))
    for idx, img_id in enumerate(all_ids):
        img = Image.new(
            "RGB",
            image_size,
            color=((idx * 29) % 255, (idx * 53) % 255, (idx * 97) % 255),
        )
        img.save(img_dir / f"COCO_train2014_{img_id:012d}.jpg", format="JPEG")

    for task_id in range(1, 15):
        # Assign every dev image to multiple tasks so shared single-pass caching is verified.
        task_img_ids = sorted(all_ids)
        images = [
            {
                "id": img_id,
                "file_name": f"COCO_train2014_{img_id:012d}.jpg",
                "width": image_size[0],
                "height": image_size[1],
            }
            for img_id in task_img_ids
        ]
        annotations = [
            {
                "id": task_id * 100000 + img_id,
                "image_id": img_id,
                "category_id": 1 if (img_id + task_id) % 2 == 0 else 0,
                "COCO_category_id": 47,
                "bbox": [10.0, 15.0, 50.0, 40.0],
                "area": 2000.0,
                "iscrowd": 0,
            }
            for img_id in task_img_ids
        ]
        payload = {
            "info": "COCO-Tasks Dataset.",
            "images": images,
            "annotations": annotations,
        }
        (ann_dir / f"task_{task_id}_train.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    split_data = {
        "seed": 42,
        "fraction": 0.2,
        "dataset_fingerprint": dataset_fingerprint,
        "split_fingerprint": compute_split_fingerprint(fit_ids, dev_ids),
        "train_only_policy": {
            "drawn_from": "official_train_only",
            "official_test_excluded": True,
            "fit_dev_disjoint": True,
            "test_overlap_count": 0,
        },
        "fit_image_ids": sorted(fit_ids),
        "dev_image_ids": sorted(dev_ids),
    }
    smoke_subset = {
        "seed": 42,
        "target_fit_ids": len(fit_ids),
        "target_dev_ids": len(dev_ids),
        "official_test_excluded": True,
        "smoke_subset_fingerprint": compute_split_fingerprint(fit_ids, dev_ids),
        "fit_image_ids": sorted(fit_ids),
        "dev_image_ids": sorted(dev_ids),
    }
    return ann_dir, img_dir, split_data, smoke_subset


class TestImportPurity(unittest.TestCase):
    def test_pure_stdlib_at_import_time(self):
        code = (
            "import sys, taskbench.detectors; "
            "forbidden = [m for m in ('ultralytics', 'torch', 'torchvision', 'PIL', 'numpy') if m in sys.modules]; "
            "assert not forbidden, f'Eagerly imported: {forbidden}'"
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
            f"taskbench.detectors imported heavy deps eagerly:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )


class TestCocoCategoryMapping(unittest.TestCase):
    def test_exact_80_class_mapping_and_unused_ids(self):
        self.assertEqual(len(YOLO_CLASS_TO_COCO_CATEGORY_ID), 80)
        self.assertEqual(len(YOLO_CLASS_NAMES), 80)
        self.assertEqual(len(COCO_CATEGORY_ID_TO_YOLO_CLASS), 80)
        self.assertEqual(len(COCO_CATEGORY_ID_TO_NAME), 80)
        self.assertEqual(
            UNUSED_COCO_CATEGORY_IDS,
            frozenset({12, 26, 29, 30, 45, 66, 68, 69, 71, 83}),
        )

        # Union of mapped IDs and unused IDs is exactly 1..90 with zero overlap.
        mapped_set = set(YOLO_CLASS_TO_COCO_CATEGORY_ID)
        self.assertEqual(len(mapped_set), 80)
        self.assertTrue(mapped_set.isdisjoint(UNUSED_COCO_CATEGORY_IDS))
        self.assertEqual(mapped_set | UNUSED_COCO_CATEGORY_IDS, set(range(1, 91)))

        # Strictly ascending order matching official COCO 1..90 minus unused IDs.
        expected_ids = tuple(
            cid for cid in range(1, 91) if cid not in UNUSED_COCO_CATEGORY_IDS
        )
        self.assertEqual(YOLO_CLASS_TO_COCO_CATEGORY_ID, expected_ids)

        # Bijective reverse lookup and names alignment.
        for idx, cid in enumerate(YOLO_CLASS_TO_COCO_CATEGORY_ID):
            self.assertEqual(map_yolo_class_to_coco_category_id(idx), cid)
            self.assertEqual(COCO_CATEGORY_ID_TO_YOLO_CLASS[cid], idx)
            self.assertEqual(COCO_CATEGORY_ID_TO_NAME[cid], YOLO_CLASS_NAMES[idx])

        # Exact anchor spot checks from official MS COCO 80-class order.
        anchors = {
            0: (1, "person"),
            10: (11, "fire hydrant"),
            11: (13, "stop sign"),
            23: (25, "giraffe"),
            24: (27, "backpack"),
            25: (28, "umbrella"),
            26: (31, "handbag"),
            39: (44, "bottle"),
            40: (46, "wine glass"),
            41: (47, "cup"),
            52: (58, "hot dog"),
            59: (65, "bed"),
            60: (67, "dining table"),
            61: (70, "toilet"),
            62: (72, "tv"),
            72: (82, "refrigerator"),
            73: (84, "book"),
            78: (89, "hair drier"),
            79: (90, "toothbrush"),
        }
        for yolo_idx, (expected_cid, expected_name) in anchors.items():
            self.assertEqual(map_yolo_class_to_coco_category_id(yolo_idx), expected_cid)
            self.assertEqual(YOLO_CLASS_NAMES[yolo_idx], expected_name)
            self.assertEqual(COCO_CATEGORY_ID_TO_NAME[expected_cid], expected_name)

        # NumPy integer acceptance without bool confusion.
        self.assertEqual(map_yolo_class_to_coco_category_id(np.int64(40)), 46)

    def test_invalid_yolo_indices_raise(self):
        for bad in (-1, 80, 90, True, False, np.bool_(True), 0.0, 1.5, "0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    map_yolo_class_to_coco_category_id(bad)  # type: ignore[arg-type]

    def test_mapping_fingerprint_deterministic(self):
        fp1 = coco_category_mapping_fingerprint()
        fp2 = coco_category_mapping_fingerprint()
        self.assertEqual(fp1, fp2)
        self.assertEqual(len(fp1), 64)


class TestDetectorConfigAndNormalization(unittest.TestCase):
    def test_detector_config_defaults_and_roundtrip(self):
        cfg = DetectorConfig()
        self.assertEqual(cfg.detector_id, "yolov8n")
        self.assertEqual(cfg.weights_name, "yolov8n.pt")
        self.assertEqual(cfg.conf, 0.2)
        self.assertEqual(cfg.iou, 0.7)
        self.assertEqual(cfg.imgsz, 640)
        self.assertEqual(cfg.max_det, 300)
        self.assertIs(cfg.agnostic_nms, False)
        self.assertIs(cfg.half, False)
        self.assertIsNone(cfg.classes)
        self.assertIsNone(cfg.device)
        self.assertIsNone(cfg.expected_weights_sha256)
        self.assertIsNone(cfg.expected_ultralytics_version)

        cfg2 = DetectorConfig.from_dict(cfg.to_dict())
        self.assertEqual(cfg, cfg2)

        with_classes = DetectorConfig(
            classes=[0, 40, 79],
            expected_weights_sha256="A" * 64,
            expected_ultralytics_version="8.3.100",
            device="cpu",
        )
        self.assertEqual(with_classes.classes, (0, 40, 79))
        self.assertEqual(with_classes.expected_weights_sha256, "a" * 64)

    def test_detector_config_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            DetectorConfig(conf=-0.1)
        with self.assertRaises(ValueError):
            DetectorConfig(conf=1.1)
        with self.assertRaises(ValueError):
            DetectorConfig(conf=float("nan"))
        with self.assertRaises(ValueError):
            DetectorConfig(iou=0.0)
        with self.assertRaises(ValueError):
            DetectorConfig(imgsz=0)
        with self.assertRaises(ValueError):
            DetectorConfig(max_det=-5)
        with self.assertRaises(ValueError):
            DetectorConfig(agnostic_nms="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DetectorConfig(classes=[])
        with self.assertRaises(ValueError):
            DetectorConfig(classes=[0, 0])
        with self.assertRaises(ValueError):
            DetectorConfig(classes=[80])
        with self.assertRaises(ValueError):
            DetectorConfig(expected_weights_sha256="not-a-sha")

    def test_clamping_degenerate_skipping_and_deterministic_ordering(self):
        # Image 100x80:
        # - Partially out-of-bounds box [-10, -5, 30, 25] -> clamped xywh [0, 0, 30, 25]
        # - Degenerate boxes: inverted [50, 10, 40, 30], zero-height [10, 20, 30, 20],
        #   and fully outside [105, 10, 130, 40] -> ALL skipped & logged (never [0,0,100,80])
        # - Tied scores with different coords/classes -> deterministic tie-break
        raw_dets = [
            {"bbox": [10.0, 10.0, 40.0, 30.0], "score": 0.5, "yolo_class_id": 41},  # cup (47)
            {"bbox": [10.0, 10.0, 40.0, 30.0], "score": 0.5, "yolo_class_id": 40},  # wine glass (46)
            {"bbox": [5.0, 10.0, 40.0, 30.0], "score": 0.5, "yolo_class_id": 0},   # earlier x
            {"bbox": [-10.0, -5.0, 30.0, 25.0], "score": 0.9, "yolo_class_id": 11},  # stop sign (13)
            {"bbox": [50.0, 10.0, 40.0, 30.0], "score": 0.8, "yolo_class_id": 0},   # inverted
            {"bbox": [10.0, 20.0, 30.0, 20.0], "score": 0.7, "yolo_class_id": 1},   # zero-h
            {"bbox": [105.0, 10.0, 130.0, 40.0], "score": 0.6, "yolo_class_id": 2}, # outside
        ]
        cands, skipped = normalize_and_sort_candidates(
            raw_dets, image_width=100, image_height=80, image_id=777, box_format="xyxy"
        )
        self.assertEqual(len(skipped), 3)
        self.assertEqual(len(cands), 4)
        # Never whole-image fallback [0, 0, 100, 80].
        for c in cands:
            self.assertNotEqual(c["bbox"], [0.0, 0.0, 100.0, 80.0])

        # Verify exact deterministic order and sequential candidate_index 0..3.
        self.assertEqual([c["candidate_index"] for c in cands], [0, 1, 2, 3])
        self.assertEqual(cands[0]["bbox"], [0.0, 0.0, 30.0, 25.0])
        self.assertEqual(cands[0]["yolo_class_id"], 11)
        self.assertEqual(cands[0]["coco_category_id"], 13)
        self.assertEqual(cands[0]["class_name"], "stop sign")

        self.assertEqual(cands[1]["bbox"], [5.0, 10.0, 35.0, 20.0])
        self.assertEqual(cands[2]["yolo_class_id"], 40)
        self.assertEqual(cands[2]["coco_category_id"], 46)
        self.assertEqual(cands[3]["yolo_class_id"], 41)
        self.assertEqual(cands[3]["coco_category_id"], 47)

        # Reversing input order produces byte-identical sorted candidates.
        cands_rev, _ = normalize_and_sort_candidates(
            list(reversed(raw_dets)),
            image_width=100,
            image_height=80,
            image_id=777,
            box_format="xyxy",
        )
        self.assertEqual(cands, cands_rev)


class TestYOLOv8nAdapterOffline(unittest.TestCase):
    def setUp(self):
        _FakeYOLO.last_init_source = None
        _FakeYOLO.last_predict_kwargs = None
        _FakeYOLO.next_results = None
        _FakeYOLO.override_names = None

    def test_adapter_records_identity_pins_and_predict_kwargs(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights_file = Path(tmp) / "yolov8n.pt"
            weights_file.write_bytes(b"fake-yolov8n-weights-payload")
            expected_sha = sha256_file(weights_file)

            cfg = DetectorConfig(
                device="cpu",
                conf=0.25,
                iou=0.65,
                imgsz=640,
                max_det=150,
                agnostic_nms=True,
                half=False,
                classes=(0, 40),
                expected_weights_sha256=expected_sha,
                expected_ultralytics_version="8.3.100",
            )
            adapter = YOLOv8nDetectorAdapter(
                cfg,
                weights_path=weights_file,
                yolo_cls=_FakeYOLO,
                ultralytics_version="8.3.100",
            )
            meta = adapter.metadata()
            self.assertEqual(meta["detector_id"], "yolov8n")
            self.assertEqual(meta["weights_sha256"], expected_sha)
            self.assertEqual(meta["weights_size_bytes"], weights_file.stat().st_size)
            self.assertTrue(meta["weights_pin_verified"])
            self.assertTrue(meta["ultralytics_version_pin_verified"])
            self.assertEqual(meta["ultralytics_version"], "8.3.100")
            self.assertEqual(meta["device"], "cpu")
            self.assertIn("torch_version", meta)
            self.assertIn("torchvision_version", meta)

            _FakeYOLO.next_results = [
                _FakeYOLOResult(
                    boxes=_FakeBoxes(
                        xyxy=[[-5.0, 10.0, 55.0, 60.0], [10.0, 10.0, 10.0, 50.0]],
                        conf=[0.88, 0.99],
                        cls=[40.0, 0.0],
                    )
                )
            ]
            img = Image.new("RGB", (100, 80), color=(10, 20, 30))
            out = adapter.detect_image(img, image_id=1234)
            self.assertEqual(_FakeYOLO.last_predict_kwargs["conf"], 0.25)
            self.assertEqual(_FakeYOLO.last_predict_kwargs["iou"], 0.65)
            self.assertEqual(_FakeYOLO.last_predict_kwargs["imgsz"], 640)
            self.assertEqual(_FakeYOLO.last_predict_kwargs["max_det"], 150)
            self.assertIs(_FakeYOLO.last_predict_kwargs["agnostic_nms"], True)
            self.assertIs(_FakeYOLO.last_predict_kwargs["half"], False)
            self.assertEqual(_FakeYOLO.last_predict_kwargs["classes"], [0, 40])
            self.assertEqual(_FakeYOLO.last_predict_kwargs["device"], "cpu")
            self.assertIs(_FakeYOLO.last_predict_kwargs["save"], False)
            self.assertIs(_FakeYOLO.last_predict_kwargs["verbose"], False)

            self.assertEqual(len(out["candidates"]), 1)
            self.assertEqual(len(out["skipped_degenerate_boxes"]), 1)
            cand = out["candidates"][0]
            self.assertEqual(cand["bbox"], [0.0, 10.0, 55.0, 50.0])
            self.assertEqual(cand["yolo_class_id"], 40)
            self.assertEqual(cand["coco_category_id"], 46)
            self.assertEqual(cand["class_name"], "wine glass")

    def test_adapter_rejects_pin_mismatches_and_bad_class_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights_file = Path(tmp) / "yolov8n.pt"
            weights_file.write_bytes(b"actual-weights")

            with self.assertRaises(ValueError):
                YOLOv8nDetectorAdapter(
                    DetectorConfig(device="cpu", expected_weights_sha256="0" * 64),
                    weights_path=weights_file,
                    yolo_cls=_FakeYOLO,
                    ultralytics_version="8.3.100",
                )

            with self.assertRaises(ValueError):
                YOLOv8nDetectorAdapter(
                    DetectorConfig(device="cpu", expected_ultralytics_version="8.3.999"),
                    weights_path=weights_file,
                    yolo_cls=_FakeYOLO,
                    ultralytics_version="8.3.100",
                )

            bad_names = {idx: name for idx, name in enumerate(YOLO_CLASS_NAMES)}
            bad_names[40] = "corrupted class"
            _FakeYOLO.override_names = bad_names
            with self.assertRaises(ValueError):
                YOLOv8nDetectorAdapter(
                    DetectorConfig(device="cpu"),
                    weights_path=weights_file,
                    yolo_cls=_FakeYOLO,
                    ultralytics_version="8.3.100",
                )

    def test_weights_dir_and_runtime_dir_avoid_readonly_cwd(self):
        payload_bytes = b"downloaded-yolov8n-weights-v1"
        init_sources: list[str] = []

        class _DownloadingFakeYOLO:
            def __init__(self, source):
                init_sources.append(str(source))
                target = Path(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload_bytes)
                self.ckpt_path = str(target)
                self.model_name = str(target)
                self.names = {idx: name for idx, name in enumerate(YOLO_CLASS_NAMES)}

            def predict(self, source, **kwargs):
                _FakeYOLO.last_predict_kwargs = dict(kwargs)
                return [_FakeYOLOResult(boxes=_FakeBoxes([], [], []), names=self.names)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ro_cwd = root / "readonly_source_cwd"
            ro_cwd.mkdir()
            writable_runtime = root / "writable_runtime"
            writable_weights = writable_runtime / "weights"

            orig_cwd = Path.cwd()
            orig_yolo_cfg = os.environ.get("YOLO_CONFIG_DIR")
            orig_ultra_cfg = os.environ.get("ULTRALYTICS_CONFIG_DIR")
            try:
                os.chmod(ro_cwd, stat.S_IREAD | stat.S_IEXEC)
                os.environ.pop("YOLO_CONFIG_DIR", None)
                os.environ.pop("ULTRALYTICS_CONFIG_DIR", None)
                os.chdir(ro_cwd)

                # 1) Default weights_path=None + explicit writable weights_dir & runtime_dir
                cfg = DetectorConfig(
                    device="cpu",
                    expected_ultralytics_version="8.3.100",
                )
                adapter = YOLOv8nDetectorAdapter(
                    cfg,
                    weights_dir=writable_weights,
                    runtime_dir=writable_runtime,
                    yolo_cls=_DownloadingFakeYOLO,
                    ultralytics_version="8.3.100",
                )

                expected_target = (writable_weights / "yolov8n.pt").resolve()
                self.assertEqual(init_sources[-1], str(expected_target))
                self.assertTrue(expected_target.is_file())
                # ZERO files written to read-only cwd!
                self.assertEqual(list(ro_cwd.rglob("*")), [])

                meta = adapter.metadata()
                self.assertEqual(meta["weights_path"], str(expected_target))
                self.assertEqual(meta["weights_dir"], str(writable_weights.resolve()))
                self.assertEqual(meta["runtime_dir"], str(writable_runtime.resolve()))
                self.assertEqual(
                    meta["ultralytics_config_dir"],
                    str((writable_runtime / "ultralytics_config").resolve()),
                )
                self.assertEqual(
                    os.environ.get("YOLO_CONFIG_DIR"),
                    str((writable_runtime / "ultralytics_config").resolve()),
                )
                self.assertEqual(
                    os.environ.get("ULTRALYTICS_CONFIG_DIR"),
                    str((writable_runtime / "ultralytics_config").resolve()),
                )
                self.assertEqual(meta["weights_size_bytes"], len(payload_bytes))
                self.assertEqual(meta["weights_sha256"], sha256_file(expected_target))
                self.assertIs(meta["weights_pin_verified"], False)
                self.assertIs(meta["ultralytics_version_pin_verified"], True)

                # Confirm predict uses save=False and unchanged default hyperparameters.
                img = Image.new("RGB", (64, 64), color=(1, 2, 3))
                adapter.detect_image(img, image_id=42)
                self.assertIs(_FakeYOLO.last_predict_kwargs["save"], False)
                self.assertIs(_FakeYOLO.last_predict_kwargs["verbose"], False)
                self.assertEqual(_FakeYOLO.last_predict_kwargs["conf"], 0.2)
                self.assertEqual(_FakeYOLO.last_predict_kwargs["iou"], 0.7)
                self.assertEqual(_FakeYOLO.last_predict_kwargs["imgsz"], 640)
                self.assertEqual(_FakeYOLO.last_predict_kwargs["max_det"], 300)
                self.assertIs(_FakeYOLO.last_predict_kwargs["agnostic_nms"], False)
                self.assertIs(_FakeYOLO.last_predict_kwargs["half"], False)
                self.assertIsNone(_FakeYOLO.last_predict_kwargs["classes"])

                # 2) Relative weights_path="yolov8n.pt" with weights_dir still uses weights_dir
                #    and verifies expected_weights_sha256 pin cleanly.
                adapter_rel = YOLOv8nDetectorAdapter(
                    DetectorConfig(
                        device="cpu",
                        expected_weights_sha256=sha256_file(expected_target),
                        expected_ultralytics_version="8.3.100",
                    ),
                    weights_path="yolov8n.pt",
                    weights_dir=writable_weights,
                    runtime_dir=writable_runtime,
                    yolo_cls=_DownloadingFakeYOLO,
                    ultralytics_version="8.3.100",
                )
                self.assertEqual(adapter_rel.weights_path, str(expected_target))
                self.assertTrue(adapter_rel.weights_pin_verified)
                self.assertEqual(list(ro_cwd.rglob("*")), [])

                # 3) Without weights_dir, a read-only cwd is rejected BEFORE calling YOLO(...).
                calls_before = len(init_sources)
                with mock.patch("taskbench.detectors._is_dir_writable", return_value=False):
                    with self.assertRaises(PermissionError):
                        YOLOv8nDetectorAdapter(
                            DetectorConfig(device="cpu"),
                            yolo_cls=_DownloadingFakeYOLO,
                            ultralytics_version="8.3.100",
                        )
                self.assertEqual(len(init_sources), calls_before)
                self.assertEqual(list(ro_cwd.rglob("*")), [])
            finally:
                os.chdir(orig_cwd)
                os.chmod(ro_cwd, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
                if orig_yolo_cfg is None:
                    os.environ.pop("YOLO_CONFIG_DIR", None)
                else:
                    os.environ["YOLO_CONFIG_DIR"] = orig_yolo_cfg
                if orig_ultra_cfg is None:
                    os.environ.pop("ULTRALYTICS_CONFIG_DIR", None)
                else:
                    os.environ["ULTRALYTICS_CONFIG_DIR"] = orig_ultra_cfg

    def test_expected_ultralytics_version_strict_pin_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights_file = Path(tmp) / "yolov8n.pt"
            weights_file.write_bytes(b"pinned-weights")

            # Exact version match passes and sets ultralytics_version_pin_verified=True.
            ok_adapter = YOLOv8nDetectorAdapter(
                DetectorConfig(device="cpu", expected_ultralytics_version="8.3.100"),
                weights_path=weights_file,
                yolo_cls=_FakeYOLO,
                ultralytics_version="8.3.100",
            )
            self.assertTrue(ok_adapter.ultralytics_version_pin_verified)
            self.assertTrue(ok_adapter.metadata()["ultralytics_version_pin_verified"])

            # Version mismatch raises ValueError.
            with self.assertRaises(ValueError):
                YOLOv8nDetectorAdapter(
                    DetectorConfig(device="cpu", expected_ultralytics_version="8.3.100"),
                    weights_path=weights_file,
                    yolo_cls=_FakeYOLO,
                    ultralytics_version="8.3.101",
                )

            # Unavailable version ("not_installed") raises ValueError when pin is required.
            with self.assertRaises(ValueError):
                YOLOv8nDetectorAdapter(
                    DetectorConfig(device="cpu", expected_ultralytics_version="8.3.100"),
                    weights_path=weights_file,
                    yolo_cls=_FakeYOLO,
                    ultralytics_version="not_installed",
                )

            # When ultralytics_version is omitted and package is not installed, pin fails cleanly.
            with mock.patch(
                "taskbench.detectors.importlib.metadata.version",
                side_effect=__import__("importlib.metadata").metadata.PackageNotFoundError("ultralytics"),
            ), mock.patch(
                "taskbench.detectors._detect_package_version",
                side_effect=lambda mod, dists: "not_installed" if mod == "ultralytics" else "2.0.0",
            ):
                with self.assertRaises(ValueError):
                    YOLOv8nDetectorAdapter(
                        DetectorConfig(device="cpu", expected_ultralytics_version="8.3.100"),
                        weights_path=weights_file,
                        yolo_cls=_FakeYOLO,
                    )


class TestSmokeDevCandidateCache(unittest.TestCase):
    def test_build_save_load_verify_common_cache_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit_ids = [101, 102, 103, 104]
            dev_ids = [201, 202, 203]
            ann_dir, img_dir, split_data, smoke_subset = _make_synthetic_train_only_fixture(
                root, fit_ids=fit_ids, dev_ids=dev_ids
            )
            # Confirm zero task_*_test.json exist anywhere.
            self.assertEqual(list(ann_dir.glob("*_test.json")), [])

            def fake_predict(image_pil, image_id):
                if image_id == 201:
                    # 0 detections -> must preserve empty candidate list!
                    return []
                if image_id == 202:
                    # Valid + degenerate + tied score
                    return [
                        {"bbox": [10.0, 20.0, 60.0, 80.0], "score": 0.6, "yolo_class_id": 41},
                        {"bbox": [10.0, 20.0, 60.0, 80.0], "score": 0.6, "yolo_class_id": 40},
                        {"bbox": [250.0, 10.0, 280.0, 40.0], "score": 0.9, "yolo_class_id": 0},
                    ]
                return [
                    {"bbox": [-5.0, 0.0, 95.0, 75.0], "score": 0.75, "yolo_class_id": 79},
                ]

            detector = CallableDetectorAdapter(fake_predict, config=DetectorConfig(device="cpu"))
            cache = build_smoke_dev_candidate_cache(
                smoke_subset=smoke_subset,
                split_data=split_data,
                annotations_dir=ann_dir,
                train_images_dir=img_dir,
                detector=detector,
                expected_dev_count=3,
                max_allowed_images=3,
            )

            # Detector ran ONCE per unique smoke-dev image (3 calls, NOT 3 * 14 = 42).
            self.assertEqual(detector.call_count, 3)
            self.assertEqual(detector.called_image_ids, [201, 202, 203])

            self.assertEqual(cache["schema_version"], CANDIDATE_CACHE_SCHEMA_VERSION)
            self.assertEqual(cache["scope"], SMOKE_DEV_SCOPE)
            self.assertIs(cache["diagnostic_smoke_only"], True)
            self.assertIs(cache["official_test_evaluated"], False)
            self.assertIs(cache["official_test_excluded"], True)
            self.assertEqual(cache["candidate_ordering_rule"], CANDIDATE_ORDERING_RULE)
            self.assertEqual(cache["image_ids"], [201, 202, 203])
            self.assertEqual(cache["num_images"], 3)

            # Empty-candidate image 201 preserved, never omitted.
            self.assertIn("201", cache["images"])
            self.assertEqual(cache["images"]["201"]["candidates"], [])
            self.assertEqual(cache["images"]["201"]["num_candidates"], 0)
            self.assertEqual(cache["summary"]["empty_candidate_images"], [201])
            self.assertEqual(cache["summary"]["num_empty_candidate_images"], 1)
            self.assertEqual(cache["summary"]["total_skipped_degenerate_boxes"], 1)
            self.assertEqual(cache["summary"]["total_candidates"], 3)

            # Image 203 clamped box and exact 79 -> 90 toothbrush mapping.
            c203 = cache["images"]["203"]["candidates"][0]
            self.assertEqual(c203["bbox"], [0.0, 0.0, 95.0, 75.0])
            self.assertEqual(c203["yolo_class_id"], 79)
            self.assertEqual(c203["coco_category_id"], 90)
            self.assertEqual(c203["class_name"], "toothbrush")

            # Save strict JSON and reload with full cross-checks.
            cache_path = root / "smoke_dev_yolov8n_cache.json"
            save_candidate_cache(cache, cache_path)
            loaded = load_candidate_cache(
                cache_path,
                expected_smoke_subset=smoke_subset,
                expected_split_data=split_data,
                expected_dev_image_ids=dev_ids,
                expected_dev_count=3,
                max_allowed_images=3,
            )
            self.assertEqual(loaded["cache_fingerprint"], cache["cache_fingerprint"])

            # Tampering detection: score edit, candidate reorder, detector setting edit, wrong expected IDs.
            tampered_score = copy.deepcopy(loaded)
            tampered_score["images"]["203"]["candidates"][0]["score"] = 0.74
            with self.assertRaises(ValueError):
                verify_candidate_cache(tampered_score)

            tampered_order = copy.deepcopy(loaded)
            tampered_order["images"]["202"]["candidates"].reverse()
            tampered_order["cache_fingerprint"] = compute_candidate_cache_fingerprint(
                tampered_order
            )
            with self.assertRaises(ValueError):
                verify_candidate_cache(tampered_order)

            tampered_setting = copy.deepcopy(loaded)
            tampered_setting["detector"]["settings"]["conf"] = 0.1
            with self.assertRaises(ValueError):
                verify_candidate_cache(tampered_setting)

            with self.assertRaises(ValueError):
                verify_candidate_cache(loaded, expected_dev_image_ids=[201, 202, 999])

    def test_anti_full_data_and_split_isolation_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit_ids = [1, 2, 3, 4]
            dev_ids = [10, 11, 12]
            ann_dir, img_dir, split_data, smoke_subset = _make_synthetic_train_only_fixture(
                root, fit_ids=fit_ids, dev_ids=dev_ids
            )
            detector = CallableDetectorAdapter(lambda _img, _id: [])

            # Default expected_dev_count=32 rejects a 3-image subset unless explicitly configured.
            with self.assertRaises(ValueError):
                build_smoke_dev_candidate_cache(
                    smoke_subset=smoke_subset,
                    split_data=split_data,
                    annotations_dir=ann_dir,
                    train_images_dir=img_dir,
                    detector=detector,
                )

            # Hard anti-full-data guard rejects attempting to raise max_allowed_images above HARD_MAX_SMOKE_DEV_IMAGES.
            with self.assertRaises(ValueError):
                build_smoke_dev_candidate_cache(
                    smoke_subset=smoke_subset,
                    split_data=split_data,
                    annotations_dir=ann_dir,
                    train_images_dir=img_dir,
                    detector=detector,
                    expected_dev_count=HARD_MAX_SMOKE_DEV_IMAGES + 1,
                    max_allowed_images=HARD_MAX_SMOKE_DEV_IMAGES + 1,
                )

            # Reject official_test_excluded=False.
            bad_subset = copy.deepcopy(smoke_subset)
            bad_subset["official_test_excluded"] = False
            with self.assertRaises(ValueError):
                build_smoke_dev_candidate_cache(
                    smoke_subset=bad_subset,
                    split_data=split_data,
                    annotations_dir=ann_dir,
                    train_images_dir=img_dir,
                    detector=detector,
                    expected_dev_count=3,
                    max_allowed_images=3,
                )

            # Reject dev image leaking from fit_image_ids.
            leaked_subset = copy.deepcopy(smoke_subset)
            leaked_subset["dev_image_ids"] = [1, 11, 12]
            leaked_subset["smoke_subset_fingerprint"] = compute_split_fingerprint(
                leaked_subset["fit_image_ids"], leaked_subset["dev_image_ids"]
            )
            with self.assertRaises(ValueError):
                build_smoke_dev_candidate_cache(
                    smoke_subset=leaked_subset,
                    split_data=split_data,
                    annotations_dir=ann_dir,
                    train_images_dir=img_dir,
                    detector=detector,
                    expected_dev_count=3,
                    max_allowed_images=3,
                )

            # Reject tampered smoke_subset_fingerprint.
            bad_fp = copy.deepcopy(smoke_subset)
            bad_fp["smoke_subset_fingerprint"] = "0" * 64
            with self.assertRaises(ValueError):
                build_smoke_dev_candidate_cache(
                    smoke_subset=bad_fp,
                    split_data=split_data,
                    annotations_dir=ann_dir,
                    train_images_dir=img_dir,
                    detector=detector,
                    expected_dev_count=3,
                    max_allowed_images=3,
                )

            # Detector must never have been called when any guard fails.
            self.assertEqual(detector.call_count, 0)

    def test_real_saved_split_32_dev_subset_builds_and_verifies(self):
        self.assertTrue(SAVED_SPLIT_PATH.is_file())
        saved_split = json.loads(SAVED_SPLIT_PATH.read_text(encoding="utf-8"))
        fit_ids = sorted(saved_split["fit_image_ids"][:64])
        dev_ids = sorted(saved_split["dev_image_ids"][:DEFAULT_SMOKE_DEV_COUNT])
        self.assertEqual(len(dev_ids), DEFAULT_SMOKE_DEV_COUNT)
        expected_subset_fp = compute_split_fingerprint(fit_ids, dev_ids)
        subset_doc = {
            "seed": 42,
            "target_fit_ids": len(fit_ids),
            "target_dev_ids": len(dev_ids),
            "official_test_excluded": True,
            "smoke_subset_fingerprint": expected_subset_fp,
            "fit_image_ids": fit_ids,
            "dev_image_ids": dev_ids,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ann_dir, img_dir, _, _ = _make_synthetic_train_only_fixture(
                root, fit_ids=fit_ids[:2], dev_ids=dev_ids
            )
            detector = CallableDetectorAdapter(
                lambda _img, image_id: (
                    []
                    if image_id == dev_ids[0]
                    else [([10.0, 10.0, 80.0, 70.0], 0.85, 0)]
                )
            )
            cache = build_smoke_dev_candidate_cache(
                smoke_subset=subset_doc,
                split_data=SAVED_SPLIT_PATH,
                annotations_dir=ann_dir,
                train_images_dir=img_dir,
                detector=detector,
            )
            self.assertEqual(detector.call_count, 32)
            self.assertEqual(cache["num_images"], 32)
            self.assertEqual(cache["smoke_subset_fingerprint"], expected_subset_fp)
            self.assertEqual(
                cache["split_fingerprint"],
                "e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc",
            )
            self.assertEqual(cache["summary"]["num_empty_candidate_images"], 1)
            self.assertEqual(cache["summary"]["total_candidates"], 31)

            # Verify full split (6,061 dev IDs) cannot be passed as smoke_subset.
            full_split_as_subset = {
                "official_test_excluded": True,
                "fit_image_ids": saved_split["fit_image_ids"],
                "dev_image_ids": saved_split["dev_image_ids"],
                "smoke_subset_fingerprint": saved_split["split_fingerprint"],
            }
            with self.assertRaises(ValueError):
                build_smoke_dev_candidate_cache(
                    smoke_subset=full_split_as_subset,
                    split_data=SAVED_SPLIT_PATH,
                    annotations_dir=ann_dir,
                    train_images_dir=img_dir,
                    detector=detector,
                )


if __name__ == "__main__":
    unittest.main()

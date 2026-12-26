"""Comprehensive tests for taskbench.feature_cache (Requirements 1-5)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image
import torch

from taskbench.bundle import build_portable_bundle
from taskbench.config import TASK_NUMBERS, TASK_PROMPTS, task_prompts_fingerprint
from taskbench.detectors import (
    CANDIDATE_ORDERING_RULE,
    CallableDetectorAdapter,
    DetectorConfig,
    coco_category_mapping_fingerprint,
    map_yolo_class_to_coco_category_id,
)
from taskbench.encoders import DeterministicStubEncoder
import taskbench.feature_cache as fc
from taskbench.validate_data import compute_split_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SPLIT_PATH = (
    REPO_ROOT / "manifests" / "preflight_150a540" / "grouped_split_seed42.json"
)
PREFLIGHT_EVIDENCE_PATH = (
    REPO_ROOT / "manifests" / "preflight_150a540" / "PREFLIGHT_EVIDENCE.json"
)
STAGE2_EVIDENCE_PATH = (
    REPO_ROOT / "manifests" / "stage2_smoke_93dafbe" / "STAGE2_SMOKE_EVIDENCE.json"
)
STAGE3A_EVIDENCE_DIR = REPO_ROOT / "manifests" / "stage3a_cache_b16ac6f"
STAGE3A_EVIDENCE_PATH = STAGE3A_EVIDENCE_DIR / "STAGE3A_CACHE_EVIDENCE.json"


def _reject_nan(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _read_strict_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nan)


def _create_synthetic_dataset(
    base_dir: Path,
    *,
    num_fit: int = 6,
    num_dev: int = 5,
    include_preferred_degenerate: bool = False,
) -> dict:
    """Create a synthetic 14-task train-only dataset with positive, negative-only,
    annotation-free, non-preferred degenerate, and poisoned official test files."""
    ann_dir = base_dir / "annotations"
    img_dir = base_dir / "train_images"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    fit_ids = [100 + i for i in range(num_fit)]
    dev_ids = [200 + i for i in range(num_dev)]
    all_ids = fit_ids + dev_ids

    # Create deterministic distinct RGB images
    for idx, img_id in enumerate(all_ids):
        fname = f"COCO_train2014_{img_id:012d}.jpg"
        w, h = 120, 96
        img = Image.new("RGB", (w, h), color=((idx * 37) % 255, (idx * 71) % 255, (idx * 19) % 255))
        # Paint distinct quadrant patterns so crop embeddings vary meaningfully by bbox
        for x in range(10, 50):
            for y in range(10, 40):
                img.putpixel((x, y), ((img_id * 13 + x) % 255, (y * 5) % 255, 200))
        for x in range(60, 110):
            for y in range(45, 85):
                img.putpixel((x, y), (220, (img_id * 7 + y) % 255, (x * 3) % 255))
        img.save(img_dir / fname, format="JPEG")

    # Poisoned official test file: must NEVER be opened by feature_cache!
    (ann_dir / "task_1_test.json").write_text("{BROKEN_OFFICIAL_TEST_MUST_NOT_OPEN", encoding="utf-8")

    ann_id_counter = 1
    for task_id in TASK_NUMBERS:
        images = [
            {
                "id": img_id,
                "file_name": f"COCO_train2014_{img_id:012d}.jpg",
                "width": 120,
                "height": 96,
            }
            for img_id in all_ids
        ]
        annotations = []
        for idx, img_id in enumerate(all_ids):
            # Make last fit image and last dev image annotation-free in task 1
            if task_id == 1 and img_id in (fit_ids[-1], dev_ids[-1]):
                continue
            # Make second-to-last fit & dev images negative-only across all tasks
            is_neg_only = img_id in (fit_ids[-2], dev_ids[-2])
            if not is_neg_only:
                annotations.append(
                    {
                        "id": ann_id_counter,
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": [10.0 + (idx % 5), 12.0, 36.5, 28.25],
                        "area": 36.5 * 28.25,
                        "iscrowd": 0,
                    }
                )
                ann_id_counter += 1
            annotations.append(
                {
                    "id": ann_id_counter,
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": [58.25, 44.5, 42.0, 35.0],
                    "area": 42.0 * 35.0,
                    "iscrowd": 0,
                }
            )
            ann_id_counter += 1

            # Include a degenerate non-preferred box on first fit & dev images in task 1
            if task_id == 1 and img_id in (fit_ids[0], dev_ids[0]):
                annotations.append(
                    {
                        "id": ann_id_counter,
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": [20.0, 20.0, 5.0, 0.0],
                        "area": 0.0,
                        "iscrowd": 0,
                    }
                )
                ann_id_counter += 1

            if include_preferred_degenerate and task_id == 2 and img_id == fit_ids[0]:
                annotations.append(
                    {
                        "id": ann_id_counter,
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": [15.0, 15.0, 0.0, 10.0],
                        "area": 0.0,
                        "iscrowd": 0,
                    }
                )
                ann_id_counter += 1

        payload = {
            "info": "COCO-Tasks Dataset.",
            "images": images,
            "annotations": annotations,
        }
        (ann_dir / f"task_{task_id}_train.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    split_fp = compute_split_fingerprint(fit_ids, dev_ids)
    split_payload = {
        "seed": 42,
        "fraction": 0.2,
        "dataset_fingerprint": "a" * 64,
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

    return {
        "annotations_dir": ann_dir,
        "train_images_dir": img_dir,
        "split_path": split_path,
        "split_data": split_payload,
        "fit_ids": fit_ids,
        "dev_ids": dev_ids,
    }


def _make_stub_detector(empty_image_ids: set[int]) -> CallableDetectorAdapter:
    def _predict(image_pil, image_id):
        if image_id in empty_image_ids:
            return []
        # Deliberately unsorted, with clamping, duplicate bbox (2 classes), and 1 degenerate box
        return [
            {"bbox": [55.0, 40.0, 128.0, 102.0], "score": 0.45, "yolo_class_id": 39},  # bottle -> COCO 44
            {"bbox": [-5.0, 8.0, 48.0, 42.0], "score": 0.88, "yolo_class_id": 0},      # person -> COCO 1
            {"bbox": [-5.0, 8.0, 48.0, 42.0], "score": 0.62, "yolo_class_id": 56},     # chair -> COCO 62 (same clamped box!)
            {"bbox": [30.0, 30.0, 30.0, 50.0], "score": 0.50, "yolo_class_id": 1},     # degenerate x1==x2 -> skipped!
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


class TestFeatureCacheImportsAndSplit(unittest.TestCase):
    def test_pure_stdlib_at_import_time(self):
        code = (
            "import sys\n"
            "import taskbench.feature_cache as fc\n"
            "forbidden = [m for m in ('torch', 'PIL', 'numpy', 'open_clip', 'ultralytics', 'pycocotools') if m in sys.modules]\n"
            "assert not forbidden, f'Heavy modules eagerly imported: {forbidden}'\n"
            "assert fc.CROP_POLICY_ID == 'crop_xywh_clamped_no_whole_image_fallback_hard_fail_preferred'\n"
            "assert len(fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256) == 64\n"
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

    def test_verify_full_official_grouped_split(self):
        if not OFFICIAL_SPLIT_PATH.is_file():
            self.skipTest("Official preflight grouped_split_seed42.json not present")
        data = fc.verify_full_official_grouped_split(OFFICIAL_SPLIT_PATH)
        self.assertEqual(len(data["fit_image_ids"]), 24243)
        self.assertEqual(len(data["dev_image_ids"]), 6061)
        self.assertEqual(data["dataset_fingerprint"], fc.VERIFIED_DATASET_FINGERPRINT)
        self.assertEqual(data["split_fingerprint"], fc.VERIFIED_SPLIT_FINGERPRINT)
        self.assertTrue(data["train_only_policy"]["official_test_excluded"])

        with self.assertRaises(ValueError):
            fc.load_verified_split(OFFICIAL_SPLIT_PATH, expected_fit_count=100)
        with self.assertRaises(ValueError):
            fc.load_verified_split(OFFICIAL_SPLIT_PATH, expected_dev_count=100)


class TestCacheBindingContract(unittest.TestCase):
    def _sample_detector_settings(self) -> dict:
        return {
            "detector_id": "yolov8n",
            "weights_name": "yolov8n.pt",
            "conf": 0.2,
            "iou": 0.7,
            "imgsz": 640,
            "max_det": 300,
            "agnostic_nms": False,
            "half": False,
            "classes": None,
            "ordering_rule": CANDIDATE_ORDERING_RULE,
        }

    def test_binding_contract_and_strict_mismatch_rejection(self):
        deps = {
            "python": "3.13.5",
            "torch": "2.8.0+cpu",
            "torchvision": "0.23.0",
            "numpy": "2.2.6",
            "PIL": "11.3.0",
            "open_clip": "4.3.0",
            "ultralytics": "8.3.100",
        }
        contract = fc.build_cache_binding_contract(
            cache_kind="dev_detector_crop_features",
            split_role="dev",
            dataset_fingerprint="a" * 64,
            split_fingerprint="b" * 64,
            task_prompts_fingerprint=task_prompts_fingerprint(TASK_PROMPTS),
            encoder_model="MobileCLIP-S1",
            encoder_pretrained="datacompdr",
            encoder_weights_sha256="c" * 64,
            feature_dim=512,
            preprocessing_id="open_clip:MobileCLIP-S1:datacompdr:test",
            crop_policy=fc.CROP_POLICY_ID,
            storage_dtype="float16",
            compute_dtype="float32",
            detector_settings=self._sample_detector_settings(),
            detector_weights_sha256=fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256,
            coco_category_mapping_fingerprint=coco_category_mapping_fingerprint(),
            candidate_cache_fingerprint="d" * 64,
            dependency_versions=deps,
        )
        fp = fc.compute_cache_binding_fingerprint(contract)
        self.assertEqual(len(fp), 64)
        res = fc.verify_cache_binding_contract(contract, contract, strict_dependencies=True)
        self.assertTrue(res["verified"])
        self.assertEqual(res["binding_fingerprint"], fp)

        # Every single drift dimension must hard-fail with ValueError
        mutations = [
            ("encoder_weights_sha256", "e" * 64),
            ("storage_dtype", "float32"),
            ("crop_policy", "whole_image_fallback"),
            ("split_fingerprint", "f" * 64),
            ("dataset_fingerprint", "1" * 64),
            ("task_prompts_fingerprint", "2" * 64),
            ("detector_weights_sha256", "3" * 64),
            ("candidate_cache_fingerprint", "4" * 64),
        ]
        for field, bad_val in mutations:
            mutated = copy.deepcopy(contract)
            mutated[field] = bad_val
            with self.assertRaises(ValueError, msg=f"Mutation on {field} should fail"):
                fc.verify_cache_binding_contract(mutated, contract, strict_dependencies=True)

        # Nested detector_settings drift must hard-fail
        det_mut = copy.deepcopy(contract)
        det_mut["detector_settings"]["conf"] = 0.25
        with self.assertRaises(ValueError):
            fc.verify_cache_binding_contract(det_mut, contract, strict_dependencies=True)

        # Dependency drift fails when strict_dependencies=True, succeeds when False
        dep_mut = copy.deepcopy(contract)
        dep_mut["dependency_versions"]["ultralytics"] = "8.3.101"
        with self.assertRaises(ValueError):
            fc.verify_cache_binding_contract(dep_mut, contract, strict_dependencies=True)
        relaxed = fc.verify_cache_binding_contract(
            dep_mut, contract, strict_dependencies=False
        )
        self.assertTrue(relaxed["verified"])

        # Official test role and official_test_excluded=False always rejected
        with self.assertRaises(ValueError):
            fc.build_cache_binding_contract(
                cache_kind="gt_crop_features",
                split_role="test",
                dataset_fingerprint="a" * 64,
                split_fingerprint="b" * 64,
                encoder_model="MobileCLIP-S1",
                encoder_pretrained="datacompdr",
                encoder_weights_sha256="c" * 64,
                feature_dim=512,
                storage_dtype="float16",
            )
        with self.assertRaises(ValueError):
            fc.build_cache_binding_contract(
                cache_kind="gt_crop_features",
                split_role="fit",
                dataset_fingerprint="a" * 64,
                split_fingerprint="b" * 64,
                encoder_model="MobileCLIP-S1",
                encoder_pretrained="datacompdr",
                encoder_weights_sha256="c" * 64,
                feature_dim=512,
                storage_dtype="float16",
                official_test_excluded=False,
            )


class TestShardedGTCacheAndResume(unittest.TestCase):
    def test_gt_cache_build_reader_lru_weights_only_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = _create_synthetic_dataset(tmp_path, num_fit=6, num_dev=5)
            encoder = DeterministicStubEncoder(feature_dim=32, seed=7)
            out_dir = tmp_path / "fit_gt_cache"

            manifest = fc.build_sharded_gt_crop_feature_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                split_role="fit",
                output_dir=out_dir,
                encoder=encoder,
                storage_dtype="float16",
                shard_size=2,
                batch_size=4,
                resume=True,
                repo_root=REPO_ROOT,
            )

            self.assertEqual(manifest["cache_kind"], "gt_crop_features")
            self.assertEqual(manifest["split_role"], "fit")
            self.assertTrue(manifest["official_test_excluded"])
            self.assertFalse(manifest["official_test_evaluated"])
            self.assertFalse(manifest["silent_whole_image_fallback_used"])
            self.assertEqual(manifest["num_images"], 6)
            self.assertEqual(manifest["num_shards"], 3)
            self.assertEqual(manifest["timing"]["shards_built"], 3)
            self.assertEqual(manifest["timing"]["shards_resumed"], 0)
            # Degenerate non-preferred box visibly logged, not silently substituted
            self.assertEqual(manifest["skipped_degenerate_boxes_count"], 1)
            self.assertEqual(manifest["skipped_degenerate_boxes"][0]["category_id"], 0)

            # Exact measured manifest_bytes & strict JSON
            manifest_disk = _read_strict_json(out_dir / "cache_manifest.json")
            self.assertEqual(
                manifest_disk["storage_usage"]["manifest_bytes"],
                (out_dir / "cache_manifest.json").stat().st_size,
            )

            # Every shard & task_prompt_features load strictly with weights_only=True
            tp = torch.load(out_dir / "task_prompt_features.pt", map_location="cpu", weights_only=True)
            self.assertEqual(tp["features"].dtype, torch.float32)
            self.assertEqual(tuple(tp["features"].shape), (14, 32))
            s0 = torch.load(out_dir / "shards" / "shard_0000.pt", map_location="cpu", weights_only=True)
            self.assertEqual(s0["features"].dtype, torch.float16)

            # Reader bounded LRU, prompt retrieval, box feature lookup, KeyError checks
            reader = fc.ShardedFeatureCacheReader(
                out_dir,
                expected_contract=manifest["binding_contract"],
                max_cached_shards=2,
            )
            prompts = reader.get_task_prompts()
            self.assertEqual(sorted(prompts.keys()), list(TASK_NUMBERS))
            self.assertEqual(prompts[1].dtype, torch.float32)
            self.assertEqual(tuple(prompts[1].shape), (32,))

            # Touch all 3 shards -> LRU must stay <= 2
            b0 = [10.0, 12.0, 36.5, 28.25]
            b1 = [58.25, 44.5, 42.0, 35.0]
            f0 = reader.get_box_features(ds["fit_ids"][0], [b1, b0, b1])
            self.assertEqual(tuple(f0.shape), (3, 32))
            self.assertEqual(f0.dtype, torch.float32)
            self.assertTrue(torch.equal(f0[0], f0[2]))
            _ = reader.get_box_features(ds["fit_ids"][2], [b1])
            _ = reader.get_box_features(ds["fit_ids"][4], [b1])
            self.assertLessEqual(len(reader._lru), 2)

            # Empty box list returns (0, D) float32
            f_empty = reader.get_box_features(ds["fit_ids"][-1], [])
            self.assertEqual(tuple(f_empty.shape), (0, 32))
            self.assertEqual(f_empty.dtype, torch.float32)

            # Missing image_id or missing bbox raises KeyError
            with self.assertRaises(KeyError):
                reader.get_box_features(999999, [b0])
            with self.assertRaises(KeyError):
                reader.get_box_features(ds["fit_ids"][0], [[1.0, 2.0, 3.0, 4.0]])

            verify_res = reader.verify_all_shards()
            self.assertTrue(verify_res["verified"])
            self.assertEqual(verify_res["shard_count"], 3)

            # Re-running with resume=True skips all already completed shards
            resumed_all = fc.build_sharded_gt_crop_feature_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                split_role="fit",
                output_dir=out_dir,
                encoder=encoder,
                storage_dtype="float16",
                shard_size=2,
                batch_size=4,
                resume=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(resumed_all["timing"]["shards_built"], 0)
            self.assertEqual(resumed_all["timing"]["shards_resumed"], 3)

            # Simulate interruption after shard 0 completed: delete shards 1 & 2 and manifest,
            # trim shard_progress.json to shard 0 only -> resume builds shards 1 & 2 and skips 0!
            orig_f4 = reader.get_box_features(ds["fit_ids"][4], [b1]).clone()
            (out_dir / "shards" / "shard_0001.pt").unlink()
            (out_dir / "shards" / "shard_0002.pt").unlink()
            (out_dir / "cache_manifest.json").unlink()
            prog = _read_strict_json(out_dir / "shard_progress.json")
            prog["completed_shards"] = {"0": prog["completed_shards"]["0"]}
            (out_dir / "shard_progress.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")

            resumed_mid = fc.build_sharded_gt_crop_feature_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                split_role="fit",
                output_dir=out_dir,
                encoder=encoder,
                storage_dtype="float16",
                shard_size=2,
                batch_size=4,
                resume=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(resumed_mid["timing"]["shards_resumed"], 1)
            self.assertEqual(resumed_mid["timing"]["shards_built"], 2)
            reader2 = fc.ShardedFeatureCacheReader(out_dir)
            self.assertTrue(torch.equal(orig_f4, reader2.get_box_features(ds["fit_ids"][4], [b1])))

            # Contract drift on resume (float32 vs existing float16) MUST hard-fail
            with self.assertRaises(ValueError):
                fc.build_sharded_gt_crop_feature_cache(
                    annotations_dir=ds["annotations_dir"],
                    train_images_dir=ds["train_images_dir"],
                    split_path=ds["split_path"],
                    split_role="fit",
                    output_dir=out_dir,
                    encoder=encoder,
                    storage_dtype="float32",
                    shard_size=2,
                    resume=True,
                    repo_root=REPO_ROOT,
                )

            # Corrupting an already-completed shard MUST hard-fail on both resume=True and Reader
            shard0_path = out_dir / "shards" / "shard_0000.pt"
            shard0_path.write_bytes(shard0_path.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                fc.build_sharded_gt_crop_feature_cache(
                    annotations_dir=ds["annotations_dir"],
                    train_images_dir=ds["train_images_dir"],
                    split_path=ds["split_path"],
                    split_role="fit",
                    output_dir=out_dir,
                    encoder=encoder,
                    storage_dtype="float16",
                    shard_size=2,
                    resume=True,
                    repo_root=REPO_ROOT,
                )
            with self.assertRaises(ValueError):
                fc.ShardedFeatureCacheReader(out_dir).verify_all_shards()

            # Explicit resume=False rebuilds cleanly from scratch
            rebuilt = fc.build_sharded_gt_crop_feature_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                split_role="fit",
                output_dir=out_dir,
                encoder=encoder,
                storage_dtype="float32",
                shard_size=2,
                resume=False,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(rebuilt["timing"]["shards_built"], 3)
            self.assertEqual(rebuilt["binding_contract"]["storage_dtype"], "float32")
            self.assertTrue(fc.ShardedFeatureCacheReader(out_dir).verify_all_shards()["verified"])

    def test_preferred_degenerate_box_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = _create_synthetic_dataset(
                tmp_path, num_fit=4, num_dev=3, include_preferred_degenerate=True
            )
            encoder = DeterministicStubEncoder(feature_dim=32, seed=11)
            with self.assertRaises(ValueError):
                fc.build_sharded_gt_crop_feature_cache(
                    annotations_dir=ds["annotations_dir"],
                    train_images_dir=ds["train_images_dir"],
                    split_path=ds["split_path"],
                    split_role="fit",
                    output_dir=tmp_path / "gt_fail",
                    encoder=encoder,
                    shard_size=2,
                )


class TestShardedDevYoloDetectorCachesAndParity(unittest.TestCase):
    def test_dev_yolo_candidates_detector_features_and_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = _create_synthetic_dataset(tmp_path, num_fit=5, num_dev=5)
            empty_dev_id = ds["dev_ids"][-1]
            detector = _make_stub_detector(empty_image_ids={empty_dev_id})
            encoder = DeterministicStubEncoder(feature_dim=32, seed=19)

            cand_dir = tmp_path / "dev_yolo_candidates"
            cand_manifest = fc.build_sharded_dev_yolo_candidate_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=cand_dir,
                detector=detector,
                shard_size=2,
                resume=True,
                repo_root=REPO_ROOT,
            )

            self.assertEqual(cand_manifest["scope"], "full_dev_split_only")
            self.assertEqual(cand_manifest["split_role"], "dev")
            self.assertTrue(cand_manifest["official_test_excluded"])
            self.assertFalse(cand_manifest["official_test_evaluated"])
            self.assertEqual(cand_manifest["num_images"], 5)
            self.assertEqual(cand_manifest["num_shards"], 3)
            self.assertEqual(detector.call_count, 5)
            self.assertEqual(sorted(detector.called_image_ids), sorted(ds["dev_ids"]))
            self.assertEqual(cand_manifest["summary"]["empty_candidate_images"], [empty_dev_id])
            self.assertEqual(cand_manifest["summary"]["total_skipped_degenerate_boxes"], 4)

            cand_reader = fc.ShardedCandidateCacheReader(cand_dir, max_cached_shards=2)
            self.assertTrue(cand_reader.verify_all_shards()["verified"])
            self.assertEqual(cand_reader.get_image_candidates(empty_dev_id), [])
            cands0 = cand_reader.get_image_candidates(ds["dev_ids"][0])
            self.assertEqual(len(cands0), 3)
            # Sorted descending by score: 0.88 (person->1), 0.62 (chair->62), 0.45 (bottle->44)
            self.assertEqual([c["coco_category_id"] for c in cands0], [1, 62, 44])
            self.assertEqual(
                [map_yolo_class_to_coco_category_id(c["yolo_class_id"]) for c in cands0],
                [1, 62, 44],
            )
            all_cands = cand_reader.get_all_candidates_by_image()
            self.assertEqual(sorted(all_cands.keys()), sorted(ds["dev_ids"]))
            self.assertEqual(all_cands[empty_dev_id], [])

            # Simulate candidate cache resume after shard 0
            (cand_dir / "shards" / "cand_shard_0001.json").unlink()
            (cand_dir / "shards" / "cand_shard_0002.json").unlink()
            (cand_dir / "cache_manifest.json").unlink()
            cprog = _read_strict_json(cand_dir / "shard_progress.json")
            cprog["completed_shards"] = {"0": cprog["completed_shards"]["0"]}
            (cand_dir / "shard_progress.json").write_text(json.dumps(cprog, indent=2), encoding="utf-8")

            det_resume = _make_stub_detector(empty_image_ids={empty_dev_id})
            cand_manifest_resumed = fc.build_sharded_dev_yolo_candidate_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=cand_dir,
                detector=det_resume,
                shard_size=2,
                resume=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(cand_manifest_resumed["timing"]["shards_resumed"], 1)
            self.assertEqual(cand_manifest_resumed["timing"]["shards_built"], 2)
            self.assertEqual(det_resume.call_count, 3)  # Only remaining 3 dev images run
            self.assertEqual(
                cand_manifest_resumed["cache_fingerprint"],
                cand_manifest["cache_fingerprint"],
            )

            # Build dev detector-crop feature cache (both float16 and float32)
            det_feat_dir_f16 = tmp_path / "dev_det_feats_f16"
            det_feat_manifest = fc.build_sharded_dev_detector_crop_feature_cache(
                candidate_cache_dir=cand_dir,
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=det_feat_dir_f16,
                encoder=encoder,
                storage_dtype="float16",
                shard_size=2,
                batch_size=4,
                resume=True,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(det_feat_manifest["cache_kind"], "dev_detector_crop_features")
            self.assertEqual(
                det_feat_manifest["binding_contract"]["candidate_cache_fingerprint"],
                cand_manifest["cache_fingerprint"],
            )
            self.assertEqual(
                det_feat_manifest["binding_contract"]["detector_weights_sha256"],
                fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256,
            )
            self.assertEqual(det_feat_manifest["empty_candidate_images"], [empty_dev_id])
            # 4 non-empty images x 2 unique boxes each (since 2 candidates share exact clamped box) = 8 unique boxes
            self.assertEqual(det_feat_manifest["total_boxes"], 8)

            det_reader = fc.ShardedFeatureCacheReader(det_feat_dir_f16)
            self.assertTrue(det_reader.verify_all_shards()["verified"])
            # Request all 3 candidate boxes (2 share same clamped bbox) -> returns [3, 32] float32!
            feats_3 = det_reader.get_box_features(
                ds["dev_ids"][0], [c["bbox"] for c in cands0]
            )
            self.assertEqual(tuple(feats_3.shape), (3, 32))
            self.assertEqual(feats_3.dtype, torch.float32)
            self.assertTrue(torch.equal(feats_3[0], feats_3[1]))
            # Empty-candidate image returns [0, 32] cleanly
            feats_empty = det_reader.get_box_features(empty_dev_id, [])
            self.assertEqual(tuple(feats_empty.shape), (0, 32))

            # Parity verification on float16 detector-crop cache
            parity_f16_path = tmp_path / "parity_det_f16.json"
            parity_f16 = fc.verify_online_vs_cached_parity(
                feature_cache_dir=det_feat_dir_f16,
                candidate_cache_dir=cand_dir,
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                encoder=encoder,
                output_path=parity_f16_path,
                sample_images=5,
                seed=42,
            )
            self.assertTrue(parity_f16["passed"])
            self.assertTrue(parity_f16["official_test_excluded"])
            self.assertFalse(parity_f16["official_test_evaluated"])
            self.assertEqual(parity_f16["tolerances"]["feature_atol"], 2e-3)
            self.assertEqual(parity_f16["tolerances"]["score_atol"], 5e-3)
            self.assertEqual(parity_f16["sampled_images"], 5)
            self.assertGreater(parity_f16["verified_crops"], 0)
            self.assertEqual(
                parity_f16["feature_cache_manifest_sha256"],
                fc.sha256_file(det_feat_dir_f16 / "cache_manifest.json"),
            )
            self.assertEqual(
                parity_f16["feature_cache_created_utc"],
                det_feat_manifest["created_utc"],
            )
            self.assertEqual(
                len(parity_f16["feature_cache_shards_fingerprint"]), 64
            )
            self.assertEqual(
                parity_f16["candidate_cache_manifest_sha256"],
                fc.sha256_file(cand_dir / "cache_manifest.json"),
            )
            self.assertEqual(
                parity_f16["candidate_cache_fingerprint"],
                cand_manifest["cache_fingerprint"],
            )
            self.assertEqual(
                parity_f16["detector_weights_sha256"],
                fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256,
            )
            self.assertEqual(parity_f16["sampling"]["empty_candidate_images_sampled"], 1)
            self.assertEqual(
                sorted(parity_f16["score_parity"]["per_head"].keys()),
                ["film_ext_conf", "film_legacy", "ggnn_legacy"],
            )
            self.assertTrue(_read_strict_json(parity_f16_path)["passed"])

            # Parity verification on float32 GT cache -> tight 1e-5 tolerances
            gt_f32_dir = tmp_path / "dev_gt_f32"
            fc.build_sharded_gt_crop_feature_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                split_role="dev",
                output_dir=gt_f32_dir,
                encoder=encoder,
                storage_dtype="float32",
                shard_size=2,
            )
            parity_gt_f32 = fc.verify_online_vs_cached_parity(
                feature_cache_dir=gt_f32_dir,
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                encoder=encoder,
                sample_images=5,
                seed=42,
            )
            self.assertTrue(parity_gt_f32["passed"])
            self.assertEqual(parity_gt_f32["sampled_images"], 5)
            self.assertGreater(parity_gt_f32["verified_crops"], 0)
            self.assertEqual(
                parity_gt_f32["feature_cache_manifest_sha256"],
                fc.sha256_file(gt_f32_dir / "cache_manifest.json"),
            )
            self.assertIsNone(parity_gt_f32["candidate_cache_manifest_sha256"])
            self.assertEqual(parity_gt_f32["tolerances"]["feature_atol"], 1e-5)
            self.assertEqual(parity_gt_f32["tolerances"]["score_atol"], 1e-5)
            self.assertLessEqual(parity_gt_f32["feature_parity"]["max_abs_feature_diff"], 1e-5)
            self.assertLessEqual(parity_gt_f32["score_parity"]["max_abs_score_diff"], 1e-5)

            # Mismatched encoder rejected by parity verifier
            wrong_encoder = DeterministicStubEncoder(feature_dim=32, seed=999)
            with self.assertRaises(ValueError):
                fc.verify_online_vs_cached_parity(
                    feature_cache_dir=det_feat_dir_f16,
                    candidate_cache_dir=cand_dir,
                    annotations_dir=ds["annotations_dir"],
                    train_images_dir=ds["train_images_dir"],
                    split_path=ds["split_path"],
                    encoder=wrong_encoder,
                )

            # Impossibly tight tolerance on float16 fails cleanly with RuntimeError
            with self.assertRaises(RuntimeError):
                fc.verify_online_vs_cached_parity(
                    feature_cache_dir=det_feat_dir_f16,
                    candidate_cache_dir=cand_dir,
                    annotations_dir=ds["annotations_dir"],
                    train_images_dir=ds["train_images_dir"],
                    split_path=ds["split_path"],
                    encoder=encoder,
                    feature_atol=1e-12,
                    score_atol=1e-12,
                    raise_on_failure=True,
                )

    def test_detector_feature_cache_resume_and_corrupt_candidate_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = _create_synthetic_dataset(tmp_path, num_fit=4, num_dev=5)
            empty_dev_id = ds["dev_ids"][-1]
            detector = _make_stub_detector(empty_image_ids={empty_dev_id})
            encoder = DeterministicStubEncoder(feature_dim=32, seed=31)

            cand_dir = tmp_path / "dev_yolo_candidates"
            fc.build_sharded_dev_yolo_candidate_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=cand_dir,
                detector=detector,
                shard_size=2,
            )

            det_dir = tmp_path / "dev_det_feats"
            m1 = fc.build_sharded_dev_detector_crop_feature_cache(
                candidate_cache_dir=cand_dir,
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=det_dir,
                encoder=encoder,
                storage_dtype="float16",
                shard_size=2,
            )
            reader1 = fc.ShardedFeatureCacheReader(det_dir)
            cand_reader = fc.ShardedCandidateCacheReader(cand_dir)
            sample_cands = cand_reader.get_image_candidates(ds["dev_ids"][2])
            orig_feats = reader1.get_box_features(
                ds["dev_ids"][2], [c["bbox"] for c in sample_cands]
            ).clone()

            # Simulate interruption after shard 0 of dev_detector_features
            (det_dir / "shards" / "shard_0001.pt").unlink()
            (det_dir / "shards" / "shard_0002.pt").unlink()
            (det_dir / "cache_manifest.json").unlink()
            prog = _read_strict_json(det_dir / "shard_progress.json")
            prog["completed_shards"] = {"0": prog["completed_shards"]["0"]}
            (det_dir / "shard_progress.json").write_text(
                json.dumps(prog, indent=2), encoding="utf-8"
            )

            m2 = fc.build_sharded_dev_detector_crop_feature_cache(
                candidate_cache_dir=cand_dir,
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=det_dir,
                encoder=encoder,
                storage_dtype="float16",
                shard_size=2,
                resume=True,
            )
            self.assertEqual(m2["timing"]["shards_resumed"], 1)
            self.assertEqual(m2["timing"]["shards_built"], 2)
            self.assertEqual(m2["binding_fingerprint"], m1["binding_fingerprint"])
            reader2 = fc.ShardedFeatureCacheReader(det_dir)
            self.assertTrue(
                torch.equal(
                    orig_feats,
                    reader2.get_box_features(
                        ds["dev_ids"][2], [c["bbox"] for c in sample_cands]
                    ),
                )
            )

            # Mismatched expected_contract rejected by both readers
            with self.assertRaises(ValueError):
                fc.ShardedFeatureCacheReader(
                    det_dir,
                    expected_contract={"encoder_weights_sha256": "0" * 64},
                )
            with self.assertRaises(ValueError):
                fc.ShardedCandidateCacheReader(
                    cand_dir,
                    expected_contract={"detector_weights_sha256": "0" * 64},
                )

            # Corrupting candidate shard rejects reader and detector-feature builder
            cand_shard0 = cand_dir / "shards" / "cand_shard_0000.json"
            cand_shard0.write_text(cand_shard0.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                fc.ShardedCandidateCacheReader(cand_dir).verify_all_shards()
            with self.assertRaises(ValueError):
                fc.build_sharded_dev_detector_crop_feature_cache(
                    candidate_cache_dir=cand_dir,
                    train_images_dir=ds["train_images_dir"],
                    split_path=ds["split_path"],
                    output_dir=tmp_path / "dev_det_feats_corrupt",
                    encoder=encoder,
                    shard_size=2,
                )


class TestBuildAllAndCLI(unittest.TestCase):
    def test_build_all_end_to_end_and_resumable_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = _create_synthetic_dataset(tmp_path, num_fit=4, num_dev=4)
            encoder = DeterministicStubEncoder(feature_dim=32, seed=23)
            detector = _make_stub_detector(empty_image_ids={ds["dev_ids"][-1]})
            out_dir = tmp_path / "all_caches"

            summary = fc.build_all_baseline_caches(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=out_dir,
                encoder=encoder,
                detector=detector,
                storage_dtype="float16",
                shard_size=2,
                batch_size=4,
                resume=True,
                sample_images=4,
                seed=42,
                repo_root=REPO_ROOT,
            )
            self.assertTrue(summary["all_parity_passed"])
            self.assertEqual(summary["storage_dtype"], "float16")
            self.assertEqual(
                summary["precision_mode"], "optional_precision_experiment_float16"
            )
            self.assertEqual(
                summary["parity_reports"]["fit_gt_features"]["report_file"],
                "parity_fit_gt.json",
            )
            self.assertEqual(
                summary["parity_reports"]["dev_gt_features"]["report_file"],
                "parity_dev_gt.json",
            )
            self.assertEqual(
                summary["parity_reports"]["dev_detector_features"]["report_file"],
                "parity_dev_detector.json",
            )
            self.assertTrue(summary["official_test_excluded"])
            self.assertFalse(summary["official_test_evaluated"])
            self.assertTrue((out_dir / "cache_build_summary.json").is_file())
            self.assertTrue((out_dir / "parity_fit_gt.json").is_file())
            self.assertTrue((out_dir / "parity_dev_gt.json").is_file())
            self.assertTrue((out_dir / "parity_dev_detector.json").is_file())
            self.assertTrue((out_dir / "runtime" / "weights").is_dir())
            self.assertGreater(summary["storage_usage"]["total_cache_bytes"], 0)

            # Second run with resume=True builds 0 new shards across all 4 caches
            summary2 = fc.build_all_baseline_caches(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=out_dir,
                encoder=encoder,
                detector=_make_stub_detector(empty_image_ids={ds["dev_ids"][-1]}),
                storage_dtype="float16",
                shard_size=2,
                batch_size=4,
                resume=True,
                sample_images=4,
                seed=42,
                repo_root=REPO_ROOT,
            )
            for cache_key, timing in summary2["timing"]["per_cache"].items():
                self.assertEqual(
                    timing["shards_built"],
                    0,
                    f"Expected 0 newly built shards on resume for {cache_key}",
                )
                self.assertGreater(timing["shards_resumed"], 0)

    def test_float32_default_and_float16_separate_binding_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = _create_synthetic_dataset(tmp_path, num_fit=4, num_dev=4)
            encoder = DeterministicStubEncoder(feature_dim=32, seed=41)
            detector = _make_stub_detector(empty_image_ids={ds["dev_ids"][-1]})

            # 1. All builders default to storage_dtype="float32"
            out_default = tmp_path / "default_f32"
            summary_f32 = fc.build_all_baseline_caches(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=out_default,
                encoder=encoder,
                detector=detector,
                shard_size=2,
                batch_size=4,
                resume=False,
                sample_images=4,
                seed=42,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(summary_f32["storage_dtype"], "float32")
            self.assertEqual(
                summary_f32["precision_mode"], "first_baseline_default_float32"
            )
            self.assertTrue(summary_f32["all_parity_passed"])

            fit_f32_reader = fc.ShardedFeatureCacheReader(out_default / "fit_gt_features")
            det_f32_reader = fc.ShardedFeatureCacheReader(
                out_default / "dev_detector_features"
            )
            self.assertEqual(fit_f32_reader.storage_dtype, "float32")
            self.assertEqual(det_f32_reader.storage_dtype, "float32")

            # Direct GT and dev-detector builders also default to float32
            direct_gt_dir = tmp_path / "direct_gt_default"
            m_direct_gt = fc.build_sharded_gt_crop_feature_cache(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                split_role="fit",
                output_dir=direct_gt_dir,
                encoder=encoder,
                shard_size=2,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(m_direct_gt["binding_contract"]["storage_dtype"], "float32")

            direct_det_dir = tmp_path / "direct_det_default"
            m_direct_det = fc.build_sharded_dev_detector_crop_feature_cache(
                candidate_cache_dir=out_default / "dev_yolo_candidates",
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=direct_det_dir,
                encoder=encoder,
                shard_size=2,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(m_direct_det["binding_contract"]["storage_dtype"], "float32")

            # 2. Explicit float16 optional precision experiment produces separate binding fingerprints
            out_f16 = tmp_path / "optional_f16"
            summary_f16 = fc.build_all_baseline_caches(
                annotations_dir=ds["annotations_dir"],
                train_images_dir=ds["train_images_dir"],
                split_path=ds["split_path"],
                output_dir=out_f16,
                encoder=encoder,
                detector=_make_stub_detector(empty_image_ids={ds["dev_ids"][-1]}),
                storage_dtype="float16",
                shard_size=2,
                batch_size=4,
                resume=False,
                sample_images=4,
                seed=42,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(summary_f16["storage_dtype"], "float16")
            self.assertEqual(
                summary_f16["precision_mode"], "optional_precision_experiment_float16"
            )
            self.assertTrue(summary_f16["all_parity_passed"])

            for slot in ("fit_gt_features", "dev_gt_features", "dev_detector_features"):
                self.assertNotEqual(
                    summary_f32["binding_fingerprints"][slot],
                    summary_f16["binding_fingerprints"][slot],
                    msg=f"float32 and float16 must have distinct binding_fingerprint for {slot}",
                )

            # 3. Cross-dtype binding MUST be rejected by both contract verification and reader
            fit_f16_reader = fc.ShardedFeatureCacheReader(out_f16 / "fit_gt_features")
            with self.assertRaises(ValueError):
                fc.verify_cache_binding_contract(
                    fit_f16_reader.binding_contract,
                    fit_f32_reader.binding_contract,
                    strict_dependencies=True,
                )
            with self.assertRaises(ValueError):
                fc.ShardedFeatureCacheReader(
                    out_f16 / "fit_gt_features",
                    expected_contract=fit_f32_reader.binding_contract,
                )
            with self.assertRaises(ValueError):
                fc.ShardedFeatureCacheReader(
                    out_default / "fit_gt_features",
                    expected_contract=fit_f16_reader.binding_contract,
                )

    def test_cli_parser_all_subcommands_and_flags(self):
        parser = fc.build_cli_parser()

        # Verify float32 is the CLI default across all feature-cache subcommands
        a1_default = parser.parse_args(
            [
                "build-gt-cache",
                "--annotations", "/tmp/ann",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--split-role", "fit",
                "--output", "/tmp/out",
            ]
        )
        self.assertEqual(a1_default.storage_dtype, "float32")

        a3_default = parser.parse_args(
            [
                "build-dev-detector-features",
                "--candidate-cache", "/tmp/yolo",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--output", "/tmp/det_feats",
            ]
        )
        self.assertEqual(a3_default.storage_dtype, "float32")

        a5_default = parser.parse_args(
            [
                "build-all",
                "--annotations", "/tmp/ann",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--output", "/tmp/all",
            ]
        )
        self.assertEqual(a5_default.storage_dtype, "float32")

        a1 = parser.parse_args(
            [
                "build-gt-cache",
                "--annotations", "/tmp/ann",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--split-role", "fit",
                "--output", "/tmp/out",
                "--storage-dtype", "float16",
                "--shard-size", "256",
                "--resume",
            ]
        )
        self.assertEqual(a1.command, "build-gt-cache")
        self.assertEqual(a1.storage_dtype, "float16")
        self.assertEqual(a1.expected_fit_count, 24243)
        self.assertEqual(a1.expected_dev_count, 6061)
        self.assertTrue(a1.resume)

        a2 = parser.parse_args(
            [
                "build-dev-yolo-cache",
                "--annotations", "/tmp/ann",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--output", "/tmp/yolo",
                "--runtime-dir", "/tmp/rt",
                "--detector-weights-dir", "/tmp/rt/weights",
                "--expected-ultralytics-version", "8.3.100",
                "--detector-weights-sha256", fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256,
                "--no-resume",
            ]
        )
        self.assertEqual(a2.command, "build-dev-yolo-cache")
        self.assertEqual(a2.expected_ultralytics_version, "8.3.100")
        self.assertEqual(a2.detector_weights_sha256, fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256)
        self.assertFalse(a2.resume)

        a3 = parser.parse_args(
            [
                "build-dev-detector-features",
                "--candidate-cache", "/tmp/yolo",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--output", "/tmp/det_feats",
                "--storage-dtype", "float32",
            ]
        )
        self.assertEqual(a3.command, "build-dev-detector-features")
        self.assertEqual(a3.storage_dtype, "float32")

        a4 = parser.parse_args(
            [
                "verify-parity",
                "--feature-cache", "/tmp/det_feats",
                "--candidate-cache", "/tmp/yolo",
                "--annotations", "/tmp/ann",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--output", "/tmp/parity.json",
                "--sample-images", "12",
            ]
        )
        self.assertEqual(a4.command, "verify-parity")
        self.assertEqual(a4.sample_images, 12)

        a5 = parser.parse_args(
            [
                "build-all",
                "--annotations", "/tmp/ann",
                "--train-images", "/tmp/img",
                "--split", "/tmp/split.json",
                "--output", "/tmp/all",
                "--runtime-dir", "/tmp/rt",
                "--detector-weights-dir", "/tmp/rt/weights",
                "--expected-ultralytics-version", "8.3.100",
                "--detector-weights-sha256", fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256,
                "--storage-dtype", "float16",
                "--shard-size", "512",
                "--resume",
            ]
        )
        self.assertEqual(a5.command, "build-all")
        self.assertEqual(a5.shard_size, 512)
        self.assertTrue(a5.resume)


class TestSavedStage3ACacheEvidence(unittest.TestCase):
    def test_saved_stage3a_cache_evidence_integrity_and_continuity(self):
        self.assertTrue(STAGE3A_EVIDENCE_PATH.is_file())
        ev = _read_strict_json(STAGE3A_EVIDENCE_PATH)
        preflight_ev = _read_strict_json(PREFLIGHT_EVIDENCE_PATH)
        stage2_ev = _read_strict_json(STAGE2_EVIDENCE_PATH)

        # Scope & provenance invariants.
        self.assertEqual(
            ev["evidence_type"],
            "full_fit_dev_baseline_caches_and_parity_verification",
        )
        self.assertFalse(ev["official_test_evaluated"])
        self.assertTrue(ev["official_test_excluded"])
        self.assertFalse(ev["contains_benchmark_results"])
        self.assertFalse(ev["contains_official_test_results"])
        self.assertFalse(ev["contains_model_training_results"])
        self.assertEqual(
            ev["source_commit"], "b16ac6fc887016cd2fe5ba8100cfe2144817b442"
        )
        self.assertFalse(ev["source_git_dirty"])
        self.assertTrue(ev["nested_matches_outer_entries"])
        self.assertFalse(ev["nested_contains_full_shards"])
        self.assertEqual(ev["kaggle_provenance"]["kaggle_notebook"], "unknown")
        self.assertEqual(
            ev["kaggle_provenance"]["kaggle_notebook_version"], "unknown"
        )
        self.assertIsInstance(ev["pipeline_duration_seconds"], float)
        self.assertGreater(ev["pipeline_duration_seconds"], 0.0)
        self.assertEqual(ev["total_kaggle_runtime_seconds"], "unknown")

        # Precision, pins & continuity with preflight and Stage-2 smoke.
        self.assertEqual(ev["storage_dtype"], "float32")
        self.assertEqual(ev["compute_dtype"], "float32")
        self.assertEqual(ev["precision_mode"], "first_baseline_default_float32")
        self.assertFalse(ev["silent_whole_image_fallback_used"])
        self.assertEqual(ev["split_counts"]["fit_unique_images"], 24243)
        self.assertEqual(ev["split_counts"]["dev_unique_images"], 6061)
        self.assertEqual(ev["split_counts"]["fit_dev_overlap"], 0)
        self.assertEqual(ev["split_counts"]["total_skipped_degenerate_boxes"], 0)

        self.assertEqual(
            ev["dataset_fingerprint"], preflight_ev["dataset_fingerprint"]
        )
        self.assertEqual(ev["split_fingerprint"], preflight_ev["split_fingerprint"])
        self.assertEqual(
            ev["task_prompts_fingerprint"], task_prompts_fingerprint(TASK_PROMPTS)
        )
        self.assertTrue(ev["encoder"]["encoder_frozen_verified"])
        self.assertEqual(
            ev["encoder"]["weights_sha256_before"],
            ev["encoder"]["weights_sha256_after"],
        )
        self.assertEqual(
            ev["encoder"]["weights_sha256_before"],
            stage2_ev["encoder"]["weights_sha256_before"],
        )
        self.assertEqual(ev["packages"]["ultralytics"], "8.3.100")
        self.assertTrue(ev["packages"]["ultralytics_version_pin_verified"])
        self.assertTrue(ev["detector"]["weights_pin_verified"])
        self.assertEqual(
            ev["detector"]["weights_sha256"], fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256
        )
        self.assertEqual(
            ev["detector"]["weights_sha256"],
            stage2_ev["detector_cache"]["detector"]["weights_sha256"],
        )
        self.assertEqual(
            ev["detector"]["coco_category_mapping_fingerprint"],
            coco_category_mapping_fingerprint(),
        )

        # Explicit reports vs full shards distinction and runtime separation.
        vd = ev["verification_distinction"]
        rep = vd["reports_available_and_verified"]
        shd = vd["full_shards_available_and_verified"]
        self.assertEqual(rep["total_files"], 14)
        self.assertEqual(rep["archived_in_git_count"], 10)
        self.assertEqual(rep["excluded_progress_files_count"], 4)
        self.assertTrue(rep["present_in_outer_results_zip"])
        self.assertTrue(rep["present_in_nested_summary_zip"])
        self.assertTrue(rep["byte_for_byte_identical_outer_vs_nested"])

        self.assertTrue(shd["present_and_verified_in_outer_results_zip"])
        self.assertFalse(shd["present_in_nested_summary_zip"])
        self.assertTrue(shd["omitted_from_summary_zip"])
        self.assertFalse(shd["archived_in_git"])
        self.assertEqual(shd["total_shard_files"], 84)
        self.assertEqual(shd["verified_shard_sha256_count"], 84)
        self.assertEqual(shd["total_task_prompt_files"], 3)
        self.assertEqual(shd["verified_task_prompt_sha256_count"], 3)
        self.assertTrue(shd["exact_split_coverage_verified"])
        self.assertTrue(shd["spot_loaded_pt_shards_weights_only_true"]["all_torch_float32"])
        self.assertTrue(shd["spot_loaded_pt_shards_weights_only_true"]["all_finite"])

        sep = ev["runtime_vs_exportable_separation"]
        self.assertTrue(sep["verified"])
        self.assertEqual(sep["runtime_files_leaked_into_exportable_dir"], 0)

        # Zero .pt / shard / zip / runtime / shard_progress binaries inside manifests/stage3a_cache_b16ac6f/.
        archived_paths_on_disk = set()
        for p in STAGE3A_EVIDENCE_DIR.rglob("*"):
            if p.is_file():
                rel = p.relative_to(STAGE3A_EVIDENCE_DIR).as_posix()
                archived_paths_on_disk.add(rel)
                self.assertNotIn(
                    p.suffix.lower(),
                    {".pt", ".pth", ".zip", ".safetensors"},
                    msg=f"Unexpected binary artifact in Stage-3A evidence dir: {p}",
                )
                self.assertFalse(
                    p.name.startswith("cand_shard_") or p.name.startswith("shard_"),
                    msg=f"Shard or progress file must stay outside git: {p}",
                )
                self.assertNotIn("runtime", rel.lower())

        # Exact 10 archived files + STAGE3A_CACHE_EVIDENCE.json on disk, exact sizes & SHA256s.
        self.assertEqual(len(ev["files"]), 10)
        self.assertEqual(
            archived_paths_on_disk,
            set(ev["files"].keys()) | {"STAGE3A_CACHE_EVIDENCE.json"},
        )
        for rel, meta in ev["files"].items():
            fp = STAGE3A_EVIDENCE_DIR / rel
            self.assertTrue(fp.is_file(), msg=f"Missing archived Stage-3A file: {rel}")
            self.assertEqual(fp.stat().st_size, meta["size_bytes"])
            self.assertEqual(fc.sha256_file(fp), meta["sha256"])
            if fp.suffix == ".json":
                _read_strict_json(fp)

        # Cross-check archived cache_build_summary.json, all 4 cache_manifest.json, and all 3 parity reports.
        summary = _read_strict_json(STAGE3A_EVIDENCE_DIR / "cache_build_summary.json")
        self.assertEqual(summary["git"]["commit_sha"], ev["source_commit"])
        self.assertEqual(summary["storage_dtype"], "float32")
        self.assertTrue(summary["all_parity_passed"])
        self.assertTrue(summary["official_test_excluded"])
        self.assertFalse(summary["official_test_evaluated"])

        manifests = {
            slot: _read_strict_json(STAGE3A_EVIDENCE_DIR / slot / "cache_manifest.json")
            for slot in (
                "fit_gt_features",
                "dev_gt_features",
                "dev_yolo_candidates",
                "dev_detector_features",
            )
        }
        parity_map = {
            "fit_gt_features": _read_strict_json(
                STAGE3A_EVIDENCE_DIR / "parity_fit_gt.json"
            ),
            "dev_gt_features": _read_strict_json(
                STAGE3A_EVIDENCE_DIR / "parity_dev_gt.json"
            ),
            "dev_detector_features": _read_strict_json(
                STAGE3A_EVIDENCE_DIR / "parity_dev_detector.json"
            ),
        }
        for slot, prep in parity_map.items():
            m = manifests[slot]
            self.assertTrue(prep["passed"], msg=slot)
            self.assertTrue(prep["feature_parity"]["passed"], msg=slot)
            self.assertTrue(prep["score_parity"]["passed"], msg=slot)
            self.assertTrue(prep["official_test_excluded"], msg=slot)
            self.assertFalse(prep["official_test_evaluated"], msg=slot)
            self.assertEqual(prep["storage_dtype"], "float32", msg=slot)
            self.assertGreater(prep["sampled_images"], 0, msg=slot)
            self.assertGreater(prep["verified_crops"], 0, msg=slot)
            self.assertEqual(
                prep["binding_fingerprint"], m["binding_fingerprint"], msg=slot
            )
            self.assertEqual(
                prep["feature_cache_manifest_sha256"],
                ev["files"][f"{slot}/cache_manifest.json"]["sha256"],
                msg=slot,
            )
            self.assertEqual(
                prep["feature_cache_created_utc"], m["created_utc"], msg=slot
            )
            expected_shard_hashes = {
                str(s["shard_index"]): s["sha256"] for s in m["shards"]
            }
            self.assertEqual(
                prep["feature_cache_shard_hashes"], expected_shard_hashes, msg=slot
            )
            recomputed_shards_fp = hashlib.sha256(
                json.dumps(
                    expected_shard_hashes, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()
            self.assertEqual(
                prep["feature_cache_shards_fingerprint"],
                recomputed_shards_fp,
                msg=slot,
            )

        det_prep = parity_map["dev_detector_features"]
        self.assertEqual(
            det_prep["candidate_cache_manifest_sha256"],
            ev["files"]["dev_yolo_candidates/cache_manifest.json"]["sha256"],
        )
        self.assertEqual(
            det_prep["candidate_cache_fingerprint"],
            manifests["dev_yolo_candidates"]["cache_fingerprint"],
        )
        self.assertEqual(
            det_prep["detector_weights_sha256"], fc.VERIFIED_YOLOV8N_WEIGHTS_SHA256
        )

    def test_portable_bundle_includes_stage3a_evidence_without_shards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zp = Path(tmpdir) / "stage3a_bundle.zip"
            build_portable_bundle(REPO_ROOT, zp)
            with zipfile.ZipFile(zp, "r") as zf:
                names = set(zf.namelist())
            for req in (
                "manifests/stage3a_cache_b16ac6f/STAGE3A_CACHE_EVIDENCE.json",
                "manifests/stage3a_cache_b16ac6f/cache_build_summary.json",
                "manifests/stage3a_cache_b16ac6f/parity_fit_gt.json",
                "manifests/stage3a_cache_b16ac6f/parity_dev_gt.json",
                "manifests/stage3a_cache_b16ac6f/parity_dev_detector.json",
                "manifests/stage3a_cache_b16ac6f/fit_gt_features/cache_manifest.json",
                "manifests/stage3a_cache_b16ac6f/dev_gt_features/cache_manifest.json",
                "manifests/stage3a_cache_b16ac6f/dev_yolo_candidates/cache_manifest.json",
                "manifests/stage3a_cache_b16ac6f/dev_detector_features/cache_manifest.json",
            ):
                self.assertIn(req, names, msg=f"Portable bundle missing {req}")
            self.assertFalse(any(n.endswith(".pt") for n in names))
            self.assertFalse(any("cand_shard_" in n for n in names))
            self.assertFalse(any("shard_progress.json" in n for n in names))
            self.assertFalse(any("baseline_caches_runtime" in n for n in names))


if __name__ == "__main__":
    unittest.main()

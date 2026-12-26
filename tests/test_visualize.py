"""Offline unit tests for taskbench.visualize (unittest + pytest compatible)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from taskbench.config import TASK_NUMBERS, TASK_PROMPTS
from taskbench.protocol import selection_metrics
from taskbench.visualize import (
    CASE_CATEGORIES,
    SUPPORTED_TASK_INTERFACE,
    bind_prediction_provenance,
    build_qualitative_gallery,
    load_predictions_json,
    main as visualize_main,
    render_comparison_panel,
    select_gallery_examples,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_full_headers(
    *,
    config_name: str,
    checkpoint_sha256: str,
    dataset_fp: str = "ds_fp_aaaa1111",
    split_fp: str = "sp_fp_bbbb2222",
) -> dict:
    """Return exact 14 non-per_task top-level header keys from verified dev_predictions_best.json."""
    return {
        "schema_version": "1.0",
        "created_utc": "2026-12-26T09:00:00+00:00",
        "config_name": config_name,
        "training_population": "positive_only_fit_pairs",
        "selected_epoch": 3,
        "selection_metric": "dev_detector_macro_ap50",
        "best_checkpoint_sha256": checkpoint_sha256,
        "official_test_evaluated": False,
        "contains_official_test_results": False,
        "threshold_tuning_performed": False,
        "abstain_below": None,
        "unique_dev_images": 10,
        "total_task_image_pairs": 140,
        "cache_binding_fingerprints": {
            "dataset_fingerprint": dataset_fp,
            "split_fingerprint": split_fp,
            "task_prompts_fingerprint": "tp_fp_cccc3333",
            "encoder_model": "MobileCLIP-S1",
            "encoder_pretrained": "datacompdr",
            "encoder_weights_sha256": "enc_sha_dddd4444",
            "preprocessing_id": "open_clip:MobileCLIP-S1:datacompdr:crop_xyxy_clamped_fallback_full",
            "feature_dim": 512,
            "detector_model": "yolov8n.pt",
            "detector_conf_thresh": 0.2,
            "detector_weights_sha256": "det_sha_eeee5555",
            "dev_yolo_cache_fingerprint": "yolo_cache_fp",
            "fit_gt_binding_fingerprint": "fit_gt_fp",
            "dev_yolo_binding_fingerprint": "dev_yolo_fp",
            "dev_det_feature_binding_fingerprint": "dev_det_fp",
            "dev_gt_binding_fingerprint": "dev_gt_fp",
            "fit_gt_storage_dtype": "float32",
            "dev_det_storage_dtype": "float32",
            "dev_gt_storage_dtype": "float32",
            "official_test_excluded": True,
        },
    }


def _make_det(
    image_id: int,
    bbox: list[float],
    score: float,
    det_conf: float,
    candidate_index: int = 0,
) -> dict:
    suit = min(1.0, score / max(det_conf, 1e-6))
    return {
        "image_id": image_id,
        "category_id": 1,
        "bbox": list(bbox),
        "score": float(score),
        "suitability_prob": float(suit),
        "det_conf": float(det_conf),
        "yolo_class_id": 56,
        "coco_category_id": 62,
        "candidate_index": int(candidate_index),
    }


def _build_synthetic_14_task_fixture(
    *,
    include_categories: set[str] | None = None,
    include_empty_candidate_pair: bool = True,
    with_headers: bool = True,
):
    """Build deterministic 14-task synthetic annotations + FiLM/GGNN predictions."""
    enabled = (
        set(CASE_CATEGORIES) if include_categories is None else set(include_categories)
    )
    gt_box = [40.0, 40.0, 100.0, 100.0]
    hit_box = [42.0, 42.0, 98.0, 98.0]
    miss_box = [220.0, 180.0, 70.0, 60.0]
    extra_box = [10.0, 200.0, 60.0, 50.0]

    annotations_by_task: dict[int, dict] = {}
    film_per_task: dict[str, dict] = {}
    ggnn_per_task: dict[str, dict] = {}
    all_image_filenames: dict[int, str] = {}

    ann_id_counter = 1
    for task_id in TASK_NUMBERS:
        images = []
        annotations = []
        proc_ids = []
        film_dets = []
        ggnn_dets = []

        slot_specs = [
            ("both_hit", task_id * 100 + 1),
            ("film_only_hit", task_id * 100 + 2),
            ("ggnn_only_hit", task_id * 100 + 3),
            ("both_miss", task_id * 100 + 4),
            ("negative_pair", task_id * 100 + 5),
        ]

        for cat_name, img_id in slot_specs:
            if cat_name not in enabled:
                continue
            fname = f"COCO_train2014_{img_id:012d}.jpg"
            all_image_filenames[img_id] = fname
            images.append(
                {"id": img_id, "file_name": fname, "width": 320, "height": 260}
            )
            proc_ids.append(img_id)

            if cat_name == "negative_pair":
                annotations.append(
                    {
                        "id": ann_id_counter,
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": [20.0, 20.0, 50.0, 50.0],
                        "area": 2500.0,
                        "iscrowd": 0,
                    }
                )
                ann_id_counter += 1
                if task_id == 1:
                    # Crowd preferred annotation must be ignored by non-crowd selection semantics
                    annotations.append(
                        {
                            "id": ann_id_counter,
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": list(gt_box),
                            "area": 10000.0,
                            "iscrowd": 1,
                        }
                    )
                    ann_id_counter += 1
                if not (include_empty_candidate_pair and task_id == 14):
                    film_dets.append(
                        _make_det(img_id, miss_box, 0.72 + task_id * 0.005, 0.91, 0)
                    )
                    film_dets.append(_make_det(img_id, extra_box, 0.25, 0.65, 1))
                    ggnn_dets.append(
                        _make_det(img_id, miss_box, 0.68 + task_id * 0.004, 0.91, 0)
                    )
                    ggnn_dets.append(_make_det(img_id, extra_box, 0.20, 0.65, 1))
            else:
                annotations.append(
                    {
                        "id": ann_id_counter,
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": list(gt_box),
                        "area": 10000.0,
                        "iscrowd": 0,
                    }
                )
                ann_id_counter += 1

                if cat_name == "both_hit":
                    film_dets.extend(
                        [
                            _make_det(img_id, hit_box, 0.85 + task_id * 0.002, 0.94, 0),
                            _make_det(img_id, miss_box, 0.30, 0.88, 1),
                            _make_det(img_id, extra_box, 0.15, 0.55, 2),
                            _make_det(img_id, [150.0, 20.0, 40.0, 40.0], 0.05, 0.32, 3),
                        ]
                    )
                    ggnn_dets.extend(
                        [
                            _make_det(img_id, hit_box, 0.80 + task_id * 0.002, 0.94, 0),
                            _make_det(img_id, miss_box, 0.28, 0.88, 1),
                            _make_det(img_id, extra_box, 0.12, 0.55, 2),
                        ]
                    )
                elif cat_name == "film_only_hit":
                    film_dets.extend(
                        [
                            _make_det(img_id, hit_box, 0.82 + task_id * 0.003, 0.90, 0),
                            _make_det(img_id, miss_box, 0.22, 0.84, 1),
                        ]
                    )
                    ggnn_dets.extend(
                        [
                            _make_det(img_id, hit_box, 0.18, 0.90, 0),
                            _make_det(img_id, miss_box, 0.77, 0.84, 1),
                        ]
                    )
                elif cat_name == "ggnn_only_hit":
                    film_dets.extend(
                        [
                            _make_det(img_id, hit_box, 0.16, 0.89, 0),
                            _make_det(img_id, miss_box, 0.75, 0.86, 1),
                        ]
                    )
                    ggnn_dets.extend(
                        [
                            _make_det(img_id, hit_box, 0.84 + task_id * 0.003, 0.89, 0),
                            _make_det(img_id, miss_box, 0.20, 0.86, 1),
                        ]
                    )
                elif cat_name == "both_miss":
                    if not (include_empty_candidate_pair and task_id == 13):
                        film_dets.extend(
                            [
                                _make_det(img_id, miss_box, 0.79, 0.92, 0),
                                _make_det(img_id, hit_box, 0.31, 0.75, 1),
                            ]
                        )
                        ggnn_dets.extend(
                            [
                                _make_det(img_id, miss_box, 0.74, 0.92, 0),
                                _make_det(img_id, hit_box, 0.29, 0.75, 1),
                            ]
                        )

        annotations_by_task[task_id] = {
            "info": {"description": f"Synthetic COCO-Tasks task {task_id}"},
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": 0, "name": "non_preferred"},
                {"id": 1, "name": "preferred"},
            ],
        }
        film_per_task[str(task_id)] = {
            "task_id": task_id,
            "processed_image_ids": proc_ids,
            "num_processed_images": len(proc_ids),
            "num_detections": len(film_dets),
            "detections": film_dets,
        }
        ggnn_per_task[str(task_id)] = {
            "task_id": task_id,
            "processed_image_ids": proc_ids,
            "num_processed_images": len(proc_ids),
            "num_detections": len(ggnn_dets),
            "detections": ggnn_dets,
        }

    film_preds: dict = {"per_task": film_per_task}
    ggnn_preds: dict = {"per_task": ggnn_per_task}
    if with_headers:
        film_preds = {
            **_make_full_headers(
                config_name="legacy_s1_film",
                checkpoint_sha256="film_ckpt_sha_1111",
            ),
            "per_task": film_per_task,
        }
        ggnn_preds = {
            **_make_full_headers(
                config_name="legacy_s1_ggnn",
                checkpoint_sha256="ggnn_ckpt_sha_2222",
            ),
            "per_task": ggnn_per_task,
        }

    return annotations_by_task, film_preds, ggnn_preds, all_image_filenames


def _write_synthetic_jpegs(images_dir: Path, image_filenames: dict[int, str]) -> None:
    from PIL import Image, ImageDraw

    images_dir.mkdir(parents=True, exist_ok=True)
    for img_id, fname in sorted(image_filenames.items()):
        r = (img_id * 37) % 180 + 40
        g = (img_id * 73) % 180 + 40
        b = (img_id * 113) % 180 + 40
        img = Image.new("RGB", (320, 260), (r, g, b))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 140, 140], fill=(220, 230, 240))
        draw.ellipse([210, 170, 290, 240], fill=(160, 120, 90))
        img.save(images_dir / fname, format="JPEG", quality=90)


def _write_annotations(
    ann_dir: Path, annotations_by_task: dict[int, dict], split: str = "train"
) -> None:
    ann_dir.mkdir(parents=True, exist_ok=True)
    for task_id, payload in annotations_by_task.items():
        (ann_dir / f"task_{task_id}_{split}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )


def _has_pillow() -> bool:
    try:
        import PIL  # noqa: F401

        return True
    except ImportError:
        return False


class TestVisualizeModule(unittest.TestCase):
    def test_pure_stdlib_import_no_heavy_deps(self):
        """Importing taskbench.visualize must NOT eagerly import PIL, matplotlib, torch, or numpy."""
        code = (
            "import json, sys\n"
            "import taskbench.visualize\n"
            "forbidden = ['PIL', 'matplotlib', 'torch', 'numpy', 'open_clip', 'ultralytics', 'pycocotools']\n"
            "loaded = [m for m in forbidden if m in sys.modules]\n"
            "print(json.dumps(loaded))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        loaded = json.loads(proc.stdout.strip())
        self.assertEqual(loaded, [], f"Heavy modules eagerly imported: {loaded}")

    def test_bind_provenance_with_headers_and_manifests(self):
        """Full verified prediction schema cross-checks cleanly with run and evidence manifests."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            _, film_preds, _, _ = _build_synthetic_14_task_fixture(with_headers=True)
            pred_path = tmp_path / "dev_predictions_best.json"
            pred_bytes = json.dumps(film_preds, indent=2).encode("utf-8")
            pred_path.write_bytes(pred_bytes)
            pred_sha = hashlib.sha256(pred_bytes).hexdigest()

            run_manifest = {
                "config_name": "legacy_s1_film",
                "config": {
                    "name": "legacy_s1_film",
                    "encoder_model": "MobileCLIP-S1",
                    "detector_model": "yolov8n.pt",
                    "detector_conf_thresh": 0.2,
                },
                "dataset_fingerprint": "ds_fp_aaaa1111",
                "split_fingerprint": "sp_fp_bbbb2222",
                "training_population": "positive_only_fit_pairs",
                "fit_sample_ledger": {
                    "split_role": "fit",
                    "training_population": "positive_only_fit_pairs",
                },
                "selection_summary": {
                    "selected_epoch": 3,
                    "best_checkpoint_sha256": "film_ckpt_sha_1111",
                },
                "artifacts": {
                    "best_dev_checkpoint": {"sha256": "film_ckpt_sha_1111"},
                    "dev_predictions_best": {
                        "path": "/kaggle/working/dev_predictions_best.json",
                        "sha256": pred_sha,
                    },
                },
            }
            run_manifest_path = tmp_path / "baseline_run_manifest.json"
            run_manifest_path.write_text(json.dumps(run_manifest), encoding="utf-8")

            evidence_manifest = {
                "dataset_fingerprint": "ds_fp_aaaa1111",
                "split_fingerprint": "sp_fp_bbbb2222",
                "encoder": {"model_name": "MobileCLIP-S1"},
                "detector": {"weights_name": "yolov8n.pt", "conf_thresh": 0.2},
                "models": {
                    "legacy_s1_film": {
                        "config_name": "legacy_s1_film",
                        "training_population": "positive_only_fit_pairs",
                        "fit_sample_ledger": {"split_role": "fit"},
                        "selection_summary": {
                            "selected_epoch": 3,
                            "best_checkpoint_sha256": "film_ckpt_sha_1111",
                        },
                    }
                },
            }
            ev_path = tmp_path / "evidence.json"
            ev_path.write_text(json.dumps(evidence_manifest), encoding="utf-8")

            loaded = load_predictions_json(pred_path)
            prov = bind_prediction_provenance(
                pred_path,
                loaded,
                run_manifest_path=run_manifest_path,
                evidence_manifest_path=ev_path,
                expected_config_name="legacy_s1_film",
            )

            self.assertEqual(prov["predictions_sha256"], pred_sha)
            self.assertEqual(prov["predictions_size_bytes"], len(pred_bytes))
            self.assertTrue(prov["has_prediction_headers"])
            self.assertEqual(prov["config_name"], "legacy_s1_film")
            self.assertEqual(prov["checkpoint_sha256"], "film_ckpt_sha_1111")
            self.assertEqual(prov["dataset_fingerprint"], "ds_fp_aaaa1111")
            self.assertEqual(prov["split_fingerprint"], "sp_fp_bbbb2222")
            self.assertEqual(prov["trained_on_split"], "fit")
            self.assertEqual(prov["selected_epoch"], 3)
            # Ensure original prediction file was never modified
            self.assertEqual(pred_path.read_bytes(), pred_bytes)

    def test_bind_provenance_headerless_predictions_bound_via_manifests(self):
        """Headerless prediction JSON (only per_task) binds full provenance via manifests."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            _, headerless_preds, _, _ = _build_synthetic_14_task_fixture(
                with_headers=False
            )
            self.assertEqual(list(headerless_preds.keys()), ["per_task"])

            pred_path = tmp_path / "headerless_film_preds.json"
            pred_path.write_text(json.dumps(headerless_preds), encoding="utf-8")

            run_manifest = {
                "config_name": "legacy_s1_film",
                "dataset_fingerprint": "ds_fp_from_manifest",
                "split_fingerprint": "sp_fp_from_manifest",
                "fit_sample_ledger": {
                    "split_role": "fit",
                    "training_population": "positive_only_fit_pairs",
                },
                "selection_summary": {
                    "selected_epoch": 3,
                    "best_checkpoint_sha256": "ckpt_sha_from_manifest",
                },
            }
            rm_path = tmp_path / "run_manifest.json"
            rm_path.write_text(json.dumps(run_manifest), encoding="utf-8")

            loaded = load_predictions_json(pred_path)
            prov = bind_prediction_provenance(
                pred_path, loaded, run_manifest_path=rm_path
            )
            self.assertFalse(prov["has_prediction_headers"])
            self.assertEqual(prov["present_prediction_header_keys"], [])
            self.assertEqual(prov["predictions_sha256"], _sha256(pred_path))
            self.assertEqual(prov["config_name"], "legacy_s1_film")
            self.assertEqual(prov["checkpoint_sha256"], "ckpt_sha_from_manifest")
            self.assertEqual(prov["dataset_fingerprint"], "ds_fp_from_manifest")
            self.assertEqual(prov["split_fingerprint"], "sp_fp_from_manifest")
            self.assertEqual(prov["trained_on_split"], "fit")

            # Honest None values when neither headers nor manifests are provided
            prov_unbound = bind_prediction_provenance(pred_path, loaded)
            self.assertEqual(prov_unbound["predictions_sha256"], _sha256(pred_path))
            self.assertIsNone(prov_unbound["checkpoint_sha256"])
            self.assertIsNone(prov_unbound["dataset_fingerprint"])
            self.assertIsNone(prov_unbound["split_fingerprint"])
            self.assertIsNone(prov_unbound["config_name"])
            self.assertIsNone(prov_unbound["trained_on_split"])

    def test_bind_provenance_rejects_contradictions(self):
        """Any mismatch between prediction headers and run/evidence manifests MUST raise ValueError."""
        contradictions = (
            "checkpoint_sha256",
            "dataset_fingerprint",
            "split_fingerprint",
            "config_name",
            "expected_config_name",
            "trained_on_split",
            "predictions_sha256",
        )
        for contradiction_kind in contradictions:
            with self.subTest(contradiction=contradiction_kind):
                with tempfile.TemporaryDirectory() as td:
                    tmp_path = Path(td)
                    _, film_preds, _, _ = _build_synthetic_14_task_fixture(
                        with_headers=True
                    )
                    film_preds["trained_on_split"] = "fit"
                    pred_path = tmp_path / "dev_predictions_best.json"
                    pred_path.write_text(json.dumps(film_preds), encoding="utf-8")
                    pred_sha = _sha256(pred_path)

                    run_manifest = {
                        "config_name": "legacy_s1_film",
                        "dataset_fingerprint": "ds_fp_aaaa1111",
                        "split_fingerprint": "sp_fp_bbbb2222",
                        "fit_sample_ledger": {"split_role": "fit"},
                        "selection_summary": {
                            "selected_epoch": 3,
                            "best_checkpoint_sha256": "film_ckpt_sha_1111",
                        },
                        "artifacts": {
                            "dev_predictions_best": {
                                "path": "/kaggle/working/dev_predictions_best.json",
                                "sha256": pred_sha,
                            }
                        },
                    }
                    expected_cfg = "legacy_s1_film"

                    if contradiction_kind == "checkpoint_sha256":
                        run_manifest["selection_summary"]["best_checkpoint_sha256"] = "WRONG_CKPT_SHA"
                    elif contradiction_kind == "dataset_fingerprint":
                        run_manifest["dataset_fingerprint"] = "WRONG_DATASET_FP"
                    elif contradiction_kind == "split_fingerprint":
                        run_manifest["split_fingerprint"] = "WRONG_SPLIT_FP"
                    elif contradiction_kind == "config_name":
                        run_manifest["config_name"] = "legacy_s1_ggnn"
                    elif contradiction_kind == "expected_config_name":
                        expected_cfg = "legacy_s1_ggnn"
                    elif contradiction_kind == "trained_on_split":
                        run_manifest["fit_sample_ledger"]["split_role"] = "official_train"
                    elif contradiction_kind == "predictions_sha256":
                        run_manifest["artifacts"]["dev_predictions_best"]["sha256"] = "0" * 64

                    rm_path = tmp_path / "run_manifest.json"
                    rm_path.write_text(json.dumps(run_manifest), encoding="utf-8")

                    with self.assertRaisesRegex(ValueError, "contradiction|mismatch"):
                        bind_prediction_provenance(
                            pred_path,
                            film_preds,
                            run_manifest_path=rm_path,
                            expected_config_name=expected_cfg,
                        )

    def test_bind_provenance_against_distilled_legacy_evidence_schema(self):
        """Verify read-only binding against distilled legacy_baseline_evidence.json schema."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            _, headerless_preds, _, _ = _build_synthetic_14_task_fixture(
                with_headers=False
            )
            synth_pred_path = tmp_path / "test_split_predictions.json"
            synth_pred_path.write_text(json.dumps(headerless_preds), encoding="utf-8")

            distilled_evidence = {
                "dataset_fingerprint": "0f6f03f350bd62b2a5c302c58e148ec6ab5d1fef441f37882bc3a6d34aab2def",
                "split_fingerprint": "e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc",
                "trained_on_split": "fit_subset_24243_images_not_full_official_train",
                "encoder": {"model_name": "MobileCLIP-S1"},
                "detector": {"weights_name": "yolov8n.pt", "conf_thresh": 0.2},
                "models": {
                    "legacy_s1_film": {
                        "config_name": "legacy_s1_film",
                        "best_dev_checkpoint": {
                            "sha256": "db625f023f69ff45bbecd414a538fed2a152ec8e3b6e399eefd791e1b970c1f0"
                        },
                    },
                    "legacy_s1_ggnn": {
                        "config_name": "legacy_s1_ggnn",
                        "best_dev_checkpoint": {
                            "sha256": "7e1f236bece2e6024afc29c4e68779dae34e3d61f3c516a3186e69fb7cb893ec"
                        },
                    },
                },
            }
            ev_path = tmp_path / "legacy_baseline_evidence.json"
            ev_path.write_text(json.dumps(distilled_evidence), encoding="utf-8")

            prov = bind_prediction_provenance(
                synth_pred_path,
                headerless_preds,
                evidence_manifest_path=ev_path,
                expected_config_name="legacy_s1_film",
            )
            self.assertEqual(prov["config_name"], "legacy_s1_film")
            self.assertEqual(
                prov["checkpoint_sha256"],
                "db625f023f69ff45bbecd414a538fed2a152ec8e3b6e399eefd791e1b970c1f0",
            )
            self.assertEqual(
                prov["dataset_fingerprint"],
                "0f6f03f350bd62b2a5c302c58e148ec6ab5d1fef441f37882bc3a6d34aab2def",
            )
            self.assertEqual(
                prov["split_fingerprint"],
                "e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc",
            )
            self.assertEqual(
                prov["trained_on_split"],
                "fit_subset_24243_images_not_full_official_train",
            )
            self.assertEqual(prov["detector_conf_thresh"], 0.2)

    def test_select_gallery_examples_all_14_tasks_all_5_categories_and_repeatable(self):
        """Deterministic selection covers all 14 tasks, all 5 categories, and is 100% repeatable."""
        anns, film_preds, ggnn_preds, _ = _build_synthetic_14_task_fixture()

        res1 = select_gallery_examples(anns, film_preds, ggnn_preds, min_per_category=2)
        anns_rev = {k: anns[k] for k in reversed(list(anns.keys()))}
        film_rev = {
            "per_task": {
                str(k): {
                    **film_preds["per_task"][str(k)],
                    "processed_image_ids": list(
                        reversed(film_preds["per_task"][str(k)]["processed_image_ids"])
                    ),
                }
                for k in reversed(TASK_NUMBERS)
            }
        }
        ggnn_rev = {
            "per_task": {
                str(k): {
                    **ggnn_preds["per_task"][str(k)],
                    "processed_image_ids": list(
                        reversed(ggnn_preds["per_task"][str(k)]["processed_image_ids"])
                    ),
                }
                for k in reversed(TASK_NUMBERS)
            }
        }
        res2 = select_gallery_examples(
            anns_rev, film_rev, ggnn_rev, min_per_category=2
        )

        self.assertEqual(
            json.dumps(res1, sort_keys=True), json.dumps(res2, sort_keys=True)
        )
        self.assertEqual(res1["tasks_covered"], list(range(1, 15)))
        self.assertEqual(res1["unavailable_categories"], [])
        self.assertEqual(res1["category_shortfalls"], {})
        for cat in CASE_CATEGORIES:
            self.assertGreaterEqual(res1["category_counts"][cat], 2)

        pair_keys = [(ex["task_id"], ex["image_id"]) for ex in res1["examples"]]
        self.assertEqual(len(pair_keys), len(set(pair_keys)))

        compact_cats = {ex["case_type"] for ex in res1["compact_examples"]}
        self.assertEqual(compact_cats, set(CASE_CATEGORIES))
        self.assertEqual(len(res1["compact_example_ids"]), 5)

    def test_select_gallery_examples_tie_breaking_matches_protocol(self):
        """Exact score ties MUST resolve by original candidate order (score, -original_index)."""
        anns, film_preds, ggnn_preds, _ = _build_synthetic_14_task_fixture(
            include_categories={"both_hit"}, include_empty_candidate_pair=False
        )
        img_id = film_preds["per_task"]["1"]["processed_image_ids"][0]
        miss_det = _make_det(img_id, [220.0, 180.0, 70.0, 60.0], 0.75, 0.90, 0)
        hit_det = _make_det(img_id, [42.0, 42.0, 98.0, 98.0], 0.75, 0.85, 1)
        film_preds["per_task"]["1"]["detections"] = [miss_det, hit_det]

        proto = selection_metrics(
            [
                {
                    "task_id": 1,
                    "image_id": img_id,
                    "preferred": [[40.0, 40.0, 100.0, 100.0]],
                    "candidates": [
                        {"bbox": miss_det["bbox"], "score": miss_det["score"]},
                        {"bbox": hit_det["bbox"], "score": hit_det["score"]},
                    ],
                }
            ]
        )
        self.assertEqual(proto["hits"], 0)

        sel = select_gallery_examples(anns, film_preds, ggnn_preds, min_per_category=1)
        t1_ex = [ex for ex in sel["examples"] if ex["task_id"] == 1][0]
        self.assertEqual(t1_ex["case_type"], "ggnn_only_hit")
        self.assertFalse(t1_ex["film_top1"]["hit"])
        self.assertEqual(t1_ex["film_top1"]["candidate_index"], 0)
        self.assertTrue(t1_ex["ggnn_top1"]["hit"])

    def test_select_gallery_examples_honest_unavailable_categories_and_shortfalls(self):
        """Missing categories and shortfalls are honestly reported — never fabricated."""
        anns, film_preds, ggnn_preds, _ = _build_synthetic_14_task_fixture(
            include_categories={"both_hit", "film_only_hit", "both_miss"},
            include_empty_candidate_pair=False,
        )
        for tid in range(2, 15):
            miss_img = tid * 100 + 4
            anns[tid]["images"] = [
                im for im in anns[tid]["images"] if im["id"] != miss_img
            ]
            anns[tid]["annotations"] = [
                a for a in anns[tid]["annotations"] if a["image_id"] != miss_img
            ]
            for preds in (film_preds, ggnn_preds):
                entry = preds["per_task"][str(tid)]
                entry["processed_image_ids"] = [
                    i for i in entry["processed_image_ids"] if i != miss_img
                ]
                entry["detections"] = [
                    d for d in entry["detections"] if d["image_id"] != miss_img
                ]

        sel = select_gallery_examples(anns, film_preds, ggnn_preds, min_per_category=2)
        self.assertEqual(sel["tasks_covered"], list(range(1, 15)))
        self.assertEqual(
            sel["unavailable_categories"], ["ggnn_only_hit", "negative_pair"]
        )
        self.assertEqual(sel["category_counts"]["ggnn_only_hit"], 0)
        self.assertEqual(sel["category_counts"]["negative_pair"], 0)
        self.assertEqual(sel["category_counts"]["both_miss"], 1)
        self.assertEqual(
            sel["category_shortfalls"]["both_miss"],
            {"requested_min": 2, "available": 1, "selected": 1, "shortfall": 1},
        )
        self.assertEqual(sel["category_shortfalls"]["ggnn_only_hit"]["shortfall"], 2)
        self.assertEqual(sel["category_shortfalls"]["negative_pair"]["shortfall"], 2)
        for ex in sel["examples"]:
            self.assertIn(ex["case_type"], {"both_hit", "film_only_hit", "both_miss"})

    @unittest.skipUnless(_has_pillow(), "Pillow not installed in this interpreter")
    def test_render_comparison_panel_hard_fails_on_missing_jpeg(self):
        """Rendering MUST raise FileNotFoundError when the real source COCO image is missing."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            anns, film_preds, ggnn_preds, _ = _build_synthetic_14_task_fixture()
            sel = select_gallery_examples(
                anns, film_preds, ggnn_preds, min_per_category=1
            )
            ex = sel["examples"][0]

            empty_images_dir = tmp_path / "missing_images"
            empty_images_dir.mkdir()
            with self.assertRaisesRegex(
                FileNotFoundError, "Source COCO image not found"
            ):
                render_comparison_panel(ex, empty_images_dir, tmp_path / "out.png")

    @unittest.skipUnless(_has_pillow(), "Pillow not installed in this interpreter")
    def test_render_comparison_panel_empty_candidates_negative_and_abstained(self):
        """Verify rendering succeeds cleanly for negative pairs, empty candidates, and abstention."""
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            anns, film_preds, ggnn_preds, fnames = _build_synthetic_14_task_fixture(
                include_empty_candidate_pair=True
            )
            img_dir = tmp_path / "images"
            _write_synthetic_jpegs(img_dir, fnames)

            sel = select_gallery_examples(
                anns, film_preds, ggnn_preds, min_per_category=2
            )
            neg_ex = next(
                ex for ex in sel["examples"] if ex["case_type"] == "negative_pair"
            )
            out_neg = tmp_path / "neg.png"
            info_neg = render_comparison_panel(
                neg_ex, img_dir, out_neg, split_name="dev"
            )
            with Image.open(out_neg) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(
                    im.size, (info_neg["image_width"], info_neg["image_height"])
                )
                self.assertGreaterEqual(im.width, 3 * 360)
                self.assertGreater(im.height, 360)

            empty_pos_example = {
                "example_id": "t13_img000000001304_both_miss",
                "task_id": 13,
                "task_prompt": TASK_PROMPTS[13],
                "image_id": 1304,
                "file_name": fnames[1304],
                "case_type": "both_miss",
                "num_gt_preferred": 1,
                "gt_preferred_bboxes": [[40.0, 40.0, 100.0, 100.0]],
                "film_num_candidates": 0,
                "ggnn_num_candidates": 0,
                "film_abstained": False,
                "ggnn_abstained": False,
                "film_top1": None,
                "ggnn_top1": None,
                "film_displayed_candidates": [],
                "ggnn_displayed_candidates": [],
            }
            out_empty = tmp_path / "empty_cands.png"
            render_comparison_panel(
                empty_pos_example, img_dir, out_empty, split_name="dev"
            )
            with Image.open(out_empty) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.width, 0)
                self.assertGreater(im.height, 0)

            sel_abstain = select_gallery_examples(
                anns, film_preds, ggnn_preds, abstain_below=0.99, min_per_category=1
            )
            abs_ex = next(ex for ex in sel_abstain["examples"] if ex["film_abstained"])
            out_abs = tmp_path / "abstained.png"
            render_comparison_panel(
                abs_ex, img_dir, out_abs, split_name="dev", abstain_below=0.99
            )
            with Image.open(out_abs) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.width, 0)
                self.assertGreater(im.height, 0)

    @unittest.skipUnless(_has_pillow(), "Pillow not installed in this interpreter")
    def test_build_qualitative_gallery_end_to_end_and_cli(self):
        """End-to-end test covering PNG rendering, manifest integrity, Markdown links, and CLI."""
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            anns, film_preds, ggnn_preds, fnames = _build_synthetic_14_task_fixture(
                with_headers=True
            )
            ann_dir = tmp_path / "annotations"
            img_dir = tmp_path / "train2014"
            _write_annotations(ann_dir, anns, split="train")
            _write_synthetic_jpegs(img_dir, fnames)

            film_pred_path = tmp_path / "film_dev_predictions_best.json"
            ggnn_pred_path = tmp_path / "ggnn_dev_predictions_best.json"
            film_pred_path.write_text(json.dumps(film_preds), encoding="utf-8")
            ggnn_pred_path.write_text(json.dumps(ggnn_preds), encoding="utf-8")

            out_dir = tmp_path / "docs" / "gallery_assets"
            gallery_md = tmp_path / "docs" / "GALLERY.md"
            exit_code = visualize_main(
                [
                    "--annotations",
                    str(ann_dir),
                    "--images",
                    str(img_dir),
                    "--split-name",
                    "dev",
                    "--film-predictions",
                    str(film_pred_path),
                    "--ggnn-predictions",
                    str(ggnn_pred_path),
                    "--output-dir",
                    str(out_dir),
                    "--gallery-md",
                    str(gallery_md),
                    "--max-extra-candidates",
                    "2",
                    "--min-per-category",
                    "2",
                ]
            )
            self.assertEqual(exit_code, 0)

            manifest_path = out_dir / "gallery_manifest.json"
            snippet_path = out_dir / "readme_gallery_snippet.md"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(gallery_md.is_file())
            self.assertTrue(snippet_path.is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], "1.0")
            self.assertEqual(manifest["split_name"], "dev")
            self.assertEqual(
                manifest["supported_task_interface"], SUPPORTED_TASK_INTERFACE
            )
            self.assertTrue(manifest["do_not_tune_on_gallery"])
            self.assertTrue(manifest["generated_from_saved_predictions_only"])
            self.assertEqual(manifest["tasks_covered"], list(range(1, 15)))
            self.assertEqual(manifest["unavailable_categories"], [])
            self.assertEqual(manifest["category_shortfalls"], {})
            self.assertEqual(len(manifest["compact_example_ids"]), 5)
            self.assertIn("COCO 2014", manifest["dataset_attribution"]["coco"])
            self.assertIn("COCO-Tasks", manifest["dataset_attribution"]["coco_tasks"])

            for ex in manifest["examples"]:
                png_path = out_dir / ex["image_rel_path"]
                self.assertTrue(png_path.is_file())
                self.assertEqual(_sha256(png_path), ex["image_sha256"])
                with Image.open(png_path) as im:
                    self.assertEqual(im.mode, "RGB")
                    self.assertEqual(
                        im.size, (ex["image_width"], ex["image_height"])
                    )
                    self.assertGreaterEqual(im.width, 3 * 360)
                    self.assertGreater(im.height, 360)

                for prefix in ("film", "ggnn"):
                    displayed = ex[f"{prefix}_displayed_candidates"]
                    self.assertLessEqual(len(displayed), 3)
                    if ex[f"{prefix}_num_candidates"] > 0:
                        top1_flags = [c["is_top1"] for c in displayed]
                        self.assertEqual(top1_flags.count(True), 1)
                        self.assertTrue(displayed[0]["is_top1"])
                        top1 = ex[f"{prefix}_top1"]
                        self.assertIsNotNone(top1)
                        self.assertIsNotNone(top1["det_conf"])
                        self.assertNotEqual(top1["score"], top1["det_conf"])
                        self.assertIn("suitability_prob", top1)
                        self.assertIn("iou", top1)
                        self.assertIn("hit", top1)

            img_link_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
            for md_file in (gallery_md, snippet_path):
                text = md_file.read_text(encoding="utf-8")
                self.assertIn("COCO 2014", text)
                self.assertIn("COCO-Tasks", text)
                links = img_link_re.findall(text)
                self.assertGreaterEqual(len(links), 5)
                for rel in links:
                    self.assertNotIn("\\", rel)
                    resolved = (md_file.parent / rel).resolve()
                    self.assertTrue(
                        resolved.is_file(),
                        f"Broken Markdown image link {rel} in {md_file}",
                    )

    def test_build_gallery_cross_checks_film_ggnn_fingerprint_mismatch(self):
        """build_qualitative_gallery must reject FiLM and GGNN predictions from different splits."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            anns, film_preds, ggnn_preds, _ = _build_synthetic_14_task_fixture(
                with_headers=True
            )
            ggnn_preds["cache_binding_fingerprints"]["split_fingerprint"] = (
                "DIFFERENT_SPLIT_FP"
            )

            ann_dir = tmp_path / "annotations"
            img_dir = tmp_path / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            _write_annotations(ann_dir, anns, split="train")

            fp = tmp_path / "film.json"
            gp = tmp_path / "ggnn.json"
            fp.write_text(json.dumps(film_preds), encoding="utf-8")
            gp.write_text(json.dumps(ggnn_preds), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "split_fingerprint"):
                build_qualitative_gallery(
                    annotations_dir=ann_dir,
                    images_dir=img_dir,
                    split_name="dev",
                    film_predictions_path=fp,
                    ggnn_predictions_path=gp,
                    output_dir=tmp_path / "out",
                )

    @unittest.skipUnless(_has_pillow(), "Pillow not installed in this interpreter")
    def test_headerless_minimal_detections_unavailable_categories_and_extreme_aspects(
        self,
    ):
        """Headerless predictions with minimal 5-key detections, unavailable categories, and wide/tall JPEGs."""
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            anns, film_preds, ggnn_preds, fnames = _build_synthetic_14_task_fixture(
                include_categories={"both_hit", "film_only_hit"},
                include_empty_candidate_pair=False,
                with_headers=False,
            )
            for preds in (film_preds, ggnn_preds):
                for entry in preds["per_task"].values():
                    entry["detections"] = [
                        {
                            "image_id": d["image_id"],
                            "category_id": d["category_id"],
                            "bbox": d["bbox"],
                            "score": d["score"],
                            "det_conf": d["det_conf"],
                        }
                        for d in entry["detections"]
                    ]

            ann_dir = tmp_path / "annotations"
            img_dir = tmp_path / "images"
            _write_annotations(ann_dir, anns, split="train")
            img_dir.mkdir(parents=True, exist_ok=True)
            for idx, (_, fname) in enumerate(sorted(fnames.items())):
                size = (640, 180) if idx % 2 == 0 else (180, 640)
                Image.new("RGB", size, (80, 100, 120)).save(
                    img_dir / fname, format="JPEG"
                )

            fp = tmp_path / "film_headerless.json"
            gp = tmp_path / "ggnn_headerless.json"
            fp.write_text(json.dumps(film_preds), encoding="utf-8")
            gp.write_text(json.dumps(ggnn_preds), encoding="utf-8")

            out_dir = tmp_path / "gallery_out"
            gallery_md = tmp_path / "GALLERY.md"
            manifest = build_qualitative_gallery(
                annotations_dir=ann_dir,
                images_dir=img_dir,
                split_name="dev",
                film_predictions_path=fp,
                ggnn_predictions_path=gp,
                output_dir=out_dir,
                gallery_md_path=gallery_md,
                min_per_category=2,
            )

            self.assertEqual(
                manifest["unavailable_categories"],
                ["ggnn_only_hit", "both_miss", "negative_pair"],
            )
            self.assertEqual(manifest["tasks_covered"], list(range(1, 15)))
            md_text = gallery_md.read_text(encoding="utf-8")
            snippet_text = (out_dir / "readme_gallery_snippet.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("UNAVAILABLE", md_text)
            self.assertIn("ggnn_only_hit", md_text)
            self.assertIn("negative_pair", md_text)
            self.assertIn("ggnn_only_hit", snippet_text)

            for ex in manifest["examples"]:
                self.assertLessEqual(ex["image_width"], 3 * 560 + 100)
                self.assertTrue((out_dir / ex["image_rel_path"]).is_file())

    def test_cli_help_executes_cleanly(self):
        """python -m taskbench.visualize --help exits 0 with documented CLI flags."""
        proc = subprocess.run(
            [sys.executable, "-m", "taskbench.visualize", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in (
            "--annotations",
            "--images",
            "--split-name",
            "--film-predictions",
            "--ggnn-predictions",
            "--output-dir",
            "--film-manifest",
            "--ggnn-manifest",
            "--evidence-manifest",
            "--gallery-md",
            "--max-extra-candidates",
        ):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main()

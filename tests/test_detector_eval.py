"""Unit tests for detector-box evaluation, candidate/negative audits, and oracle selection.

Exercises ``taskbench.evaluation`` strictly through the shared ``evaluate_all_tasks``
pipeline using an exact IoU-based 101-point COCO AP evaluator stub (no hardcoded
metric constants) plus an optional real ``pycocotools`` integration check when
``pycocotools`` is installed.
"""

from collections import defaultdict
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from taskbench.evaluation import (
    build_candidate_and_negative_audit,
    build_gt_coco,
    evaluate_all_tasks,
    evaluate_detector_box_all_tasks,
    evaluate_oracle_selection_all_tasks,
)
from taskbench.protocol import iou_xywh

try:
    import pycocotools.coco  # noqa: F401
    import pycocotools.cocoeval  # noqa: F401

    _HAS_PYCOCOTOOLS = True
except ImportError:
    _HAS_PYCOCOTOOLS = False


REPO_ROOT = Path(__file__).resolve().parents[1]


class _StrictTrackingCOCO:
    """Dependency-injected COCO stub that forbids loadRes([]) and tracks calls."""

    load_res_calls = []

    def __init__(self):
        self.dataset = {}
        self.indexed = False

    def createIndex(self):
        self.indexed = True

    def loadRes(self, detections):
        type(self).load_res_calls.append(list(detections))
        if not detections:
            raise AssertionError("loadRes must NEVER be called with empty detections")
        dt = _StrictTrackingCOCO()
        dt.dataset = {
            "images": list(self.dataset.get("images", [])),
            "categories": list(self.dataset.get("categories", [])),
            "annotations": list(detections),
        }
        dt.createIndex()
        return dt


class _ExactIoUParams:
    def __init__(self):
        self.catIds = [np.int64(1)]
        self.iouThrs = np.linspace(0.5, 0.95, 10, dtype=np.float64)
        self.maxDets = [np.int64(1), np.int64(10), np.int64(100)]
        self.areaRngLbl = ["all", "small", "medium", "large"]


class _ExactIoUCOCOeval:
    """Exact single-class COCO 101-point AP evaluator over iouThrs=[0.50..0.95]."""

    def __init__(self, coco_gt, coco_dt, iou_type):
        self.coco_gt = coco_gt
        self.coco_dt = coco_dt
        self.iou_type = iou_type
        self.params = _ExactIoUParams()
        self.stats = None
        self._ap_by_thr = {}

    def evaluate(self):
        gt_by_img = defaultdict(list)
        total_gt = 0
        for ann in self.coco_gt.dataset.get("annotations", []):
            if ann.get("category_id") == 1 and ann.get("iscrowd", 0) == 0:
                gt_by_img[ann["image_id"]].append(ann["bbox"])
                total_gt += 1

        dets = list(self.coco_dt.dataset.get("annotations", []))
        # Stable sort by descending score across the whole task (COCOeval semantics).
        dets_sorted = sorted(dets, key=lambda d: -float(d["score"]))

        recall_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
        self._ap_by_thr = {}

        for thr in self.params.iouThrs:
            thr_f = float(thr)
            if total_gt == 0 or not dets_sorted:
                self._ap_by_thr[thr_f] = 0.0
                continue

            matched_gt = {
                img_id: [False] * len(boxes) for img_id, boxes in gt_by_img.items()
            }
            tp = np.zeros(len(dets_sorted), dtype=np.float64)
            fp = np.zeros(len(dets_sorted), dtype=np.float64)

            for idx, det in enumerate(dets_sorted):
                img_id = det["image_id"]
                gt_boxes = gt_by_img.get(img_id, [])
                best_iou = 0.0
                best_j = -1
                for j, gt_box in enumerate(gt_boxes):
                    if matched_gt[img_id][j]:
                        continue
                    val = iou_xywh(det["bbox"], gt_box)
                    if val >= thr_f and val > best_iou:
                        best_iou = val
                        best_j = j
                if best_j >= 0:
                    matched_gt[img_id][best_j] = True
                    tp[idx] = 1.0
                else:
                    fp[idx] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / float(total_gt)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

            # Monotonic precision envelope (standard COCO 101-point interpolation).
            for i in range(len(precisions) - 2, -1, -1):
                if precisions[i] < precisions[i + 1]:
                    precisions[i] = precisions[i + 1]

            interp = np.zeros_like(recall_grid)
            for k, r_thr in enumerate(recall_grid):
                idx_pos = np.searchsorted(recalls, r_thr, side="left")
                if idx_pos < len(precisions):
                    interp[k] = precisions[idx_pos]
            self._ap_by_thr[thr_f] = float(np.mean(interp))

    def accumulate(self):
        pass

    def summarize(self):
        ap_vals = [self._ap_by_thr[float(t)] for t in self.params.iouThrs]
        ap_coco = float(np.mean(ap_vals))
        ap50 = float(self._ap_by_thr[float(self.params.iouThrs[0])])
        ap75 = float(self._ap_by_thr[float(self.params.iouThrs[5])])
        self.stats = np.array([ap_coco, ap50, ap75], dtype=np.float64)


def _make_rich_14_task_scenario():
    """Build a 14-task detector-box fixture with imperfect IoUs, empty candidates, and negatives.

    Shared unique images across tasks (total 6 unique images):
    - img 101: positive in tasks 1..14 (1 preferred box [0, 0, 100, 100])
        * tasks 1..12: 2 candidates — distractor [200, 200, 50, 50] + imperfect box [0, 0, 60, 100] (IoU=0.60)
          - tasks 1..6: model ranks matching box higher (0.85 > 0.30) -> conditional hit
          - tasks 7..12: model ranks distractor higher (0.90 > 0.40) -> conditional miss
        * task 13: 1 non-matching candidate [200, 200, 50, 50] (IoU=0.0) -> proposal recall miss
        * task 14: 0 candidates on ALL images -> valid empty-task detection (create_empty_coco_dt)
    - img 102: positive in tasks 1..13 (2 preferred boxes [10, 10, 40, 40] and [100, 100, 40, 40])
        * tasks 1..10: 1 matching candidate [10, 10, 40, 40] (IoU=1.0, covers 1 of 2 preferred objects)
        * tasks 11..13: 0 candidates -> empty-candidate POSITIVE pair
    - img 103: negative-only in tasks 1..14 (1 category_id=0 annotation)
        * tasks 1..13: 1 candidate [20, 20, 30, 30] with model score 0.45 (triggers FP at abstain_below=None,
          abstains at abstain_below=0.50!)
        * task 14: 0 candidates -> empty-candidate NEGATIVE pair
    - img 104: annotation-free in tasks 1..14 (0 GT annotations)
        * tasks 1..7: 1 candidate [30, 30, 30, 30] with model score 0.70 (FP even at abstain_below=0.50)
        * tasks 8..14: 0 candidates -> empty-candidate NEGATIVE (annotation-free) pair
    - img 105: positive ONLY in tasks 1..3 (verifies per-task image subsets differ across tasks)
        * tasks 1..3: 1 exact candidate [50, 50, 40, 40] scored 0.80
    - img 106: negative-only ONLY in task 14 (0 candidates -> empty-candidate negative)
    """
    payloads = {}
    candidates_only_payloads = {}
    shared_candidates_by_image_task1 = {}

    for task_id in range(1, 15):
        images = [
            {"id": 101, "file_name": "101.jpg", "width": 400, "height": 400},
            {"id": 103, "file_name": "103.jpg", "width": 400, "height": 400},
            {"id": 104, "file_name": "104.jpg", "width": 400, "height": 400},
        ]
        anns = [
            {
                "id": task_id * 100 + 1,
                "image_id": 101,
                "category_id": 1,
                "COCO_category_id": 1,
                "bbox": [0.0, 0.0, 100.0, 100.0],
                "area": 10000.0,
                "iscrowd": 0,
            },
            {
                "id": task_id * 100 + 2,
                "image_id": 103,
                "category_id": 0,
                "COCO_category_id": 2,
                "bbox": [20.0, 20.0, 30.0, 30.0],
                "area": 900.0,
                "iscrowd": 0,
            },
        ]
        if task_id <= 13:
            images.append(
                {"id": 102, "file_name": "102.jpg", "width": 400, "height": 400}
            )
            anns.extend(
                [
                    {
                        "id": task_id * 100 + 3,
                        "image_id": 102,
                        "category_id": 1,
                        "COCO_category_id": 1,
                        "bbox": [10.0, 10.0, 40.0, 40.0],
                        "area": 1600.0,
                        "iscrowd": 0,
                    },
                    {
                        "id": task_id * 100 + 4,
                        "image_id": 102,
                        "category_id": 1,
                        "COCO_category_id": 1,
                        "bbox": [100.0, 100.0, 40.0, 40.0],
                        "area": 1600.0,
                        "iscrowd": 0,
                    },
                ]
            )
        if task_id <= 3:
            images.append(
                {"id": 105, "file_name": "105.jpg", "width": 400, "height": 400}
            )
            anns.append(
                {
                    "id": task_id * 100 + 5,
                    "image_id": 105,
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": [50.0, 50.0, 40.0, 40.0],
                    "area": 1600.0,
                    "iscrowd": 0,
                }
            )
        if task_id == 14:
            images.append(
                {"id": 106, "file_name": "106.jpg", "width": 400, "height": 400}
            )
            anns.append(
                {
                    "id": task_id * 100 + 6,
                    "image_id": 106,
                    "category_id": 0,
                    "COCO_category_id": 3,
                    "bbox": [60.0, 60.0, 20.0, 20.0],
                    "area": 400.0,
                    "iscrowd": 0,
                }
            )

        raw = {
            "info": "COCO-Tasks Dataset.",
            "images": images,
            "annotations": anns,
        }
        processed_ids = [im["id"] for im in images]

        dets = []
        cands_by_img = {img_id: [] for img_id in processed_ids}

        if task_id <= 6:
            cands_by_img[101] = [
                {"bbox": [200.0, 200.0, 50.0, 50.0], "score": 0.30},
                {"bbox": [0.0, 0.0, 60.0, 100.0], "score": 0.85},  # IoU = 0.60
            ]
        elif task_id <= 12:
            cands_by_img[101] = [
                {"bbox": [200.0, 200.0, 50.0, 50.0], "score": 0.90},
                {"bbox": [0.0, 0.0, 60.0, 100.0], "score": 0.40},  # IoU = 0.60
            ]
        elif task_id == 13:
            cands_by_img[101] = [
                {"bbox": [200.0, 200.0, 50.0, 50.0], "score": 0.75},  # IoU = 0.0
            ]
        else:
            cands_by_img[101] = []

        if task_id <= 10:
            cands_by_img[102] = [
                {"bbox": [10.0, 10.0, 40.0, 40.0], "score": 0.95},
            ]
        elif task_id <= 13:
            cands_by_img[102] = []

        if task_id <= 13:
            cands_by_img[103] = [
                {"bbox": [20.0, 20.0, 30.0, 30.0], "score": 0.45},
            ]
        else:
            cands_by_img[103] = []

        if task_id <= 7:
            cands_by_img[104] = [
                {"bbox": [30.0, 30.0, 30.0, 30.0], "score": 0.70},
            ]
        else:
            cands_by_img[104] = []

        if task_id <= 3:
            cands_by_img[105] = [
                {"bbox": [50.0, 50.0, 40.0, 40.0], "score": 0.80},
            ]
        if task_id == 14:
            cands_by_img[106] = []

        for img_id in processed_ids:
            for c in cands_by_img[img_id]:
                dets.append(
                    {
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": list(c["bbox"]),
                        "score": c["score"],
                    }
                )

        if task_id == 1:
            shared_candidates_by_image_task1 = copy.deepcopy(cands_by_img)

        payloads[task_id] = {
            "raw_task_data": raw,
            "detections": dets,
            "processed_image_ids": processed_ids,
        }
        candidates_only_payloads[task_id] = {
            "raw_task_data": raw,
            "candidates_by_image": {
                str(img_id): [{"bbox": list(c["bbox"])} for c in cands_by_img[img_id]]
                for img_id in processed_ids
            },
            "processed_image_ids": processed_ids,
        }

    return payloads, candidates_only_payloads, shared_candidates_by_image_task1


class EvaluationPureImportTests(unittest.TestCase):
    def test_evaluation_module_remains_pure_stdlib_at_import_time(self):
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
                "import taskbench.evaluation\n"
                "forbidden = ['torch', 'numpy', 'PIL', 'open_clip', 'ultralytics', 'pycocotools']\n"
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


class DetectorBoxAndOracleEvaluationTests(unittest.TestCase):
    def setUp(self):
        _StrictTrackingCOCO.load_res_calls.clear()

    def test_detector_box_eval_imperfect_iou_recall_conditional_and_empty_task(self):
        payloads, _, _ = _make_rich_14_task_scenario()
        res = evaluate_detector_box_all_tasks(
            payloads,
            threshold=0.5,
            abstain_below=None,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
            diagnostic_smoke_only=True,
        )

        # Strict JSON serialization without NaN/Inf.
        dumped = json.dumps(res, allow_nan=False)
        self.assertIsInstance(json.loads(dumped), dict)

        # Scope tags.
        self.assertEqual(res["eval_mode"], "detector_boxes")
        self.assertTrue(res["diagnostic_smoke_only"])
        self.assertFalse(res["official_test_evaluated"])

        # Task-image pairs vs unique images enrichment on evaluate_all_tasks coverage.
        # Tasks 1..3: 5 imgs (15); Tasks 4..13: 4 imgs (40); Task 14: 4 imgs (4) -> 59 pairs across 6 unique images.
        cov = res["coverage"]
        self.assertEqual(cov["tasks_evaluated"], 14)
        self.assertTrue(cov["all_complete"])
        self.assertEqual(cov["total_expected_images"], 59)
        self.assertEqual(cov["total_processed_images"], 59)
        self.assertEqual(cov["total_task_image_pairs"], 59)
        self.assertEqual(cov["unique_expected_images"], 6)
        self.assertEqual(cov["unique_processed_images"], 6)

        # Imperfect IoU (0.60) passes AP@0.50 but fails AP@0.75, so macro_ap_coco < macro_ap50.
        self.assertGreater(res["macro_ap50"], 0.0)
        self.assertLess(res["macro_ap50"], 1.0)
        self.assertLess(res["macro_ap_coco"], res["macro_ap50"])

        # Task 14 has 0 detections -> create_empty_coco_dt used, loadRes([]) NEVER called.
        self.assertTrue(res["per_task"][14]["coco"]["empty_predictions"])
        self.assertEqual(res["per_task"][14]["coco"]["num_detections"], 0)
        self.assertEqual(res["per_task"][14]["coco"]["ap50"], 0.0)
        self.assertEqual(len(_StrictTrackingCOCO.load_res_calls), 13)

        # Exact pooled selection checks:
        # Positive pairs: img101 (14) + img102 (13) + img105 (3) = 30
        # Candidate available positive pairs: img101 (tasks 1..12 = 12) + img102 (tasks 1..10 = 10) + img105 (3) = 25
        # Hits: img101 (tasks 1..6 = 6) + img102 (10) + img105 (3) = 19
        # Preferred objects: img101 (14*1) + img102 (13*2) + img105 (3*1) = 43
        # Matched preferred objects: img101 (12) + img102 (10*1) + img105 (3) = 25
        # Negative pairs: img103 (14) + img104 (14) + img106 (1) = 29
        # Negative false selections (abstain_below=None): img103 (tasks 1..13 = 13) + img104 (tasks 1..7 = 7) = 20
        # Negative correct abstentions (0 candidates): img103 (task 14 = 1) + img104 (tasks 8..14 = 7) + img106 (1) = 9
        ps = res["pooled_selection"]
        self.assertEqual(ps["pairs"], 59)
        self.assertEqual(ps["positive_pairs"], 30)
        self.assertEqual(ps["candidate_available_pairs"], 25)
        self.assertEqual(ps["hits"], 19)
        self.assertEqual(ps["conditional_hits"], 19)
        self.assertAlmostEqual(ps["preferred_proposal_image_recall"], 25.0 / 30.0)
        self.assertLess(ps["preferred_proposal_image_recall"], 1.0)
        self.assertAlmostEqual(ps["conditional_selection_accuracy"], 19.0 / 25.0)
        self.assertLess(ps["conditional_selection_accuracy"], 1.0)
        self.assertAlmostEqual(ps["top1_success_positive"], 19.0 / 30.0)
        self.assertAlmostEqual(ps["oracle_preferred_instance_recall"], 25.0 / 43.0)
        self.assertEqual(ps["negative_pairs"], 29)
        self.assertEqual(ps["negative_false_selections"], 20)
        self.assertEqual(ps["negative_correct_abstentions"], 9)
        self.assertAlmostEqual(ps["negative_false_selection_rate"], 20.0 / 29.0)

        # Candidate & negative audit checks:
        # Empty-candidate pairs:
        #   img101 (task 14 = 1, pos)
        #   img102 (tasks 11..13 = 3, pos)
        #   img103 (task 14 = 1, neg)
        #   img104 (tasks 8..14 = 7, neg)
        #   img106 (task 14 = 1, neg)
        # Total empty pairs = 13 (4 positive, 9 negative) across 5 unique images {101, 102, 103, 104, 106}!
        # Negative-only pairs: img103 (14) + img106 (1) = 15
        # Annotation-free pairs: img104 (14) = 14
        # Total candidates: img101 (12*2 + 1*1 = 25) + img102 (10) + img103 (13) + img104 (7) + img105 (3) = 58
        audit_p = res["candidate_and_negative_audit"]["pooled"]
        self.assertEqual(audit_p["total_task_image_pairs"], 59)
        self.assertEqual(audit_p["unique_images"], 6)
        self.assertEqual(audit_p["positive_pairs"], 30)
        self.assertEqual(audit_p["negative_pairs"], 29)
        self.assertEqual(audit_p["negative_only_pairs"], 15)
        self.assertEqual(audit_p["annotation_free_pairs"], 14)
        self.assertTrue(audit_p["negative_subtype_available"])
        self.assertEqual(audit_p["empty_candidate_pairs"], 13)
        self.assertEqual(audit_p["empty_candidate_positive_pairs"], 4)
        self.assertEqual(audit_p["empty_candidate_negative_pairs"], 9)
        self.assertEqual(audit_p["empty_candidate_unique_images"], 5)
        self.assertLess(
            audit_p["empty_candidate_unique_images"], audit_p["empty_candidate_pairs"]
        )
        self.assertEqual(audit_p["total_candidates"], 58)
        self.assertAlmostEqual(audit_p["mean_candidates_per_pair"], 58.0 / 59.0)

        # Proposal & selection summary mirrors key metrics cleanly.
        summary = res["proposal_and_selection_summary"]
        self.assertEqual(summary["macro_ap50"], res["macro_ap50"])
        self.assertEqual(summary["unique_images"], 6)
        self.assertEqual(summary["total_task_image_pairs"], 59)
        self.assertEqual(
            summary["preferred_proposal_image_recall"],
            ps["preferred_proposal_image_recall"],
        )
        self.assertEqual(
            summary["conditional_selection_accuracy"],
            ps["conditional_selection_accuracy"],
        )
        self.assertEqual(
            summary["oracle_preferred_instance_recall"],
            ps["oracle_preferred_instance_recall"],
        )
        self.assertEqual(
            summary["top1_success_positive"], ps["top1_success_positive"]
        )
        self.assertEqual(
            summary["negative_false_selection_rate"],
            ps["negative_false_selection_rate"],
        )

    def test_negative_abstention_threshold_reduces_false_selections(self):
        payloads, _, _ = _make_rich_14_task_scenario()
        res_no_abs = evaluate_detector_box_all_tasks(
            payloads,
            threshold=0.5,
            abstain_below=None,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )
        res_abs_05 = evaluate_detector_box_all_tasks(
            payloads,
            threshold=0.5,
            abstain_below=0.5,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )

        # With abstain_below=0.5, img103's 0.45 candidates (tasks 1..13) abstain -> false selections drop from 20 to 7!
        self.assertEqual(
            res_no_abs["pooled_selection"]["negative_false_selections"], 20
        )
        self.assertEqual(
            res_no_abs["pooled_selection"]["negative_correct_abstentions"], 9
        )
        self.assertEqual(
            res_abs_05["pooled_selection"]["negative_false_selections"], 7
        )
        self.assertEqual(
            res_abs_05["pooled_selection"]["negative_correct_abstentions"], 22
        )
        self.assertAlmostEqual(
            res_abs_05["pooled_selection"]["negative_false_selection_rate"], 7.0 / 29.0
        )
        # Abstention must NOT alter proposal recall.
        self.assertEqual(
            res_abs_05["pooled_selection"]["preferred_proposal_image_recall"],
            res_no_abs["pooled_selection"]["preferred_proposal_image_recall"],
        )

    def test_oracle_selection_guarantees_and_ap_ceiling_vs_model(self):
        model_payloads, cand_only_payloads, _ = _make_rich_14_task_scenario()

        model_eval = evaluate_detector_box_all_tasks(
            model_payloads,
            threshold=0.5,
            abstain_below=None,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )

        _StrictTrackingCOCO.load_res_calls.clear()
        oracle_from_cands = evaluate_oracle_selection_all_tasks(
            cand_only_payloads,
            threshold=0.5,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
            diagnostic_smoke_only=True,
        )

        # Strict JSON serialization.
        json.dumps(oracle_from_cands, allow_nan=False)

        # Scope & oracle metadata (diagnostic-reference wording, NOT proven AP upper bound).
        self.assertEqual(
            oracle_from_cands["eval_mode"], "detector_boxes_oracle_selection"
        )
        self.assertTrue(oracle_from_cands["diagnostic_smoke_only"])
        self.assertFalse(oracle_from_cands["official_test_evaluated"])
        rule = oracle_from_cands["oracle_scoring_rule"]
        self.assertEqual(rule["iou_threshold"], 0.5)
        self.assertEqual(rule["abstain_below"], 0.5)
        self.assertEqual(
            rule["ap_interpretation"],
            "diagnostic_reference_not_mathematical_ap_upper_bound",
        )
        self.assertFalse(rule["is_proven_mathematical_ap_upper_bound"])
        self.assertIn("diagnostic reference", rule["ap_diagnostic_note"].lower())
        self.assertIn(
            "not a proven mathematical ap upper bound",
            rule["ap_diagnostic_note"].lower(),
        )
        self.assertIn("global cross-image score ranking", rule["ap_diagnostic_note"].lower())
        self.assertIn(
            "preferred_proposal_image_recall", rule["selection_ceiling_note"]
        )
        self.assertIn("top1_success_positive", rule["selection_ceiling_note"])
        self.assertIn(
            "conditional_selection_accuracy == 1.0", rule["selection_ceiling_note"]
        )
        self.assertIn("top-1 selection ceiling", rule["selection_ceiling_note"].lower())
        self.assertIn("diagnostic reference", rule["description"].lower())

        # Tasks 13 and 14 have ZERO matching candidates -> both hit create_empty_coco_dt (12 loadRes calls).
        self.assertTrue(oracle_from_cands["per_task"][13]["coco"]["empty_predictions"])
        self.assertTrue(oracle_from_cands["per_task"][14]["coco"]["empty_predictions"])
        self.assertEqual(oracle_from_cands["per_task"][13]["coco"]["ap50"], 0.0)
        self.assertEqual(oracle_from_cands["per_task"][14]["coco"]["ap50"], 0.0)
        self.assertEqual(len(_StrictTrackingCOCO.load_res_calls), 12)

        # Mathematical guarantees:
        ops = oracle_from_cands["pooled_selection"]
        self.assertGreater(ops["candidate_available_pairs"], 0)
        self.assertEqual(ops["conditional_selection_accuracy"], 1.0)
        self.assertEqual(
            ops["top1_success_positive"], ops["preferred_proposal_image_recall"]
        )
        self.assertEqual(ops["negative_false_selection_rate"], 0.0)
        self.assertEqual(ops["negative_false_selections"], 0)
        self.assertEqual(ops["negative_correct_abstentions"], ops["negative_pairs"])

        # Proposal recall is invariant between model and oracle on the exact same candidates.
        self.assertEqual(
            ops["preferred_proposal_image_recall"],
            model_eval["pooled_selection"]["preferred_proposal_image_recall"],
        )
        self.assertEqual(
            ops["oracle_preferred_instance_recall"],
            model_eval["pooled_selection"]["oracle_preferred_instance_recall"],
        )
        self.assertEqual(
            oracle_from_cands["candidate_and_negative_audit"],
            model_eval["candidate_and_negative_audit"],
        )

        # Max-IoU oracle AP@0.50 diagnostic reference dominates the imperfect model on this fixture.
        self.assertGreaterEqual(
            oracle_from_cands["macro_ap50"], model_eval["macro_ap50"]
        )
        self.assertGreater(oracle_from_cands["macro_ap50"], model_eval["macro_ap50"])
        for t in range(1, 15):
            self.assertGreaterEqual(
                oracle_from_cands["per_task"][t]["coco"]["ap50"],
                model_eval["per_task"][t]["coco"]["ap50"],
                msg=f"Oracle AP50 must be >= model AP50 on task {t}",
            )

        # Passing model_payloads (with detections) directly to oracle produces IDENTICAL metrics!
        oracle_from_dets = evaluate_oracle_selection_all_tasks(
            model_payloads,
            threshold=0.5,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )
        self.assertEqual(oracle_from_dets, oracle_from_cands)

        # Passing shared superset candidates_by_image (containing extra images from other tasks) also matches!
        superset_payloads = copy.deepcopy(cand_only_payloads)
        superset_payloads[14]["candidates_by_image"]["999999"] = [
            {"bbox": [1.0, 1.0, 10.0, 10.0]}
        ]
        oracle_superset = evaluate_oracle_selection_all_tasks(
            superset_payloads,
            threshold=0.5,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )
        self.assertEqual(oracle_superset, oracle_from_cands)

    def test_score_ties_resolved_deterministically_by_candidate_order(self):
        gt_box = [10.0, 10.0, 50.0, 50.0]
        hit_box = [10.0, 10.0, 50.0, 50.0]
        miss_box = [200.0, 200.0, 50.0, 50.0]

        def _make_tie_payloads(hit_first: bool):
            out = {}
            for t in range(1, 15):
                raw = {
                    "images": [{"id": 1, "file_name": "1.jpg"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": gt_box,
                            "area": 2500.0,
                            "iscrowd": 0,
                        }
                    ],
                }
                pair = (
                    [
                        {"image_id": 1, "category_id": 1, "bbox": hit_box, "score": 0.75},
                        {"image_id": 1, "category_id": 1, "bbox": miss_box, "score": 0.75},
                    ]
                    if hit_first
                    else [
                        {"image_id": 1, "category_id": 1, "bbox": miss_box, "score": 0.75},
                        {"image_id": 1, "category_id": 1, "bbox": hit_box, "score": 0.75},
                    ]
                )
                out[t] = {
                    "raw_task_data": raw,
                    "detections": pair,
                    "processed_image_ids": [1],
                }
            return out

        res_hit_first = evaluate_detector_box_all_tasks(
            _make_tie_payloads(hit_first=True),
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )
        res_miss_first = evaluate_detector_box_all_tasks(
            _make_tie_payloads(hit_first=False),
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )

        self.assertEqual(
            res_hit_first["pooled_selection"]["conditional_selection_accuracy"], 1.0
        )
        self.assertEqual(
            res_miss_first["pooled_selection"]["conditional_selection_accuracy"], 0.0
        )
        # Oracle resolves the tie by true max_iou (1.0 vs 0.0) regardless of order!
        oracle_hit_first = evaluate_oracle_selection_all_tasks(
            _make_tie_payloads(hit_first=True),
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )
        oracle_miss_first = evaluate_oracle_selection_all_tasks(
            _make_tie_payloads(hit_first=False),
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )
        self.assertEqual(
            oracle_hit_first["pooled_selection"]["conditional_selection_accuracy"], 1.0
        )
        self.assertEqual(
            oracle_miss_first["pooled_selection"]["conditional_selection_accuracy"], 1.0
        )

    def test_gt_dict_only_audit_fallback_and_evaluate_all_tasks_unique_counts(self):
        payloads, _, _ = _make_rich_14_task_scenario()

        # Verify evaluate_all_tasks directly returns unique vs task-image pair counts.
        base_res = evaluate_all_tasks(
            payloads,
            coco_cls=_StrictTrackingCOCO,
            cocoeval_cls=_ExactIoUCOCOeval,
        )
        self.assertEqual(base_res["coverage"]["total_task_image_pairs"], 59)
        self.assertEqual(base_res["coverage"]["total_processed_images"], 59)
        self.assertEqual(base_res["coverage"]["unique_expected_images"], 6)
        self.assertEqual(base_res["coverage"]["unique_processed_images"], 6)

        # Strip raw_task_data leaving only gt_dict -> negative subtypes cleanly fall back to None.
        gt_only_payloads = {}
        for t, p in payloads.items():
            gt_only_payloads[t] = {
                "gt_dict": build_gt_coco(p["raw_task_data"]),
                "detections": p["detections"],
                "processed_image_ids": p["processed_image_ids"],
            }
        audit_gt_only = build_candidate_and_negative_audit(gt_only_payloads)
        self.assertEqual(audit_gt_only["pooled"]["negative_pairs"], 29)
        self.assertIsNone(audit_gt_only["pooled"]["negative_only_pairs"])
        self.assertIsNone(audit_gt_only["pooled"]["annotation_free_pairs"])
        self.assertFalse(audit_gt_only["pooled"]["negative_subtype_available"])
        self.assertEqual(audit_gt_only["pooled"]["empty_candidate_pairs"], 13)
        self.assertEqual(audit_gt_only["pooled"]["empty_candidate_unique_images"], 5)
        json.dumps(audit_gt_only, allow_nan=False)

        # If gt_dict has 0 negative pairs, negative_only_pairs & annotation_free_pairs are deterministically 0.
        pos_only_gt_payloads = {}
        for t in range(1, 15):
            gt = build_gt_coco(
                {
                    "images": [{"id": 501, "file_name": "501.jpg"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 501,
                            "category_id": 1,
                            "bbox": [0, 0, 20, 20],
                            "area": 400.0,
                            "iscrowd": 0,
                        }
                    ],
                }
            )
            pos_only_gt_payloads[t] = {
                "gt_dict": gt,
                "detections": [],
                "processed_image_ids": [501],
            }
        audit_pos_only = build_candidate_and_negative_audit(pos_only_gt_payloads)
        self.assertEqual(audit_pos_only["pooled"]["negative_pairs"], 0)
        self.assertEqual(audit_pos_only["pooled"]["negative_only_pairs"], 0)
        self.assertEqual(audit_pos_only["pooled"]["annotation_free_pairs"], 0)
        self.assertTrue(audit_pos_only["pooled"]["negative_subtype_available"])
        self.assertEqual(audit_pos_only["pooled"]["total_task_image_pairs"], 14)
        self.assertEqual(audit_pos_only["pooled"]["unique_images"], 1)
        self.assertEqual(audit_pos_only["pooled"]["empty_candidate_pairs"], 14)
        self.assertEqual(audit_pos_only["pooled"]["empty_candidate_unique_images"], 1)

    def test_validation_guards_reject_malformed_oracle_and_audit_inputs(self):
        _, cand_payloads, _ = _make_rich_14_task_scenario()

        # Invalid IoU thresholds.
        for bad_thr in (0.0, -0.5, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                evaluate_oracle_selection_all_tasks(
                    cand_payloads,
                    threshold=bad_thr,
                    coco_cls=_StrictTrackingCOCO,
                    cocoeval_cls=_ExactIoUCOCOeval,
                )

        # Missing expected image in candidates_by_image.
        missing_img = copy.deepcopy(cand_payloads)
        del missing_img[1]["candidates_by_image"]["104"]
        with self.assertRaises(ValueError):
            evaluate_oracle_selection_all_tasks(
                missing_img,
                coco_cls=_StrictTrackingCOCO,
                cocoeval_cls=_ExactIoUCOCOeval,
            )

        # Duplicate int and str key for the same image_id.
        dup_key = copy.deepcopy(cand_payloads)
        dup_key[1]["candidates_by_image"][101] = []
        with self.assertRaises(ValueError):
            evaluate_oracle_selection_all_tasks(
                dup_key,
                coco_cls=_StrictTrackingCOCO,
                cocoeval_cls=_ExactIoUCOCOeval,
            )

        # Boolean key in candidates_by_image must be rejected.
        bool_key = copy.deepcopy(cand_payloads)
        bool_key[1]["candidates_by_image"][True] = []
        with self.assertRaises(ValueError):
            evaluate_oracle_selection_all_tasks(
                bool_key,
                coco_cls=_StrictTrackingCOCO,
                cocoeval_cls=_ExactIoUCOCOeval,
            )

        # Failed image must propagate coverage failure.
        failed_img = copy.deepcopy(cand_payloads)
        failed_img[2]["failed_images"] = [101]
        with self.assertRaises(ValueError):
            evaluate_oracle_selection_all_tasks(
                failed_img,
                coco_cls=_StrictTrackingCOCO,
                cocoeval_cls=_ExactIoUCOCOeval,
            )

        # Degenerate candidate bbox (w <= 0) must raise ValueError.
        bad_box = copy.deepcopy(cand_payloads)
        bad_box[1]["candidates_by_image"]["101"] = [{"bbox": [0.0, 0.0, 0.0, 10.0]}]
        with self.assertRaises(ValueError):
            evaluate_oracle_selection_all_tasks(
                bad_box,
                coco_cls=_StrictTrackingCOCO,
                cocoeval_cls=_ExactIoUCOCOeval,
            )

        # Missing 14th task must fail.
        incomplete = {t: cand_payloads[t] for t in range(1, 14)}
        with self.assertRaises(ValueError):
            build_candidate_and_negative_audit(incomplete)

    @unittest.skipUnless(
        _HAS_PYCOCOTOOLS,
        "pycocotools is not installed; runs in Kaggle/pycocotools environments",
    )
    def test_real_pycocotools_detector_and_oracle_parity(self):
        model_payloads, cand_only_payloads, _ = _make_rich_14_task_scenario()
        model_eval = evaluate_detector_box_all_tasks(model_payloads, threshold=0.5)
        oracle_eval = evaluate_oracle_selection_all_tasks(
            cand_only_payloads, threshold=0.5
        )
        json.dumps(model_eval, allow_nan=False)
        json.dumps(oracle_eval, allow_nan=False)
        self.assertEqual(
            oracle_eval["pooled_selection"]["conditional_selection_accuracy"], 1.0
        )
        self.assertEqual(
            oracle_eval["pooled_selection"]["top1_success_positive"],
            oracle_eval["pooled_selection"]["preferred_proposal_image_recall"],
        )
        self.assertEqual(
            oracle_eval["pooled_selection"]["negative_false_selection_rate"], 0.0
        )
        self.assertGreaterEqual(oracle_eval["macro_ap50"], model_eval["macro_ap50"])


if __name__ == "__main__":
    unittest.main()

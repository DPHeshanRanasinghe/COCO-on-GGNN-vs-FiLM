"""Real pycocotools COCOeval integration tests for taskbench.evaluation.

Uses actual ``pycocotools.coco.COCO`` and ``pycocotools.cocoeval.COCOeval``
(zero stubs). Skips cleanly when ``pycocotools`` is not installed locally and
runs strictly in Kaggle or any environment with ``pycocotools``.
"""

import json
import unittest

from taskbench.evaluation import build_gt_coco, evaluate_all_tasks, evaluate_task_coco
from taskbench.protocol import selection_metrics

try:
    import pycocotools.coco  # noqa: F401
    import pycocotools.cocoeval  # noqa: F401

    _HAS_PYCOCOTOOLS = True
except ImportError:
    _HAS_PYCOCOTOOLS = False


@unittest.skipUnless(
    _HAS_PYCOCOTOOLS,
    "pycocotools is not installed; run on Kaggle or an environment with "
    "pycocotools for real COCOeval verification",
)
class RealPycocotoolsIntegrationTests(unittest.TestCase):
    def _assert_strict_json_native(self, res):
        dumped = json.dumps(res, allow_nan=False)
        reloaded = json.loads(dumped)
        self.assertIs(type(res["ap50"]), float)
        self.assertIs(type(res["ap_coco"]), float)
        cat_ids = res["coco_eval_params"]["catIds"]
        self.assertTrue(all(type(x) is int for x in cat_ids))
        self.assertEqual(reloaded["coco_eval_params"]["catIds"], cat_ids)

    def _single_box_raw(self):
        return {
            "info": {},
            "images": [
                {
                    "id": 1,
                    "file_name": "img_1.jpg",
                    "width": 640,
                    "height": 480,
                }
            ],
            "annotations": [
                {
                    "id": 101,
                    "image_id": 1,
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": [10.0, 20.0, 40.0, 50.0],
                    "area": 2000.0,
                    "iscrowd": 0,
                }
            ],
        }

    def test_perfect_prediction_scores_one(self):
        gt = build_gt_coco(self._single_box_raw())
        dets = [
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 20.0, 40.0, 50.0],
                "score": 0.95,
            }
        ]
        res = evaluate_task_coco(gt, dets)
        self._assert_strict_json_native(res)
        self.assertFalse(res["empty_predictions"])
        self.assertEqual(res["num_detections"], 1)
        self.assertAlmostEqual(res["ap50"], 1.0, places=6)
        self.assertAlmostEqual(res["ap_coco"], 1.0, places=6)

    def test_wrong_prediction_scores_zero(self):
        gt = build_gt_coco(self._single_box_raw())
        dets = [
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [200.0, 200.0, 40.0, 50.0],
                "score": 0.95,
            }
        ]
        res = evaluate_task_coco(gt, dets)
        self._assert_strict_json_native(res)
        self.assertFalse(res["empty_predictions"])
        self.assertAlmostEqual(res["ap50"], 0.0, places=6)
        self.assertAlmostEqual(res["ap_coco"], 0.0, places=6)

    def test_negative_image_penalizes_false_positive_in_real_cocoeval(self):
        raw = {
            "info": {},
            "images": [
                {"id": 1, "file_name": "pos.jpg", "width": 640, "height": 480},
                {"id": 2, "file_name": "neg.jpg", "width": 640, "height": 480},
            ],
            "annotations": [
                {
                    "id": 101,
                    "image_id": 1,
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": [10.0, 20.0, 40.0, 50.0],
                    "area": 2000.0,
                    "iscrowd": 0,
                },
                {
                    "id": 102,
                    "image_id": 2,
                    "category_id": 0,
                    "COCO_category_id": 2,
                    "bbox": [15.0, 15.0, 30.0, 30.0],
                    "area": 900.0,
                    "iscrowd": 0,
                },
            ],
        }
        gt = build_gt_coco(raw)

        # Zero detections on negative image -> perfect AP50 == 1.0.
        dets_clean = [
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 20.0, 40.0, 50.0],
                "score": 0.90,
            }
        ]
        res_clean = evaluate_task_coco(gt, dets_clean)
        self._assert_strict_json_native(res_clean)
        self.assertAlmostEqual(res_clean["ap50"], 1.0, places=6)

        # High-scoring false positive on negative image (ranked above TP) drops AP50 to ~0.50.
        dets_with_fp = [
            {
                "image_id": 2,
                "category_id": 1,
                "bbox": [15.0, 15.0, 30.0, 30.0],
                "score": 0.99,
            },
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 20.0, 40.0, 50.0],
                "score": 0.90,
            },
        ]
        res_fp = evaluate_task_coco(gt, dets_with_fp)
        self._assert_strict_json_native(res_fp)
        self.assertGreaterEqual(res_fp["ap50"], 0.45)
        self.assertLessEqual(res_fp["ap50"], 0.55)
        self.assertLess(res_fp["ap50"], res_clean["ap50"])

    def test_multiple_preferred_objects_ap_vs_selection_metrics(self):
        box_a = [10.0, 10.0, 40.0, 40.0]
        box_b = [100.0, 100.0, 40.0, 40.0]
        raw = {
            "info": {},
            "images": [
                {"id": 1, "file_name": "multi.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": box_a,
                    "area": 1600.0,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": box_b,
                    "area": 1600.0,
                    "iscrowd": 0,
                },
            ],
        }
        gt = build_gt_coco(raw)

        # Detecting 1 of 2 preferred objects -> ~0.505 COCO AP50, but top-1 == 1.0.
        dets_one = [
            {"image_id": 1, "category_id": 1, "bbox": box_a, "score": 0.90}
        ]
        res_one = evaluate_task_coco(gt, dets_one)
        self._assert_strict_json_native(res_one)
        self.assertGreaterEqual(res_one["ap50"], 0.45)
        self.assertLessEqual(res_one["ap50"], 0.55)

        sel_one = selection_metrics(
            [
                {
                    "task_id": 1,
                    "image_id": 1,
                    "preferred": [box_a, box_b],
                    "candidates": [{"bbox": box_a, "score": 0.90}],
                }
            ]
        )
        self.assertEqual(sel_one["top1_success_positive"], 1.0)
        self.assertEqual(sel_one["oracle_preferred_instance_recall"], 0.5)

        # Detecting both preferred objects -> AP50 == 1.0 and AP_COCO == 1.0.
        dets_both = [
            {"image_id": 1, "category_id": 1, "bbox": box_a, "score": 0.95},
            {"image_id": 1, "category_id": 1, "bbox": box_b, "score": 0.90},
        ]
        res_both = evaluate_task_coco(gt, dets_both)
        self._assert_strict_json_native(res_both)
        self.assertAlmostEqual(res_both["ap50"], 1.0, places=6)
        self.assertAlmostEqual(res_both["ap_coco"], 1.0, places=6)

    def test_empty_predictions_run_cleanly_without_index_error(self):
        gt = build_gt_coco(self._single_box_raw())
        res = evaluate_task_coco(gt, [])
        self._assert_strict_json_native(res)
        self.assertTrue(res["empty_predictions"])
        self.assertEqual(res["num_detections"], 0)
        self.assertEqual(res["num_gt_preferred"], 1)
        self.assertAlmostEqual(res["ap50"], 0.0, places=6)
        self.assertAlmostEqual(res["ap_coco"], 0.0, places=6)

    def test_cvpr2019_string_info_and_nonpreferred_zero_height_box(self):
        raw = {
            "info": "COCO-Tasks Dataset.",
            "images": [
                {
                    "id": 200365,
                    "file_name": "COCO_val2014_000000200365.jpg",
                    "width": 640,
                    "height": 480,
                },
                {
                    "id": 200366,
                    "file_name": "COCO_val2014_000000200366.jpg",
                    "width": 640,
                    "height": 480,
                },
            ],
            "annotations": [
                {
                    "id": 918,
                    "image_id": 200365,
                    "category_id": 0,
                    "COCO_category_id": 58,
                    "bbox": [296.65, 388.33, 1.03, 0.0],
                    "area": 0.0,
                    "iscrowd": 0,
                },
                {
                    "id": 919,
                    "image_id": 200366,
                    "category_id": 1,
                    "COCO_category_id": 1,
                    "bbox": [10.0, 20.0, 40.0, 50.0],
                    "area": 2000.0,
                    "iscrowd": 0,
                },
            ],
        }
        gt = build_gt_coco(raw)
        self.assertEqual(gt["info"], {"description": "COCO-Tasks Dataset."})
        dets = [
            {
                "image_id": 200366,
                "category_id": 1,
                "bbox": [10.0, 20.0, 40.0, 50.0],
                "score": 0.92,
            }
        ]
        res = evaluate_task_coco(gt, dets)
        self._assert_strict_json_native(res)
        self.assertEqual(res["num_images"], 2)
        self.assertEqual(res["num_gt_preferred"], 1)
        self.assertAlmostEqual(res["ap50"], 1.0, places=6)
        self.assertAlmostEqual(res["ap_coco"], 1.0, places=6)

        # Also verify full 14-task evaluate_all_tasks strict JSON round-trip (kept within 6 test methods
        # so 00_kaggle_preflight.ipynb's strict "Ran 6 tests" gate remains compatible).
        payloads = {}
        for task_id in range(1, 15):
            task_dets = (
                [
                    {
                        "image_id": 200366,
                        "category_id": 1,
                        "bbox": [10.0, 20.0, 40.0, 50.0],
                        "score": 0.92,
                    }
                ]
                if task_id != 14
                else []
            )
            payloads[task_id] = {
                "raw_task_data": raw,
                "detections": task_dets,
                "processed_image_ids": [200365, 200366],
            }
        out = evaluate_all_tasks(payloads)
        dumped = json.dumps(out, allow_nan=False)
        reloaded = json.loads(dumped)
        self.assertIs(type(out["macro_ap50"]), float)
        self.assertIs(type(out["macro_ap_coco"]), float)
        self.assertAlmostEqual(out["macro_ap50"], 13.0 / 14.0, places=6)
        for task_id in range(1, 15):
            cat_ids = out["per_task"][task_id]["coco"]["coco_eval_params"]["catIds"]
            self.assertEqual(cat_ids, [1])
            self.assertTrue(all(type(x) is int for x in cat_ids))
            self.assertEqual(
                reloaded["per_task"][str(task_id)]["coco"]["coco_eval_params"]["catIds"],
                [1],
            )


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

from taskbench.protocol import (
    CONTRACT_FIELDS,
    iou_xywh,
    maximum_matches,
    selection_metrics,
    strict_macro_ap50,
    validate_contract,
)
from taskbench.validate_data import grouped_split, validate


class ProtocolTests(unittest.TestCase):
    def test_exact_iou_boundary(self):
        self.assertEqual(iou_xywh([0, 0, 10, 10], [0, 0, 5, 10]), 0.5)
        r = selection_metrics(
            [
                dict(
                    task_id=1,
                    image_id=1,
                    preferred=[[0, 0, 10, 10]],
                    candidates=[dict(bbox=[0, 0, 5, 10], score=1)],
                )
            ]
        )
        self.assertEqual(r["hits"], 1)

    def test_any_equally_preferred_instance(self):
        r = selection_metrics(
            [
                dict(
                    task_id=1,
                    image_id=1,
                    preferred=[[0, 0, 10, 10], [20, 20, 10, 10]],
                    candidates=[dict(bbox=[20, 20, 10, 10], score=0.9)],
                )
            ]
        )
        self.assertEqual(r["top1_success_positive"], 1)
        self.assertEqual(r["oracle_preferred_instance_recall"], 0.5)

    def test_proposal_and_selection_denominators(self):
        r = selection_metrics(
            [
                dict(task_id=1, image_id=1, preferred=[[0, 0, 10, 10]], candidates=[]),
                dict(
                    task_id=1,
                    image_id=2,
                    preferred=[[0, 0, 10, 10]],
                    candidates=[dict(bbox=[0, 0, 10, 10], score=1)],
                ),
                dict(
                    task_id=1,
                    image_id=3,
                    preferred=[],
                    candidates=[dict(bbox=[0, 0, 10, 10], score=1)],
                ),
            ]
        )
        self.assertEqual(r["top1_success_positive"], 0.5)
        self.assertEqual(r["conditional_selection_accuracy"], 1)
        self.assertEqual(r["negative_false_selection_rate"], 1)

    def test_abstention_does_not_change_proposal_recall(self):
        r = selection_metrics(
            [
                dict(
                    task_id=1,
                    image_id=1,
                    preferred=[[0, 0, 10, 10]],
                    candidates=[dict(bbox=[0, 0, 10, 10], score=0.2)],
                )
            ],
            abstain_below=0.5,
        )
        self.assertEqual(r["hits"], 0)
        self.assertEqual(r["preferred_proposal_image_recall"], 1)

    def test_duplicate_proposals_not_double_counted(self):
        self.assertEqual(maximum_matches([[0, 0, 10, 10]] * 3, [[0, 0, 10, 10]]), 1)

    def test_matching_reassigns_greedy_choice(self):
        self.assertEqual(
            maximum_matches(
                [[0, 0, 15, 10], [0, 0, 10, 10]],
                [[0, 0, 10, 10], [5, 0, 10, 10]],
            ),
            2,
        )

    def test_reject_duplicate_records_and_nan(self):
        r = dict(task_id=1, image_id=1, preferred=[], candidates=[])
        with self.assertRaises(ValueError):
            selection_metrics([r, r])
        with self.assertRaises(ValueError):
            iou_xywh([0, 0, float("nan"), 1], [0, 0, 1, 1])

    def test_missing_and_failed_ap_are_not_zero(self):
        with self.assertRaises(ValueError):
            strict_macro_ap50({1: 0.5})
        with self.assertRaises(ValueError):
            strict_macro_ap50({i: None for i in range(1, 15)})
        self.assertEqual(strict_macro_ap50({i: 0.5 for i in range(1, 15)}), 0.5)

    def test_contract_rejects_encoder_and_semantics_drift(self):
        expected = {k: "same" for k in CONTRACT_FIELDS}
        validate_contract(expected, expected)
        for key in ("encoder_model", "score_semantics", "internal_confidence"):
            actual = {**expected, key: "different"}
            with self.assertRaises(ValueError):
                validate_contract(actual, expected)
        with self.assertRaises(ValueError):
            validate_contract({}, expected)

    def test_grouped_split_stable_and_disjoint(self):
        a, b = grouped_split(list(range(100)) * 2)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(a) + len(b), 100)
        self.assertEqual((a, b), grouped_split(reversed(range(100))))

    def test_missing_annotation_and_lfs_fail_fast(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "task_1_train.json").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
            )
            r = validate(d)
            self.assertEqual(r["status"], "failed")
            self.assertEqual(len(r["errors"]), 28)
            self.assertIn("Git-LFS pointer", r["errors"][0])

    def test_validation_retains_negative_and_annotation_free_images(self):
        with tempfile.TemporaryDirectory() as d:
            for split, n in [("train", 3600), ("test", 900)]:
                offset = 0 if split == "train" else 10000
                data = {
                    "images": [
                        {"id": i + offset, "file_name": str(i) + ".jpg"}
                        for i in range(n)
                    ],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": offset,
                            "category_id": 1,
                            "COCO_category_id": 1,
                            "bbox": [0, 0, 1, 1],
                        },
                        {
                            "id": 2,
                            "image_id": offset + 1,
                            "category_id": 0,
                            "COCO_category_id": 1,
                            "bbox": [0, 0, 1, 1],
                        },
                    ],
                }
                for task in range(1, 15):
                    Path(d, f"task_{task}_{split}.json").write_text(json.dumps(data))
            r = validate(d)
            self.assertEqual(r["status"], "passed")
            self.assertEqual(r["tasks"][0]["negative_only_pairs"], 1)
            self.assertEqual(r["tasks"][0]["annotation_free_pairs"], 3598)
            self.assertEqual(r["unique_images"], {"train": 3600, "test": 900})
            manifest = {
                "files": {
                    f"task_{t}_{s}.json": {"size": 1, "sha256": "bad"}
                    for t in range(1, 15)
                    for s in ("train", "test")
                }
            }
            self.assertEqual(
                validate(d, release_manifest=manifest)["status"], "failed"
            )


if __name__ == "__main__":
    unittest.main()

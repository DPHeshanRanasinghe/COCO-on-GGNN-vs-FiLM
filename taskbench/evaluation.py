"""Strict COCO detection evaluation and coverage enforcement for COCO-Tasks.

Pure standard-library at import time. ``pycocotools`` is imported lazily only
when real COCO evaluation is invoked without dependency-injected classes.

Key guarantees:
- All images (positive, negative-only, and annotation-free) are preserved in GT.
- Missing, unexpected, duplicate, or failed images raise ``ValueError``.
- Empty detection lists are handled via ``create_empty_coco_dt`` (never calling
  ``coco_gt.loadRes([])``, which crashes in pycocotools).
- Unexpected errors are NEVER swallowed into ``AP = 0.0``.
"""

from collections import defaultdict
from collections.abc import Mapping
import contextlib
import copy
import io
import math
import sys

from .protocol import checked_box, selection_metrics, strict_macro_ap50


def _normalize_json_key(key):
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(key, np.bool_):
            return bool(key)
        if isinstance(key, np.integer):
            return int(key)
        if isinstance(key, np.floating):
            f = float(key)
            if not math.isfinite(f):
                raise ValueError(f"Non-finite float key is not JSON serializable: {key!r}")
            return f
    if key is None or isinstance(key, (bool, int, str)):
        return key
    if isinstance(key, float):
        if not math.isfinite(key):
            raise ValueError(f"Non-finite float key is not JSON serializable: {key!r}")
        return key
    raise TypeError(f"Mapping key of type {type(key).__name__} is not JSON serializable")


def to_json_native(value):
    """Recursively convert nested containers and NumPy scalars/arrays to native JSON types.

    Does NOT eagerly import ``numpy``; inspects ``sys.modules.get('numpy')`` only when
    NumPy is already loaded. Raises ``ValueError`` on ``NaN``/``Inf`` and ``TypeError``
    on unsupported objects (never falls back to ``str()``).
    """
    if value is None:
        return None
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            f = float(value)
            if not math.isfinite(f):
                raise ValueError(f"Non-finite float is not JSON serializable: {value!r}")
            return f
        if isinstance(value, np.ndarray):
            return to_json_native(value.tolist())
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not JSON serializable: {value!r}")
        return float(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [to_json_native(item) for item in value]
    if isinstance(value, Mapping):
        return {_normalize_json_key(k): to_json_native(v) for k, v in value.items()}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _to_json_list(value):
    if value is None:
        return None
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray):
        normalized = to_json_native(value.tolist())
        if not isinstance(normalized, list):
            raise TypeError("0-d ndarray cannot be converted to a JSON list")
        return normalized
    if isinstance(value, (str, bytes)):
        raise TypeError(f"Object of type {type(value).__name__} is not a JSON list")
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        normalized = to_json_native(value.tolist())
        if not isinstance(normalized, list):
            raise TypeError(f"Object of type {type(value).__name__} is not a JSON list")
        return normalized
    return to_json_native(list(value))


def _checked_finite_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return num


def _checked_nonnegative_box(box):
    """Validate four finite xywh values with non-negative width and height."""
    if isinstance(box, (str, bytes)):
        raise ValueError("bbox must contain four finite xywh values")
    try:
        coords = list(box)
    except TypeError as exc:
        raise ValueError("bbox must contain four finite xywh values") from exc
    if len(coords) != 4:
        raise ValueError("bbox must contain four finite xywh values")
    x, y, w, h = (_checked_finite_number(v, "bbox coordinate") for v in coords)
    if w < 0.0 or h < 0.0:
        raise ValueError("bbox width and height must be non-negative")
    return x, y, w, h


def _parse_task_id(key):
    if isinstance(key, bool):
        raise ValueError(f"invalid task id: {key!r}")
    if isinstance(key, int):
        return key
    if isinstance(key, str):
        stripped = key.strip()
        if stripped.isdigit():
            return int(stripped)
    raise ValueError(f"invalid task id: {key!r}")


def _resolve_coco_classes(coco_cls=None, cocoeval_cls=None):
    if coco_cls is not None and cocoeval_cls is not None:
        return coco_cls, cocoeval_cls
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise ImportError(
            "pycocotools is required for COCO evaluation when coco_cls/cocoeval_cls "
            "are not provided"
        ) from exc
    return coco_cls or COCO, cocoeval_cls or COCOeval


def build_gt_coco(raw_task_data: dict) -> dict:
    """Build a single-class COCO GT dict from raw COCO-Tasks annotation data.

    Preserves ALL images in ``raw_task_data['images']`` (including negative-only
    and annotation-free images), filters preferred annotations
    (``category_id == 1``), validates every bounding box with ``checked_box``,
    and preserves ``ann.get('iscrowd', 0)`` and ``ann['area']``.
    """
    if not isinstance(raw_task_data, Mapping):
        raise ValueError("raw_task_data must be a mapping")
    if "images" not in raw_task_data or "annotations" not in raw_task_data:
        raise ValueError("raw_task_data must contain 'images' and 'annotations'")

    raw_images = raw_task_data["images"]
    raw_anns = raw_task_data["annotations"]

    images = []
    image_ids = set()
    for im in raw_images:
        if "id" not in im:
            raise ValueError("every image record must have an 'id'")
        img_id = im["id"]
        if img_id in image_ids:
            raise ValueError(f"duplicate image id in GT: {img_id}")
        image_ids.add(img_id)
        images.append(dict(im))

    seen_ann_ids = set()
    preferred_anns = []
    for ann in raw_anns:
        if "id" not in ann or "image_id" not in ann or "category_id" not in ann:
            raise ValueError("annotation missing required id/image_id/category_id")
        ann_id = ann["id"]
        if ann_id in seen_ann_ids:
            raise ValueError(f"duplicate annotation id in GT: {ann_id}")
        seen_ann_ids.add(ann_id)

        if ann["image_id"] not in image_ids:
            raise ValueError(f"orphan annotation references unknown image_id: {ann['image_id']}")

        cat_id = ann["category_id"]
        if isinstance(cat_id, bool) or cat_id not in (0, 1):
            raise ValueError(f"invalid category_id in COCO-Tasks annotation: {cat_id!r}")

        if cat_id != 1:
            _checked_nonnegative_box(ann["bbox"])
            continue

        x, y, w, h = checked_box(ann["bbox"])

        iscrowd_raw = ann.get("iscrowd", 0)
        if isinstance(iscrowd_raw, bool) or iscrowd_raw not in (0, 1):
            raise ValueError(f"invalid iscrowd value: {iscrowd_raw!r}")

        if "area" in ann:
            area = _checked_finite_number(ann["area"], "annotation area")
            if area < 0.0:
                raise ValueError("annotation area must be non-negative")
        else:
            area = w * h

        out_ann = {
            "id": ann_id,
            "image_id": ann["image_id"],
            "category_id": 1,
            "bbox": [x, y, w, h],
            "area": area,
            "iscrowd": int(iscrowd_raw),
        }
        if "segmentation" in ann:
            out_ann["segmentation"] = copy.deepcopy(ann["segmentation"])
        preferred_anns.append(out_ann)

    raw_info = raw_task_data.get("info")
    if raw_info is None:
        info = {}
    elif isinstance(raw_info, Mapping):
        info = dict(raw_info)
    else:
        info = {"description": str(raw_info)}

    return {
        "info": info,
        "images": images,
        "annotations": preferred_anns,
        "categories": [{"id": 1, "name": "preferred", "supercategory": "task"}],
    }


def validate_prediction_coverage(
    expected_image_ids,
    processed_image_ids,
    *,
    task_id,
    failed_images=None,
) -> dict:
    """Strictly verify complete, non-duplicate, failure-free image coverage."""
    expected_list = list(expected_image_ids)
    processed_list = list(processed_image_ids)

    if len(set(expected_list)) != len(expected_list):
        raise ValueError(f"task {task_id}: expected_image_ids contains duplicates")
    if len(set(processed_list)) != len(processed_list):
        raise ValueError(f"task {task_id}: processed_image_ids contains duplicates")

    expected_set = set(expected_list)
    processed_set = set(processed_list)
    missing = sorted(expected_set - processed_set)
    unexpected = sorted(processed_set - expected_set)
    failed = sorted(set(failed_images)) if failed_images else []

    problems = []
    if missing:
        problems.append(f"{len(missing)} missing images (e.g. {missing[:5]})")
    if unexpected:
        problems.append(f"{len(unexpected)} unexpected images (e.g. {unexpected[:5]})")
    if failed:
        problems.append(f"{len(failed)} failed images (e.g. {failed[:5]})")
    if problems:
        raise ValueError(
            f"task {task_id} prediction coverage check failed: " + "; ".join(problems)
        )

    return {
        "task_id": task_id,
        "expected_images": len(expected_set),
        "processed_images": len(processed_set),
        "missing_images": [],
        "unexpected_images": [],
        "failed_images": [],
        "complete": True,
    }


def create_empty_coco_dt(coco_gt, *, coco_cls=None):
    """Construct a valid empty COCO detection object without calling loadRes([])."""
    cls = coco_cls or type(coco_gt)
    coco_dt = cls()
    coco_dt.dataset = {
        "images": [dict(im) for im in coco_gt.dataset.get("images", [])],
        "categories": [dict(cat) for cat in coco_gt.dataset.get("categories", [])],
        "annotations": [],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt.createIndex()
    return coco_dt


def _validate_detections(detections, valid_image_ids):
    cleaned = []
    for idx, det in enumerate(detections):
        if not isinstance(det, Mapping):
            raise ValueError(f"detection[{idx}] must be a mapping")
        for req in ("image_id", "category_id", "bbox", "score"):
            if req not in det:
                raise ValueError(f"detection[{idx}] missing required key '{req}'")
        img_id = det["image_id"]
        if img_id not in valid_image_ids:
            raise ValueError(
                f"detection[{idx}] references unknown image_id: {img_id}"
            )
        cat_id = det["category_id"]
        if isinstance(cat_id, bool) or cat_id != 1:
            raise ValueError(
                f"detection[{idx}] must have category_id == 1, got {cat_id!r}"
            )
        x, y, w, h = checked_box(det["bbox"])
        score = _checked_finite_number(det["score"], f"detection[{idx}].score")
        cleaned.append(
            {
                "image_id": img_id,
                "category_id": 1,
                "bbox": [x, y, w, h],
                "score": score,
            }
        )
    return cleaned


def evaluate_task_coco(
    gt_dict: dict,
    detections,
    *,
    coco_cls=None,
    cocoeval_cls=None,
) -> dict:
    """Evaluate COCO detection metrics for a single task.

    Handles ``len(detections) == 0`` as a valid empty prediction via
    ``create_empty_coco_dt`` (never swallowing unexpected exceptions into 0.0).
    """
    if not isinstance(gt_dict, Mapping):
        raise ValueError("gt_dict must be a mapping")
    for req in ("images", "annotations", "categories"):
        if req not in gt_dict:
            raise ValueError(f"gt_dict missing required key '{req}'")

    valid_image_ids = {im["id"] for im in gt_dict["images"]}
    cleaned_detections = _validate_detections(detections, valid_image_ids)
    num_gt_preferred = len(gt_dict["annotations"])
    if num_gt_preferred == 0:
        raise ValueError(
            "gt_dict contains zero preferred annotations; COCO AP is undefined"
        )

    resolved_coco_cls, resolved_cocoeval_cls = _resolve_coco_classes(
        coco_cls=coco_cls, cocoeval_cls=cocoeval_cls
    )

    coco_gt = resolved_coco_cls()
    coco_gt.dataset = copy.deepcopy(dict(gt_dict))
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()

    empty_predictions = len(cleaned_detections) == 0
    if empty_predictions:
        coco_dt = create_empty_coco_dt(coco_gt, coco_cls=resolved_coco_cls)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(cleaned_detections)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_eval = resolved_cocoeval_cls(coco_gt, coco_dt, "bbox")
        coco_eval.params.catIds = [1]
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = getattr(coco_eval, "stats", None)
    if stats is None or len(stats) < 3:
        raise ValueError("COCOeval did not populate at least 3 summary stats")

    ap_coco = _checked_finite_number(stats[0], "ap_coco")
    ap50 = _checked_finite_number(stats[1], "ap50")
    ap75 = _checked_finite_number(stats[2], "ap75")
    for metric_name, val in (("ap_coco", ap_coco), ("ap50", ap50), ("ap75", ap75)):
        if not 0.0 <= val <= 1.0:
            raise ValueError(f"{metric_name} out of valid [0,1] bounds: {val}")

    params = coco_eval.params
    return to_json_native(
        {
            "ap50": ap50,
            "ap_coco": ap_coco,
            "ap75": ap75,
            "empty_predictions": empty_predictions,
            "num_detections": len(cleaned_detections),
            "num_gt_preferred": num_gt_preferred,
            "num_images": len(gt_dict["images"]),
            "coco_eval_params": {
                "iouType": "bbox",
                "catIds": _to_json_list(getattr(params, "catIds", [1])),
                "iouThrs": _to_json_list(getattr(params, "iouThrs", None)),
                "maxDets": _to_json_list(getattr(params, "maxDets", None)),
                "areaRngLbl": _to_json_list(getattr(params, "areaRngLbl", None)),
            },
        }
    )


def _build_selection_records(task_id, gt_dict, detections):
    """Build selection_metrics records from GT (non-crowd preferred) and detections."""
    pref_by_image = defaultdict(list)
    for ann in gt_dict["annotations"]:
        if ann.get("iscrowd", 0) == 0:
            pref_by_image[ann["image_id"]].append(ann["bbox"])

    cands_by_image = defaultdict(list)
    for det in detections:
        cands_by_image[det["image_id"]].append(
            {"bbox": det["bbox"], "score": det["score"]}
        )

    records = []
    for im in gt_dict["images"]:
        img_id = im["id"]
        records.append(
            {
                "task_id": task_id,
                "image_id": img_id,
                "preferred": pref_by_image[img_id],
                "candidates": cands_by_image[img_id],
            }
        )
    return records


def evaluate_all_tasks(
    task_payloads,
    *,
    threshold=0.5,
    abstain_below=None,
    coco_cls=None,
    cocoeval_cls=None,
) -> dict:
    """Strictly evaluate all 14 COCO-Tasks (COCO AP + selection diagnostics).

    ``task_payloads`` must map every task ``1..14`` to a dict containing:
    - ``raw_task_data`` (raw COCO-Tasks dict) OR ``gt_dict`` (from ``build_gt_coco``)
    - ``detections``: list of COCO detection dicts (may be empty ``[]``)
    - ``processed_image_ids``: iterable of all processed image IDs for that task
    - Optional ``failed_images``: iterable of failed image IDs (non-empty raises)
    - Optional ``selection_records``: explicit records for ``selection_metrics``;
      if omitted, constructed automatically from GT non-crowd preferred boxes
      and ``detections`` (preserving candidate order).
    """
    if not isinstance(task_payloads, Mapping):
        raise ValueError("task_payloads must be a mapping for tasks 1..14")

    normalized = {}
    for k, payload in task_payloads.items():
        task_id = _parse_task_id(k)
        if task_id in normalized:
            raise ValueError(f"duplicate task id in task_payloads: {task_id}")
        normalized[task_id] = payload

    if len(task_payloads) != 14 or set(normalized) != set(range(1, 15)):
        missing_tasks = sorted(set(range(1, 15)) - set(normalized))
        extra_tasks = sorted(set(normalized) - set(range(1, 15)))
        raise ValueError(
            f"exactly tasks 1..14 are required (missing={missing_tasks}, extra={extra_tasks})"
        )

    per_task = {}
    ap50_by_task = {}
    ap_coco_by_task = {}
    pooled_records = []

    for task_id in range(1, 15):
        payload = normalized[task_id]
        if not isinstance(payload, Mapping):
            raise ValueError(f"task {task_id} payload must be a mapping")
        if "raw_task_data" in payload:
            gt_dict = build_gt_coco(payload["raw_task_data"])
        elif "gt_dict" in payload:
            gt_dict = payload["gt_dict"]
        else:
            raise ValueError(
                f"task {task_id} payload must include 'raw_task_data' or 'gt_dict'"
            )
        if "detections" not in payload:
            raise ValueError(f"task {task_id} payload missing 'detections'")
        if "processed_image_ids" not in payload:
            raise ValueError(f"task {task_id} payload missing 'processed_image_ids'")

        expected_image_ids = [im["id"] for im in gt_dict["images"]]
        coverage = validate_prediction_coverage(
            expected_image_ids,
            payload["processed_image_ids"],
            task_id=task_id,
            failed_images=payload.get("failed_images"),
        )

        detections = payload["detections"]
        coco_result = evaluate_task_coco(
            gt_dict,
            detections,
            coco_cls=coco_cls,
            cocoeval_cls=cocoeval_cls,
        )

        if "selection_records" in payload and payload["selection_records"] is not None:
            task_records = list(payload["selection_records"])
            record_ids = []
            for rec in task_records:
                if rec.get("task_id") != task_id:
                    raise ValueError(
                        f"task {task_id}: selection record has mismatched task_id {rec.get('task_id')!r}"
                    )
                record_ids.append(rec["image_id"])
            validate_prediction_coverage(
                expected_image_ids,
                record_ids,
                task_id=task_id,
            )
        else:
            task_records = _build_selection_records(task_id, gt_dict, detections)

        sel_result = selection_metrics(
            task_records,
            threshold=threshold,
            abstain_below=abstain_below,
        )
        pooled_records.extend(task_records)

        per_task[task_id] = {
            "coco": coco_result,
            "selection": sel_result,
            "coverage": coverage,
        }
        ap50_by_task[task_id] = coco_result["ap50"]
        ap_coco_by_task[task_id] = coco_result["ap_coco"]

    macro_ap50 = strict_macro_ap50(ap50_by_task)
    macro_ap_coco = strict_macro_ap50(ap_coco_by_task)
    pooled_selection = selection_metrics(
        pooled_records,
        threshold=threshold,
        abstain_below=abstain_below,
    )

    return to_json_native(
        {
            "macro_ap50": macro_ap50,
            "macro_ap_coco": macro_ap_coco,
            "per_task": per_task,
            "pooled_selection": pooled_selection,
            "coverage": {
                "tasks_evaluated": 14,
                "all_complete": True,
                "total_expected_images": sum(
                    per_task[t]["coverage"]["expected_images"] for t in range(1, 15)
                ),
                "total_processed_images": sum(
                    per_task[t]["coverage"]["processed_images"] for t in range(1, 15)
                ),
                "per_task": {t: per_task[t]["coverage"] for t in range(1, 15)},
            },
            "settings": {
                "selection_iou_threshold": threshold,
                "abstain_below": abstain_below,
            },
        }
    )

"""Selection diagnostics alongside (never replacing) official COCO detection AP.

Boxes use COCO xywh throughout. One record is one task-image pair. Only
non-crowd preferred annotations enter these selection diagnostics; COCOeval
must retain its own crowd/ignore semantics for detection AP.
"""

from collections.abc import Mapping
import math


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


def _parse_task_key(key):
    if isinstance(key, bool):
        raise ValueError(f"invalid task id: {key!r}")
    if isinstance(key, int):
        return key
    if isinstance(key, str):
        stripped = key.strip()
        if stripped.isdigit():
            return int(stripped)
    raise ValueError(f"invalid task id: {key!r}")


def checked_box(box):
    """Validate and normalize a COCO xywh bounding box into four finite floats."""
    if isinstance(box, (str, bytes)):
        raise ValueError("bbox must contain four finite xywh values")
    try:
        coords = list(box)
    except TypeError as exc:
        raise ValueError("bbox must contain four finite xywh values") from exc
    if len(coords) != 4:
        raise ValueError("bbox must contain four finite xywh values")
    x, y, w, h = (_checked_finite_number(v, "bbox coordinate") for v in coords)
    if w <= 0 or h <= 0:
        raise ValueError("bbox width and height must be positive")
    return x, y, w, h


def iou_xywh(a, b):
    """Compute intersection-over-union for two COCO xywh bounding boxes."""
    ax, ay, aw, ah = checked_box(a)
    bx, by, bw, bh = checked_box(b)
    inter_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    inter_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = inter_w * inter_h
    if inter == 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    if not math.isfinite(union) or union <= 0.0:
        raise ValueError("bbox area overflow")
    return inter / union


def maximum_matches(candidates, preferred, threshold=0.5):
    """Maximum one-to-one matching: duplicate proposals cannot inflate recall."""
    thr = _checked_finite_number(threshold, "IoU threshold")
    if not 0.0 < thr <= 1.0:
        raise ValueError("IoU threshold must be in (0,1]")
    cand_boxes = [checked_box(box) for box in candidates]
    pref_boxes = [checked_box(gt) for gt in preferred]
    edges = [
        [j for j, gt in enumerate(pref_boxes) if iou_xywh(box, gt) >= thr]
        for box in cand_boxes
    ]
    owner = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(augment(i, set()) for i in range(len(cand_boxes)))


def selection_metrics(records, threshold=0.5, abstain_below=None):
    """Compute selection diagnostics over task-image records.

    Each record: ``task_id``, ``image_id``, ``preferred: [xywh]``,
    ``candidates: [{bbox, score}]``.

    Candidate list order resolves score ties; callers must preserve a stable
    detector candidate order. Missing records are errors at the calling layer,
    not equivalent to images with zero candidates. No metric is named AP here.
    """
    thr = _checked_finite_number(threshold, "IoU threshold")
    if not 0.0 < thr <= 1.0:
        raise ValueError("IoU threshold must be in (0,1]")
    abstain_thr = (
        None
        if abstain_below is None
        else _checked_finite_number(abstain_below, "abstention threshold")
    )

    counts = dict(
        pairs=0,
        positive_pairs=0,
        negative_pairs=0,
        hits=0,
        candidate_available_pairs=0,
        conditional_hits=0,
        preferred_objects=0,
        matched_preferred_objects=0,
        negative_false_selections=0,
        negative_correct_abstentions=0,
    )
    seen = set()
    for r in records:
        key = (r["task_id"], r["image_id"])
        if key in seen:
            raise ValueError(f"duplicate task-image pair: {key}")
        seen.add(key)
        preferred = [checked_box(b) for b in r["preferred"]]
        candidates = r["candidates"]
        boxes = [checked_box(c["bbox"]) for c in candidates]
        scores = [_checked_finite_number(c["score"], "candidate score") for c in candidates]
        best = max(range(len(scores)), key=scores.__getitem__) if scores else None
        if best is not None and abstain_thr is not None and scores[best] < abstain_thr:
            best = None

        counts["pairs"] += 1
        if preferred:
            counts["positive_pairs"] += 1
            counts["preferred_objects"] += len(preferred)
            matched = maximum_matches(boxes, preferred, thr)
            counts["matched_preferred_objects"] += matched
            available = matched > 0
            hit = best is not None and any(
                iou_xywh(boxes[best], gt) >= thr for gt in preferred
            )
            counts["candidate_available_pairs"] += int(available)
            counts["hits"] += int(hit)
            counts["conditional_hits"] += int(hit and available)
        else:
            counts["negative_pairs"] += 1
            counts["negative_false_selections"] += int(best is not None)
            counts["negative_correct_abstentions"] += int(best is None)

    def ratio(a, b):
        return counts[a] / counts[b] if counts[b] else None

    return {
        **counts,
        "top1_success_positive": ratio("hits", "positive_pairs"),
        "preferred_proposal_image_recall": ratio(
            "candidate_available_pairs", "positive_pairs"
        ),
        "conditional_selection_accuracy": ratio(
            "conditional_hits", "candidate_available_pairs"
        ),
        "oracle_preferred_instance_recall": ratio(
            "matched_preferred_objects", "preferred_objects"
        ),
        "negative_false_selection_rate": ratio(
            "negative_false_selections", "negative_pairs"
        ),
    }


def strict_macro_ap50(per_task):
    """Require all 14 successful tasks; exceptions must never become AP=0."""
    if not isinstance(per_task, Mapping):
        raise ValueError("per_task must be a mapping of tasks 1..14")
    values = {}
    for k, v in per_task.items():
        task_id = _parse_task_key(k)
        if task_id in values:
            raise ValueError(f"duplicate task id: {task_id}")
        values[task_id] = v
    if len(per_task) != 14 or set(values) != set(range(1, 15)):
        raise ValueError("exactly tasks 1..14 are required")
    numeric_values = []
    for v in values.values():
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("AP50 must be a successful finite fraction in [0,1]")
        fv = float(v)
        if not math.isfinite(fv) or not 0.0 <= fv <= 1.0:
            raise ValueError("AP50 must be a successful finite fraction in [0,1]")
        numeric_values.append(fv)
    return sum(numeric_values) / 14.0


CONTRACT_FIELDS = (
    "schema_version",
    "head_id",
    "encoder_model",
    "encoder_weights_sha256",
    "preprocessing_id",
    "feature_dim",
    "score_semantics",
    "internal_confidence",
    "dataset_fingerprint",
    "task_prompts_fingerprint",
)


def validate_contract(actual, expected):
    """Use before loading weights. Shape-compatible state_dicts are insufficient.

    This guard is provided for the refactor; legacy training scripts do not yet
    invoke it. A metadata-free historical checkpoint needs explicit migration.
    """
    if not isinstance(actual, Mapping) or not isinstance(expected, Mapping):
        raise ValueError("checkpoint contracts must be mappings")
    for key in CONTRACT_FIELDS:
        if key not in actual or key not in expected:
            raise ValueError(f"checkpoint contract missing or incompatible: {key}")
        actual_val = actual[key]
        expected_val = expected[key]
        if (isinstance(actual_val, bool) != isinstance(expected_val, bool)) or (
            actual_val != expected_val
        ):
            raise ValueError(f"checkpoint contract missing or incompatible: {key}")

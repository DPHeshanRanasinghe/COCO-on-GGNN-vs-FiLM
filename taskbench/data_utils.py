"""Shared pure-stdlib data, bounding-box cropping, split verification, and seeding utilities.

Pure standard-library at import time: ``torch``, ``numpy``, and ``PIL`` are imported
lazily only when invoked.

Hard boundaries:
- Never silently substitutes a whole-image (0, 0, W, H) crop for a degenerate box:
  preferred (``category_id == 1``) degenerate boxes raise ``ValueError``;
  non-preferred (``category_id == 0``) degenerate boxes return ``(None, skip_record)``.
- ``load_verified_grouped_split`` strictly verifies split fingerprint, disjointness,
  and train-only policy.
"""

from collections.abc import Mapping
import json
import math
from pathlib import Path
import random

from .validate_data import compute_split_fingerprint


__all__ = [
    "_checked_finite_box_coords",
    "_clamp_box_xywh",
    "crop_box_xywh",
    "load_verified_grouped_split",
    "_set_deterministic_seeds",
    "set_deterministic_seeds",
]


def _checked_finite_box_coords(bbox):
    if isinstance(bbox, (str, bytes)):
        raise ValueError("bbox must contain four finite xywh values")
    try:
        coords = list(bbox)
    except TypeError as exc:
        raise ValueError("bbox must contain four finite xywh values") from exc
    if len(coords) != 4:
        raise ValueError("bbox must contain four finite xywh values")
    vals = []
    for v in coords:
        if isinstance(v, bool):
            raise ValueError("bbox coordinate must be finite numeric, not bool")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("bbox coordinate must be finite")
        vals.append(fv)
    return tuple(vals)


def _clamp_box_xywh(bbox, img_w: int, img_h: int):
    x, y, w, h = _checked_finite_box_coords(bbox)
    x1 = max(0, min(img_w, math.floor(x)))
    y1 = max(0, min(img_h, math.floor(y)))
    x2 = max(0, min(img_w, math.ceil(x + w)))
    y2 = max(0, min(img_h, math.ceil(y + h)))
    is_degenerate = w <= 0.0 or h <= 0.0 or x2 <= x1 or y2 <= y1
    reason = None
    if is_degenerate:
        reason = (
            "non_positive_bbox_dimensions"
            if (w <= 0.0 or h <= 0.0)
            else "empty_after_image_clamp"
        )
    return (x, y, w, h), (x1, y1, x2, y2), is_degenerate, reason


def crop_box_xywh(
    image_pil,
    bbox,
    *,
    category_id,
    task_id=None,
    image_id=None,
    annotation_id=None,
):
    """Explicit xywh crop helper that NEVER silently substitutes a whole-image crop.

    - Preferred (``category_id == 1``) degenerate boxes raise ``ValueError``.
    - Non-preferred (``category_id == 0``) degenerate boxes return
      ``(None, skip_record_dict)`` for explicit audit logging.
    - Valid boxes return ``(image_pil.crop((x1, y1, x2, y2)), None)``.
    """
    if isinstance(category_id, bool) or category_id not in (0, 1):
        raise ValueError(f"category_id must be 0 or 1, got {category_id!r}")

    img_w, img_h = image_pil.size
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image dimensions: {(img_w, img_h)}")

    (x, y, w, h), (x1, y1, x2, y2), is_degenerate, reason = _clamp_box_xywh(
        bbox, img_w, img_h
    )
    if is_degenerate:
        skip_record = {
            "task_id": task_id,
            "image_id": image_id,
            "annotation_id": annotation_id,
            "category_id": int(category_id),
            "bbox": [x, y, w, h],
            "image_size": [img_w, img_h],
            "clamped_xyxy": [x1, y1, x2, y2],
            "reason": reason,
        }
        if category_id == 1:
            raise ValueError(
                f"Degenerate preferred bbox (will NOT substitute whole image): {skip_record}"
            )
        return None, skip_record

    return image_pil.crop((x1, y1, x2, y2)), None


def load_verified_grouped_split(split_path) -> dict:
    """Load grouped_split_seed42.json and verify fingerprint, disjointness, and train-only policy."""
    p = Path(split_path)
    if not p.is_file():
        raise FileNotFoundError(f"Grouped split file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("Grouped split file must contain a JSON object")

    required = (
        "seed",
        "fraction",
        "dataset_fingerprint",
        "split_fingerprint",
        "train_only_policy",
        "fit_image_ids",
        "dev_image_ids",
    )
    for key in required:
        if key not in data:
            raise ValueError(f"Grouped split missing required key: {key}")

    fit_ids = list(data["fit_image_ids"])
    dev_ids = list(data["dev_image_ids"])
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError("fit_image_ids contains duplicate IDs")
    if len(set(dev_ids)) != len(dev_ids):
        raise ValueError("dev_image_ids contains duplicate IDs")
    if not fit_ids or not dev_ids:
        raise ValueError("fit_image_ids and dev_image_ids must be non-empty")

    fit_set = set(fit_ids)
    dev_set = set(dev_ids)
    if fit_set & dev_set:
        raise ValueError("fit_image_ids and dev_image_ids are not disjoint")

    expected_fp = compute_split_fingerprint(fit_ids, dev_ids)
    if data["split_fingerprint"] != expected_fp:
        raise ValueError(
            f"split_fingerprint mismatch: expected {expected_fp}, found {data['split_fingerprint']}"
        )

    policy = data["train_only_policy"]
    if not isinstance(policy, Mapping):
        raise ValueError("train_only_policy must be a mapping")
    if policy.get("drawn_from") != "official_train_only":
        raise ValueError(
            f"train_only_policy.drawn_from must be 'official_train_only', got {policy.get('drawn_from')!r}"
        )
    if policy.get("official_test_excluded") is not True:
        raise ValueError("train_only_policy.official_test_excluded must be True")
    if policy.get("fit_dev_disjoint", True) is not True:
        raise ValueError("train_only_policy.fit_dev_disjoint must be True")
    if policy.get("test_overlap_count", 0) != 0:
        raise ValueError("train_only_policy.test_overlap_count must be 0")

    return dict(data)


def _set_deterministic_seeds(seed: int):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_deterministic_seeds = _set_deterministic_seeds

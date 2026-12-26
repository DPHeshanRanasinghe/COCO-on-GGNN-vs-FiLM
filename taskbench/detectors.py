"""Pinned YOLOv8n detector adapter and bounded smoke-dev candidate cache.

Pure standard-library at import time: ``ultralytics``, ``torch``, ``torchvision``,
``PIL``, and ``numpy`` are imported lazily only when detector inference or image
reading is invoked.

Hard boundaries:
- Explicit 80-class YOLO index (0..79) -> original COCO category ID (1..90)
  mapping excluding the 10 unused COCO category IDs.
- Clamps detector boxes to [0, img_w] x [0, img_h] and skips+logs degenerate
  boxes; NEVER silently substitutes a whole-image crop.
- Common candidate cache is restricted strictly to the saved smoke-dev subset
  (default 32 images, hard anti-full-data guard) and resolves filenames strictly
  from ``task_{1..14}_train.json`` (never opens ``task_*_test.json``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Optional

from .config import TASK_NUMBERS
from .evaluation import to_json_native
from .manifest import _detect_package_version, sha256_file
from .protocol import checked_box
from .data_utils import load_verified_grouped_split
from .validate_data import compute_split_fingerprint


CANDIDATE_CACHE_SCHEMA_VERSION = "1.0"
SMOKE_DEV_SCOPE = "smoke_dev_32_images_only"
DEFAULT_SMOKE_DEV_COUNT = 32
HARD_MAX_SMOKE_DEV_IMAGES = 64
CANDIDATE_ORDERING_RULE = (
    "sort_by(-score, round(x, 6), round(y, 6), round(w, 6), round(h, 6), "
    "yolo_class_id, coco_category_id)"
)

# Official MS COCO 80-class category table in canonical YOLO 0..79 order.
_COCO_80_CLASSES: tuple[tuple[int, str], ...] = (
    (1, "person"),
    (2, "bicycle"),
    (3, "car"),
    (4, "motorcycle"),
    (5, "airplane"),
    (6, "bus"),
    (7, "train"),
    (8, "truck"),
    (9, "boat"),
    (10, "traffic light"),
    (11, "fire hydrant"),
    (13, "stop sign"),
    (14, "parking meter"),
    (15, "bench"),
    (16, "bird"),
    (17, "cat"),
    (18, "dog"),
    (19, "horse"),
    (20, "sheep"),
    (21, "cow"),
    (22, "elephant"),
    (23, "bear"),
    (24, "zebra"),
    (25, "giraffe"),
    (27, "backpack"),
    (28, "umbrella"),
    (31, "handbag"),
    (32, "tie"),
    (33, "suitcase"),
    (34, "frisbee"),
    (35, "skis"),
    (36, "snowboard"),
    (37, "sports ball"),
    (38, "kite"),
    (39, "baseball bat"),
    (40, "baseball glove"),
    (41, "skateboard"),
    (42, "surfboard"),
    (43, "tennis racket"),
    (44, "bottle"),
    (46, "wine glass"),
    (47, "cup"),
    (48, "fork"),
    (49, "knife"),
    (50, "spoon"),
    (51, "bowl"),
    (52, "banana"),
    (53, "apple"),
    (54, "sandwich"),
    (55, "orange"),
    (56, "broccoli"),
    (57, "carrot"),
    (58, "hot dog"),
    (59, "pizza"),
    (60, "donut"),
    (61, "cake"),
    (62, "chair"),
    (63, "couch"),
    (64, "potted plant"),
    (65, "bed"),
    (67, "dining table"),
    (70, "toilet"),
    (72, "tv"),
    (73, "laptop"),
    (74, "mouse"),
    (75, "remote"),
    (76, "keyboard"),
    (77, "cell phone"),
    (78, "microwave"),
    (79, "oven"),
    (80, "toaster"),
    (81, "sink"),
    (82, "refrigerator"),
    (84, "book"),
    (85, "clock"),
    (86, "vase"),
    (87, "scissors"),
    (88, "teddy bear"),
    (89, "hair drier"),
    (90, "toothbrush"),
)

UNUSED_COCO_CATEGORY_IDS: frozenset[int] = frozenset(
    {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
)
YOLO_CLASS_TO_COCO_CATEGORY_ID: tuple[int, ...] = tuple(
    cid for cid, _ in _COCO_80_CLASSES
)
YOLO_CLASS_NAMES: tuple[str, ...] = tuple(name for _, name in _COCO_80_CLASSES)
COCO_CATEGORY_ID_TO_YOLO_CLASS: dict[int, int] = {
    cid: idx for idx, (cid, _) in enumerate(_COCO_80_CLASSES)
}
COCO_CATEGORY_ID_TO_NAME: dict[int, str] = {
    cid: name for cid, name in _COCO_80_CLASSES
}


def _checked_int(value: Any, name: str) -> int:
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(value, np.bool_):
            raise ValueError(f"{name} must be an integer, not bool")
        if isinstance(value, np.integer):
            return int(value)
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    if isinstance(value, int):
        return int(value)
    raise ValueError(f"{name} must be an integer, got {type(value).__name__}: {value!r}")


def _checked_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


def _checked_sha256_hex(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a 64-character hex string")
    cleaned = value.strip().lower()
    if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ValueError(f"{name} must be a 64-character hex SHA256 digest, got {value!r}")
    return cleaned


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant is forbidden: {token!r}")


def map_yolo_class_to_coco_category_id(yolo_idx: int) -> int:
    """Map a 0-based YOLO COCO class index (0..79) to original COCO category ID (1..90)."""
    idx = _checked_int(yolo_idx, "yolo_idx")
    if not (0 <= idx < len(YOLO_CLASS_TO_COCO_CATEGORY_ID)):
        raise ValueError(
            f"yolo_idx out of valid range [0, {len(YOLO_CLASS_TO_COCO_CATEGORY_ID) - 1}]: {idx}"
        )
    return YOLO_CLASS_TO_COCO_CATEGORY_ID[idx]


def coco_category_mapping_fingerprint() -> str:
    """Return a deterministic SHA256 hex digest of the complete 80-class YOLO->COCO mapping."""
    payload = {
        "mapping": [
            {
                "yolo_class_id": idx,
                "coco_category_id": cid,
                "class_name": name,
            }
            for idx, (cid, name) in enumerate(_COCO_80_CLASSES)
        ],
        "unused_coco_category_ids": sorted(UNUSED_COCO_CATEGORY_IDS),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _candidate_sort_key(cand: Mapping[str, Any]) -> tuple[Any, ...]:
    x, y, w, h = cand["bbox"]
    return (
        -float(cand["score"]),
        round(float(x), 6),
        round(float(y), 6),
        round(float(w), 6),
        round(float(h), 6),
        int(cand["yolo_class_id"]),
        int(cand["coco_category_id"]),
    )


def _to_python_list(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        out = value.tolist()
        if not isinstance(out, list):
            raise ValueError("Expected sequence/array value, got scalar")
        return out
    if isinstance(value, (str, bytes)):
        raise ValueError(f"Expected sequence, got {type(value).__name__}")
    return list(value)


def _coerce_strict_yolo_class_id(raw_cls: Any) -> int:
    if isinstance(raw_cls, bool):
        raise ValueError("yolo_class_id must be an integer in [0, 79], not bool")
    if isinstance(raw_cls, int):
        idx = int(raw_cls)
    elif isinstance(raw_cls, float):
        if not math.isfinite(raw_cls) or raw_cls != math.floor(raw_cls):
            raise ValueError(f"yolo_class_id must be an integral value, got {raw_cls!r}")
        idx = int(raw_cls)
    else:
        raise ValueError(
            f"yolo_class_id must be an integer in [0, 79], got {type(raw_cls).__name__}: {raw_cls!r}"
        )
    map_yolo_class_to_coco_category_id(idx)
    return idx


def normalize_and_sort_candidates(
    raw_detections: Sequence[Any],
    *,
    image_width: int,
    image_height: int,
    image_id: Any = None,
    box_format: str = "xyxy",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Clamp raw detector boxes to [0, W] x [0, H], skip+log degenerate boxes, and sort deterministically.

    NEVER silently substitutes a whole-image (0, 0, W, H) crop for a degenerate box.
    """
    img_w = _checked_int(image_width, "image_width")
    img_h = _checked_int(image_height, "image_height")
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"image dimensions must be positive, got ({img_w}, {img_h})")
    if box_format not in ("xyxy", "xywh"):
        raise ValueError(f"box_format must be 'xyxy' or 'xywh', got {box_format!r}")

    normalized: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for det_idx, raw in enumerate(raw_detections):
        if isinstance(raw, Mapping):
            if "bbox" not in raw or "score" not in raw or "yolo_class_id" not in raw:
                raise ValueError(
                    f"raw detection[{det_idx}] must contain 'bbox', 'score', and 'yolo_class_id'"
                )
            raw_bbox = raw["bbox"]
            raw_score = raw["score"]
            raw_cls = raw["yolo_class_id"]
        elif isinstance(raw, (tuple, list)) and len(raw) == 3:
            raw_bbox, raw_score, raw_cls = raw
        else:
            raise ValueError(
                f"raw detection[{det_idx}] must be a mapping or (bbox, score, yolo_class_id) triple"
            )

        if isinstance(raw_bbox, (str, bytes)):
            raise ValueError(f"raw detection[{det_idx}].bbox must have 4 numeric values")
        coords_raw = list(raw_bbox)
        if len(coords_raw) != 4:
            raise ValueError(
                f"raw detection[{det_idx}].bbox must have 4 numeric values, got {len(coords_raw)}"
            )
        c0, c1, c2, c3 = (
            _checked_finite_float(v, f"raw detection[{det_idx}].bbox") for v in coords_raw
        )
        score = _checked_finite_float(raw_score, f"raw detection[{det_idx}].score")
        yolo_cls = _coerce_strict_yolo_class_id(raw_cls)
        coco_cat_id = map_yolo_class_to_coco_category_id(yolo_cls)
        class_name = YOLO_CLASS_NAMES[yolo_cls]

        if box_format == "xyxy":
            x1, y1, x2, y2 = c0, c1, c2, c3
            raw_non_positive = x2 <= x1 or y2 <= y1
        else:
            x1, y1, x2, y2 = c0, c1, c0 + c2, c1 + c3
            raw_non_positive = c2 <= 0.0 or c3 <= 0.0

        cx1 = min(max(x1, 0.0), float(img_w))
        cy1 = min(max(y1, 0.0), float(img_h))
        cx2 = min(max(x2, 0.0), float(img_w))
        cy2 = min(max(y2, 0.0), float(img_h))
        cw = cx2 - cx1
        ch = cy2 - cy1

        if raw_non_positive or cw <= 0.0 or ch <= 0.0:
            reason = (
                "non_positive_raw_box_dimensions"
                if raw_non_positive
                else "empty_after_image_clamp"
            )
            skipped.append(
                {
                    "image_id": image_id,
                    "raw_bbox": [c0, c1, c2, c3],
                    "box_format": box_format,
                    "clamped_xywh": [cx1, cy1, cw, ch],
                    "image_size": [img_w, img_h],
                    "score": score,
                    "yolo_class_id": yolo_cls,
                    "coco_category_id": coco_cat_id,
                    "class_name": class_name,
                    "reason": reason,
                }
            )
            continue

        bx, by, bw, bh = checked_box([cx1, cy1, cw, ch])
        normalized.append(
            {
                "candidate_index": -1,
                "bbox": [bx, by, bw, bh],
                "score": score,
                "yolo_class_id": yolo_cls,
                "coco_category_id": coco_cat_id,
                "class_name": class_name,
            }
        )

    normalized.sort(key=_candidate_sort_key)
    for idx, cand in enumerate(normalized):
        cand["candidate_index"] = idx

    return normalized, skipped


@dataclass
class DetectorConfig:
    """Explicit pinned detector configuration for reproducible candidate extraction."""

    detector_id: str = "yolov8n"
    weights_name: str = "yolov8n.pt"
    conf: float = 0.2
    iou: float = 0.7
    imgsz: int = 640
    max_det: int = 300
    agnostic_nms: bool = False
    half: bool = False
    classes: Optional[tuple[int, ...]] = None
    device: Optional[str] = None
    expected_weights_sha256: Optional[str] = None
    expected_ultralytics_version: Optional[str] = None

    def __post_init__(self) -> None:
        if self.classes is not None:
            if isinstance(self.classes, (str, bytes)):
                raise ValueError("classes must be None or a sequence of YOLO class IDs (0..79)")
            self.classes = tuple(_checked_int(c, "classes entry") for c in self.classes)
        if self.expected_weights_sha256 is not None:
            self.expected_weights_sha256 = _checked_sha256_hex(
                self.expected_weights_sha256, "expected_weights_sha256"
            )
        if self.expected_ultralytics_version is not None:
            if (
                not isinstance(self.expected_ultralytics_version, str)
                or not self.expected_ultralytics_version.strip()
            ):
                raise ValueError("expected_ultralytics_version must be a non-empty string or None")
            self.expected_ultralytics_version = self.expected_ultralytics_version.strip()
        if self.device is not None:
            if not isinstance(self.device, str) or not self.device.strip():
                raise ValueError("device must be a non-empty string or None")
            self.device = self.device.strip()
        self.validate()

    def validate(self) -> None:
        for field_name in ("detector_id", "weights_name"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

        conf_val = _checked_finite_float(self.conf, "conf")
        if not (0.0 <= conf_val <= 1.0):
            raise ValueError(f"conf must be in [0.0, 1.0], got {self.conf!r}")
        self.conf = conf_val

        iou_val = _checked_finite_float(self.iou, "iou")
        if not (0.0 < iou_val <= 1.0):
            raise ValueError(f"iou must be in (0.0, 1.0], got {self.iou!r}")
        self.iou = iou_val

        imgsz_val = _checked_int(self.imgsz, "imgsz")
        if imgsz_val <= 0:
            raise ValueError(f"imgsz must be positive, got {self.imgsz!r}")
        self.imgsz = imgsz_val

        max_det_val = _checked_int(self.max_det, "max_det")
        if max_det_val <= 0:
            raise ValueError(f"max_det must be positive, got {self.max_det!r}")
        self.max_det = max_det_val

        if not isinstance(self.agnostic_nms, bool):
            raise ValueError(f"agnostic_nms must be bool, got {self.agnostic_nms!r}")
        if not isinstance(self.half, bool):
            raise ValueError(f"half must be bool, got {self.half!r}")

        if self.classes is not None:
            if len(self.classes) == 0:
                raise ValueError("classes must be None or a non-empty sequence")
            seen = set()
            for c in self.classes:
                map_yolo_class_to_coco_category_id(c)
                if c in seen:
                    raise ValueError(f"duplicate YOLO class ID in classes: {c}")
                seen.add(c)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        if raw["classes"] is not None:
            raw["classes"] = list(raw["classes"])
        return to_json_native(raw)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DetectorConfig":
        if not isinstance(data, Mapping):
            raise ValueError("DetectorConfig data must be a mapping")
        allowed = set(cls.__dataclass_fields__.keys())
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown DetectorConfig fields: {sorted(unknown)}")
        return cls(**dict(data))


def _verify_yolo_model_names(names: Any) -> None:
    if names is None:
        return
    if isinstance(names, Mapping):
        if len(names) != len(YOLO_CLASS_NAMES):
            raise ValueError(
                f"YOLO model reports {len(names)} classes, expected {len(YOLO_CLASS_NAMES)}"
            )
        for idx, expected_name in enumerate(YOLO_CLASS_NAMES):
            actual = names.get(idx, names.get(str(idx)))
            if actual != expected_name:
                raise ValueError(
                    f"YOLO class {idx} name mismatch: expected {expected_name!r}, got {actual!r}"
                )
    elif isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        if len(names) != len(YOLO_CLASS_NAMES):
            raise ValueError(
                f"YOLO model reports {len(names)} classes, expected {len(YOLO_CLASS_NAMES)}"
            )
        for idx, expected_name in enumerate(YOLO_CLASS_NAMES):
            if names[idx] != expected_name:
                raise ValueError(
                    f"YOLO class {idx} name mismatch: expected {expected_name!r}, got {names[idx]!r}"
                )


_UNAVAILABLE_VERSIONS = frozenset(
    {
        "",
        "not_installed",
        "installed_version_unknown",
        "installed_import_error",
        "unknown",
    }
)


def _is_dir_writable(path: str | Path) -> bool:
    try:
        p = Path(path).resolve()
        if not p.is_dir():
            return False
        with tempfile.NamedTemporaryFile(dir=p, prefix=".tb_write_probe_", delete=True):
            return True
    except OSError:
        return False


def _ensure_writable_dir(path: str | Path, label: str) -> Path:
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError(f"{label} must be a non-empty directory path")
    p = Path(path).resolve()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PermissionError(f"{label} could not be created or is not writable: {p}") from exc
    if not p.is_dir():
        raise ValueError(f"{label} is not a directory: {p}")
    try:
        with tempfile.NamedTemporaryFile(dir=p, prefix=".tb_write_probe_", delete=True):
            pass
    except OSError as exc:
        raise PermissionError(f"{label} is not writable: {p}") from exc
    return p


def _configure_ultralytics_runtime_env(runtime_dir: str | Path) -> tuple[Path, Path]:
    """Ensure writable runtime_dir/ultralytics_config and configure env vars before importing ultralytics."""
    resolved_runtime = _ensure_writable_dir(runtime_dir, "runtime_dir")
    config_dir = _ensure_writable_dir(
        resolved_runtime / "ultralytics_config", "ultralytics_config_dir"
    )
    for env_var in ("YOLO_CONFIG_DIR", "ULTRALYTICS_CONFIG_DIR"):
        existing = os.environ.get(env_var, "").strip()
        if not existing or not _is_dir_writable(existing):
            os.environ[env_var] = str(config_dir)
    return resolved_runtime, config_dir


def _resolve_target_weights_path(
    *,
    weights_name: str,
    weights_path: Optional[str | Path],
    weights_dir: Optional[str | Path],
) -> tuple[str, Optional[Path], Optional[Path]]:
    """Resolve the explicit weights target passed to YOLO(...) without writing to a read-only cwd."""
    resolved_weights_dir: Optional[Path] = None
    if weights_dir is not None:
        resolved_weights_dir = _ensure_writable_dir(weights_dir, "weights_dir")

    if weights_path is not None:
        if not isinstance(weights_path, (str, Path)) or not str(weights_path).strip():
            raise ValueError("weights_path must be a non-empty path or None")
        wp = Path(weights_path)
        if wp.is_absolute():
            target = wp.resolve()
            if not target.is_file() and not _is_dir_writable(target.parent):
                raise PermissionError(
                    f"weights_path does not exist and parent directory is not writable: {target}"
                )
            return str(target), target, resolved_weights_dir

        if resolved_weights_dir is not None:
            target = (resolved_weights_dir / wp).resolve()
            if not target.is_relative_to(resolved_weights_dir):
                raise ValueError(
                    f"Relative weights_path {str(wp)!r} escapes weights_dir {resolved_weights_dir}"
                )
            _ensure_writable_dir(target.parent, "weights_dir")
            return str(target), target, resolved_weights_dir

        if wp.is_file():
            target = wp.resolve()
            return str(target), target, None

        cwd = Path.cwd()
        if not _is_dir_writable(cwd):
            raise PermissionError(
                f"Cannot download relative weights_path {str(wp)!r} into read-only working "
                f"directory {cwd}; pass a writable weights_dir or existing weights_path."
            )
        target = (cwd / wp).resolve()
        return str(target), target, None

    if resolved_weights_dir is not None:
        target = (resolved_weights_dir / Path(weights_name).name).resolve()
        return str(target), target, resolved_weights_dir

    default_path = Path(weights_name)
    if default_path.is_file():
        target = default_path.resolve()
        return str(target), target, None

    cwd = Path.cwd()
    if not _is_dir_writable(cwd):
        raise PermissionError(
            f"Cannot download detector weights {weights_name!r} into read-only working "
            f"directory {cwd}; pass a writable weights_dir or existing weights_path."
        )
    return weights_name, (cwd / default_path).resolve(), None


def _resolve_weights_file(
    model: Any,
    weights_path: Optional[str | Path],
    weights_name: str,
    *,
    weights_dir: Optional[Path] = None,
) -> Path:
    candidates: list[Any] = []
    if weights_path is not None:
        candidates.append(weights_path)
    if weights_dir is not None:
        candidates.append(weights_dir / Path(weights_name).name)
    for attr in ("ckpt_path", "model_name"):
        val = getattr(model, attr, None)
        if isinstance(val, (str, Path)) and str(val).strip():
            candidates.append(val)
    inner_model = getattr(model, "model", None)
    inner_pt = getattr(inner_model, "pt_path", None) if inner_model is not None else None
    if isinstance(inner_pt, (str, Path)) and str(inner_pt).strip():
        candidates.append(inner_pt)
    overrides = getattr(model, "overrides", None)
    if isinstance(overrides, Mapping):
        ov_model = overrides.get("model")
        if isinstance(ov_model, (str, Path)) and str(ov_model).strip():
            candidates.append(ov_model)
    candidates.append(weights_name)
    ultralytics_mod = sys.modules.get("ultralytics")
    if ultralytics_mod is not None:
        utils_mod = getattr(ultralytics_mod, "utils", None)
        settings = getattr(utils_mod, "SETTINGS", None) if utils_mod is not None else None
        if isinstance(settings, Mapping) and settings.get("weights_dir"):
            candidates.append(Path(settings["weights_dir"]) / Path(weights_name).name)

    for raw in candidates:
        p = Path(raw)
        if p.is_file():
            return p.resolve()

    raise FileNotFoundError(
        f"Unable to resolve detector weights file on disk for {weights_name!r} "
        f"(checked {[str(c) for c in candidates]})"
    )


def _check_expected_ultralytics_version(
    *,
    expected_version: Optional[str],
    detected_version: Optional[str],
    module_version: Optional[str] = None,
    dist_version: Optional[str] = None,
) -> bool:
    if expected_version is None:
        return False
    if detected_version is None or detected_version.strip() in _UNAVAILABLE_VERSIONS:
        raise ValueError(
            f"Cannot verify expected_ultralytics_version={expected_version!r}: "
            f"installed ultralytics version is unavailable ({detected_version!r})"
        )
    if detected_version.strip() != expected_version:
        raise ValueError(
            f"ultralytics version mismatch: expected {expected_version!r}, "
            f"found {detected_version!r}"
        )
    if module_version is not None and module_version.strip() != expected_version:
        raise ValueError(
            f"ultralytics.__version__ mismatch: expected {expected_version!r}, "
            f"found {module_version!r}"
        )
    if dist_version is not None and dist_version.strip() != expected_version:
        raise ValueError(
            f"ultralytics package metadata version mismatch: expected {expected_version!r}, "
            f"found {dist_version!r}"
        )
    return True


class YOLOv8nDetectorAdapter:
    """Pinned Ultralytics YOLOv8n detector adapter with full dependency & weight provenance.

    Lazily imports ``torch`` and ``ultralytics`` only inside ``__init__``.
    """

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        *,
        weights_path: Optional[str | Path] = None,
        weights_dir: Optional[str | Path] = None,
        runtime_dir: Optional[str | Path] = None,
        yolo_cls: Any = None,
        ultralytics_version: Optional[str] = None,
    ) -> None:
        cfg = config if config is not None else DetectorConfig()
        if not isinstance(cfg, DetectorConfig):
            raise ValueError("config must be a DetectorConfig instance")
        cfg.validate()

        resolved_runtime_dir: Optional[Path] = None
        ultralytics_config_dir: Optional[Path] = None
        if runtime_dir is not None:
            resolved_runtime_dir, ultralytics_config_dir = _configure_ultralytics_runtime_env(
                runtime_dir
            )

        model_source, target_weights_path, resolved_weights_dir = _resolve_target_weights_path(
            weights_name=cfg.weights_name,
            weights_path=weights_path,
            weights_dir=weights_dir,
        )

        module_ver: Optional[str] = None
        dist_ver: Optional[str] = None
        try:
            dist_ver = importlib.metadata.version("ultralytics")
        except importlib.metadata.PackageNotFoundError:
            dist_ver = None

        if yolo_cls is None:
            try:
                import ultralytics
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for YOLOv8nDetectorAdapter. "
                    "Install a pinned `ultralytics` release using a torch constraints "
                    "file so preinstalled CUDA PyTorch is not overwritten."
                ) from exc
            resolved_yolo_cls = YOLO
            raw_mod_ver = getattr(ultralytics, "__version__", None)
            module_ver = str(raw_mod_ver).strip() if raw_mod_ver is not None else None
            if ultralytics_version is not None:
                detected_ultralytics_version = str(ultralytics_version).strip()
            else:
                detected_ultralytics_version = (
                    module_ver
                    or dist_ver
                    or _detect_package_version("ultralytics", ("ultralytics",))
                )
        else:
            resolved_yolo_cls = yolo_cls
            if ultralytics_version is not None:
                detected_ultralytics_version = str(ultralytics_version).strip()
                # Do not fail injected mock version against host dist metadata.
                dist_ver = None
            else:
                detected_ultralytics_version = (
                    dist_ver or _detect_package_version("ultralytics", ("ultralytics",))
                )

        ultralytics_version_pin_verified = _check_expected_ultralytics_version(
            expected_version=cfg.expected_ultralytics_version,
            detected_version=detected_ultralytics_version,
            module_version=module_ver if ultralytics_version is None else None,
            dist_version=dist_ver if ultralytics_version is None else None,
        )

        torch_version = _detect_package_version("torch", ("torch",))
        torchvision_version = _detect_package_version("torchvision", ("torchvision",))

        if cfg.device is not None:
            resolved_device = cfg.device
            if resolved_device.startswith("cuda"):
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        f"Requested CUDA device {resolved_device!r} is not available"
                    )
        else:
            if torch_version != "not_installed":
                import torch

                resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                resolved_device = "cpu"

        model = resolved_yolo_cls(model_source)
        _verify_yolo_model_names(getattr(model, "names", None))

        resolved_weights = _resolve_weights_file(
            model,
            target_weights_path,
            cfg.weights_name,
            weights_dir=resolved_weights_dir,
        )
        weights_size = resolved_weights.stat().st_size
        weights_sha = sha256_file(resolved_weights)

        weights_pin_verified = False
        if cfg.expected_weights_sha256 is not None:
            if weights_sha.lower() != cfg.expected_weights_sha256.lower():
                raise ValueError(
                    f"Detector weights SHA256 mismatch for {resolved_weights}: "
                    f"expected {cfg.expected_weights_sha256}, got {weights_sha}"
                )
            weights_pin_verified = True

        self.config = cfg
        self.model = model
        self.device = resolved_device
        self.weights_dir = str(resolved_weights_dir) if resolved_weights_dir is not None else None
        self.runtime_dir = str(resolved_runtime_dir) if resolved_runtime_dir is not None else None
        self.ultralytics_config_dir = (
            str(ultralytics_config_dir) if ultralytics_config_dir is not None else None
        )
        self.weights_path = str(resolved_weights)
        self.weights_size_bytes = int(weights_size)
        self.weights_sha256 = weights_sha
        self.weights_pin_verified = weights_pin_verified
        self.ultralytics_version = detected_ultralytics_version
        self.ultralytics_version_pin_verified = ultralytics_version_pin_verified
        self.torch_version = torch_version
        self.torchvision_version = torchvision_version
        self.call_count = 0
        self.called_image_ids: list[Any] = []

    def settings_dict(self) -> dict[str, Any]:
        return to_json_native(
            {
                "conf": self.config.conf,
                "iou": self.config.iou,
                "imgsz": self.config.imgsz,
                "max_det": self.config.max_det,
                "agnostic_nms": self.config.agnostic_nms,
                "half": self.config.half,
                "classes": (
                    list(self.config.classes) if self.config.classes is not None else None
                ),
                "device": self.device,
            }
        )

    def metadata(self) -> dict[str, Any]:
        return to_json_native(
            {
                "detector_id": self.config.detector_id,
                "adapter_class": type(self).__name__,
                "weights_name": self.config.weights_name,
                "weights_dir": self.weights_dir,
                "runtime_dir": self.runtime_dir,
                "ultralytics_config_dir": self.ultralytics_config_dir,
                "weights_path": self.weights_path,
                "weights_size_bytes": self.weights_size_bytes,
                "weights_sha256": self.weights_sha256,
                "expected_weights_sha256": self.config.expected_weights_sha256,
                "weights_pin_verified": self.weights_pin_verified,
                "ultralytics_version": self.ultralytics_version,
                "expected_ultralytics_version": self.config.expected_ultralytics_version,
                "ultralytics_version_pin_verified": self.ultralytics_version_pin_verified,
                "torch_version": self.torch_version,
                "torchvision_version": self.torchvision_version,
                "device": self.device,
                "settings": self.settings_dict(),
            }
        )

    def detect_image(self, image_pil: Any, *, image_id: Any = None) -> dict[str, Any]:
        """Run pinned YOLOv8n inference on one RGB PIL image and return normalized candidates."""
        img_w, img_h = image_pil.size
        self.call_count += 1
        self.called_image_ids.append(image_id)

        predict_kwargs = {
            "conf": self.config.conf,
            "iou": self.config.iou,
            "imgsz": self.config.imgsz,
            "max_det": self.config.max_det,
            "agnostic_nms": self.config.agnostic_nms,
            "half": self.config.half,
            "classes": (
                list(self.config.classes) if self.config.classes is not None else None
            ),
            "device": self.device,
            "save": False,
            "verbose": False,
        }
        if hasattr(self.model, "predict"):
            results = self.model.predict(image_pil, **predict_kwargs)
        else:
            results = self.model(image_pil, **predict_kwargs)

        if not results or len(results) != 1:
            raise RuntimeError(
                f"Expected exactly 1 prediction result for image_id={image_id}, "
                f"got {0 if not results else len(results)}"
            )

        res0 = results[0]
        _verify_yolo_model_names(getattr(res0, "names", None))
        boxes_obj = getattr(res0, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return {
                "image_id": image_id,
                "width": int(img_w),
                "height": int(img_h),
                "candidates": [],
                "skipped_degenerate_boxes": [],
            }

        xyxy_list = _to_python_list(boxes_obj.xyxy)
        conf_list = _to_python_list(boxes_obj.conf)
        cls_list = _to_python_list(boxes_obj.cls)
        if not (len(xyxy_list) == len(conf_list) == len(cls_list)):
            raise RuntimeError(
                f"Detector returned mismatched xyxy/conf/cls lengths for image_id={image_id}: "
                f"{len(xyxy_list)}, {len(conf_list)}, {len(cls_list)}"
            )

        raw_dets = [
            {
                "bbox": box,
                "score": conf,
                "yolo_class_id": cls_val,
            }
            for box, conf, cls_val in zip(xyxy_list, conf_list, cls_list)
        ]
        candidates, skipped = normalize_and_sort_candidates(
            raw_dets,
            image_width=int(img_w),
            image_height=int(img_h),
            image_id=image_id,
            box_format="xyxy",
        )
        return {
            "image_id": image_id,
            "width": int(img_w),
            "height": int(img_h),
            "candidates": candidates,
            "skipped_degenerate_boxes": skipped,
        }


class CallableDetectorAdapter:
    """Deterministic offline detector adapter wrapping a Python callable for unit/integration tests."""

    def __init__(
        self,
        predict_fn: Callable[..., Sequence[Any]],
        *,
        config: Optional[DetectorConfig] = None,
        weights_sha256: Optional[str] = None,
        weights_path: str = "<callable_stub>",
        weights_size_bytes: int = 0,
        ultralytics_version: str = "stub_callable",
        box_format: str = "xyxy",
    ) -> None:
        if not callable(predict_fn):
            raise TypeError("predict_fn must be callable")
        if box_format not in ("xyxy", "xywh"):
            raise ValueError(f"box_format must be 'xyxy' or 'xywh', got {box_format!r}")

        cfg = config if config is not None else DetectorConfig(device="cpu")
        if not isinstance(cfg, DetectorConfig):
            raise ValueError("config must be a DetectorConfig instance")
        cfg.validate()

        ultralytics_version_pin_verified = _check_expected_ultralytics_version(
            expected_version=cfg.expected_ultralytics_version,
            detected_version=str(ultralytics_version),
        )

        if weights_sha256 is not None:
            resolved_sha = _checked_sha256_hex(weights_sha256, "weights_sha256")
        else:
            resolved_sha = hashlib.sha256(
                f"callable:{cfg.detector_id}:{cfg.weights_name}".encode("utf-8")
            ).hexdigest()

        weights_pin_verified = False
        if cfg.expected_weights_sha256 is not None:
            if resolved_sha.lower() != cfg.expected_weights_sha256.lower():
                raise ValueError(
                    f"Detector weights SHA256 mismatch: expected {cfg.expected_weights_sha256}, "
                    f"got {resolved_sha}"
                )
            weights_pin_verified = True

        self.predict_fn = predict_fn
        self.config = cfg
        self.box_format = box_format
        self.device = cfg.device or "cpu"
        self.weights_path = str(weights_path)
        self.weights_size_bytes = _checked_int(weights_size_bytes, "weights_size_bytes")
        self.weights_sha256 = resolved_sha
        self.weights_pin_verified = weights_pin_verified
        self.ultralytics_version = str(ultralytics_version)
        self.ultralytics_version_pin_verified = ultralytics_version_pin_verified
        self.torch_version = _detect_package_version("torch", ("torch",))
        self.torchvision_version = _detect_package_version("torchvision", ("torchvision",))
        self.call_count = 0
        self.called_image_ids: list[Any] = []

        sig = inspect.signature(predict_fn)
        positional_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        self._accepts_image_id = has_varargs or len(positional_params) >= 2

    def settings_dict(self) -> dict[str, Any]:
        return to_json_native(
            {
                "conf": self.config.conf,
                "iou": self.config.iou,
                "imgsz": self.config.imgsz,
                "max_det": self.config.max_det,
                "agnostic_nms": self.config.agnostic_nms,
                "half": self.config.half,
                "classes": (
                    list(self.config.classes) if self.config.classes is not None else None
                ),
                "device": self.device,
            }
        )

    def metadata(self) -> dict[str, Any]:
        return to_json_native(
            {
                "detector_id": self.config.detector_id,
                "adapter_class": type(self).__name__,
                "weights_name": self.config.weights_name,
                "weights_path": self.weights_path,
                "weights_size_bytes": self.weights_size_bytes,
                "weights_sha256": self.weights_sha256,
                "expected_weights_sha256": self.config.expected_weights_sha256,
                "weights_pin_verified": self.weights_pin_verified,
                "ultralytics_version": self.ultralytics_version,
                "expected_ultralytics_version": self.config.expected_ultralytics_version,
                "ultralytics_version_pin_verified": self.ultralytics_version_pin_verified,
                "torch_version": self.torch_version,
                "torchvision_version": self.torchvision_version,
                "device": self.device,
                "settings": self.settings_dict(),
            }
        )

    def detect_image(self, image_pil: Any, *, image_id: Any = None) -> dict[str, Any]:
        """Run the wrapped deterministic callable on one image and normalize outputs."""
        img_w, img_h = image_pil.size
        self.call_count += 1
        self.called_image_ids.append(image_id)

        if self._accepts_image_id:
            raw_dets = self.predict_fn(image_pil, image_id)
        else:
            raw_dets = self.predict_fn(image_pil)

        raw_list = list(raw_dets) if raw_dets is not None else []
        candidates, skipped = normalize_and_sort_candidates(
            raw_list,
            image_width=int(img_w),
            image_height=int(img_h),
            image_id=image_id,
            box_format=self.box_format,
        )
        return {
            "image_id": image_id,
            "width": int(img_w),
            "height": int(img_h),
            "candidates": candidates,
            "skipped_degenerate_boxes": skipped,
        }


def _load_and_verify_split_data(split_data: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(split_data, (str, Path)):
        return load_verified_grouped_split(split_data)
    if not isinstance(split_data, Mapping):
        raise ValueError("split_data must be a mapping or path to grouped_split_seed42.json")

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
        if key not in split_data:
            raise ValueError(f"Grouped split missing required key: {key}")

    fit_ids = [_checked_int(i, "fit_image_ids entry") for i in split_data["fit_image_ids"]]
    dev_ids = [_checked_int(i, "dev_image_ids entry") for i in split_data["dev_image_ids"]]
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError("fit_image_ids contains duplicate IDs")
    if len(set(dev_ids)) != len(dev_ids):
        raise ValueError("dev_image_ids contains duplicate IDs")
    if not fit_ids or not dev_ids:
        raise ValueError("fit_image_ids and dev_image_ids must be non-empty")
    if set(fit_ids) & set(dev_ids):
        raise ValueError("fit_image_ids and dev_image_ids are not disjoint")

    expected_fp = compute_split_fingerprint(fit_ids, dev_ids)
    if split_data["split_fingerprint"] != expected_fp:
        raise ValueError(
            f"split_fingerprint mismatch: expected {expected_fp}, found {split_data['split_fingerprint']}"
        )

    policy = split_data["train_only_policy"]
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

    return dict(split_data)


def _load_and_verify_smoke_subset(
    smoke_subset: Mapping[str, Any] | str | Path,
    verified_split: Mapping[str, Any],
    *,
    expected_dev_count: Optional[int] = DEFAULT_SMOKE_DEV_COUNT,
    max_allowed_images: int = DEFAULT_SMOKE_DEV_COUNT,
) -> dict[str, Any]:
    max_allowed = _checked_int(max_allowed_images, "max_allowed_images")
    if max_allowed <= 0:
        raise ValueError(f"max_allowed_images must be positive, got {max_allowed}")
    if max_allowed > HARD_MAX_SMOKE_DEV_IMAGES:
        raise ValueError(
            f"Anti-full-data guard: max_allowed_images={max_allowed} exceeds "
            f"HARD_MAX_SMOKE_DEV_IMAGES={HARD_MAX_SMOKE_DEV_IMAGES}"
        )

    if expected_dev_count is not None:
        exp_count = _checked_int(expected_dev_count, "expected_dev_count")
        if exp_count <= 0:
            raise ValueError(f"expected_dev_count must be positive, got {exp_count}")
        if exp_count > HARD_MAX_SMOKE_DEV_IMAGES:
            raise ValueError(
                f"Anti-full-data guard: expected_dev_count={exp_count} exceeds "
                f"HARD_MAX_SMOKE_DEV_IMAGES={HARD_MAX_SMOKE_DEV_IMAGES}"
            )
        if exp_count > max_allowed:
            raise ValueError(
                f"expected_dev_count={exp_count} exceeds max_allowed_images={max_allowed}"
            )
    else:
        exp_count = None

    if isinstance(smoke_subset, (str, Path)):
        p = Path(smoke_subset)
        if not p.is_file():
            raise FileNotFoundError(f"smoke_subset file not found: {p}")
        subset = json.loads(
            p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    else:
        subset = smoke_subset

    if not isinstance(subset, Mapping):
        raise ValueError("smoke_subset must be a mapping or path to smoke_subset.json")

    for req in (
        "fit_image_ids",
        "dev_image_ids",
        "smoke_subset_fingerprint",
        "official_test_excluded",
    ):
        if req not in subset:
            raise ValueError(f"smoke_subset missing required key: {req}")

    if subset["official_test_excluded"] is not True:
        raise ValueError("smoke_subset.official_test_excluded must be True")

    fit_ids = [_checked_int(i, "smoke_subset.fit_image_ids entry") for i in subset["fit_image_ids"]]
    dev_ids = [_checked_int(i, "smoke_subset.dev_image_ids entry") for i in subset["dev_image_ids"]]
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError("smoke_subset.fit_image_ids contains duplicates")
    if len(set(dev_ids)) != len(dev_ids):
        raise ValueError("smoke_subset.dev_image_ids contains duplicates")
    if not dev_ids:
        raise ValueError("smoke_subset.dev_image_ids must be non-empty")

    if len(dev_ids) > HARD_MAX_SMOKE_DEV_IMAGES:
        raise ValueError(
            f"Anti-full-data guard: smoke_subset has {len(dev_ids)} dev images "
            f"(hard max {HARD_MAX_SMOKE_DEV_IMAGES})"
        )
    if len(dev_ids) > max_allowed:
        raise ValueError(
            f"smoke_subset has {len(dev_ids)} dev images, exceeding max_allowed_images={max_allowed}"
        )
    if exp_count is not None and len(dev_ids) != exp_count:
        raise ValueError(
            f"smoke_subset has {len(dev_ids)} dev images, expected exact count {exp_count}"
        )

    expected_fp = compute_split_fingerprint(fit_ids, dev_ids)
    if subset["smoke_subset_fingerprint"] != expected_fp:
        raise ValueError(
            f"smoke_subset_fingerprint mismatch: expected {expected_fp}, "
            f"found {subset['smoke_subset_fingerprint']}"
        )

    fit_set = set(fit_ids)
    dev_set = set(dev_ids)
    if fit_set & dev_set:
        raise ValueError("smoke_subset fit_image_ids and dev_image_ids are not disjoint")

    split_fit_set = set(verified_split["fit_image_ids"])
    split_dev_set = set(verified_split["dev_image_ids"])

    if not fit_set.issubset(split_fit_set):
        escaped = sorted(fit_set - split_fit_set)[:5]
        raise ValueError(
            f"smoke_subset fit_image_ids not contained in split_data['fit_image_ids']: {escaped}"
        )
    if not dev_set.issubset(split_dev_set):
        escaped = sorted(dev_set - split_dev_set)[:5]
        raise ValueError(
            f"smoke_subset dev_image_ids not contained in split_data['dev_image_ids']: {escaped}"
        )
    if dev_set & split_fit_set:
        leaked = sorted(dev_set & split_fit_set)[:5]
        raise ValueError(
            f"smoke_subset dev_image_ids overlap split_data['fit_image_ids']: {leaked}"
        )

    return {
        **dict(subset),
        "fit_image_ids": sorted(fit_ids),
        "dev_image_ids": sorted(dev_ids),
    }


def compute_candidate_cache_fingerprint(cache: Mapping[str, Any]) -> str:
    """Compute the deterministic SHA256 fingerprint of a smoke-dev candidate cache."""
    if not isinstance(cache, Mapping):
        raise ValueError("cache must be a mapping")

    detector_meta = cache["detector"]
    if not isinstance(detector_meta, Mapping):
        raise ValueError("cache['detector'] must be a mapping")

    image_ids = sorted(_checked_int(i, "image_ids entry") for i in cache["image_ids"])
    images_map = cache["images"]
    if not isinstance(images_map, Mapping):
        raise ValueError("cache['images'] must be a mapping")

    canonical_images = []
    for img_id in image_ids:
        key = str(img_id)
        if key not in images_map:
            raise ValueError(f"cache['images'] missing entry for image_id {img_id}")
        entry = images_map[key]
        canonical_images.append(
            {
                "image_id": entry["image_id"],
                "file_name": entry["file_name"],
                "width": entry["width"],
                "height": entry["height"],
                "task_ids": sorted(entry["task_ids"]),
                "candidates": entry["candidates"],
            }
        )

    payload = to_json_native(
        {
            "schema_version": cache["schema_version"],
            "scope": cache["scope"],
            "diagnostic_smoke_only": cache["diagnostic_smoke_only"],
            "official_test_evaluated": cache["official_test_evaluated"],
            "official_test_excluded": cache["official_test_excluded"],
            "dataset_fingerprint": cache["dataset_fingerprint"],
            "split_fingerprint": cache["split_fingerprint"],
            "smoke_subset_fingerprint": cache["smoke_subset_fingerprint"],
            "coco_category_mapping_fingerprint": cache["coco_category_mapping_fingerprint"],
            "candidate_ordering_rule": cache["candidate_ordering_rule"],
            "detector_id": detector_meta["detector_id"],
            "weights_name": detector_meta["weights_name"],
            "weights_sha256": detector_meta["weights_sha256"],
            "detector_settings": detector_meta["settings"],
            "image_ids": image_ids,
            "images": canonical_images,
        }
    )
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_candidate_cache(
    cache: Mapping[str, Any],
    *,
    expected_smoke_subset: Optional[Mapping[str, Any] | str | Path] = None,
    expected_split_data: Optional[Mapping[str, Any] | str | Path] = None,
    expected_dev_image_ids: Optional[Sequence[int]] = None,
    expected_dev_count: Optional[int] = None,
    max_allowed_images: int = HARD_MAX_SMOKE_DEV_IMAGES,
) -> dict[str, Any]:
    """Strictly verify schema, invariants, ordering, scope guards, and cache_fingerprint."""
    if not isinstance(cache, Mapping):
        raise ValueError("candidate cache must be a mapping")

    max_allowed = _checked_int(max_allowed_images, "max_allowed_images")
    if max_allowed <= 0 or max_allowed > HARD_MAX_SMOKE_DEV_IMAGES:
        raise ValueError(
            f"max_allowed_images must be in [1, {HARD_MAX_SMOKE_DEV_IMAGES}], got {max_allowed}"
        )

    required_keys = (
        "schema_version",
        "scope",
        "diagnostic_smoke_only",
        "official_test_evaluated",
        "official_test_excluded",
        "dataset_fingerprint",
        "split_fingerprint",
        "smoke_subset_fingerprint",
        "coco_category_mapping_fingerprint",
        "candidate_ordering_rule",
        "detector",
        "image_ids",
        "num_images",
        "summary",
        "skipped_degenerate_boxes",
        "images",
        "cache_fingerprint",
    )
    for key in required_keys:
        if key not in cache:
            raise ValueError(f"candidate cache missing required key: {key}")

    if cache["schema_version"] != CANDIDATE_CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported candidate cache schema_version: {cache['schema_version']!r}"
        )
    if cache["diagnostic_smoke_only"] is not True:
        raise ValueError("candidate cache must have diagnostic_smoke_only == True")
    if cache["official_test_evaluated"] is not False:
        raise ValueError("candidate cache must have official_test_evaluated == False")
    if cache["official_test_excluded"] is not True:
        raise ValueError("candidate cache must have official_test_excluded == True")
    if cache["candidate_ordering_rule"] != CANDIDATE_ORDERING_RULE:
        raise ValueError(
            f"candidate_ordering_rule mismatch: {cache['candidate_ordering_rule']!r}"
        )
    if cache["coco_category_mapping_fingerprint"] != coco_category_mapping_fingerprint():
        raise ValueError("coco_category_mapping_fingerprint mismatch")

    detector_meta = cache["detector"]
    if not isinstance(detector_meta, Mapping):
        raise ValueError("cache['detector'] must be a mapping")
    for dkey in (
        "detector_id",
        "weights_name",
        "weights_sha256",
        "settings",
        "ultralytics_version",
        "torch_version",
        "torchvision_version",
        "weights_pin_verified",
    ):
        if dkey not in detector_meta:
            raise ValueError(f"cache['detector'] missing required key: {dkey}")
    _checked_sha256_hex(detector_meta["weights_sha256"], "detector.weights_sha256")
    if not isinstance(detector_meta["settings"], Mapping):
        raise ValueError("cache['detector']['settings'] must be a mapping")

    image_ids = [_checked_int(i, "cache.image_ids entry") for i in cache["image_ids"]]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("cache['image_ids'] contains duplicate IDs")
    if image_ids != sorted(image_ids):
        raise ValueError("cache['image_ids'] must be sorted ascending")
    if not image_ids:
        raise ValueError("cache['image_ids'] must be non-empty")
    if len(image_ids) > HARD_MAX_SMOKE_DEV_IMAGES or len(image_ids) > max_allowed:
        raise ValueError(
            f"Anti-full-data guard: cache contains {len(image_ids)} images "
            f"(limit={min(max_allowed, HARD_MAX_SMOKE_DEV_IMAGES)})"
        )
    if expected_dev_count is not None:
        exp_cnt = _checked_int(expected_dev_count, "expected_dev_count")
        if len(image_ids) != exp_cnt:
            raise ValueError(
                f"cache has {len(image_ids)} images, expected {exp_cnt}"
            )
    if cache["num_images"] != len(image_ids):
        raise ValueError(
            f"cache['num_images']={cache['num_images']} != len(image_ids)={len(image_ids)}"
        )

    images_map = cache["images"]
    if not isinstance(images_map, Mapping):
        raise ValueError("cache['images'] must be a mapping")
    expected_keys = {str(i) for i in image_ids}
    if set(images_map.keys()) != expected_keys:
        raise ValueError("cache['images'] keys do not exactly match cache['image_ids']")

    total_cands = 0
    empty_ids = []
    for img_id in image_ids:
        entry = images_map[str(img_id)]
        if not isinstance(entry, Mapping):
            raise ValueError(f"cache['images'][{img_id!r}] must be a mapping")
        if entry.get("image_id") != img_id:
            raise ValueError(f"mismatched image_id in cache['images'][{img_id!r}]")
        w = _checked_int(entry.get("width"), f"images[{img_id}].width")
        h = _checked_int(entry.get("height"), f"images[{img_id}].height")
        if w <= 0 or h <= 0:
            raise ValueError(f"invalid image dimensions for image_id={img_id}")
        if not isinstance(entry.get("file_name"), str) or not entry["file_name"].strip():
            raise ValueError(f"missing file_name for image_id={img_id}")
        cands = entry.get("candidates")
        if not isinstance(cands, list):
            raise ValueError(f"candidates must be a list for image_id={img_id}")
        if entry.get("num_candidates") != len(cands):
            raise ValueError(f"num_candidates mismatch for image_id={img_id}")
        if not cands:
            empty_ids.append(img_id)
        prev_key = None
        for idx, cand in enumerate(cands):
            if not isinstance(cand, Mapping):
                raise ValueError(f"candidate[{idx}] for image_id={img_id} must be a mapping")
            if cand.get("candidate_index") != idx:
                raise ValueError(
                    f"candidate_index mismatch for image_id={img_id}: expected {idx}, got {cand.get('candidate_index')!r}"
                )
            bx, by, bw, bh = checked_box(cand.get("bbox"))
            if bx < -1e-9 or by < -1e-9 or (bx + bw) > w + 1e-6 or (by + bh) > h + 1e-6:
                raise ValueError(
                    f"candidate[{idx}] bbox for image_id={img_id} exceeds image bounds ({w}x{h})"
                )
            _checked_finite_float(cand.get("score"), f"candidate[{idx}].score")
            yolo_cls = _checked_int(cand.get("yolo_class_id"), f"candidate[{idx}].yolo_class_id")
            expected_coco_id = map_yolo_class_to_coco_category_id(yolo_cls)
            if cand.get("coco_category_id") != expected_coco_id:
                raise ValueError(
                    f"coco_category_id mismatch for image_id={img_id}, candidate[{idx}]: "
                    f"expected {expected_coco_id}, got {cand.get('coco_category_id')!r}"
                )
            if cand.get("class_name") != YOLO_CLASS_NAMES[yolo_cls]:
                raise ValueError(
                    f"class_name mismatch for image_id={img_id}, candidate[{idx}]"
                )
            sort_key = _candidate_sort_key(cand)
            if prev_key is not None and sort_key < prev_key:
                raise ValueError(
                    f"candidates for image_id={img_id} violate deterministic ordering rule"
                )
            prev_key = sort_key
        total_cands += len(cands)

    summary = cache["summary"]
    if not isinstance(summary, Mapping):
        raise ValueError("cache['summary'] must be a mapping")
    if summary.get("total_candidates") != total_cands:
        raise ValueError("cache['summary']['total_candidates'] mismatch")
    if summary.get("empty_candidate_images") != empty_ids:
        raise ValueError("cache['summary']['empty_candidate_images'] mismatch")
    if summary.get("num_empty_candidate_images") != len(empty_ids):
        raise ValueError("cache['summary']['num_empty_candidate_images'] mismatch")

    recomputed_fp = compute_candidate_cache_fingerprint(cache)
    if cache["cache_fingerprint"] != recomputed_fp:
        raise ValueError(
            f"cache_fingerprint mismatch: expected {recomputed_fp}, found {cache['cache_fingerprint']}"
        )

    verified_split = None
    if expected_split_data is not None:
        verified_split = _load_and_verify_split_data(expected_split_data)
        if cache["split_fingerprint"] != verified_split["split_fingerprint"]:
            raise ValueError("cache split_fingerprint does not match expected_split_data")
        if cache["dataset_fingerprint"] != verified_split["dataset_fingerprint"]:
            raise ValueError("cache dataset_fingerprint does not match expected_split_data")
        split_dev_set = set(verified_split["dev_image_ids"])
        split_fit_set = set(verified_split["fit_image_ids"])
        if not set(image_ids).issubset(split_dev_set):
            raise ValueError("cache image_ids are not contained in expected split dev_image_ids")
        if set(image_ids) & split_fit_set:
            raise ValueError("cache image_ids overlap expected split fit_image_ids")

    if expected_smoke_subset is not None:
        if verified_split is not None:
            verified_subset = _load_and_verify_smoke_subset(
                expected_smoke_subset,
                verified_split,
                expected_dev_count=expected_dev_count,
                max_allowed_images=max_allowed,
            )
        else:
            if isinstance(expected_smoke_subset, (str, Path)):
                verified_subset = json.loads(
                    Path(expected_smoke_subset).read_text(encoding="utf-8"),
                    parse_constant=_reject_json_constant,
                )
            else:
                verified_subset = dict(expected_smoke_subset)
            if verified_subset.get("official_test_excluded") is not True:
                raise ValueError("expected_smoke_subset must have official_test_excluded == True")
            expected_sub_fp = compute_split_fingerprint(
                verified_subset["fit_image_ids"], verified_subset["dev_image_ids"]
            )
            if verified_subset.get("smoke_subset_fingerprint") != expected_sub_fp:
                raise ValueError("expected_smoke_subset has invalid smoke_subset_fingerprint")
            verified_subset["dev_image_ids"] = sorted(verified_subset["dev_image_ids"])

        if cache["smoke_subset_fingerprint"] != verified_subset["smoke_subset_fingerprint"]:
            raise ValueError("cache smoke_subset_fingerprint does not match expected_smoke_subset")
        if image_ids != sorted(verified_subset["dev_image_ids"]):
            raise ValueError(
                "cache image_ids do not match the exact saved smoke-dev image IDs"
            )

    if expected_dev_image_ids is not None:
        expected_id_list = sorted(
            _checked_int(i, "expected_dev_image_ids entry") for i in expected_dev_image_ids
        )
        if len(set(expected_id_list)) != len(expected_id_list):
            raise ValueError("expected_dev_image_ids contains duplicates")
        if image_ids != expected_id_list:
            raise ValueError(
                "cache image_ids do not match expected_dev_image_ids"
            )

    return to_json_native(cache)


def build_smoke_dev_candidate_cache(
    *,
    smoke_subset: Mapping[str, Any] | str | Path,
    split_data: Mapping[str, Any] | str | Path,
    annotations_dir: str | Path,
    train_images_dir: str | Path,
    detector: Any,
    expected_dev_count: int = DEFAULT_SMOKE_DEV_COUNT,
    max_allowed_images: int = DEFAULT_SMOKE_DEV_COUNT,
    expected_dev_image_ids: Optional[Sequence[int]] = None,
    scope: str = SMOKE_DEV_SCOPE,
) -> dict[str, Any]:
    """Build a deterministic common candidate cache restricted strictly to the smoke-dev images.

    - Never opens ``task_*_test.json``; resolves filenames strictly from ``task_{1..14}_train.json``.
    - Runs ``detector`` exactly ONCE per unique smoke-dev image.
    - Preserves empty candidate lists (``candidates: []``) for 0-detection images.
    """
    from PIL import Image

    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope must be a non-empty string")
    if not hasattr(detector, "detect_image") or not hasattr(detector, "metadata"):
        raise TypeError("detector must implement detect_image(image_pil, image_id=...) and metadata()")

    verified_split = _load_and_verify_split_data(split_data)
    verified_subset = _load_and_verify_smoke_subset(
        smoke_subset,
        verified_split,
        expected_dev_count=expected_dev_count,
        max_allowed_images=max_allowed_images,
    )
    dev_ids = verified_subset["dev_image_ids"]

    if expected_dev_image_ids is not None:
        exp_ids = sorted(
            _checked_int(i, "expected_dev_image_ids entry") for i in expected_dev_image_ids
        )
        if len(set(exp_ids)) != len(exp_ids):
            raise ValueError("expected_dev_image_ids contains duplicates")
        if dev_ids != exp_ids:
            raise ValueError(
                "smoke_subset dev_image_ids do not match expected_dev_image_ids"
            )

    ann_root = Path(annotations_dir)
    if not ann_root.is_dir():
        raise FileNotFoundError(f"annotations_dir not found: {ann_root}")
    images_root = Path(train_images_dir).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"train_images_dir not found: {images_root}")

    dev_set = set(dev_ids)
    file_name_by_id: dict[int, str] = {}
    tasks_by_id: dict[int, list[int]] = defaultdict(list)

    for task_id in TASK_NUMBERS:
        ann_path = ann_root / f"task_{task_id}_train.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Training annotation file not found: {ann_path}")
        raw = json.loads(ann_path.read_bytes())
        for im in raw["images"]:
            img_id = im["id"]
            if img_id not in dev_set:
                continue
            fname = im["file_name"]
            if not isinstance(fname, str) or not fname.strip():
                raise ValueError(
                    f"Invalid file_name for image_id={img_id} in {ann_path.name}"
                )
            prev_fname = file_name_by_id.get(img_id)
            if prev_fname is not None and prev_fname != fname:
                raise ValueError(
                    f"Conflicting file_name for image_id={img_id}: {prev_fname!r} vs {fname!r}"
                )
            file_name_by_id[img_id] = fname
            tasks_by_id[img_id].append(task_id)

    missing_in_anns = sorted(dev_set - set(file_name_by_id.keys()))
    if missing_in_anns:
        raise ValueError(
            f"smoke-dev image IDs missing from task_{{1..14}}_train.json: {missing_in_anns[:10]}"
        )

    images_entries: dict[str, dict[str, Any]] = {}
    all_skipped: list[dict[str, Any]] = []
    empty_candidate_ids: list[int] = []
    total_candidates = 0

    for img_id in dev_ids:
        fname = file_name_by_id[img_id]
        img_path = (images_root / fname).resolve()
        if not img_path.is_relative_to(images_root):
            raise ValueError(f"Image path escapes train_images_dir: {fname!r}")
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Smoke-dev image missing on disk (image_id={img_id}): {img_path}"
            )

        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            img_w, img_h = rgb_img.size
            det_out = detector.detect_image(rgb_img, image_id=img_id)

        candidates = list(det_out["candidates"])
        skipped = list(det_out.get("skipped_degenerate_boxes", []))
        all_skipped.extend(skipped)
        if not candidates:
            empty_candidate_ids.append(img_id)
        total_candidates += len(candidates)

        images_entries[str(img_id)] = {
            "image_id": img_id,
            "file_name": fname,
            "width": int(img_w),
            "height": int(img_h),
            "task_ids": sorted(set(tasks_by_id[img_id])),
            "num_candidates": len(candidates),
            "candidates": candidates,
        }

    cache: dict[str, Any] = {
        "schema_version": CANDIDATE_CACHE_SCHEMA_VERSION,
        "scope": scope.strip(),
        "diagnostic_smoke_only": True,
        "official_test_evaluated": False,
        "official_test_excluded": True,
        "dataset_fingerprint": verified_split["dataset_fingerprint"],
        "split_fingerprint": verified_split["split_fingerprint"],
        "smoke_subset_fingerprint": verified_subset["smoke_subset_fingerprint"],
        "coco_category_mapping_fingerprint": coco_category_mapping_fingerprint(),
        "candidate_ordering_rule": CANDIDATE_ORDERING_RULE,
        "detector": detector.metadata(),
        "image_ids": list(dev_ids),
        "num_images": len(dev_ids),
        "summary": {
            "num_images": len(dev_ids),
            "total_candidates": total_candidates,
            "empty_candidate_images": empty_candidate_ids,
            "num_empty_candidate_images": len(empty_candidate_ids),
            "total_skipped_degenerate_boxes": len(all_skipped),
            "mean_candidates_per_image": float(total_candidates) / float(len(dev_ids)),
        },
        "skipped_degenerate_boxes": all_skipped,
        "images": images_entries,
    }
    cache["cache_fingerprint"] = compute_candidate_cache_fingerprint(cache)
    return verify_candidate_cache(
        cache,
        expected_smoke_subset=verified_subset,
        expected_split_data=verified_split,
        expected_dev_image_ids=dev_ids,
        expected_dev_count=expected_dev_count,
        max_allowed_images=max_allowed_images,
    )


def save_candidate_cache(cache: Mapping[str, Any], path: str | Path) -> Path:
    """Verify and write a smoke-dev candidate cache to strict UTF-8 JSON (allow_nan=False)."""
    verified = verify_candidate_cache(cache)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(verified, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_candidate_cache(
    path: str | Path,
    *,
    expected_smoke_subset: Optional[Mapping[str, Any] | str | Path] = None,
    expected_split_data: Optional[Mapping[str, Any] | str | Path] = None,
    expected_dev_image_ids: Optional[Sequence[int]] = None,
    expected_dev_count: Optional[int] = None,
    max_allowed_images: int = HARD_MAX_SMOKE_DEV_IMAGES,
) -> dict[str, Any]:
    """Load a smoke-dev candidate cache JSON and strictly verify its integrity and fingerprint."""
    cache_path = Path(path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Candidate cache file not found: {cache_path}")
    raw = json.loads(
        cache_path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    return verify_candidate_cache(
        raw,
        expected_smoke_subset=expected_smoke_subset,
        expected_split_data=expected_split_data,
        expected_dev_image_ids=expected_dev_image_ids,
        expected_dev_count=expected_dev_count,
        max_allowed_images=max_allowed_images,
    )


__all__ = [
    "CANDIDATE_CACHE_SCHEMA_VERSION",
    "CANDIDATE_ORDERING_RULE",
    "COCO_CATEGORY_ID_TO_NAME",
    "COCO_CATEGORY_ID_TO_YOLO_CLASS",
    "DEFAULT_SMOKE_DEV_COUNT",
    "HARD_MAX_SMOKE_DEV_IMAGES",
    "SMOKE_DEV_SCOPE",
    "UNUSED_COCO_CATEGORY_IDS",
    "YOLO_CLASS_NAMES",
    "YOLO_CLASS_TO_COCO_CATEGORY_ID",
    "CallableDetectorAdapter",
    "DetectorConfig",
    "YOLOv8nDetectorAdapter",
    "build_smoke_dev_candidate_cache",
    "coco_category_mapping_fingerprint",
    "compute_candidate_cache_fingerprint",
    "load_candidate_cache",
    "map_yolo_class_to_coco_category_id",
    "normalize_and_sort_candidates",
    "save_candidate_cache",
    "verify_candidate_cache",
]

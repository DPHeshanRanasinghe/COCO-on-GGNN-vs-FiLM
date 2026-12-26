"""Resumable sharded feature & YOLO candidate caches with strict binding contracts.

python -m taskbench.feature_cache build-gt-cache ...
python -m taskbench.feature_cache build-dev-yolo-cache ...
python -m taskbench.feature_cache build-dev-detector-features ...
python -m taskbench.feature_cache verify-parity ...
python -m taskbench.feature_cache build-all ...

Hard scientific boundaries:
- Pure standard-library at import time (lazy torch/PIL/numpy/open_clip/ultralytics).
- Strict JSON everywhere (to_json_native, allow_nan=False, NaN/Inf rejected on read).
- Official test set is DISABLED: never opens task_*_test.json and enforces
  official_test_excluded=True / official_test_evaluated=False everywhere.
- Never silently substitutes a whole-image (0, 0, W, H) crop for a degenerate box:
  degenerate preferred boxes (category_id == 1) hard-fail with ValueError;
  degenerate non-preferred boxes (category_id == 0) are visibly skipped and logged.
- Every shard is written atomically (temp file + os.replace), verified by SHA256,
  and all PyTorch payloads are strictly loadable with torch.load(..., weights_only=True).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Optional

from .config import (
    DEFAULT_PREPROCESSING_ID,
    ExperimentConfig,
    TASK_NUMBERS,
    TASK_PROMPTS,
    task_prompts_fingerprint as compute_task_prompts_fingerprint,
)
from .detectors import (
    CANDIDATE_ORDERING_RULE,
    DetectorConfig,
    YOLO_CLASS_NAMES,
    YOLOv8nDetectorAdapter,
    _candidate_sort_key,
    coco_category_mapping_fingerprint as compute_coco_category_mapping_fingerprint,
    map_yolo_class_to_coco_category_id,
)
from .evaluation import to_json_native
from .manifest import (
    _detect_package_version,
    collect_environment,
    collect_git_state,
    sha256_file,
)
from .protocol import checked_box
from .data_utils import (
    _checked_finite_box_coords,
    _clamp_box_xywh,
    crop_box_xywh,
    load_verified_grouped_split,
)
from .validate_data import compute_split_fingerprint


CACHE_SCHEMA_VERSION = "1.0"
CROP_POLICY_ID = "crop_xywh_clamped_no_whole_image_fallback_hard_fail_preferred"
VERIFIED_DATASET_FINGERPRINT = (
    "0f6f03f350bd62b2a5c302c58e148ec6ab5d1fef441f37882bc3a6d34aab2def"
)
VERIFIED_SPLIT_FINGERPRINT = (
    "e5648f4c2bc934b8aae48aa332ca4915bcf3dcf9e50bfb4b600425233ebe89cc"
)
VERIFIED_FIT_IMAGE_COUNT = 24243
VERIFIED_DEV_IMAGE_COUNT = 6061
VERIFIED_TEST_IMAGE_COUNT = 9505
VERIFIED_YOLOV8N_WEIGHTS_SHA256 = (
    "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
)
DEFAULT_PINNED_ULTRALYTICS_VERSION = "8.3.100"
DEFAULT_SAVED_SPLIT_PATH = "manifests/grouped_split_seed42.json"

FULL_DEV_CANDIDATE_SCOPE = "full_dev_split_only"
OFFICIAL_TEST_CANDIDATE_SCOPE = "official_test_split_only"
OFFICIAL_TEST_SPLIT_ROLE = "official_test"
# First-baseline default storage precision is float32 (tight 1e-5 parity tolerance).
# float16 is preserved strictly as an explicitly labeled optional precision experiment
# with its own separate cache_binding_fingerprint (storage_dtype="float16").
# FP16 storage is NOT numerically identical to FP32 and must never share bindings
# or parity reports with FP32 caches.
DEFAULT_STORAGE_DTYPE = "float32"
OPTIONAL_PRECISION_EXPERIMENT_DTYPES = frozenset({"float16"})
VALID_STORAGE_DTYPES = frozenset({"float16", "float32"})
VALID_SPLIT_ROLES = frozenset({"fit", "dev"})
OFFICIAL_TEST_CACHE_KINDS = frozenset(
    {
        "test_yolo_candidates",
        "test_detector_crop_features",
    }
)
VALID_CACHE_KINDS = frozenset(
    {
        "gt_crop_features",
        "dev_yolo_candidates",
        "dev_detector_crop_features",
    }
)
FEATURE_CACHE_KINDS = frozenset({"gt_crop_features", "dev_detector_crop_features"})
DETECTOR_CACHE_KINDS = frozenset({"dev_yolo_candidates", "dev_detector_crop_features"})
ALL_VALID_SPLIT_ROLES = VALID_SPLIT_ROLES | frozenset({OFFICIAL_TEST_SPLIT_ROLE})
ALL_VALID_CACHE_KINDS = VALID_CACHE_KINDS | OFFICIAL_TEST_CACHE_KINDS
ALL_FEATURE_CACHE_KINDS = FEATURE_CACHE_KINDS | frozenset({"test_detector_crop_features"})
ALL_DETECTOR_CACHE_KINDS = DETECTOR_CACHE_KINDS | OFFICIAL_TEST_CACHE_KINDS

REQUIRED_DETECTOR_SETTINGS_KEYS = (
    "detector_id",
    "weights_name",
    "conf",
    "iou",
    "imgsz",
    "max_det",
    "agnostic_nms",
    "half",
    "classes",
    "ordering_rule",
)
BASE_DEPENDENCY_KEYS = (
    "python",
    "torch",
    "torchvision",
    "numpy",
    "PIL",
    "open_clip",
)
DETECTOR_DEPENDENCY_KEYS = BASE_DEPENDENCY_KEYS + ("ultralytics",)

DEFAULT_PARITY_TOLERANCES: dict[str, dict[str, float]] = {
    "float32": {"feature_atol": 1e-5, "score_atol": 1e-5},
    "float16": {"feature_atol": 2e-3, "score_atol": 5e-3},
}
TASK_PROMPT_PARITY_ATOL = 1e-5


def _log_progress(message: str) -> None:
    print(f"[feature_cache] {message}", flush=True)


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant is forbidden: {token!r}")


def _load_strict_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON file not found: {p}")
    raw = json.loads(
        p.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in {p}, got {type(raw).__name__}")
    return dict(raw)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return path


def _atomic_write_json(path: str | Path, payload: Any) -> Path:
    out_path = Path(path)
    normalized = to_json_native(payload)
    serialized = json.dumps(normalized, indent=2, allow_nan=False) + "\n"
    return _atomic_write_text(out_path, serialized)


def _atomic_torch_save(path: str | Path, payload: Any) -> Path:
    import torch

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(out_path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return out_path


def _checked_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _checked_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _checked_sha256_hex(value: Any, name: str) -> str:
    cleaned = _checked_nonempty_str(value, name).lower()
    if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ValueError(f"{name} must be a 64-character hex SHA256 digest, got {value!r}")
    return cleaned


def _canonical_sha256(payload: Any) -> str:
    normalized = to_json_native(payload)
    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _exact_bbox_key(bbox: Sequence[Any]) -> tuple[float, float, float, float]:
    return _checked_finite_box_coords(bbox)


def _rounded_bbox_key(bbox: Sequence[Any]) -> tuple[float, float, float, float]:
    x, y, w, h = _checked_finite_box_coords(bbox)
    return (round(x, 6), round(y, 6), round(w, 6), round(h, 6))


# ---------------------------------------------------------------------------
# 1. Verified Split Loading Helpers (Req 1)
# ---------------------------------------------------------------------------


def load_verified_split(
    split_path: str | Path | Mapping[str, Any],
    *,
    expected_fit_count: Optional[int] = None,
    expected_dev_count: Optional[int] = None,
    expected_dataset_fingerprint: Optional[str] = None,
    expected_split_fingerprint: Optional[str] = None,
) -> dict[str, Any]:
    """Load and verify grouped_split_seed42.json with optional count/fingerprint locks."""
    if isinstance(split_path, Mapping):
        data = dict(split_path)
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
        if set(fit_ids) & set(dev_ids):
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
            raise ValueError("train_only_policy.drawn_from must be 'official_train_only'")
        if policy.get("official_test_excluded") is not True:
            raise ValueError("train_only_policy.official_test_excluded must be True")
        if policy.get("fit_dev_disjoint", True) is not True:
            raise ValueError("train_only_policy.fit_dev_disjoint must be True")
        if policy.get("test_overlap_count", 0) != 0:
            raise ValueError("train_only_policy.test_overlap_count must be 0")
    else:
        data = load_verified_grouped_split(split_path)

    fit_ids = [int(i) for i in data["fit_image_ids"]]
    dev_ids = [int(i) for i in data["dev_image_ids"]]

    if expected_fit_count is not None:
        exp_fit = _checked_positive_int(expected_fit_count, "expected_fit_count")
        if len(fit_ids) != exp_fit:
            raise ValueError(
                f"Grouped split fit_image_ids count mismatch: expected {exp_fit}, got {len(fit_ids)}"
            )
    if expected_dev_count is not None:
        exp_dev = _checked_positive_int(expected_dev_count, "expected_dev_count")
        if len(dev_ids) != exp_dev:
            raise ValueError(
                f"Grouped split dev_image_ids count mismatch: expected {exp_dev}, got {len(dev_ids)}"
            )
    if expected_dataset_fingerprint is not None:
        exp_dfp = _checked_nonempty_str(
            expected_dataset_fingerprint, "expected_dataset_fingerprint"
        )
        if data["dataset_fingerprint"] != exp_dfp:
            raise ValueError(
                f"dataset_fingerprint mismatch: expected {exp_dfp}, got {data['dataset_fingerprint']}"
            )
    if expected_split_fingerprint is not None:
        exp_sfp = _checked_nonempty_str(
            expected_split_fingerprint, "expected_split_fingerprint"
        )
        if data["split_fingerprint"] != exp_sfp:
            raise ValueError(
                f"split_fingerprint mismatch: expected {exp_sfp}, got {data['split_fingerprint']}"
            )

    data["fit_image_ids"] = sorted(fit_ids)
    data["dev_image_ids"] = sorted(dev_ids)
    return data


def verify_full_official_grouped_split(split_path: str | Path) -> dict[str, Any]:
    """Verify the exact official 24,243-fit / 6,061-dev grouped split file."""
    return load_verified_split(
        split_path,
        expected_fit_count=VERIFIED_FIT_IMAGE_COUNT,
        expected_dev_count=VERIFIED_DEV_IMAGE_COUNT,
        expected_dataset_fingerprint=VERIFIED_DATASET_FINGERPRINT,
        expected_split_fingerprint=VERIFIED_SPLIT_FINGERPRINT,
    )


# ---------------------------------------------------------------------------
# 2. Explicit Cache Binding Contract (Req 4)
# ---------------------------------------------------------------------------


def collect_cache_dependency_versions(
    *,
    include_ultralytics: bool = False,
    ultralytics_version_override: Optional[str] = None,
) -> dict[str, str]:
    """Collect pinned runtime dependency versions without eagerly importing heavy libs."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "torch": _detect_package_version("torch", ("torch",)),
        "torchvision": _detect_package_version("torchvision", ("torchvision",)),
        "numpy": _detect_package_version("numpy", ("numpy",)),
        "PIL": _detect_package_version("PIL", ("Pillow", "PIL")),
        "open_clip": _detect_package_version(
            "open_clip", ("open_clip_torch", "open-clip-torch", "open_clip")
        ),
    }
    if include_ultralytics:
        if ultralytics_version_override is not None:
            versions["ultralytics"] = _checked_nonempty_str(
                ultralytics_version_override, "ultralytics_version_override"
            )
        else:
            versions["ultralytics"] = _detect_package_version(
                "ultralytics", ("ultralytics",)
            )
    return versions


def build_detector_settings_binding(detector_or_meta: Any) -> dict[str, Any]:
    """Extract the canonical 10-field detector settings binding dict."""
    if hasattr(detector_or_meta, "metadata") and callable(detector_or_meta.metadata):
        meta = detector_or_meta.metadata()
    elif isinstance(detector_or_meta, Mapping):
        meta = dict(detector_or_meta)
    else:
        raise TypeError(
            "detector_or_meta must be a detector adapter with metadata() or a mapping"
        )

    settings = meta.get("settings") if isinstance(meta.get("settings"), Mapping) else meta
    classes_raw = settings.get("classes")
    if classes_raw is not None:
        classes_val: Optional[list[int]] = [int(c) for c in classes_raw]
    else:
        classes_val = None

    bound = {
        "detector_id": _checked_nonempty_str(
            meta.get("detector_id", settings.get("detector_id")), "detector_id"
        ),
        "weights_name": _checked_nonempty_str(
            meta.get("weights_name", settings.get("weights_name")), "weights_name"
        ),
        "conf": float(settings["conf"]),
        "iou": float(settings["iou"]),
        "imgsz": int(settings["imgsz"]),
        "max_det": int(settings["max_det"]),
        "agnostic_nms": bool(settings["agnostic_nms"]),
        "half": bool(settings["half"]),
        "classes": classes_val,
        "ordering_rule": _checked_nonempty_str(
            meta.get("ordering_rule", settings.get("ordering_rule", CANDIDATE_ORDERING_RULE)),
            "ordering_rule",
        ),
    }
    if not (0.0 <= bound["conf"] <= 1.0) or not math.isfinite(bound["conf"]):
        raise ValueError(f"Invalid detector conf: {bound['conf']!r}")
    if not (0.0 < bound["iou"] <= 1.0) or not math.isfinite(bound["iou"]):
        raise ValueError(f"Invalid detector iou: {bound['iou']!r}")
    if bound["imgsz"] <= 0 or bound["max_det"] <= 0:
        raise ValueError("detector imgsz and max_det must be positive")
    return to_json_native(bound)


def _validate_detector_settings_dict(settings: Any) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise ValueError("detector_settings must be a mapping")
    missing = [k for k in REQUIRED_DETECTOR_SETTINGS_KEYS if k not in settings]
    if missing:
        raise ValueError(f"detector_settings missing required keys: {missing}")
    return build_detector_settings_binding(settings)


def _validate_dependency_versions_dict(
    dep_versions: Any, *, include_ultralytics: bool
) -> dict[str, str]:
    if not isinstance(dep_versions, Mapping):
        raise ValueError("dependency_versions must be a mapping")
    required = DETECTOR_DEPENDENCY_KEYS if include_ultralytics else BASE_DEPENDENCY_KEYS
    missing = [k for k in required if k not in dep_versions]
    if missing:
        raise ValueError(f"dependency_versions missing required keys: {missing}")
    out: dict[str, str] = {}
    for k, v in dep_versions.items():
        key = _checked_nonempty_str(str(k), "dependency_versions key")
        val = _checked_nonempty_str(str(v), f"dependency_versions[{key!r}]")
        out[key] = val
    return out


def build_cache_binding_contract(
    *,
    cache_kind: str,
    split_role: str,
    dataset_fingerprint: str,
    split_fingerprint: str,
    task_prompts_fingerprint: Optional[str] = None,
    encoder_model: Optional[str] = None,
    encoder_pretrained: Optional[str] = None,
    encoder_weights_sha256: Optional[str] = None,
    feature_dim: Optional[int] = None,
    preprocessing_id: Optional[str] = None,
    crop_policy: str = CROP_POLICY_ID,
    storage_dtype: Optional[str] = None,
    compute_dtype: str = "float32",
    detector_settings: Optional[Mapping[str, Any]] = None,
    detector_weights_sha256: Optional[str] = None,
    coco_category_mapping_fingerprint: Optional[str] = None,
    candidate_cache_fingerprint: Optional[str] = None,
    dependency_versions: Optional[Mapping[str, Any]] = None,
    schema_version: str = CACHE_SCHEMA_VERSION,
    official_test_excluded: bool = True,
    allow_official_test_eval: bool = False,
) -> dict[str, Any]:
    """Construct and strictly validate a complete cache binding contract."""
    sv = _checked_nonempty_str(schema_version, "schema_version")
    if sv != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported cache binding schema_version: {sv!r} (expected {CACHE_SCHEMA_VERSION!r})"
        )

    ck = _checked_nonempty_str(cache_kind, "cache_kind")
    sr = _checked_nonempty_str(split_role, "split_role")

    is_official_test = ck in OFFICIAL_TEST_CACHE_KINDS or sr == OFFICIAL_TEST_SPLIT_ROLE
    if is_official_test:
        if allow_official_test_eval is not True:
            raise ValueError(
                "Official test cache binding is locked by default; "
                "pass allow_official_test_eval=True explicitly."
            )
        if ck not in OFFICIAL_TEST_CACHE_KINDS:
            raise ValueError(
                f"Official test cache_kind must be one of {sorted(OFFICIAL_TEST_CACHE_KINDS)}, got {ck!r}"
            )
        if sr != OFFICIAL_TEST_SPLIT_ROLE:
            raise ValueError(
                f"Official test cache_kind={ck!r} requires split_role={OFFICIAL_TEST_SPLIT_ROLE!r}, got {sr!r}"
            )
        if official_test_excluded is not False:
            raise ValueError(
                "Official test cache binding must set official_test_excluded=False"
            )
    else:
        if ck not in VALID_CACHE_KINDS:
            raise ValueError(
                f"cache_kind must be one of {sorted(VALID_CACHE_KINDS)}, got {ck!r}"
            )
        if sr not in VALID_SPLIT_ROLES:
            raise ValueError(
                f"split_role must be 'fit' or 'dev' (official 'test' is disabled), got {sr!r}"
            )
        if ck in DETECTOR_CACHE_KINDS and sr != "dev":
            raise ValueError(
                f"cache_kind={ck!r} is strictly dev-only (split_role must be 'dev', got {sr!r})"
            )
        if official_test_excluded is not True:
            raise ValueError("official_test_excluded must be True (official test set is disabled)")

    dfp = _checked_nonempty_str(dataset_fingerprint, "dataset_fingerprint")
    sfp = _checked_nonempty_str(split_fingerprint, "split_fingerprint")
    tpfp = (
        compute_task_prompts_fingerprint(TASK_PROMPTS)
        if task_prompts_fingerprint is None
        else _checked_nonempty_str(task_prompts_fingerprint, "task_prompts_fingerprint")
    )
    cp = _checked_nonempty_str(crop_policy, "crop_policy")

    cdtype = _checked_nonempty_str(compute_dtype, "compute_dtype")
    if cdtype != "float32":
        raise ValueError(f"compute_dtype must be 'float32', got {cdtype!r}")

    is_feature_cache = ck in ALL_FEATURE_CACHE_KINDS
    is_detector_cache = ck in ALL_DETECTOR_CACHE_KINDS
    needs_candidate_fp = ck in ("dev_detector_crop_features", "test_detector_crop_features")

    if is_feature_cache:
        enc_model: Optional[str] = _checked_nonempty_str(encoder_model, "encoder_model")
        enc_pre: Optional[str] = _checked_nonempty_str(
            encoder_pretrained, "encoder_pretrained"
        )
        enc_sha: Optional[str] = _checked_sha256_hex(
            encoder_weights_sha256, "encoder_weights_sha256"
        )
        fdim: Optional[int] = _checked_positive_int(feature_dim, "feature_dim")
        prep_id: Optional[str] = _checked_nonempty_str(
            preprocessing_id if preprocessing_id is not None else DEFAULT_PREPROCESSING_ID,
            "preprocessing_id",
        )
        sdtype: Optional[str] = _checked_nonempty_str(storage_dtype, "storage_dtype")
        if sdtype not in VALID_STORAGE_DTYPES:
            raise ValueError(
                f"storage_dtype must be one of {sorted(VALID_STORAGE_DTYPES)}, got {sdtype!r}"
            )
    else:
        enc_model = (
            _checked_nonempty_str(encoder_model, "encoder_model")
            if encoder_model is not None
            else None
        )
        enc_pre = (
            _checked_nonempty_str(encoder_pretrained, "encoder_pretrained")
            if encoder_pretrained is not None
            else None
        )
        enc_sha = (
            _checked_sha256_hex(encoder_weights_sha256, "encoder_weights_sha256")
            if encoder_weights_sha256 is not None
            else None
        )
        fdim = (
            _checked_positive_int(feature_dim, "feature_dim")
            if feature_dim is not None
            else None
        )
        prep_id = (
            _checked_nonempty_str(preprocessing_id, "preprocessing_id")
            if preprocessing_id is not None
            else None
        )
        if storage_dtype is not None:
            sdtype = _checked_nonempty_str(storage_dtype, "storage_dtype")
            if sdtype not in VALID_STORAGE_DTYPES:
                raise ValueError(
                    f"storage_dtype must be one of {sorted(VALID_STORAGE_DTYPES)}, got {sdtype!r}"
                )
        else:
            sdtype = None

    if is_detector_cache:
        det_settings: Optional[dict[str, Any]] = _validate_detector_settings_dict(
            detector_settings
        )
        det_sha: Optional[str] = _checked_sha256_hex(
            detector_weights_sha256, "detector_weights_sha256"
        )
        expected_coco_fp = compute_coco_category_mapping_fingerprint()
        coco_fp: Optional[str] = (
            expected_coco_fp
            if coco_category_mapping_fingerprint is None
            else _checked_nonempty_str(
                coco_category_mapping_fingerprint,
                "coco_category_mapping_fingerprint",
            )
        )
        if coco_fp != expected_coco_fp:
            raise ValueError(
                f"coco_category_mapping_fingerprint mismatch: expected {expected_coco_fp}, got {coco_fp}"
            )
        if needs_candidate_fp:
            cand_fp: Optional[str] = _checked_sha256_hex(
                candidate_cache_fingerprint, "candidate_cache_fingerprint"
            )
        else:
            cand_fp = (
                _checked_sha256_hex(
                    candidate_cache_fingerprint, "candidate_cache_fingerprint"
                )
                if candidate_cache_fingerprint is not None
                else None
            )
    else:
        det_settings = None
        det_sha = None
        coco_fp = None
        cand_fp = None

    raw_deps = (
        collect_cache_dependency_versions(include_ultralytics=is_detector_cache)
        if dependency_versions is None
        else dependency_versions
    )
    deps = _validate_dependency_versions_dict(
        raw_deps, include_ultralytics=is_detector_cache
    )

    contract: dict[str, Any] = {
        "schema_version": sv,
        "cache_kind": ck,
        "split_role": sr,
        "official_test_excluded": not is_official_test,
        "dataset_fingerprint": dfp,
        "split_fingerprint": sfp,
        "task_prompts_fingerprint": tpfp,
        "encoder_model": enc_model,
        "encoder_pretrained": enc_pre,
        "encoder_weights_sha256": enc_sha,
        "feature_dim": fdim,
        "preprocessing_id": prep_id,
        "crop_policy": cp,
        "storage_dtype": sdtype,
        "compute_dtype": cdtype,
        "dependency_versions": deps,
    }
    if is_official_test:
        contract["evaluation_only_locked"] = True
    if is_detector_cache:
        contract["detector_settings"] = det_settings
        contract["detector_weights_sha256"] = det_sha
        contract["coco_category_mapping_fingerprint"] = coco_fp
        if needs_candidate_fp:
            contract["candidate_cache_fingerprint"] = cand_fp

    return to_json_native(contract)


def compute_cache_binding_fingerprint(contract: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA256 fingerprint over a cache binding contract."""
    if not isinstance(contract, Mapping) or not contract:
        raise ValueError("contract must be a non-empty mapping")
    return _canonical_sha256(contract)


def _validate_contract_structure(
    contract: Mapping[str, Any],
    label: str,
    *,
    allow_official_test_eval: bool = False,
) -> None:
    if not isinstance(contract, Mapping):
        raise ValueError(f"{label} must be a mapping")
    for req in (
        "schema_version",
        "cache_kind",
        "split_role",
        "official_test_excluded",
        "dataset_fingerprint",
        "split_fingerprint",
        "task_prompts_fingerprint",
        "crop_policy",
        "compute_dtype",
        "dependency_versions",
    ):
        if req not in contract:
            raise ValueError(f"{label} missing required binding field: {req!r}")

    ck = contract["cache_kind"]
    sr = contract["split_role"]
    is_official_test = ck in OFFICIAL_TEST_CACHE_KINDS or sr == OFFICIAL_TEST_SPLIT_ROLE

    if is_official_test:
        if allow_official_test_eval is not True:
            raise ValueError(
                f"{label} refers to official_test cache ({ck!r}, {sr!r}), "
                "which is locked unless allow_official_test_eval=True"
            )
        if sr != OFFICIAL_TEST_SPLIT_ROLE:
            raise ValueError(
                f"{label}.split_role must be {OFFICIAL_TEST_SPLIT_ROLE!r}, got {sr!r}"
            )
        if ck not in OFFICIAL_TEST_CACHE_KINDS:
            raise ValueError(f"{label}.cache_kind invalid for official_test: {ck!r}")
        if contract["official_test_excluded"] is not False:
            raise ValueError(
                f"{label}.official_test_excluded must be False for official_test cache"
            )
        if contract.get("evaluation_only_locked") is not True:
            raise ValueError(
                f"{label}.evaluation_only_locked must be True for official_test cache"
            )
    else:
        if contract["official_test_excluded"] is not True:
            raise ValueError(f"{label}.official_test_excluded must be True")
        if sr not in VALID_SPLIT_ROLES:
            raise ValueError(
                f"{label}.split_role must be in {sorted(VALID_SPLIT_ROLES)}, got {sr!r}"
            )
        if ck not in VALID_CACHE_KINDS:
            raise ValueError(f"{label}.cache_kind invalid: {ck!r}")

    if ck in ALL_FEATURE_CACHE_KINDS:
        for req in (
            "encoder_model",
            "encoder_pretrained",
            "encoder_weights_sha256",
            "feature_dim",
            "preprocessing_id",
            "storage_dtype",
        ):
            if contract.get(req) is None:
                raise ValueError(f"{label} ({ck}) missing required feature field: {req!r}")
        if contract["storage_dtype"] not in VALID_STORAGE_DTYPES:
            raise ValueError(f"{label}.storage_dtype invalid: {contract['storage_dtype']!r}")
    if ck in ALL_DETECTOR_CACHE_KINDS:
        for req in (
            "detector_settings",
            "detector_weights_sha256",
            "coco_category_mapping_fingerprint",
        ):
            if contract.get(req) is None:
                raise ValueError(f"{label} ({ck}) missing required detector field: {req!r}")
        _validate_detector_settings_dict(contract["detector_settings"])
        if ck in ("dev_detector_crop_features", "test_detector_crop_features") and not contract.get(
            "candidate_cache_fingerprint"
        ):
            raise ValueError(
                f"{label} ({ck}) missing required field: 'candidate_cache_fingerprint'"
            )
    _validate_dependency_versions_dict(
        contract["dependency_versions"],
        include_ultralytics=(ck in ALL_DETECTOR_CACHE_KINDS),
    )


def verify_cache_binding_contract(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    strict_dependencies: bool = True,
    allow_official_test_eval: bool = False,
) -> dict[str, Any]:
    """Strictly verify an actual cache binding contract against expected values.

    Hard-fails with ``ValueError`` on ANY mismatch across schema, split/dataset/prompt
    fingerprints, encoder identity/weights/dim/preprocessing, crop policy, dtype,
    detector settings/weights/COCO mapping/candidate fingerprint, or dependency pins
    (when ``strict_dependencies=True``).
    """
    _validate_contract_structure(
        actual, "actual_contract", allow_official_test_eval=allow_official_test_eval
    )
    if not isinstance(expected, Mapping) or not expected:
        raise ValueError("expected_contract must be a non-empty mapping")

    actual_is_official_test = actual.get("split_role") == OFFICIAL_TEST_SPLIT_ROLE
    if not (allow_official_test_eval is True and actual_is_official_test):
        if "official_test_excluded" in expected and expected["official_test_excluded"] is not True:
            raise ValueError("expected_contract.official_test_excluded must be True")

    mismatches: list[str] = []

    for key, exp_val in expected.items():
        if key == "dependency_versions":
            if not strict_dependencies:
                continue
            if not isinstance(exp_val, Mapping):
                mismatches.append("dependency_versions: expected value must be a mapping")
                continue
            act_deps = actual.get("dependency_versions")
            if not isinstance(act_deps, Mapping):
                mismatches.append("dependency_versions: actual is missing or not a mapping")
                continue
            all_dep_keys = sorted(set(exp_val.keys()) | set(act_deps.keys()))
            for dkey in all_dep_keys:
                if dkey not in act_deps:
                    mismatches.append(
                        f"dependency_versions.{dkey}: missing in actual (expected={exp_val[dkey]!r})"
                    )
                elif dkey not in exp_val:
                    mismatches.append(
                        f"dependency_versions.{dkey}: unexpected extra key in actual ({act_deps[dkey]!r})"
                    )
                elif act_deps[dkey] != exp_val[dkey]:
                    mismatches.append(
                        f"dependency_versions.{dkey}: actual={act_deps[dkey]!r} != expected={exp_val[dkey]!r}"
                    )
            continue

        if key == "detector_settings":
            act_det = actual.get("detector_settings")
            if exp_val is None:
                if act_det is not None:
                    mismatches.append(
                        f"detector_settings: actual={act_det!r} != expected=None"
                    )
                continue
            if not isinstance(exp_val, Mapping) or not isinstance(act_det, Mapping):
                mismatches.append(
                    f"detector_settings: actual={act_det!r} != expected={exp_val!r}"
                )
                continue
            all_det_keys = sorted(set(exp_val.keys()) | set(act_det.keys()))
            for s_key in all_det_keys:
                if s_key not in act_det:
                    mismatches.append(
                        f"detector_settings.{s_key}: missing in actual (expected={exp_val[s_key]!r})"
                    )
                elif s_key not in exp_val:
                    mismatches.append(
                        f"detector_settings.{s_key}: unexpected extra key in actual ({act_det[s_key]!r})"
                    )
                elif act_det[s_key] != exp_val[s_key]:
                    mismatches.append(
                        f"detector_settings.{s_key}: actual={act_det[s_key]!r} != expected={exp_val[s_key]!r}"
                    )
            continue

        if key not in actual:
            mismatches.append(f"{key}: missing in actual (expected={exp_val!r})")
            continue
        act_val = actual[key]
        if type(act_val) is bool or type(exp_val) is bool:
            if act_val is not exp_val:
                mismatches.append(f"{key}: actual={act_val!r} != expected={exp_val!r}")
        elif act_val != exp_val:
            mismatches.append(f"{key}: actual={act_val!r} != expected={exp_val!r}")

    if mismatches:
        raise ValueError(
            "Cache binding contract verification failed:\n  - "
            + "\n  - ".join(mismatches)
        )

    return {
        "verified": True,
        "binding_fingerprint": compute_cache_binding_fingerprint(actual),
        "strict_dependencies": bool(strict_dependencies),
    }


# ---------------------------------------------------------------------------
# 3. Internal Helpers for Annotations, Encoders, Sharding, Storage Accounting
# ---------------------------------------------------------------------------


def _resolve_device(device: Optional[str] = None) -> str:
    import torch

    if device is None:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    resolved = str(device).strip()
    if resolved.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {resolved!r} is not available")
    return resolved


def _resolve_encoder(
    *,
    encoder: Any,
    encoder_model: Optional[str],
    encoder_pretrained: Optional[str],
    feature_dim: Optional[int],
    device: Optional[str],
) -> tuple[Any, str, str, int, str]:
    from .encoders import (
        FrozenOpenCLIPEncoder,
        assert_module_frozen,
        compute_module_weights_sha256,
    )

    if encoder is None:
        resolved_model = encoder_model or "MobileCLIP-S1"
        resolved_pretrained = encoder_pretrained or "datacompdr"
        resolved_dim = 512 if feature_dim is None else _checked_positive_int(feature_dim, "feature_dim")
        resolved_device = _resolve_device(device)
        enc = FrozenOpenCLIPEncoder(
            model_name=resolved_model,
            pretrained=resolved_pretrained,
            device=resolved_device,
            expected_dim=resolved_dim,
        )
    else:
        enc = encoder
        enc_dim = _checked_positive_int(getattr(enc, "feature_dim", None), "encoder.feature_dim")
        if feature_dim is not None and _checked_positive_int(feature_dim, "feature_dim") != enc_dim:
            raise ValueError(
                f"feature_dim={feature_dim} does not match encoder.feature_dim={enc_dim}"
            )
        resolved_dim = enc_dim
        enc_model = getattr(enc, "model_name", None)
        enc_pre = getattr(enc, "pretrained", None)
        if encoder_model is not None and enc_model is not None and encoder_model != enc_model:
            raise ValueError(
                f"encoder_model={encoder_model!r} does not match encoder.model_name={enc_model!r}"
            )
        if (
            encoder_pretrained is not None
            and enc_pre is not None
            and encoder_pretrained != enc_pre
        ):
            raise ValueError(
                f"encoder_pretrained={encoder_pretrained!r} does not match "
                f"encoder.pretrained={enc_pre!r}"
            )
        resolved_model = _checked_nonempty_str(
            enc_model or encoder_model or "MobileCLIP-S1", "encoder_model"
        )
        resolved_pretrained = _checked_nonempty_str(
            enc_pre or encoder_pretrained or "datacompdr", "encoder_pretrained"
        )

    assert_module_frozen(enc.module)
    weights_sha = compute_module_weights_sha256(enc.module)
    return enc, resolved_model, resolved_pretrained, resolved_dim, weights_sha


def _partition_image_ids(image_ids: Sequence[int], shard_size: int) -> list[list[int]]:
    sz = _checked_positive_int(shard_size, "shard_size")
    ordered = sorted(int(i) for i in image_ids)
    if len(set(ordered)) != len(ordered):
        raise ValueError("image_ids contains duplicate IDs")
    return [ordered[i : i + sz] for i in range(0, len(ordered), sz)]


def _scan_train_annotations_for_images(
    annotations_dir: str | Path,
    train_images_dir: str | Path,
    target_image_ids: Sequence[int],
) -> tuple[
    dict[int, str],
    dict[int, list[int]],
    dict[int, dict[tuple[float, float, float, float], dict[str, Any]]],
]:
    """Scan task_{1..14}_train.json strictly (never opens task_*_test.json).

    Returns:
      - file_name_by_id: image_id -> file_name
      - tasks_by_id: image_id -> sorted list of task_ids declaring this image
      - boxes_by_image: image_id -> {exact_bbox_key -> metadata(category_id=max, task_id, annotation_id, occurrences)}
    """
    ann_root = Path(annotations_dir)
    if not ann_root.is_dir():
        raise FileNotFoundError(f"annotations_dir not found: {ann_root}")
    images_root = Path(train_images_dir).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"train_images_dir not found: {images_root}")

    target_set = set(int(i) for i in target_image_ids)
    file_name_by_id: dict[int, str] = {}
    tasks_by_id: dict[int, list[int]] = defaultdict(list)
    boxes_by_image: dict[int, dict[tuple[float, float, float, float], dict[str, Any]]] = {
        img_id: {} for img_id in target_set
    }

    for task_id in TASK_NUMBERS:
        ann_path = ann_root / f"task_{task_id}_train.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Training annotation file not found: {ann_path}")
        raw = json.loads(ann_path.read_bytes())

        task_target_ids: set[int] = set()
        for im in raw["images"]:
            img_id = int(im["id"])
            if img_id not in target_set:
                continue
            fname = im.get("file_name")
            if not isinstance(fname, str) or not fname.strip():
                raise ValueError(
                    f"Missing file_name for image_id={img_id} in task_{task_id}_train.json"
                )
            if img_id in file_name_by_id and file_name_by_id[img_id] != fname:
                raise ValueError(
                    f"Conflicting file_name for image_id={img_id}: "
                    f"{file_name_by_id[img_id]!r} vs {fname!r}"
                )
            file_name_by_id[img_id] = fname
            tasks_by_id[img_id].append(task_id)
            task_target_ids.add(img_id)

        for ann in raw["annotations"]:
            img_id = int(ann["image_id"])
            if img_id not in task_target_ids:
                continue
            cat_id = ann["category_id"]
            if isinstance(cat_id, bool) or cat_id not in (0, 1):
                raise ValueError(
                    f"Invalid category_id {cat_id!r} for ann_id={ann.get('id')} in task {task_id}"
                )
            box_key = _exact_bbox_key(ann["bbox"])
            img_boxes = boxes_by_image[img_id]
            if box_key not in img_boxes:
                img_boxes[box_key] = {
                    "category_id": int(cat_id),
                    "task_id": task_id,
                    "annotation_id": ann["id"],
                    "occurrences": [
                        {
                            "task_id": task_id,
                            "annotation_id": ann["id"],
                            "category_id": int(cat_id),
                        }
                    ],
                }
            else:
                entry = img_boxes[box_key]
                entry["occurrences"].append(
                    {
                        "task_id": task_id,
                        "annotation_id": ann["id"],
                        "category_id": int(cat_id),
                    }
                )
                # Preferred (category_id == 1) in ANY task must always hard-fail if degenerate.
                if int(cat_id) == 1 and entry["category_id"] != 1:
                    entry["category_id"] = 1
                    entry["task_id"] = task_id
                    entry["annotation_id"] = ann["id"]

    missing_meta = sorted(target_set - set(file_name_by_id.keys()))
    if missing_meta:
        raise ValueError(
            f"{len(missing_meta)} split image IDs were not found in task_{{1..14}}_train.json "
            f"(e.g. {missing_meta[:5]})"
        )

    for img_id, fname in file_name_by_id.items():
        img_path = (images_root / fname).resolve()
        if not img_path.is_relative_to(images_root):
            raise ValueError(f"Image path escapes train_images_dir: {fname!r}")
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Referenced image missing on disk (image_id={img_id}): {img_path}"
            )
        tasks_by_id[img_id] = sorted(set(tasks_by_id[img_id]))

    return file_name_by_id, tasks_by_id, boxes_by_image


def _scan_test_annotations_for_images(
    annotations_dir: str | Path,
    test_images_dir: str | Path,
    *,
    fit_image_ids: Sequence[int],
    dev_image_ids: Sequence[int],
    allow_official_test_eval: bool = False,
    expected_test_count: Optional[int] = None,
) -> tuple[
    list[int],
    dict[int, str],
    dict[int, list[int]],
    dict[int, dict[tuple[float, float, float, float], dict[str, Any]]],
]:
    """Scan task_{1..14}_test.json ONLY when allow_official_test_eval=True.

    Strictly verifies 0 overlap with fit_image_ids U dev_image_ids and checks
    every referenced test image exists under test_images_dir without path traversal.
    """
    if allow_official_test_eval is not True:
        raise ValueError(
            "Refusing to open task_{1..14}_test.json: official test access is locked "
            "unless allow_official_test_eval=True is passed explicitly."
        )

    ann_root = Path(annotations_dir)
    if not ann_root.is_dir():
        raise FileNotFoundError(f"annotations_dir not found: {ann_root}")
    images_root = Path(test_images_dir).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"test_images_dir not found: {images_root}")

    train_union = {int(i) for i in fit_image_ids} | {int(i) for i in dev_image_ids}
    file_name_by_id: dict[int, str] = {}
    tasks_by_id: dict[int, list[int]] = defaultdict(list)
    boxes_by_image: dict[int, dict[tuple[float, float, float, float], dict[str, Any]]] = {}

    for task_id in TASK_NUMBERS:
        ann_path = ann_root / f"task_{task_id}_test.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Official test annotation file not found: {ann_path}")
        raw = json.loads(ann_path.read_bytes())

        task_image_ids: set[int] = set()
        for im in raw["images"]:
            img_id = int(im["id"])
            fname = im.get("file_name")
            if not isinstance(fname, str) or not fname.strip():
                raise ValueError(
                    f"Missing file_name for image_id={img_id} in task_{task_id}_test.json"
                )
            if img_id in file_name_by_id and file_name_by_id[img_id] != fname:
                raise ValueError(
                    f"Conflicting file_name for test image_id={img_id}: "
                    f"{file_name_by_id[img_id]!r} vs {fname!r}"
                )
            file_name_by_id[img_id] = fname
            tasks_by_id[img_id].append(task_id)
            task_image_ids.add(img_id)
            boxes_by_image.setdefault(img_id, {})

        for ann in raw["annotations"]:
            img_id = int(ann["image_id"])
            if img_id not in task_image_ids:
                continue
            cat_id = ann["category_id"]
            if isinstance(cat_id, bool) or cat_id not in (0, 1):
                raise ValueError(
                    f"Invalid category_id {cat_id!r} for ann_id={ann.get('id')} in task {task_id} test"
                )
            box_key = _exact_bbox_key(ann["bbox"])
            img_boxes = boxes_by_image[img_id]
            if box_key not in img_boxes:
                img_boxes[box_key] = {
                    "category_id": int(cat_id),
                    "task_id": task_id,
                    "annotation_id": ann["id"],
                }
            elif int(cat_id) == 1 and img_boxes[box_key]["category_id"] != 1:
                img_boxes[box_key]["category_id"] = 1
                img_boxes[box_key]["task_id"] = task_id
                img_boxes[box_key]["annotation_id"] = ann["id"]

    test_ids = sorted(file_name_by_id.keys())
    if not test_ids:
        raise ValueError("Official test annotations contain zero images")

    overlap = sorted(set(test_ids) & train_union)
    if overlap:
        raise ValueError(
            f"Official test image IDs overlap fit/dev split: {len(overlap)} overlapping "
            f"images detected (e.g. {overlap[:5]}); refusing to proceed."
        )

    if expected_test_count is not None:
        exp_test = _checked_positive_int(expected_test_count, "expected_test_count")
        if len(test_ids) != exp_test:
            raise ValueError(
                f"Official test unique image count mismatch: expected {exp_test}, got {len(test_ids)}"
            )

    for img_id, fname in file_name_by_id.items():
        img_path = (images_root / fname).resolve()
        if not img_path.is_relative_to(images_root):
            raise ValueError(f"Image path escapes test_images_dir: {fname!r}")
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Referenced test image missing on disk (image_id={img_id}): {img_path}"
            )
        tasks_by_id[img_id] = sorted(set(tasks_by_id[img_id]))

    return test_ids, file_name_by_id, tasks_by_id, boxes_by_image


def _export_or_verify_task_prompt_features(
    *,
    output_dir: Path,
    encoder: Any,
    encoder_model: str,
    encoder_pretrained: str,
    encoder_weights_sha256: str,
    feature_dim: int,
    prompts_fp: str,
    resume: bool,
    existing_sha256: Optional[str] = None,
) -> tuple[Path, str, int]:
    import torch

    prompt_path = output_dir / "task_prompt_features.pt"
    if resume and prompt_path.is_file():
        actual_sha = sha256_file(prompt_path)
        if existing_sha256 is not None and actual_sha != existing_sha256:
            raise ValueError(
                f"Corrupted task_prompt_features.pt on resume: "
                f"expected sha256={existing_sha256}, got {actual_sha}"
            )
        loaded = torch.load(str(prompt_path), map_location="cpu", weights_only=True)
        if not isinstance(loaded, Mapping):
            raise ValueError("Invalid task_prompt_features.pt payload")
        if loaded.get("task_prompts_fingerprint") != prompts_fp:
            raise ValueError("task_prompt_features.pt task_prompts_fingerprint mismatch")
        if loaded.get("encoder_weights_sha256") != encoder_weights_sha256:
            raise ValueError("task_prompt_features.pt encoder_weights_sha256 mismatch")
        if loaded.get("feature_dim") != feature_dim:
            raise ValueError("task_prompt_features.pt feature_dim mismatch")
        feats = loaded.get("features")
        if (
            not isinstance(feats, torch.Tensor)
            or feats.dtype != torch.float32
            or tuple(feats.shape) != (len(TASK_NUMBERS), feature_dim)
            or not bool(torch.isfinite(feats).all())
        ):
            raise ValueError("task_prompt_features.pt tensor validation failed")
        return prompt_path, actual_sha, int(prompt_path.stat().st_size)

    with torch.no_grad():
        encoded_map = encoder.encode_text_prompts(TASK_PROMPTS)
        ordered_vecs = []
        for tid in TASK_NUMBERS:
            vec = encoded_map[tid].detach().to(device="cpu", dtype=torch.float32)
            if tuple(vec.shape) != (feature_dim,):
                raise ValueError(
                    f"Task {tid} prompt embedding shape {tuple(vec.shape)} != ({feature_dim},)"
                )
            if not bool(torch.isfinite(vec).all()):
                raise RuntimeError(f"Non-finite prompt embedding for task {tid}")
            ordered_vecs.append(vec)
        stacked = torch.stack(ordered_vecs, dim=0).contiguous()

    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "task_prompts_fingerprint": prompts_fp,
        "encoder_model": encoder_model,
        "encoder_pretrained": encoder_pretrained,
        "encoder_weights_sha256": encoder_weights_sha256,
        "feature_dim": int(feature_dim),
        "dtype": "float32",
        "task_ids": list(TASK_NUMBERS),
        "prompts": {str(t): TASK_PROMPTS[t] for t in TASK_NUMBERS},
        "features": stacked,
    }
    _atomic_torch_save(prompt_path, payload)
    return prompt_path, sha256_file(prompt_path), int(prompt_path.stat().st_size)


def _check_existing_resume_state(
    *,
    output_dir: Path,
    binding_contract: Mapping[str, Any],
    binding_fingerprint: str,
    shard_size: int,
    sorted_image_ids: list[int],
    resume: bool,
    allow_official_test_eval: bool = False,
) -> tuple[dict[int, dict[str, Any]], Optional[str]]:
    """Verify resume compatibility and already-completed shard hashes.

    Returns (verified_completed_shards_by_index, existing_task_prompts_sha256).
    """
    progress_path = output_dir / "shard_progress.json"
    manifest_path = output_dir / "cache_manifest.json"
    shards_dir = output_dir / "shards"

    if not resume:
        if shards_dir.is_dir():
            shutil.rmtree(shards_dir)
        for stale in (progress_path, manifest_path):
            if stale.is_file():
                stale.unlink()
        return {}, None

    existing_state: Optional[dict[str, Any]] = None
    if progress_path.is_file():
        existing_state = _load_strict_json(progress_path)
    elif manifest_path.is_file():
        existing_state = _load_strict_json(manifest_path)

    if existing_state is None:
        return {}, None

    existing_contract = existing_state.get("binding_contract")
    if not isinstance(existing_contract, Mapping):
        raise ValueError("Existing cache state missing valid 'binding_contract'")
    verify_cache_binding_contract(
        existing_contract,
        binding_contract,
        strict_dependencies=True,
        allow_official_test_eval=allow_official_test_eval,
    )
    if existing_state.get("binding_fingerprint") != binding_fingerprint:
        raise ValueError(
            f"Existing cache binding_fingerprint mismatch: "
            f"{existing_state.get('binding_fingerprint')!r} != {binding_fingerprint!r}"
        )
    if existing_state.get("shard_size") != shard_size:
        raise ValueError(
            f"Existing cache shard_size mismatch: "
            f"{existing_state.get('shard_size')!r} != {shard_size!r}"
        )
    if existing_state.get("image_ids") != sorted_image_ids:
        raise ValueError("Existing cache image_ids do not match current split image_ids")

    raw_completed: dict[int, dict[str, Any]] = {}
    if isinstance(existing_state.get("completed_shards"), Mapping):
        for k, v in existing_state["completed_shards"].items():
            raw_completed[int(k)] = dict(v)
    elif isinstance(existing_state.get("shards"), list):
        for entry in existing_state["shards"]:
            raw_completed[int(entry["shard_index"])] = dict(entry)

    verified_completed: dict[int, dict[str, Any]] = {}
    for shard_idx, meta in sorted(raw_completed.items()):
        rel_path = meta.get("rel_path")
        expected_sha = meta.get("sha256")
        if not isinstance(rel_path, str) or not isinstance(expected_sha, str):
            raise ValueError(
                f"Malformed completed shard metadata for shard {shard_idx}"
            )
        shard_file = (output_dir / rel_path).resolve()
        if not shard_file.is_relative_to(output_dir.resolve()):
            raise ValueError(f"Shard path escapes cache directory: {rel_path!r}")
        if not shard_file.is_file():
            raise ValueError(
                f"Already-completed shard {shard_idx} is missing on disk ({shard_file}); "
                f"refusing to silently continue (pass resume=False to rebuild)."
            )
        actual_sha = sha256_file(shard_file)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Corrupted completed shard {shard_idx} ({shard_file}): "
                f"expected sha256={expected_sha}, got {actual_sha} "
                f"(pass resume=False to rebuild)."
            )
        verified_completed[shard_idx] = meta

    existing_prompt_sha: Optional[str] = None
    tp_meta = existing_state.get("task_prompt_features")
    if isinstance(tp_meta, Mapping) and isinstance(tp_meta.get("sha256"), str):
        existing_prompt_sha = tp_meta["sha256"]

    return verified_completed, existing_prompt_sha


def _write_manifest_with_exact_storage_usage(
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    shard_bytes_total: int,
    task_prompts_bytes: int,
    progress_bytes: int,
    shard_count: int,
    storage_dtype: Optional[str],
) -> dict[str, Any]:
    """Write cache_manifest.json atomically with exact measured manifest_bytes & total_bytes."""
    manifest_bytes_est = 0
    for _ in range(3):
        manifest["storage_usage"] = {
            "total_bytes": (
                shard_bytes_total + task_prompts_bytes + progress_bytes + manifest_bytes_est
            ),
            "shard_bytes_total": shard_bytes_total,
            "task_prompts_bytes": task_prompts_bytes,
            "progress_bytes": progress_bytes,
            "manifest_bytes": manifest_bytes_est,
            "shard_count": shard_count,
            "storage_dtype": storage_dtype,
        }
        serialized = json.dumps(to_json_native(manifest), indent=2, allow_nan=False) + "\n"
        actual_bytes = len(serialized.encode("utf-8"))
        if actual_bytes == manifest_bytes_est:
            _atomic_write_text(manifest_path, serialized)
            return to_json_native(manifest)
        manifest_bytes_est = actual_bytes

    # Final write after convergence
    manifest["storage_usage"]["manifest_bytes"] = manifest_bytes_est
    manifest["storage_usage"]["total_bytes"] = (
        shard_bytes_total + task_prompts_bytes + progress_bytes + manifest_bytes_est
    )
    _atomic_write_json(manifest_path, manifest)
    return to_json_native(manifest)


# ---------------------------------------------------------------------------
# 4. Resumable Sharded GT-Crop Feature Cache Builder (Req 2)
# ---------------------------------------------------------------------------


def build_sharded_gt_crop_feature_cache(
    *,
    annotations_dir: str | Path,
    train_images_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    split_role: str,
    output_dir: str | Path,
    encoder: Any = None,
    encoder_model: Optional[str] = None,
    encoder_pretrained: Optional[str] = None,
    feature_dim: Optional[int] = None,
    preprocessing_id: str = DEFAULT_PREPROCESSING_ID,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
    shard_size: int = 512,
    batch_size: int = 64,
    resume: bool = True,
    device: Optional[str] = None,
    expected_fit_count: Optional[int] = None,
    expected_dev_count: Optional[int] = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Build a resumable, sharded deterministic GT-crop feature cache (fit or dev only).

    Defaults to ``storage_dtype="float32"`` for the first full baseline.
    ``storage_dtype="float16"`` is supported strictly as an explicitly labeled optional
    precision experiment with its own separate ``binding_fingerprint`` (FP16 storage is
    NOT numerically identical to FP32 and must never share bindings with FP32).
    """
    t0 = time.perf_counter()
    if split_role not in VALID_SPLIT_ROLES:
        raise ValueError(
            f"split_role must be 'fit' or 'dev' (official 'test' is disabled), got {split_role!r}"
        )
    if storage_dtype not in VALID_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {sorted(VALID_STORAGE_DTYPES)}, got {storage_dtype!r}"
        )
    shard_sz = _checked_positive_int(shard_size, "shard_size")
    batch_sz = _checked_positive_int(batch_size, "batch_size")

    from PIL import Image
    import torch
    from .encoders import assert_module_frozen, compute_module_weights_sha256

    torch_storage_dtype = torch.float16 if storage_dtype == "float16" else torch.float32

    split_data = load_verified_split(
        split_path,
        expected_fit_count=expected_fit_count,
        expected_dev_count=expected_dev_count,
    )
    target_ids = sorted(
        split_data["fit_image_ids"] if split_role == "fit" else split_data["dev_image_ids"]
    )
    prompts_fp = compute_task_prompts_fingerprint(TASK_PROMPTS)

    enc, resolved_model, resolved_pretrained, resolved_dim, weights_sha_before = (
        _resolve_encoder(
            encoder=encoder,
            encoder_model=encoder_model,
            encoder_pretrained=encoder_pretrained,
            feature_dim=feature_dim,
            device=device,
        )
    )

    binding_contract = build_cache_binding_contract(
        cache_kind="gt_crop_features",
        split_role=split_role,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
        encoder_model=resolved_model,
        encoder_pretrained=resolved_pretrained,
        encoder_weights_sha256=weights_sha_before,
        feature_dim=resolved_dim,
        preprocessing_id=preprocessing_id,
        crop_policy=CROP_POLICY_ID,
        storage_dtype=storage_dtype,
        compute_dtype="float32",
    )
    binding_fp = compute_cache_binding_fingerprint(binding_contract)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "shard_progress.json"
    manifest_path = out_dir / "cache_manifest.json"

    completed_shards, existing_prompt_sha = _check_existing_resume_state(
        output_dir=out_dir,
        binding_contract=binding_contract,
        binding_fingerprint=binding_fp,
        shard_size=shard_sz,
        sorted_image_ids=target_ids,
        resume=resume,
    )

    prompt_path, prompt_sha, prompt_bytes = _export_or_verify_task_prompt_features(
        output_dir=out_dir,
        encoder=enc,
        encoder_model=resolved_model,
        encoder_pretrained=resolved_pretrained,
        encoder_weights_sha256=weights_sha_before,
        feature_dim=resolved_dim,
        prompts_fp=prompts_fp,
        resume=resume,
        existing_sha256=existing_prompt_sha,
    )
    task_prompt_meta = {
        "rel_path": "task_prompt_features.pt",
        "sha256": prompt_sha,
        "size_bytes": prompt_bytes,
        "dtype": "float32",
        "num_tasks": len(TASK_NUMBERS),
        "task_prompts_fingerprint": prompts_fp,
    }

    partitions = _partition_image_ids(target_ids, shard_sz)
    all_shards_already_done = len(completed_shards) == len(partitions)

    file_name_by_id: dict[int, str] = {}
    boxes_by_image: dict[int, dict[tuple[float, float, float, float], dict[str, Any]]] = {}
    if not all_shards_already_done:
        file_name_by_id, _, boxes_by_image = _scan_train_annotations_for_images(
            annotations_dir, train_images_dir, target_ids
        )
    images_root = Path(train_images_dir).resolve()

    shards_built = 0
    shards_resumed = 0
    images_processed_this_run = 0
    crops_encoded_this_run = 0

    for shard_idx, shard_image_ids in enumerate(partitions):
        if shard_idx in completed_shards:
            shards_resumed += 1
            continue

        rel_path = f"shards/shard_{shard_idx:04d}.pt"
        shard_path = out_dir / rel_path

        shard_boxes: list[list[float]] = []
        shard_feats_chunks: list[Any] = []
        image_offsets: list[int] = [0]
        shard_skipped: list[dict[str, Any]] = []

        for img_id in shard_image_ids:
            img_path = (images_root / file_name_by_id[img_id]).resolve()
            box_meta_map = boxes_by_image[img_id]
            ordered_box_keys = sorted(box_meta_map.keys())

            crops = []
            valid_boxes: list[list[float]] = []

            if ordered_box_keys:
                with Image.open(img_path) as raw_img:
                    rgb_img = raw_img.convert("RGB")
                    for box_key in ordered_box_keys:
                        meta = box_meta_map[box_key]
                        crop, skip_rec = crop_box_xywh(
                            rgb_img,
                            box_key,
                            category_id=meta["category_id"],
                            task_id=meta["task_id"],
                            image_id=img_id,
                            annotation_id=meta["annotation_id"],
                        )
                        if skip_rec is not None:
                            skip_rec["occurrences"] = list(meta["occurrences"])
                            shard_skipped.append(skip_rec)
                            continue
                        crops.append(crop)
                        valid_boxes.append(list(box_key))

            if crops:
                with torch.no_grad():
                    for start in range(0, len(crops), batch_sz):
                        batch_crops = crops[start : start + batch_sz]
                        feats_fp32 = (
                            enc.encode_crops(batch_crops)
                            .detach()
                            .to(device="cpu", dtype=torch.float32)
                        )
                        if tuple(feats_fp32.shape) != (len(batch_crops), resolved_dim):
                            raise RuntimeError(
                                f"Encoder returned unexpected shape {tuple(feats_fp32.shape)}, "
                                f"expected ({len(batch_crops)}, {resolved_dim})"
                            )
                        if not bool(torch.isfinite(feats_fp32).all()):
                            raise RuntimeError(
                                f"Frozen encoder produced non-finite embeddings for image_id={img_id}"
                            )
                        feats_stored = feats_fp32.to(dtype=torch_storage_dtype).contiguous()
                        if not bool(torch.isfinite(feats_stored).all()):
                            raise RuntimeError(
                                f"Storage dtype cast ({storage_dtype}) produced non-finite "
                                f"embeddings for image_id={img_id}"
                            )
                        shard_feats_chunks.append(feats_stored)

                shard_boxes.extend(valid_boxes)
                crops_encoded_this_run += len(valid_boxes)

            image_offsets.append(len(shard_boxes))
            images_processed_this_run += 1

        if shard_feats_chunks:
            shard_features = torch.cat(shard_feats_chunks, dim=0).contiguous()
        else:
            shard_features = torch.zeros(
                (0, resolved_dim), dtype=torch_storage_dtype
            ).contiguous()

        shard_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "gt_crop_features",
            "split_role": split_role,
            "shard_index": shard_idx,
            "binding_fingerprint": binding_fp,
            "storage_dtype": storage_dtype,
            "feature_dim": int(resolved_dim),
            "image_ids": list(shard_image_ids),
            "image_offsets": image_offsets,
            "boxes": shard_boxes,
            "features": shard_features,
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        _atomic_torch_save(shard_path, shard_payload)

        shard_entry = {
            "shard_index": shard_idx,
            "rel_path": rel_path,
            "sha256": sha256_file(shard_path),
            "size_bytes": int(shard_path.stat().st_size),
            "num_images": len(shard_image_ids),
            "num_boxes": len(shard_boxes),
            "first_image_id": shard_image_ids[0],
            "last_image_id": shard_image_ids[-1],
            "image_ids": list(shard_image_ids),
            "skipped_degenerate_boxes_count": len(shard_skipped),
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        completed_shards[shard_idx] = shard_entry
        shards_built += 1

        progress_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "gt_crop_features",
            "split_role": split_role,
            "official_test_excluded": True,
            "official_test_evaluated": False,
            "binding_contract": binding_contract,
            "binding_fingerprint": binding_fp,
            "shard_size": shard_sz,
            "total_shards": len(partitions),
            "image_ids": target_ids,
            "task_prompt_features": task_prompt_meta,
            "completed_shards": {
                str(idx): completed_shards[idx] for idx in sorted(completed_shards)
            },
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(progress_path, progress_payload)
        _log_progress(
            f"[gt:{split_role}] shard {shard_idx + 1}/{len(partitions)} written "
            f"({len(shard_image_ids)} imgs, {len(shard_boxes)} crops)"
        )

    assert_module_frozen(enc.module)
    weights_sha_after = compute_module_weights_sha256(enc.module)
    if weights_sha_before != weights_sha_after:
        raise RuntimeError(
            f"Frozen encoder weights mutated during GT cache build: "
            f"{weights_sha_before} != {weights_sha_after}"
        )

    ordered_shards = [completed_shards[i] for i in range(len(partitions))]
    all_skipped: list[dict[str, Any]] = []
    for entry in ordered_shards:
        all_skipped.extend(entry.get("skipped_degenerate_boxes", []))

    total_boxes = sum(int(entry["num_boxes"]) for entry in ordered_shards)
    shard_bytes_total = sum(int(entry["size_bytes"]) for entry in ordered_shards)
    progress_bytes = int(progress_path.stat().st_size) if progress_path.is_file() else 0
    wall_seconds = max(time.perf_counter() - t0, 1e-9)

    manifest: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_kind": "gt_crop_features",
        "split_role": split_role,
        "official_test_excluded": True,
        "official_test_evaluated": False,
        "silent_whole_image_fallback_used": False,
        "dataset_fingerprint": split_data["dataset_fingerprint"],
        "split_fingerprint": split_data["split_fingerprint"],
        "task_prompts_fingerprint": prompts_fp,
        "binding_contract": binding_contract,
        "binding_fingerprint": binding_fp,
        "encoder": {
            "model_name": resolved_model,
            "pretrained": resolved_pretrained,
            "feature_dim": int(resolved_dim),
            "weights_sha256_before": weights_sha_before,
            "weights_sha256_after": weights_sha_after,
            "encoder_frozen_verified": True,
            "device": str(getattr(enc, "device", device or "cpu")),
        },
        "shard_size": shard_sz,
        "batch_size": batch_sz,
        "num_images": len(target_ids),
        "num_shards": len(ordered_shards),
        "total_boxes": total_boxes,
        "image_ids": target_ids,
        "task_prompt_features": task_prompt_meta,
        "shards": ordered_shards,
        "skipped_degenerate_boxes_count": len(all_skipped),
        "skipped_degenerate_boxes": all_skipped,
        "timing": {
            "wall_clock_seconds": round(wall_seconds, 6),
            "shards_built": shards_built,
            "shards_resumed": shards_resumed,
            "images_processed_this_run": images_processed_this_run,
            "crops_encoded_this_run": crops_encoded_this_run,
            "images_per_second": round(images_processed_this_run / wall_seconds, 4),
            "crops_per_second": round(crops_encoded_this_run / wall_seconds, 4),
        },
        "git": collect_git_state(repo_root=repo_root),
        "environment": collect_environment(),
    }

    return _write_manifest_with_exact_storage_usage(
        manifest_path,
        manifest,
        shard_bytes_total=shard_bytes_total,
        task_prompts_bytes=prompt_bytes,
        progress_bytes=progress_bytes,
        shard_count=len(ordered_shards),
        storage_dtype=storage_dtype,
    )


# ---------------------------------------------------------------------------
# 5. Sharded Feature Cache Reader (GT-Crop & Detector-Crop)
# ---------------------------------------------------------------------------


class ShardedFeatureCacheReader:
    """Bounded-RAM LRU reader for sharded `.pt` feature caches (weights_only=True)."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_contract: Optional[Mapping[str, Any]] = None,
        strict_dependencies: bool = True,
        max_cached_shards: int = 4,
        allow_official_test_eval: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(f"Feature cache directory not found: {self.cache_dir}")
        self.max_cached_shards = _checked_positive_int(
            max_cached_shards, "max_cached_shards"
        )

        manifest = _load_strict_json(self.cache_dir / "cache_manifest.json")
        manifest_ck = manifest.get("cache_kind")
        manifest_sr = manifest.get("split_role")
        is_official_test = (
            manifest_ck == "test_detector_crop_features"
            or manifest_sr == OFFICIAL_TEST_SPLIT_ROLE
        )
        if is_official_test:
            if allow_official_test_eval is not True:
                raise ValueError(
                    "Refusing to open official_test feature cache without allow_official_test_eval=True"
                )
            if manifest_ck != "test_detector_crop_features":
                raise ValueError(
                    f"Expected official_test cache_kind='test_detector_crop_features', got {manifest_ck!r}"
                )
            if manifest_sr != OFFICIAL_TEST_SPLIT_ROLE:
                raise ValueError(
                    f"Expected official_test split_role={OFFICIAL_TEST_SPLIT_ROLE!r}, got {manifest_sr!r}"
                )
            if manifest.get("official_test_excluded") is not False:
                raise ValueError(
                    "Official test feature cache manifest must have official_test_excluded == False"
                )
            if manifest.get("evaluation_only_locked") is not True:
                raise ValueError(
                    "Official test feature cache manifest must have evaluation_only_locked == True"
                )
        else:
            if manifest_ck not in FEATURE_CACHE_KINDS:
                raise ValueError(
                    f"Expected feature cache_kind in {sorted(FEATURE_CACHE_KINDS)}, "
                    f"got {manifest_ck!r}"
                )
            if manifest.get("official_test_excluded") is not True:
                raise ValueError("Feature cache manifest must have official_test_excluded == True")
            if manifest.get("official_test_evaluated") is not False:
                raise ValueError("Feature cache manifest must have official_test_evaluated == False")

        contract = manifest.get("binding_contract")
        _validate_contract_structure(
            contract,
            "manifest.binding_contract",
            allow_official_test_eval=allow_official_test_eval,
        )
        recomputed_fp = compute_cache_binding_fingerprint(contract)
        if manifest.get("binding_fingerprint") != recomputed_fp:
            raise ValueError(
                f"Manifest binding_fingerprint mismatch: "
                f"expected {recomputed_fp}, found {manifest.get('binding_fingerprint')!r}"
            )

        if expected_contract is not None:
            verify_cache_binding_contract(
                contract,
                expected_contract,
                strict_dependencies=strict_dependencies,
                allow_official_test_eval=allow_official_test_eval,
            )

        self.manifest: dict[str, Any] = manifest
        self.binding_contract: dict[str, Any] = dict(contract)
        self.binding_fingerprint: str = recomputed_fp
        self.cache_kind: str = str(contract["cache_kind"])
        self.split_role: str = str(contract["split_role"])
        self.storage_dtype: str = str(contract["storage_dtype"])
        self.feature_dim: int = int(contract["feature_dim"])

        self._shard_meta: dict[int, dict[str, Any]] = {}
        self._image_to_shard: dict[int, int] = {}
        for entry in manifest.get("shards", []):
            sidx = int(entry["shard_index"])
            self._shard_meta[sidx] = dict(entry)
            for img_id in entry["image_ids"]:
                iid = int(img_id)
                if iid in self._image_to_shard:
                    raise ValueError(f"Duplicate image_id {iid} across feature cache shards")
                self._image_to_shard[iid] = sidx

        manifest_ids = [int(i) for i in manifest.get("image_ids", [])]
        if sorted(self._image_to_shard.keys()) != sorted(manifest_ids):
            raise ValueError("Shard image_ids do not exactly match manifest image_ids")
        self.image_ids: tuple[int, ...] = tuple(sorted(manifest_ids))

        self._lru: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._task_prompts_cache: Optional[dict[int, Any]] = None

    def get_task_prompts(self) -> dict[int, Any]:
        """Return `{task_id: Tensor([D], float32)}` verified against contract & SHA256."""
        import torch

        if self._task_prompts_cache is not None:
            return {tid: vec.clone() for tid, vec in self._task_prompts_cache.items()}

        tp_meta = self.manifest.get("task_prompt_features")
        if not isinstance(tp_meta, Mapping):
            raise ValueError("Feature cache manifest missing 'task_prompt_features'")
        tp_path = (self.cache_dir / tp_meta["rel_path"]).resolve()
        if not tp_path.is_relative_to(self.cache_dir):
            raise ValueError(f"task_prompt_features path escapes cache_dir: {tp_path}")
        if not tp_path.is_file():
            raise FileNotFoundError(f"task_prompt_features file not found: {tp_path}")

        actual_sha = sha256_file(tp_path)
        if actual_sha != tp_meta["sha256"]:
            raise ValueError(
                f"task_prompt_features.pt SHA256 mismatch: "
                f"expected {tp_meta['sha256']}, got {actual_sha}"
            )

        payload = torch.load(str(tp_path), map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError("task_prompt_features.pt must contain a mapping")
        if payload.get("task_prompts_fingerprint") != self.binding_contract["task_prompts_fingerprint"]:
            raise ValueError("task_prompt_features.pt task_prompts_fingerprint mismatch")
        if payload.get("encoder_weights_sha256") != self.binding_contract["encoder_weights_sha256"]:
            raise ValueError("task_prompt_features.pt encoder_weights_sha256 mismatch")
        if payload.get("feature_dim") != self.feature_dim:
            raise ValueError("task_prompt_features.pt feature_dim mismatch")

        task_ids = [int(t) for t in payload["task_ids"]]
        if task_ids != list(TASK_NUMBERS):
            raise ValueError(f"Unexpected task_ids in task_prompt_features.pt: {task_ids}")
        feats = payload["features"]
        if (
            not isinstance(feats, torch.Tensor)
            or feats.dtype != torch.float32
            or tuple(feats.shape) != (len(TASK_NUMBERS), self.feature_dim)
            or not bool(torch.isfinite(feats).all())
        ):
            raise ValueError("Invalid features tensor in task_prompt_features.pt")

        cached = {
            tid: feats[idx].detach().to(device="cpu", dtype=torch.float32).contiguous()
            for idx, tid in enumerate(task_ids)
        }
        self._task_prompts_cache = cached
        return {tid: vec.clone() for tid, vec in cached.items()}

    def _load_shard(self, shard_idx: int) -> dict[str, Any]:
        import torch

        if shard_idx in self._lru:
            self._lru.move_to_end(shard_idx)
            return self._lru[shard_idx]

        meta = self._shard_meta[shard_idx]
        shard_path = (self.cache_dir / meta["rel_path"]).resolve()
        if not shard_path.is_relative_to(self.cache_dir):
            raise ValueError(f"Shard path escapes cache_dir: {meta['rel_path']!r}")
        if not shard_path.is_file():
            raise FileNotFoundError(f"Feature shard file not found: {shard_path}")

        actual_sha = sha256_file(shard_path)
        if actual_sha != meta["sha256"]:
            raise ValueError(
                f"Feature shard {shard_idx} SHA256 mismatch: "
                f"expected {meta['sha256']}, got {actual_sha}"
            )

        raw = torch.load(str(shard_path), map_location="cpu", weights_only=True)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Feature shard {shard_idx} payload must be a mapping")
        if raw.get("binding_fingerprint") != self.binding_fingerprint:
            raise ValueError(
                f"Feature shard {shard_idx} binding_fingerprint mismatch: "
                f"{raw.get('binding_fingerprint')!r} != {self.binding_fingerprint!r}"
            )
        if raw.get("storage_dtype") != self.storage_dtype:
            raise ValueError(
                f"Feature shard {shard_idx} storage_dtype mismatch: "
                f"{raw.get('storage_dtype')!r} != {self.storage_dtype!r}"
            )
        if raw.get("feature_dim") != self.feature_dim:
            raise ValueError(
                f"Feature shard {shard_idx} feature_dim mismatch: "
                f"{raw.get('feature_dim')!r} != {self.feature_dim!r}"
            )

        shard_ids = [int(i) for i in raw["image_ids"]]
        if shard_ids != [int(i) for i in meta["image_ids"]]:
            raise ValueError(f"Feature shard {shard_idx} image_ids mismatch vs manifest")

        offsets = [int(o) for o in raw["image_offsets"]]
        boxes = raw["boxes"]
        features = raw["features"]
        expected_torch_dtype = (
            torch.float16 if self.storage_dtype == "float16" else torch.float32
        )
        if len(offsets) != len(shard_ids) + 1:
            raise ValueError(f"Feature shard {shard_idx} invalid image_offsets length")
        if offsets[0] != 0 or offsets[-1] != len(boxes):
            raise ValueError(f"Feature shard {shard_idx} inconsistent image_offsets bounds")
        if (
            not isinstance(features, torch.Tensor)
            or features.dtype != expected_torch_dtype
            or tuple(features.shape) != (len(boxes), self.feature_dim)
        ):
            raise ValueError(
                f"Feature shard {shard_idx} tensor shape/dtype mismatch: "
                f"got {type(features).__name__}"
            )
        if features.numel() > 0 and not bool(torch.isfinite(features).all()):
            raise ValueError(f"Feature shard {shard_idx} contains non-finite features")

        per_image_index: dict[int, tuple[dict[tuple[float, float, float, float], int], dict[tuple[float, float, float, float], Optional[int]]]] = {}
        for pos, img_id in enumerate(shard_ids):
            start = offsets[pos]
            end = offsets[pos + 1]
            if end < start:
                raise ValueError(f"Feature shard {shard_idx} non-monotonic offsets")
            exact_map: dict[tuple[float, float, float, float], int] = {}
            rounded_map: dict[tuple[float, float, float, float], Optional[int]] = {}
            for row_idx in range(start, end):
                ek = _exact_bbox_key(boxes[row_idx])
                exact_map[ek] = row_idx
                rk = _rounded_bbox_key(ek)
                if rk in rounded_map and rounded_map[rk] != row_idx:
                    rounded_map[rk] = None  # Ambiguous rounded key; require exact match
                else:
                    rounded_map[rk] = row_idx
            per_image_index[img_id] = (exact_map, rounded_map)

        entry = {
            "shard_index": shard_idx,
            "features": features,
            "num_boxes": len(boxes),
            "per_image_index": per_image_index,
        }
        self._lru[shard_idx] = entry
        while len(self._lru) > self.max_cached_shards:
            self._lru.popitem(last=False)
        return entry

    def get_box_features(self, image_id: int, bboxes: Sequence[Sequence[Any]]) -> Any:
        """Return `[N, D]` float32 tensor of cached box features in requested box order."""
        import torch

        iid = int(image_id)
        if iid not in self._image_to_shard:
            raise KeyError(f"image_id {iid} not found in feature cache {self.cache_dir}")

        bbox_list = list(bboxes)
        if not bbox_list:
            return torch.zeros((0, self.feature_dim), dtype=torch.float32)

        shard_idx = self._image_to_shard[iid]
        shard = self._load_shard(shard_idx)
        exact_map, rounded_map = shard["per_image_index"][iid]

        row_indices: list[int] = []
        for bbox in bbox_list:
            ek = _exact_bbox_key(bbox)
            row_idx = exact_map.get(ek)
            if row_idx is None:
                rk = _rounded_bbox_key(ek)
                cand_idx = rounded_map.get(rk)
                if cand_idx is not None:
                    row_idx = cand_idx
            if row_idx is None:
                raise KeyError(
                    f"bbox {list(ek)} not found in feature cache for image_id={iid}"
                )
            row_indices.append(row_idx)

        idx_tensor = torch.tensor(row_indices, dtype=torch.long)
        gathered = (
            shard["features"]
            .index_select(0, idx_tensor)
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
        )
        if not bool(torch.isfinite(gathered).all()):
            raise RuntimeError(f"Non-finite cached features loaded for image_id={iid}")
        return gathered

    def verify_all_shards(self) -> dict[str, Any]:
        """Verify task prompt features and every single feature shard on disk."""
        self.get_task_prompts()
        total_boxes = 0
        for shard_idx in sorted(self._shard_meta.keys()):
            # Evict so disk SHA256 + weights_only=True load is always re-verified
            self._lru.pop(shard_idx, None)
            loaded = self._load_shard(shard_idx)
            total_boxes += int(loaded["num_boxes"])
        return {
            "verified": True,
            "cache_kind": self.cache_kind,
            "split_role": self.split_role,
            "binding_fingerprint": self.binding_fingerprint,
            "shard_count": len(self._shard_meta),
            "total_images": len(self.image_ids),
            "total_boxes": total_boxes,
        }


# ---------------------------------------------------------------------------
# 6. Resumable Sharded Common Dev YOLO Candidate Cache (Req 3A)
# ---------------------------------------------------------------------------


def _compute_candidate_shard_content_sha256(
    image_ids: list[int], images_map: Mapping[str, Any]
) -> str:
    canonical_images = []
    for img_id in image_ids:
        entry = images_map[str(img_id)]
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
    return _canonical_sha256({"image_ids": image_ids, "images": canonical_images})


def _compute_sharded_candidate_cache_fingerprint(
    *,
    binding_contract: Mapping[str, Any],
    scope: str,
    image_ids: list[int],
    shard_entries: Sequence[Mapping[str, Any]],
    cache_kind: str = "dev_yolo_candidates",
    official_test_excluded: bool = True,
) -> str:
    payload: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "cache_kind": cache_kind,
        "scope": scope,
        "official_test_excluded": bool(official_test_excluded),
        "official_test_evaluated": False,
        "dataset_fingerprint": binding_contract["dataset_fingerprint"],
        "split_fingerprint": binding_contract["split_fingerprint"],
        "coco_category_mapping_fingerprint": binding_contract[
            "coco_category_mapping_fingerprint"
        ],
        "detector_settings": binding_contract["detector_settings"],
        "detector_weights_sha256": binding_contract["detector_weights_sha256"],
        "image_ids": sorted(int(i) for i in image_ids),
        "shards": [
            {
                "shard_index": int(s["shard_index"]),
                "content_sha256": str(s["content_sha256"]),
                "num_images": int(s["num_images"]),
                "total_candidates": int(s["total_candidates"]),
            }
            for s in sorted(shard_entries, key=lambda x: int(x["shard_index"]))
        ],
    }
    if cache_kind == "test_yolo_candidates":
        payload["evaluation_only_locked"] = True
    return _canonical_sha256(payload)


def build_sharded_dev_yolo_candidate_cache(
    *,
    annotations_dir: str | Path,
    train_images_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    output_dir: str | Path,
    detector: Any = None,
    detector_config: Optional[DetectorConfig] = None,
    weights_path: Optional[str | Path] = None,
    weights_dir: Optional[str | Path] = None,
    runtime_dir: Optional[str | Path] = None,
    shard_size: int = 512,
    resume: bool = True,
    expected_fit_count: Optional[int] = None,
    expected_dev_count: Optional[int] = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Build a resumable, sharded deterministic YOLOv8n candidate cache strictly on dev_image_ids."""
    t0 = time.perf_counter()
    shard_sz = _checked_positive_int(shard_size, "shard_size")

    from PIL import Image

    split_data = load_verified_split(
        split_path,
        expected_fit_count=expected_fit_count,
        expected_dev_count=expected_dev_count,
    )
    fit_set = set(split_data["fit_image_ids"])
    dev_ids = sorted(split_data["dev_image_ids"])
    if set(dev_ids) & fit_set:
        raise ValueError("dev_image_ids overlap fit_image_ids")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    if detector is None:
        cfg = detector_config if detector_config is not None else DetectorConfig()
        det_adapter = YOLOv8nDetectorAdapter(
            config=cfg,
            weights_path=weights_path,
            weights_dir=weights_dir,
            runtime_dir=runtime_dir,
        )
    else:
        if not hasattr(detector, "detect_image") or not hasattr(detector, "metadata"):
            raise TypeError(
                "detector must implement detect_image(image_pil, image_id=...) and metadata()"
            )
        det_adapter = detector

    det_meta = det_adapter.metadata()
    det_settings_bound = build_detector_settings_binding(det_meta)
    coco_fp = compute_coco_category_mapping_fingerprint()
    prompts_fp = compute_task_prompts_fingerprint(TASK_PROMPTS)

    raw_ul_ver = det_meta.get("ultralytics_version")
    dep_versions = collect_cache_dependency_versions(
        include_ultralytics=True,
        ultralytics_version_override=(
            str(raw_ul_ver).strip() if raw_ul_ver is not None and str(raw_ul_ver).strip() else None
        ),
    )

    binding_contract = build_cache_binding_contract(
        cache_kind="dev_yolo_candidates",
        split_role="dev",
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
        crop_policy=CROP_POLICY_ID,
        compute_dtype="float32",
        detector_settings=det_settings_bound,
        detector_weights_sha256=det_meta["weights_sha256"],
        coco_category_mapping_fingerprint=coco_fp,
        dependency_versions=dep_versions,
    )
    binding_fp = compute_cache_binding_fingerprint(binding_contract)

    progress_path = out_dir / "shard_progress.json"
    manifest_path = out_dir / "cache_manifest.json"

    completed_shards, _ = _check_existing_resume_state(
        output_dir=out_dir,
        binding_contract=binding_contract,
        binding_fingerprint=binding_fp,
        shard_size=shard_sz,
        sorted_image_ids=dev_ids,
        resume=resume,
    )

    partitions = _partition_image_ids(dev_ids, shard_sz)
    all_shards_already_done = len(completed_shards) == len(partitions)

    file_name_by_id: dict[int, str] = {}
    tasks_by_id: dict[int, list[int]] = {}
    if not all_shards_already_done:
        file_name_by_id, tasks_by_id, _ = _scan_train_annotations_for_images(
            annotations_dir, train_images_dir, dev_ids
        )
    images_root = Path(train_images_dir).resolve()

    shards_built = 0
    shards_resumed = 0
    images_processed_this_run = 0
    candidates_detected_this_run = 0

    for shard_idx, shard_image_ids in enumerate(partitions):
        if shard_idx in completed_shards:
            shards_resumed += 1
            continue

        rel_path = f"shards/cand_shard_{shard_idx:04d}.json"
        shard_path = out_dir / rel_path

        images_payload: dict[str, Any] = {}
        shard_skipped: list[dict[str, Any]] = []
        shard_empty_ids: list[int] = []
        shard_total_cands = 0

        for img_id in shard_image_ids:
            if img_id in fit_set:
                raise ValueError(
                    f"Refusing to run dev YOLO detector on fit image_id={img_id}"
                )
            fname = file_name_by_id[img_id]
            img_path = (images_root / fname).resolve()
            with Image.open(img_path) as raw_img:
                rgb_img = raw_img.convert("RGB")
                img_w, img_h = rgb_img.size
                det_result = det_adapter.detect_image(rgb_img, image_id=img_id)

            cands = list(det_result.get("candidates", []))
            skipped = list(det_result.get("skipped_degenerate_boxes", []))
            shard_skipped.extend(skipped)
            if not cands:
                shard_empty_ids.append(img_id)
            shard_total_cands += len(cands)
            candidates_detected_this_run += len(cands)
            images_processed_this_run += 1

            images_payload[str(img_id)] = {
                "image_id": img_id,
                "file_name": fname,
                "width": int(img_w),
                "height": int(img_h),
                "task_ids": list(tasks_by_id[img_id]),
                "num_candidates": len(cands),
                "candidates": cands,
            }

        content_sha = _compute_candidate_shard_content_sha256(
            shard_image_ids, images_payload
        )
        shard_doc = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "dev_yolo_candidates",
            "scope": FULL_DEV_CANDIDATE_SCOPE,
            "split_role": "dev",
            "official_test_excluded": True,
            "official_test_evaluated": False,
            "shard_index": shard_idx,
            "binding_fingerprint": binding_fp,
            "content_sha256": content_sha,
            "coco_category_mapping_fingerprint": coco_fp,
            "candidate_ordering_rule": CANDIDATE_ORDERING_RULE,
            "image_ids": list(shard_image_ids),
            "images": images_payload,
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
            "summary": {
                "num_images": len(shard_image_ids),
                "total_candidates": shard_total_cands,
                "empty_candidate_images": shard_empty_ids,
                "num_empty_candidate_images": len(shard_empty_ids),
                "total_skipped_degenerate_boxes": len(shard_skipped),
            },
        }
        _atomic_write_json(shard_path, shard_doc)

        shard_entry = {
            "shard_index": shard_idx,
            "rel_path": rel_path,
            "sha256": sha256_file(shard_path),
            "content_sha256": content_sha,
            "size_bytes": int(shard_path.stat().st_size),
            "num_images": len(shard_image_ids),
            "total_candidates": shard_total_cands,
            "empty_candidate_images": shard_empty_ids,
            "num_empty_candidate_images": len(shard_empty_ids),
            "first_image_id": shard_image_ids[0],
            "last_image_id": shard_image_ids[-1],
            "image_ids": list(shard_image_ids),
            "skipped_degenerate_boxes_count": len(shard_skipped),
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        completed_shards[shard_idx] = shard_entry
        shards_built += 1

        progress_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "dev_yolo_candidates",
            "scope": FULL_DEV_CANDIDATE_SCOPE,
            "split_role": "dev",
            "official_test_excluded": True,
            "official_test_evaluated": False,
            "binding_contract": binding_contract,
            "binding_fingerprint": binding_fp,
            "shard_size": shard_sz,
            "total_shards": len(partitions),
            "image_ids": dev_ids,
            "completed_shards": {
                str(idx): completed_shards[idx] for idx in sorted(completed_shards)
            },
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(progress_path, progress_payload)
        _log_progress(
            f"[dev_yolo] shard {shard_idx + 1}/{len(partitions)} written "
            f"({len(shard_image_ids)} imgs, {shard_total_cands} cands, "
            f"{len(shard_empty_ids)} empty)"
        )

    ordered_shards = [completed_shards[i] for i in range(len(partitions))]
    cache_fp = _compute_sharded_candidate_cache_fingerprint(
        binding_contract=binding_contract,
        scope=FULL_DEV_CANDIDATE_SCOPE,
        image_ids=dev_ids,
        shard_entries=ordered_shards,
    )

    total_candidates = sum(int(e["total_candidates"]) for e in ordered_shards)
    empty_images: list[int] = []
    all_skipped: list[dict[str, Any]] = []
    for entry in ordered_shards:
        empty_images.extend(int(i) for i in entry.get("empty_candidate_images", []))
        all_skipped.extend(entry.get("skipped_degenerate_boxes", []))
    empty_images.sort()

    shard_bytes_total = sum(int(e["size_bytes"]) for e in ordered_shards)
    progress_bytes = int(progress_path.stat().st_size) if progress_path.is_file() else 0
    wall_seconds = max(time.perf_counter() - t0, 1e-9)

    manifest: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_kind": "dev_yolo_candidates",
        "scope": FULL_DEV_CANDIDATE_SCOPE,
        "split_role": "dev",
        "official_test_excluded": True,
        "official_test_evaluated": False,
        "silent_whole_image_fallback_used": False,
        "dataset_fingerprint": split_data["dataset_fingerprint"],
        "split_fingerprint": split_data["split_fingerprint"],
        "coco_category_mapping_fingerprint": coco_fp,
        "candidate_ordering_rule": CANDIDATE_ORDERING_RULE,
        "binding_contract": binding_contract,
        "binding_fingerprint": binding_fp,
        "cache_fingerprint": cache_fp,
        "detector": det_meta,
        "shard_size": shard_sz,
        "num_images": len(dev_ids),
        "num_shards": len(ordered_shards),
        "image_ids": dev_ids,
        "summary": {
            "num_images": len(dev_ids),
            "total_candidates": total_candidates,
            "empty_candidate_images": empty_images,
            "num_empty_candidate_images": len(empty_images),
            "empty_candidate_rate": round(len(empty_images) / len(dev_ids), 6),
            "total_skipped_degenerate_boxes": len(all_skipped),
            "mean_candidates_per_image": round(total_candidates / len(dev_ids), 6),
        },
        "skipped_degenerate_boxes": all_skipped,
        "shards": ordered_shards,
        "timing": {
            "wall_clock_seconds": round(wall_seconds, 6),
            "shards_built": shards_built,
            "shards_resumed": shards_resumed,
            "images_processed_this_run": images_processed_this_run,
            "candidates_detected_this_run": candidates_detected_this_run,
            "images_per_second": round(images_processed_this_run / wall_seconds, 4),
            "candidates_per_second": round(
                candidates_detected_this_run / wall_seconds, 4
            ),
        },
        "git": collect_git_state(repo_root=repo_root),
        "environment": collect_environment(),
    }

    return _write_manifest_with_exact_storage_usage(
        manifest_path,
        manifest,
        shard_bytes_total=shard_bytes_total,
        task_prompts_bytes=0,
        progress_bytes=progress_bytes,
        shard_count=len(ordered_shards),
        storage_dtype=None,
    )


class ShardedCandidateCacheReader:
    """Bounded-RAM LRU reader for sharded JSON dev/official-test YOLO candidate caches."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_contract: Optional[Mapping[str, Any]] = None,
        strict_dependencies: bool = True,
        max_cached_shards: int = 4,
        allow_official_test_eval: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(
                f"Candidate cache directory not found: {self.cache_dir}"
            )
        self.max_cached_shards = _checked_positive_int(
            max_cached_shards, "max_cached_shards"
        )

        manifest = _load_strict_json(self.cache_dir / "cache_manifest.json")
        manifest_ck = manifest.get("cache_kind")
        manifest_sr = manifest.get("split_role")
        is_official_test = (
            manifest_ck == "test_yolo_candidates"
            or manifest_sr == OFFICIAL_TEST_SPLIT_ROLE
        )
        if is_official_test:
            if allow_official_test_eval is not True:
                raise ValueError(
                    "Refusing to open official_test candidate cache without allow_official_test_eval=True"
                )
            if manifest_ck != "test_yolo_candidates":
                raise ValueError(
                    f"Expected cache_kind='test_yolo_candidates', got {manifest_ck!r}"
                )
            if manifest.get("scope") != OFFICIAL_TEST_CANDIDATE_SCOPE:
                raise ValueError(
                    f"Expected scope={OFFICIAL_TEST_CANDIDATE_SCOPE!r}, got {manifest.get('scope')!r}"
                )
            if manifest_sr != OFFICIAL_TEST_SPLIT_ROLE:
                raise ValueError(
                    f"Official test candidate cache must have split_role={OFFICIAL_TEST_SPLIT_ROLE!r}, got {manifest_sr!r}"
                )
            if manifest.get("official_test_excluded") is not False:
                raise ValueError(
                    "Official test candidate cache must have official_test_excluded == False"
                )
            if manifest.get("evaluation_only_locked") is not True:
                raise ValueError(
                    "Official test candidate cache must have evaluation_only_locked == True"
                )
        else:
            if manifest_ck != "dev_yolo_candidates":
                raise ValueError(
                    f"Expected cache_kind='dev_yolo_candidates', got {manifest_ck!r}"
                )
            if manifest.get("scope") != FULL_DEV_CANDIDATE_SCOPE:
                raise ValueError(
                    f"Expected scope={FULL_DEV_CANDIDATE_SCOPE!r}, got {manifest.get('scope')!r}"
                )
            if manifest_sr != "dev":
                raise ValueError(
                    f"Candidate cache must have split_role='dev', got {manifest_sr!r}"
                )
            if manifest.get("official_test_excluded") is not True:
                raise ValueError("Candidate cache must have official_test_excluded == True")
            if manifest.get("official_test_evaluated") is not False:
                raise ValueError("Candidate cache must have official_test_evaluated == False")

        if manifest.get("candidate_ordering_rule") != CANDIDATE_ORDERING_RULE:
            raise ValueError("Candidate cache candidate_ordering_rule mismatch")
        if (
            manifest.get("coco_category_mapping_fingerprint")
            != compute_coco_category_mapping_fingerprint()
        ):
            raise ValueError("Candidate cache coco_category_mapping_fingerprint mismatch")

        contract = manifest.get("binding_contract")
        _validate_contract_structure(
            contract,
            "manifest.binding_contract",
            allow_official_test_eval=allow_official_test_eval,
        )
        recomputed_bfp = compute_cache_binding_fingerprint(contract)
        if manifest.get("binding_fingerprint") != recomputed_bfp:
            raise ValueError(
                f"Candidate cache binding_fingerprint mismatch: "
                f"expected {recomputed_bfp}, found {manifest.get('binding_fingerprint')!r}"
            )
        if expected_contract is not None:
            verify_cache_binding_contract(
                contract,
                expected_contract,
                strict_dependencies=strict_dependencies,
                allow_official_test_eval=allow_official_test_eval,
            )

        self._shard_meta: dict[int, dict[str, Any]] = {}
        self._image_to_shard: dict[int, int] = {}
        for entry in manifest.get("shards", []):
            sidx = int(entry["shard_index"])
            self._shard_meta[sidx] = dict(entry)
            for img_id in entry["image_ids"]:
                iid = int(img_id)
                if iid in self._image_to_shard:
                    raise ValueError(
                        f"Duplicate image_id {iid} across candidate cache shards"
                    )
                self._image_to_shard[iid] = sidx

        manifest_ids = [int(i) for i in manifest.get("image_ids", [])]
        if sorted(self._image_to_shard.keys()) != sorted(manifest_ids):
            raise ValueError("Candidate shard image_ids do not match manifest image_ids")

        recomputed_cfp = _compute_sharded_candidate_cache_fingerprint(
            binding_contract=contract,
            scope=str(manifest["scope"]),
            image_ids=manifest_ids,
            shard_entries=list(self._shard_meta.values()),
            cache_kind=str(manifest_ck),
            official_test_excluded=bool(manifest["official_test_excluded"]),
        )
        if manifest.get("cache_fingerprint") != recomputed_cfp:
            raise ValueError(
                f"Candidate cache_fingerprint mismatch: "
                f"expected {recomputed_cfp}, found {manifest.get('cache_fingerprint')!r}"
            )

        self.manifest: dict[str, Any] = manifest
        self.binding_contract: dict[str, Any] = dict(contract)
        self.binding_fingerprint: str = recomputed_bfp
        self.cache_fingerprint: str = recomputed_cfp
        self.cache_kind: str = str(manifest_ck)
        self.split_role: str = str(manifest_sr)
        self.image_ids: tuple[int, ...] = tuple(sorted(manifest_ids))
        self._lru: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def _validate_and_load_shard(self, shard_idx: int) -> dict[str, Any]:
        if shard_idx in self._lru:
            self._lru.move_to_end(shard_idx)
            return self._lru[shard_idx]

        meta = self._shard_meta[shard_idx]
        shard_path = (self.cache_dir / meta["rel_path"]).resolve()
        if not shard_path.is_relative_to(self.cache_dir):
            raise ValueError(f"Candidate shard path escapes cache_dir: {meta['rel_path']!r}")
        if not shard_path.is_file():
            raise FileNotFoundError(f"Candidate shard file not found: {shard_path}")

        actual_sha = sha256_file(shard_path)
        if actual_sha != meta["sha256"]:
            raise ValueError(
                f"Candidate shard {shard_idx} SHA256 mismatch: "
                f"expected {meta['sha256']}, got {actual_sha}"
            )

        shard_doc = _load_strict_json(shard_path)
        if shard_doc.get("binding_fingerprint") != self.binding_fingerprint:
            raise ValueError(f"Candidate shard {shard_idx} binding_fingerprint mismatch")
        shard_ids = [int(i) for i in shard_doc.get("image_ids", [])]
        if shard_ids != [int(i) for i in meta["image_ids"]]:
            raise ValueError(f"Candidate shard {shard_idx} image_ids mismatch vs manifest")

        images_map = shard_doc.get("images")
        if not isinstance(images_map, Mapping):
            raise ValueError(f"Candidate shard {shard_idx} missing 'images' mapping")
        if set(images_map.keys()) != {str(i) for i in shard_ids}:
            raise ValueError(f"Candidate shard {shard_idx} images keys mismatch")

        recomputed_content = _compute_candidate_shard_content_sha256(shard_ids, images_map)
        if recomputed_content != meta["content_sha256"]:
            raise ValueError(f"Candidate shard {shard_idx} content_sha256 mismatch")

        for img_id in shard_ids:
            rec = images_map[str(img_id)]
            w = int(rec["width"])
            h = int(rec["height"])
            cands = rec["candidates"]
            if not isinstance(cands, list) or rec.get("num_candidates") != len(cands):
                raise ValueError(
                    f"Candidate shard {shard_idx}, image {img_id}: invalid candidates list"
                )
            prev_key = None
            for idx, cand in enumerate(cands):
                if cand.get("candidate_index") != idx:
                    raise ValueError(
                        f"Candidate shard {shard_idx}, image {img_id}: candidate_index mismatch"
                    )
                bx, by, bw, bh = checked_box(cand["bbox"])
                if bx < -1e-9 or by < -1e-9 or (bx + bw) > w + 1e-6 or (by + bh) > h + 1e-6:
                    raise ValueError(
                        f"Candidate shard {shard_idx}, image {img_id}: bbox out of bounds"
                    )
                yolo_cls = int(cand["yolo_class_id"])
                exp_coco = map_yolo_class_to_coco_category_id(yolo_cls)
                if cand.get("coco_category_id") != exp_coco:
                    raise ValueError(
                        f"Candidate shard {shard_idx}, image {img_id}: coco_category_id mismatch"
                    )
                if cand.get("class_name") != YOLO_CLASS_NAMES[yolo_cls]:
                    raise ValueError(
                        f"Candidate shard {shard_idx}, image {img_id}: class_name mismatch"
                    )
                skey = _candidate_sort_key(cand)
                if prev_key is not None and skey < prev_key:
                    raise ValueError(
                        f"Candidate shard {shard_idx}, image {img_id}: ordering rule violated"
                    )
                prev_key = skey

        self._lru[shard_idx] = shard_doc
        while len(self._lru) > self.max_cached_shards:
            self._lru.popitem(last=False)
        return shard_doc

    def get_image_record(self, image_id: int) -> dict[str, Any]:
        """Return the full candidate record for one image_id (preserves candidates=[])."""
        iid = int(image_id)
        if iid not in self._image_to_shard:
            raise KeyError(
                f"image_id {iid} not found in candidate cache {self.cache_dir}"
            )
        shard_doc = self._validate_and_load_shard(self._image_to_shard[iid])
        rec = shard_doc["images"][str(iid)]
        return {
            "image_id": int(rec["image_id"]),
            "file_name": str(rec["file_name"]),
            "width": int(rec["width"]),
            "height": int(rec["height"]),
            "task_ids": list(rec["task_ids"]),
            "num_candidates": int(rec["num_candidates"]),
            "candidates": [dict(c, bbox=list(c["bbox"])) for c in rec["candidates"]],
        }

    def get_image_candidates(self, image_id: int) -> list[dict[str, Any]]:
        """Return ordered candidate dicts for image_id ([] for empty-candidate images)."""
        return self.get_image_record(image_id)["candidates"]

    def get_all_candidates_by_image(self) -> dict[int, list[dict[str, Any]]]:
        """Load and return `{image_id: [candidates]}` for every dev image in the cache."""
        out: dict[int, list[dict[str, Any]]] = {}
        for shard_idx in sorted(self._shard_meta.keys()):
            shard_doc = self._validate_and_load_shard(shard_idx)
            for img_id in shard_doc["image_ids"]:
                iid = int(img_id)
                rec = shard_doc["images"][str(iid)]
                out[iid] = [dict(c, bbox=list(c["bbox"])) for c in rec["candidates"]]
        return out

    def verify_all_shards(self) -> dict[str, Any]:
        """Verify every candidate shard SHA256, content digest, ordering, and COCO mapping."""
        total_cands = 0
        empty_count = 0
        for shard_idx in sorted(self._shard_meta.keys()):
            self._lru.pop(shard_idx, None)
            shard_doc = self._validate_and_load_shard(shard_idx)
            summary = shard_doc["summary"]
            total_cands += int(summary["total_candidates"])
            empty_count += int(summary["num_empty_candidate_images"])
        return {
            "verified": True,
            "cache_kind": self.cache_kind,
            "split_role": self.split_role,
            "binding_fingerprint": self.binding_fingerprint,
            "cache_fingerprint": self.cache_fingerprint,
            "shard_count": len(self._shard_meta),
            "total_images": len(self.image_ids),
            "total_candidates": total_cands,
            "num_empty_candidate_images": empty_count,
        }


# ---------------------------------------------------------------------------
# 7. Resumable Sharded Dev Detector-Crop Feature Cache Builder (Req 3B)
# ---------------------------------------------------------------------------


def build_sharded_dev_detector_crop_feature_cache(
    *,
    candidate_cache_dir: str | Path,
    train_images_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    output_dir: str | Path,
    encoder: Any = None,
    encoder_model: Optional[str] = None,
    encoder_pretrained: Optional[str] = None,
    feature_dim: Optional[int] = None,
    preprocessing_id: str = DEFAULT_PREPROCESSING_ID,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
    shard_size: int = 512,
    batch_size: int = 64,
    resume: bool = True,
    device: Optional[str] = None,
    expected_fit_count: Optional[int] = None,
    expected_dev_count: Optional[int] = None,
    strict_candidate_dependencies: bool = True,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Build a resumable sharded dev detector-crop feature cache bound to candidate cache + encoder.

    Defaults to ``storage_dtype="float32"`` for the first full baseline.
    ``storage_dtype="float16"`` is supported strictly as an explicitly labeled optional
    precision experiment with its own separate ``binding_fingerprint`` (FP16 storage is
    NOT numerically identical to FP32 and must never share bindings with FP32).
    """
    t0 = time.perf_counter()
    if storage_dtype not in VALID_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {sorted(VALID_STORAGE_DTYPES)}, got {storage_dtype!r}"
        )
    shard_sz = _checked_positive_int(shard_size, "shard_size")
    batch_sz = _checked_positive_int(batch_size, "batch_size")

    from PIL import Image
    import torch
    from .encoders import assert_module_frozen, compute_module_weights_sha256

    torch_storage_dtype = torch.float16 if storage_dtype == "float16" else torch.float32

    split_data = load_verified_split(
        split_path,
        expected_fit_count=expected_fit_count,
        expected_dev_count=expected_dev_count,
    )
    dev_ids = sorted(split_data["dev_image_ids"])

    cand_reader = ShardedCandidateCacheReader(
        candidate_cache_dir,
        expected_contract={
            "cache_kind": "dev_yolo_candidates",
            "split_role": "dev",
            "official_test_excluded": True,
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
        },
        strict_dependencies=strict_candidate_dependencies,
    )
    if list(cand_reader.image_ids) != dev_ids:
        raise ValueError(
            "Candidate cache image_ids do not exactly match verified split dev_image_ids"
        )
    cand_reader.verify_all_shards()

    prompts_fp = compute_task_prompts_fingerprint(TASK_PROMPTS)
    enc, resolved_model, resolved_pretrained, resolved_dim, weights_sha_before = (
        _resolve_encoder(
            encoder=encoder,
            encoder_model=encoder_model,
            encoder_pretrained=encoder_pretrained,
            feature_dim=feature_dim,
            device=device,
        )
    )

    cand_contract = cand_reader.binding_contract
    cand_ultralytics_ver = cand_contract["dependency_versions"].get("ultralytics")
    dep_versions = collect_cache_dependency_versions(
        include_ultralytics=True,
        ultralytics_version_override=cand_ultralytics_ver,
    )

    binding_contract = build_cache_binding_contract(
        cache_kind="dev_detector_crop_features",
        split_role="dev",
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
        encoder_model=resolved_model,
        encoder_pretrained=resolved_pretrained,
        encoder_weights_sha256=weights_sha_before,
        feature_dim=resolved_dim,
        preprocessing_id=preprocessing_id,
        crop_policy=CROP_POLICY_ID,
        storage_dtype=storage_dtype,
        compute_dtype="float32",
        detector_settings=cand_contract["detector_settings"],
        detector_weights_sha256=cand_contract["detector_weights_sha256"],
        coco_category_mapping_fingerprint=cand_contract[
            "coco_category_mapping_fingerprint"
        ],
        candidate_cache_fingerprint=cand_reader.cache_fingerprint,
        dependency_versions=dep_versions,
    )
    binding_fp = compute_cache_binding_fingerprint(binding_contract)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "shard_progress.json"
    manifest_path = out_dir / "cache_manifest.json"

    completed_shards, existing_prompt_sha = _check_existing_resume_state(
        output_dir=out_dir,
        binding_contract=binding_contract,
        binding_fingerprint=binding_fp,
        shard_size=shard_sz,
        sorted_image_ids=dev_ids,
        resume=resume,
    )

    prompt_path, prompt_sha, prompt_bytes = _export_or_verify_task_prompt_features(
        output_dir=out_dir,
        encoder=enc,
        encoder_model=resolved_model,
        encoder_pretrained=resolved_pretrained,
        encoder_weights_sha256=weights_sha_before,
        feature_dim=resolved_dim,
        prompts_fp=prompts_fp,
        resume=resume,
        existing_sha256=existing_prompt_sha,
    )
    task_prompt_meta = {
        "rel_path": "task_prompt_features.pt",
        "sha256": prompt_sha,
        "size_bytes": prompt_bytes,
        "dtype": "float32",
        "num_tasks": len(TASK_NUMBERS),
        "task_prompts_fingerprint": prompts_fp,
    }

    images_root = Path(train_images_dir).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"train_images_dir not found: {images_root}")

    partitions = _partition_image_ids(dev_ids, shard_sz)
    shards_built = 0
    shards_resumed = 0
    images_processed_this_run = 0
    crops_encoded_this_run = 0

    for shard_idx, shard_image_ids in enumerate(partitions):
        if shard_idx in completed_shards:
            shards_resumed += 1
            continue

        rel_path = f"shards/shard_{shard_idx:04d}.pt"
        shard_path = out_dir / rel_path

        shard_boxes: list[list[float]] = []
        shard_feats_chunks: list[Any] = []
        image_offsets: list[int] = [0]
        shard_skipped: list[dict[str, Any]] = []
        empty_images_in_shard: list[int] = []

        for img_id in shard_image_ids:
            rec = cand_reader.get_image_record(img_id)
            fname = rec["file_name"]
            img_path = (images_root / fname).resolve()
            if not img_path.is_relative_to(images_root):
                raise ValueError(f"Image path escapes train_images_dir: {fname!r}")
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Referenced dev image missing on disk (image_id={img_id}): {img_path}"
                )

            cands = rec["candidates"]
            if not cands:
                empty_images_in_shard.append(img_id)
                image_offsets.append(len(shard_boxes))
                images_processed_this_run += 1
                continue

            unique_box_keys = sorted({_exact_bbox_key(c["bbox"]) for c in cands})
            crops = []
            valid_boxes: list[list[float]] = []

            with Image.open(img_path) as raw_img:
                rgb_img = raw_img.convert("RGB")
                for box_key in unique_box_keys:
                    crop, skip_rec = crop_box_xywh(
                        rgb_img,
                        box_key,
                        category_id=0,
                        task_id=None,
                        image_id=img_id,
                        annotation_id=None,
                    )
                    if skip_rec is not None:
                        shard_skipped.append(skip_rec)
                        continue
                    crops.append(crop)
                    valid_boxes.append(list(box_key))

            if crops:
                with torch.no_grad():
                    for start in range(0, len(crops), batch_sz):
                        batch_crops = crops[start : start + batch_sz]
                        feats_fp32 = (
                            enc.encode_crops(batch_crops)
                            .detach()
                            .to(device="cpu", dtype=torch.float32)
                        )
                        if tuple(feats_fp32.shape) != (len(batch_crops), resolved_dim):
                            raise RuntimeError(
                                f"Encoder returned unexpected shape {tuple(feats_fp32.shape)}"
                            )
                        if not bool(torch.isfinite(feats_fp32).all()):
                            raise RuntimeError(
                                f"Frozen encoder produced non-finite detector-crop embeddings for image_id={img_id}"
                            )
                        feats_stored = feats_fp32.to(dtype=torch_storage_dtype).contiguous()
                        if not bool(torch.isfinite(feats_stored).all()):
                            raise RuntimeError(
                                f"Storage dtype cast ({storage_dtype}) produced non-finite "
                                f"detector-crop embeddings for image_id={img_id}"
                            )
                        shard_feats_chunks.append(feats_stored)

                shard_boxes.extend(valid_boxes)
                crops_encoded_this_run += len(valid_boxes)

            image_offsets.append(len(shard_boxes))
            images_processed_this_run += 1

        if shard_feats_chunks:
            shard_features = torch.cat(shard_feats_chunks, dim=0).contiguous()
        else:
            shard_features = torch.zeros(
                (0, resolved_dim), dtype=torch_storage_dtype
            ).contiguous()

        shard_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "dev_detector_crop_features",
            "split_role": "dev",
            "shard_index": shard_idx,
            "binding_fingerprint": binding_fp,
            "candidate_cache_fingerprint": cand_reader.cache_fingerprint,
            "storage_dtype": storage_dtype,
            "feature_dim": int(resolved_dim),
            "image_ids": list(shard_image_ids),
            "image_offsets": image_offsets,
            "boxes": shard_boxes,
            "features": shard_features,
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        _atomic_torch_save(shard_path, shard_payload)

        shard_entry = {
            "shard_index": shard_idx,
            "rel_path": rel_path,
            "sha256": sha256_file(shard_path),
            "size_bytes": int(shard_path.stat().st_size),
            "num_images": len(shard_image_ids),
            "num_boxes": len(shard_boxes),
            "empty_candidate_images": empty_images_in_shard,
            "num_empty_candidate_images": len(empty_images_in_shard),
            "first_image_id": shard_image_ids[0],
            "last_image_id": shard_image_ids[-1],
            "image_ids": list(shard_image_ids),
            "skipped_degenerate_boxes_count": len(shard_skipped),
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        completed_shards[shard_idx] = shard_entry
        shards_built += 1

        progress_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "dev_detector_crop_features",
            "split_role": "dev",
            "official_test_excluded": True,
            "official_test_evaluated": False,
            "binding_contract": binding_contract,
            "binding_fingerprint": binding_fp,
            "candidate_cache_fingerprint": cand_reader.cache_fingerprint,
            "shard_size": shard_sz,
            "total_shards": len(partitions),
            "image_ids": dev_ids,
            "task_prompt_features": task_prompt_meta,
            "completed_shards": {
                str(idx): completed_shards[idx] for idx in sorted(completed_shards)
            },
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(progress_path, progress_payload)
        _log_progress(
            f"[dev_det_feats] shard {shard_idx + 1}/{len(partitions)} written "
            f"({len(shard_image_ids)} imgs, {len(shard_boxes)} unique crops)"
        )

    assert_module_frozen(enc.module)
    weights_sha_after = compute_module_weights_sha256(enc.module)
    if weights_sha_before != weights_sha_after:
        raise RuntimeError(
            f"Frozen encoder weights mutated during detector feature cache build: "
            f"{weights_sha_before} != {weights_sha_after}"
        )

    ordered_shards = [completed_shards[i] for i in range(len(partitions))]
    all_skipped: list[dict[str, Any]] = []
    empty_images: list[int] = []
    for entry in ordered_shards:
        all_skipped.extend(entry.get("skipped_degenerate_boxes", []))
        empty_images.extend(int(i) for i in entry.get("empty_candidate_images", []))
    empty_images.sort()

    total_boxes = sum(int(e["num_boxes"]) for e in ordered_shards)
    shard_bytes_total = sum(int(e["size_bytes"]) for e in ordered_shards)
    progress_bytes = int(progress_path.stat().st_size) if progress_path.is_file() else 0
    wall_seconds = max(time.perf_counter() - t0, 1e-9)

    manifest: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_kind": "dev_detector_crop_features",
        "split_role": "dev",
        "official_test_excluded": True,
        "official_test_evaluated": False,
        "silent_whole_image_fallback_used": False,
        "dataset_fingerprint": split_data["dataset_fingerprint"],
        "split_fingerprint": split_data["split_fingerprint"],
        "task_prompts_fingerprint": prompts_fp,
        "candidate_cache_dir": str(Path(candidate_cache_dir).resolve()),
        "candidate_cache_fingerprint": cand_reader.cache_fingerprint,
        "candidate_cache_binding_fingerprint": cand_reader.binding_fingerprint,
        "binding_contract": binding_contract,
        "binding_fingerprint": binding_fp,
        "encoder": {
            "model_name": resolved_model,
            "pretrained": resolved_pretrained,
            "feature_dim": int(resolved_dim),
            "weights_sha256_before": weights_sha_before,
            "weights_sha256_after": weights_sha_after,
            "encoder_frozen_verified": True,
            "device": str(getattr(enc, "device", device or "cpu")),
        },
        "shard_size": shard_sz,
        "batch_size": batch_sz,
        "num_images": len(dev_ids),
        "num_shards": len(ordered_shards),
        "total_boxes": total_boxes,
        "num_empty_candidate_images": len(empty_images),
        "empty_candidate_images": empty_images,
        "image_ids": dev_ids,
        "task_prompt_features": task_prompt_meta,
        "shards": ordered_shards,
        "skipped_degenerate_boxes_count": len(all_skipped),
        "skipped_degenerate_boxes": all_skipped,
        "timing": {
            "wall_clock_seconds": round(wall_seconds, 6),
            "shards_built": shards_built,
            "shards_resumed": shards_resumed,
            "images_processed_this_run": images_processed_this_run,
            "crops_encoded_this_run": crops_encoded_this_run,
            "images_per_second": round(images_processed_this_run / wall_seconds, 4),
            "crops_per_second": round(crops_encoded_this_run / wall_seconds, 4),
        },
        "git": collect_git_state(repo_root=repo_root),
        "environment": collect_environment(),
    }

    return _write_manifest_with_exact_storage_usage(
        manifest_path,
        manifest,
        shard_bytes_total=shard_bytes_total,
        task_prompts_bytes=prompt_bytes,
        progress_bytes=progress_bytes,
        shard_count=len(ordered_shards),
        storage_dtype=storage_dtype,
    )


# ---------------------------------------------------------------------------
# 7B. Lock-Gated Official-Test Candidate & Detector-Crop Feature Cache Builders
# ---------------------------------------------------------------------------


def build_sharded_test_yolo_candidate_cache(
    *,
    annotations_dir: str | Path,
    test_images_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    output_dir: str | Path,
    allow_official_test_eval: bool = False,
    detector: Any = None,
    detector_config: Optional[DetectorConfig] = None,
    weights_path: Optional[str | Path] = None,
    weights_dir: Optional[str | Path] = None,
    runtime_dir: Optional[str | Path] = None,
    shard_size: int = 512,
    resume: bool = True,
    expected_test_count: Optional[int] = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Build a lock-gated resumable sharded YOLOv8n candidate cache on official test images.

    HARD-FAILS with ``ValueError`` unless ``allow_official_test_eval=True``.
    Strictly verifies 0 image overlap with ``fit_image_ids U dev_image_ids``.
    """
    if allow_official_test_eval is not True:
        raise ValueError(
            "build_sharded_test_yolo_candidate_cache is locked by default; "
            "pass allow_official_test_eval=True explicitly to build official test caches."
        )

    t0 = time.perf_counter()
    shard_sz = _checked_positive_int(shard_size, "shard_size")

    from PIL import Image

    split_data = load_verified_split(split_path)
    fit_ids = split_data["fit_image_ids"]
    dev_ids = split_data["dev_image_ids"]
    train_union = set(fit_ids) | set(dev_ids)

    test_ids, file_name_by_id, tasks_by_id, _ = _scan_test_annotations_for_images(
        annotations_dir,
        test_images_dir,
        fit_image_ids=fit_ids,
        dev_image_ids=dev_ids,
        allow_official_test_eval=True,
        expected_test_count=expected_test_count,
    )

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    if detector is None:
        cfg = (
            detector_config
            if detector_config is not None
            else DetectorConfig(
                detector_id="yolov8n",
                weights_name="yolov8n.pt",
                conf=0.2,
                iou=0.7,
                imgsz=640,
                max_det=300,
                expected_weights_sha256=VERIFIED_YOLOV8N_WEIGHTS_SHA256,
                expected_ultralytics_version=DEFAULT_PINNED_ULTRALYTICS_VERSION,
            )
        )
        det_adapter = YOLOv8nDetectorAdapter(
            config=cfg,
            weights_path=weights_path,
            weights_dir=weights_dir,
            runtime_dir=runtime_dir,
        )
    else:
        if not hasattr(detector, "detect_image") or not hasattr(detector, "metadata"):
            raise TypeError(
                "detector must implement detect_image(image_pil, image_id=...) and metadata()"
            )
        det_adapter = detector

    det_meta = det_adapter.metadata()
    det_settings_bound = build_detector_settings_binding(det_meta)
    coco_fp = compute_coco_category_mapping_fingerprint()
    prompts_fp = compute_task_prompts_fingerprint(TASK_PROMPTS)

    raw_ul_ver = det_meta.get("ultralytics_version")
    dep_versions = collect_cache_dependency_versions(
        include_ultralytics=True,
        ultralytics_version_override=(
            str(raw_ul_ver).strip()
            if raw_ul_ver is not None and str(raw_ul_ver).strip()
            else None
        ),
    )

    binding_contract = build_cache_binding_contract(
        cache_kind="test_yolo_candidates",
        split_role=OFFICIAL_TEST_SPLIT_ROLE,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
        crop_policy=CROP_POLICY_ID,
        compute_dtype="float32",
        detector_settings=det_settings_bound,
        detector_weights_sha256=det_meta["weights_sha256"],
        coco_category_mapping_fingerprint=coco_fp,
        dependency_versions=dep_versions,
        official_test_excluded=False,
        allow_official_test_eval=True,
    )
    binding_fp = compute_cache_binding_fingerprint(binding_contract)

    progress_path = out_dir / "shard_progress.json"
    manifest_path = out_dir / "cache_manifest.json"

    completed_shards, _ = _check_existing_resume_state(
        output_dir=out_dir,
        binding_contract=binding_contract,
        binding_fingerprint=binding_fp,
        shard_size=shard_sz,
        sorted_image_ids=test_ids,
        resume=resume,
        allow_official_test_eval=True,
    )

    partitions = _partition_image_ids(test_ids, shard_sz)
    images_root = Path(test_images_dir).resolve()

    shards_built = 0
    shards_resumed = 0
    images_processed_this_run = 0
    candidates_detected_this_run = 0

    for shard_idx, shard_image_ids in enumerate(partitions):
        if shard_idx in completed_shards:
            shards_resumed += 1
            continue

        rel_path = f"shards/cand_shard_{shard_idx:04d}.json"
        shard_path = out_dir / rel_path

        images_payload: dict[str, Any] = {}
        shard_skipped: list[dict[str, Any]] = []
        shard_empty_ids: list[int] = []
        shard_total_cands = 0

        for img_id in shard_image_ids:
            if img_id in train_union:
                raise ValueError(
                    f"Refusing to run official test YOLO detector on fit/dev image_id={img_id}"
                )
            fname = file_name_by_id[img_id]
            img_path = (images_root / fname).resolve()
            with Image.open(img_path) as raw_img:
                rgb_img = raw_img.convert("RGB")
                img_w, img_h = rgb_img.size
                det_result = det_adapter.detect_image(rgb_img, image_id=img_id)

            cands = list(det_result.get("candidates", []))
            skipped = list(det_result.get("skipped_degenerate_boxes", []))
            shard_skipped.extend(skipped)
            if not cands:
                shard_empty_ids.append(img_id)
            shard_total_cands += len(cands)
            candidates_detected_this_run += len(cands)
            images_processed_this_run += 1

            images_payload[str(img_id)] = {
                "image_id": img_id,
                "file_name": fname,
                "width": int(img_w),
                "height": int(img_h),
                "task_ids": list(tasks_by_id[img_id]),
                "num_candidates": len(cands),
                "candidates": cands,
            }

        content_sha = _compute_candidate_shard_content_sha256(
            shard_image_ids, images_payload
        )
        shard_doc = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "test_yolo_candidates",
            "scope": OFFICIAL_TEST_CANDIDATE_SCOPE,
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_excluded": False,
            "evaluation_only_locked": True,
            "shard_index": shard_idx,
            "binding_fingerprint": binding_fp,
            "content_sha256": content_sha,
            "coco_category_mapping_fingerprint": coco_fp,
            "candidate_ordering_rule": CANDIDATE_ORDERING_RULE,
            "image_ids": list(shard_image_ids),
            "images": images_payload,
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
            "summary": {
                "num_images": len(shard_image_ids),
                "total_candidates": shard_total_cands,
                "empty_candidate_images": shard_empty_ids,
                "num_empty_candidate_images": len(shard_empty_ids),
                "total_skipped_degenerate_boxes": len(shard_skipped),
            },
        }
        _atomic_write_json(shard_path, shard_doc)

        shard_entry = {
            "shard_index": shard_idx,
            "rel_path": rel_path,
            "sha256": sha256_file(shard_path),
            "content_sha256": content_sha,
            "size_bytes": int(shard_path.stat().st_size),
            "num_images": len(shard_image_ids),
            "total_candidates": shard_total_cands,
            "empty_candidate_images": shard_empty_ids,
            "num_empty_candidate_images": len(shard_empty_ids),
            "first_image_id": shard_image_ids[0],
            "last_image_id": shard_image_ids[-1],
            "image_ids": list(shard_image_ids),
            "skipped_degenerate_boxes_count": len(shard_skipped),
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        completed_shards[shard_idx] = shard_entry
        shards_built += 1

        progress_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "test_yolo_candidates",
            "scope": OFFICIAL_TEST_CANDIDATE_SCOPE,
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_excluded": False,
            "evaluation_only_locked": True,
            "binding_contract": binding_contract,
            "binding_fingerprint": binding_fp,
            "shard_size": shard_sz,
            "total_shards": len(partitions),
            "image_ids": test_ids,
            "completed_shards": {
                str(idx): completed_shards[idx] for idx in sorted(completed_shards)
            },
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(progress_path, progress_payload)
        _log_progress(
            f"[test_yolo] shard {shard_idx + 1}/{len(partitions)} written "
            f"({len(shard_image_ids)} imgs, {shard_total_cands} cands, "
            f"{len(shard_empty_ids)} empty)"
        )

    ordered_shards = [completed_shards[i] for i in range(len(partitions))]
    cache_fp = _compute_sharded_candidate_cache_fingerprint(
        binding_contract=binding_contract,
        scope=OFFICIAL_TEST_CANDIDATE_SCOPE,
        image_ids=test_ids,
        shard_entries=ordered_shards,
        cache_kind="test_yolo_candidates",
        official_test_excluded=False,
    )

    total_candidates = sum(int(e["total_candidates"]) for e in ordered_shards)
    empty_images: list[int] = []
    all_skipped: list[dict[str, Any]] = []
    for entry in ordered_shards:
        empty_images.extend(int(i) for i in entry.get("empty_candidate_images", []))
        all_skipped.extend(entry.get("skipped_degenerate_boxes", []))
    empty_images.sort()

    shard_bytes_total = sum(int(e["size_bytes"]) for e in ordered_shards)
    progress_bytes = int(progress_path.stat().st_size) if progress_path.is_file() else 0
    wall_seconds = max(time.perf_counter() - t0, 1e-9)

    manifest: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_kind": "test_yolo_candidates",
        "scope": OFFICIAL_TEST_CANDIDATE_SCOPE,
        "split_role": OFFICIAL_TEST_SPLIT_ROLE,
        "official_test_excluded": False,
        "evaluation_only_locked": True,
        "fit_dev_overlap_count": 0,
        "silent_whole_image_fallback_used": False,
        "dataset_fingerprint": split_data["dataset_fingerprint"],
        "split_fingerprint": split_data["split_fingerprint"],
        "coco_category_mapping_fingerprint": coco_fp,
        "candidate_ordering_rule": CANDIDATE_ORDERING_RULE,
        "binding_contract": binding_contract,
        "binding_fingerprint": binding_fp,
        "cache_fingerprint": cache_fp,
        "detector": det_meta,
        "shard_size": shard_sz,
        "num_images": len(test_ids),
        "num_shards": len(ordered_shards),
        "image_ids": test_ids,
        "summary": {
            "num_images": len(test_ids),
            "total_candidates": total_candidates,
            "empty_candidate_images": empty_images,
            "num_empty_candidate_images": len(empty_images),
            "empty_candidate_rate": round(len(empty_images) / len(test_ids), 6),
            "total_skipped_degenerate_boxes": len(all_skipped),
            "mean_candidates_per_image": round(total_candidates / len(test_ids), 6),
        },
        "skipped_degenerate_boxes": all_skipped,
        "shards": ordered_shards,
        "timing": {
            "wall_clock_seconds": round(wall_seconds, 6),
            "shards_built": shards_built,
            "shards_resumed": shards_resumed,
            "images_processed_this_run": images_processed_this_run,
            "candidates_detected_this_run": candidates_detected_this_run,
            "images_per_second": round(images_processed_this_run / wall_seconds, 4),
            "candidates_per_second": round(
                candidates_detected_this_run / wall_seconds, 4
            ),
        },
        "git": collect_git_state(repo_root=repo_root),
        "environment": collect_environment(),
    }

    return _write_manifest_with_exact_storage_usage(
        manifest_path,
        manifest,
        shard_bytes_total=shard_bytes_total,
        task_prompts_bytes=0,
        progress_bytes=progress_bytes,
        shard_count=len(ordered_shards),
        storage_dtype=None,
    )


def build_sharded_test_detector_crop_feature_cache(
    *,
    candidate_cache_dir: str | Path,
    test_images_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    output_dir: str | Path,
    allow_official_test_eval: bool = False,
    encoder: Any = None,
    encoder_model: Optional[str] = None,
    encoder_pretrained: Optional[str] = None,
    feature_dim: Optional[int] = None,
    preprocessing_id: str = DEFAULT_PREPROCESSING_ID,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
    shard_size: int = 512,
    batch_size: int = 64,
    resume: bool = True,
    device: Optional[str] = None,
    strict_candidate_dependencies: bool = True,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Build a lock-gated resumable sharded official-test detector-crop feature cache.

    HARD-FAILS with ``ValueError`` unless ``allow_official_test_eval=True``.
    """
    if allow_official_test_eval is not True:
        raise ValueError(
            "build_sharded_test_detector_crop_feature_cache is locked by default; "
            "pass allow_official_test_eval=True explicitly to build official test feature caches."
        )

    t0 = time.perf_counter()
    if storage_dtype not in VALID_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {sorted(VALID_STORAGE_DTYPES)}, got {storage_dtype!r}"
        )
    shard_sz = _checked_positive_int(shard_size, "shard_size")
    batch_sz = _checked_positive_int(batch_size, "batch_size")

    from PIL import Image
    import torch
    from .encoders import assert_module_frozen, compute_module_weights_sha256

    torch_storage_dtype = torch.float16 if storage_dtype == "float16" else torch.float32

    split_data = load_verified_split(split_path)
    train_union = set(split_data["fit_image_ids"]) | set(split_data["dev_image_ids"])

    cand_reader = ShardedCandidateCacheReader(
        candidate_cache_dir,
        expected_contract={
            "cache_kind": "test_yolo_candidates",
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_excluded": False,
            "evaluation_only_locked": True,
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
        },
        strict_dependencies=strict_candidate_dependencies,
        allow_official_test_eval=True,
    )
    test_ids = sorted(cand_reader.image_ids)
    overlap = sorted(set(test_ids) & train_union)
    if overlap:
        raise ValueError(
            f"Official test candidate cache overlaps fit/dev split ({len(overlap)} images, e.g. {overlap[:5]})"
        )
    cand_reader.verify_all_shards()

    prompts_fp = compute_task_prompts_fingerprint(TASK_PROMPTS)
    enc, resolved_model, resolved_pretrained, resolved_dim, weights_sha_before = (
        _resolve_encoder(
            encoder=encoder,
            encoder_model=encoder_model,
            encoder_pretrained=encoder_pretrained,
            feature_dim=feature_dim,
            device=device,
        )
    )

    cand_contract = cand_reader.binding_contract
    cand_ultralytics_ver = cand_contract["dependency_versions"].get("ultralytics")
    dep_versions = collect_cache_dependency_versions(
        include_ultralytics=True,
        ultralytics_version_override=cand_ultralytics_ver,
    )

    binding_contract = build_cache_binding_contract(
        cache_kind="test_detector_crop_features",
        split_role=OFFICIAL_TEST_SPLIT_ROLE,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
        encoder_model=resolved_model,
        encoder_pretrained=resolved_pretrained,
        encoder_weights_sha256=weights_sha_before,
        feature_dim=resolved_dim,
        preprocessing_id=preprocessing_id,
        crop_policy=CROP_POLICY_ID,
        storage_dtype=storage_dtype,
        compute_dtype="float32",
        detector_settings=cand_contract["detector_settings"],
        detector_weights_sha256=cand_contract["detector_weights_sha256"],
        coco_category_mapping_fingerprint=cand_contract[
            "coco_category_mapping_fingerprint"
        ],
        candidate_cache_fingerprint=cand_reader.cache_fingerprint,
        dependency_versions=dep_versions,
        official_test_excluded=False,
        allow_official_test_eval=True,
    )
    binding_fp = compute_cache_binding_fingerprint(binding_contract)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "shard_progress.json"
    manifest_path = out_dir / "cache_manifest.json"

    completed_shards, existing_prompt_sha = _check_existing_resume_state(
        output_dir=out_dir,
        binding_contract=binding_contract,
        binding_fingerprint=binding_fp,
        shard_size=shard_sz,
        sorted_image_ids=test_ids,
        resume=resume,
        allow_official_test_eval=True,
    )

    prompt_path, prompt_sha, prompt_bytes = _export_or_verify_task_prompt_features(
        output_dir=out_dir,
        encoder=enc,
        encoder_model=resolved_model,
        encoder_pretrained=resolved_pretrained,
        encoder_weights_sha256=weights_sha_before,
        feature_dim=resolved_dim,
        prompts_fp=prompts_fp,
        resume=resume,
        existing_sha256=existing_prompt_sha,
    )
    task_prompt_meta = {
        "rel_path": "task_prompt_features.pt",
        "sha256": prompt_sha,
        "size_bytes": prompt_bytes,
        "dtype": "float32",
        "num_tasks": len(TASK_NUMBERS),
        "task_prompts_fingerprint": prompts_fp,
    }

    images_root = Path(test_images_dir).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"test_images_dir not found: {images_root}")

    partitions = _partition_image_ids(test_ids, shard_sz)
    shards_built = 0
    shards_resumed = 0
    images_processed_this_run = 0
    crops_encoded_this_run = 0

    for shard_idx, shard_image_ids in enumerate(partitions):
        if shard_idx in completed_shards:
            shards_resumed += 1
            continue

        rel_path = f"shards/shard_{shard_idx:04d}.pt"
        shard_path = out_dir / rel_path

        shard_boxes: list[list[float]] = []
        shard_feats_chunks: list[Any] = []
        image_offsets: list[int] = [0]
        shard_skipped: list[dict[str, Any]] = []
        empty_images_in_shard: list[int] = []

        for img_id in shard_image_ids:
            rec = cand_reader.get_image_record(img_id)
            fname = rec["file_name"]
            img_path = (images_root / fname).resolve()
            if not img_path.is_relative_to(images_root):
                raise ValueError(f"Image path escapes test_images_dir: {fname!r}")
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Referenced test image missing on disk (image_id={img_id}): {img_path}"
                )

            cands = rec["candidates"]
            if not cands:
                empty_images_in_shard.append(img_id)
                image_offsets.append(len(shard_boxes))
                images_processed_this_run += 1
                continue

            unique_box_keys = sorted({_exact_bbox_key(c["bbox"]) for c in cands})
            crops = []
            valid_boxes: list[list[float]] = []

            with Image.open(img_path) as raw_img:
                rgb_img = raw_img.convert("RGB")
                for box_key in unique_box_keys:
                    crop, skip_rec = crop_box_xywh(
                        rgb_img,
                        box_key,
                        category_id=0,
                        task_id=None,
                        image_id=img_id,
                        annotation_id=None,
                    )
                    if skip_rec is not None:
                        shard_skipped.append(skip_rec)
                        continue
                    crops.append(crop)
                    valid_boxes.append(list(box_key))

            if crops:
                with torch.no_grad():
                    for start in range(0, len(crops), batch_sz):
                        batch_crops = crops[start : start + batch_sz]
                        feats_fp32 = (
                            enc.encode_crops(batch_crops)
                            .detach()
                            .to(device="cpu", dtype=torch.float32)
                        )
                        if tuple(feats_fp32.shape) != (len(batch_crops), resolved_dim):
                            raise RuntimeError(
                                f"Encoder returned unexpected shape {tuple(feats_fp32.shape)}"
                            )
                        if not bool(torch.isfinite(feats_fp32).all()):
                            raise RuntimeError(
                                f"Frozen encoder produced non-finite detector-crop embeddings for test image_id={img_id}"
                            )
                        feats_stored = feats_fp32.to(dtype=torch_storage_dtype).contiguous()
                        if not bool(torch.isfinite(feats_stored).all()):
                            raise RuntimeError(
                                f"Storage dtype cast ({storage_dtype}) produced non-finite "
                                f"detector-crop embeddings for test image_id={img_id}"
                            )
                        shard_feats_chunks.append(feats_stored)

                shard_boxes.extend(valid_boxes)
                crops_encoded_this_run += len(valid_boxes)

            image_offsets.append(len(shard_boxes))
            images_processed_this_run += 1

        if shard_feats_chunks:
            shard_features = torch.cat(shard_feats_chunks, dim=0).contiguous()
        else:
            shard_features = torch.zeros(
                (0, resolved_dim), dtype=torch_storage_dtype
            ).contiguous()

        shard_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "test_detector_crop_features",
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "shard_index": shard_idx,
            "binding_fingerprint": binding_fp,
            "candidate_cache_fingerprint": cand_reader.cache_fingerprint,
            "storage_dtype": storage_dtype,
            "feature_dim": int(resolved_dim),
            "image_ids": list(shard_image_ids),
            "image_offsets": image_offsets,
            "boxes": shard_boxes,
            "features": shard_features,
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        _atomic_torch_save(shard_path, shard_payload)

        shard_entry = {
            "shard_index": shard_idx,
            "rel_path": rel_path,
            "sha256": sha256_file(shard_path),
            "size_bytes": int(shard_path.stat().st_size),
            "num_images": len(shard_image_ids),
            "num_boxes": len(shard_boxes),
            "empty_candidate_images": empty_images_in_shard,
            "num_empty_candidate_images": len(empty_images_in_shard),
            "first_image_id": shard_image_ids[0],
            "last_image_id": shard_image_ids[-1],
            "image_ids": list(shard_image_ids),
            "skipped_degenerate_boxes_count": len(shard_skipped),
            "skipped_degenerate_boxes": to_json_native(shard_skipped),
        }
        completed_shards[shard_idx] = shard_entry
        shards_built += 1

        progress_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_kind": "test_detector_crop_features",
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_excluded": False,
            "evaluation_only_locked": True,
            "binding_contract": binding_contract,
            "binding_fingerprint": binding_fp,
            "candidate_cache_fingerprint": cand_reader.cache_fingerprint,
            "shard_size": shard_sz,
            "total_shards": len(partitions),
            "image_ids": test_ids,
            "task_prompt_features": task_prompt_meta,
            "completed_shards": {
                str(idx): completed_shards[idx] for idx in sorted(completed_shards)
            },
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(progress_path, progress_payload)
        _log_progress(
            f"[test_det_feats] shard {shard_idx + 1}/{len(partitions)} written "
            f"({len(shard_image_ids)} imgs, {len(shard_boxes)} unique crops)"
        )

    assert_module_frozen(enc.module)
    weights_sha_after = compute_module_weights_sha256(enc.module)
    if weights_sha_before != weights_sha_after:
        raise RuntimeError(
            f"Frozen encoder weights mutated during official test feature cache build: "
            f"{weights_sha_before} != {weights_sha_after}"
        )

    ordered_shards = [completed_shards[i] for i in range(len(partitions))]
    all_skipped: list[dict[str, Any]] = []
    empty_images: list[int] = []
    for entry in ordered_shards:
        all_skipped.extend(entry.get("skipped_degenerate_boxes", []))
        empty_images.extend(int(i) for i in entry.get("empty_candidate_images", []))
    empty_images.sort()

    total_boxes = sum(int(e["num_boxes"]) for e in ordered_shards)
    shard_bytes_total = sum(int(e["size_bytes"]) for e in ordered_shards)
    progress_bytes = int(progress_path.stat().st_size) if progress_path.is_file() else 0
    wall_seconds = max(time.perf_counter() - t0, 1e-9)

    manifest: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_kind": "test_detector_crop_features",
        "split_role": OFFICIAL_TEST_SPLIT_ROLE,
        "official_test_excluded": False,
        "evaluation_only_locked": True,
        "fit_dev_overlap_count": 0,
        "silent_whole_image_fallback_used": False,
        "dataset_fingerprint": split_data["dataset_fingerprint"],
        "split_fingerprint": split_data["split_fingerprint"],
        "task_prompts_fingerprint": prompts_fp,
        "candidate_cache_dir": str(Path(candidate_cache_dir).resolve()),
        "candidate_cache_fingerprint": cand_reader.cache_fingerprint,
        "candidate_cache_binding_fingerprint": cand_reader.binding_fingerprint,
        "binding_contract": binding_contract,
        "binding_fingerprint": binding_fp,
        "encoder": {
            "model_name": resolved_model,
            "pretrained": resolved_pretrained,
            "feature_dim": int(resolved_dim),
            "weights_sha256_before": weights_sha_before,
            "weights_sha256_after": weights_sha_after,
            "encoder_frozen_verified": True,
            "device": str(getattr(enc, "device", device or "cpu")),
        },
        "shard_size": shard_sz,
        "batch_size": batch_sz,
        "num_images": len(test_ids),
        "num_shards": len(ordered_shards),
        "total_boxes": total_boxes,
        "num_empty_candidate_images": len(empty_images),
        "empty_candidate_images": empty_images,
        "image_ids": test_ids,
        "task_prompt_features": task_prompt_meta,
        "shards": ordered_shards,
        "skipped_degenerate_boxes_count": len(all_skipped),
        "skipped_degenerate_boxes": all_skipped,
        "timing": {
            "wall_clock_seconds": round(wall_seconds, 6),
            "shards_built": shards_built,
            "shards_resumed": shards_resumed,
            "images_processed_this_run": images_processed_this_run,
            "crops_encoded_this_run": crops_encoded_this_run,
            "images_per_second": round(images_processed_this_run / wall_seconds, 4),
            "crops_per_second": round(crops_encoded_this_run / wall_seconds, 4),
        },
        "git": collect_git_state(repo_root=repo_root),
        "environment": collect_environment(),
    }

    return _write_manifest_with_exact_storage_usage(
        manifest_path,
        manifest,
        shard_bytes_total=shard_bytes_total,
        task_prompts_bytes=prompt_bytes,
        progress_bytes=progress_bytes,
        shard_count=len(ordered_shards),
        storage_dtype=storage_dtype,
    )


# ---------------------------------------------------------------------------
# 8. Bounded Online vs. Cached Feature & Score Parity Verifier (Req 5)
# ---------------------------------------------------------------------------


def _build_deterministic_parity_heads(feature_dim: int, seed: int, torch_device: Any):
    import torch
    from .models import build_head

    configs = {
        "film_legacy": ExperimentConfig(
            name="parity_film_legacy",
            variant_kind="legacy",
            head_id="film_legacy",
            feature_dim=feature_dim,
            hidden_dim=256,
            score_semantics="prob_sigmoid_in_head",
            internal_confidence=True,
            external_confidence=True,
            loss_type="bce",
            retain_negative_pairs=False,
            seed=seed,
        ),
        "film_ext_conf": ExperimentConfig(
            name="parity_film_ext_conf",
            variant_kind="experimental_variant",
            head_id="film_ext_conf",
            feature_dim=feature_dim,
            hidden_dim=256,
            score_semantics="logits_bce_with_logits",
            internal_confidence=False,
            external_confidence=True,
            loss_type="bce_with_logits",
            retain_negative_pairs=True,
            seed=seed,
        ),
        "ggnn_legacy": ExperimentConfig(
            name="parity_ggnn_legacy",
            variant_kind="legacy",
            head_id="ggnn_legacy",
            feature_dim=feature_dim,
            hidden_dim=256,
            ggnn_steps=3,
            score_semantics="prob_sigmoid_in_head",
            internal_confidence=True,
            external_confidence=True,
            loss_type="bce",
            graph_normalization="none",
            retain_negative_pairs=False,
            seed=seed,
        ),
    }

    heads = {}
    for offset, (key, cfg) in enumerate(configs.items()):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + offset * 1009)
            head = build_head(cfg).to(device=torch_device, dtype=torch.float32).eval()
        heads[key] = (head, cfg)
    return heads


def _sample_parity_image_ids(
    cached_ids: Sequence[int],
    *,
    pos_ids: set[int],
    neg_only_ids: set[int],
    empty_cand_ids: set[int],
    sample_images: int,
    seed: int,
) -> list[int]:
    rng = random.Random(seed)
    target = min(int(sample_images), len(cached_ids))
    selected: list[int] = []
    selected_set: set[int] = set()

    def _take_from(pool: set[int], limit: int) -> None:
        ordered = sorted(pool - selected_set)
        rng.shuffle(ordered)
        for img_id in ordered[:limit]:
            if len(selected) >= target:
                break
            selected.append(img_id)
            selected_set.add(img_id)

    # Ensure empty-candidate image(s) included if detector cache has them,
    # while leaving room for non-empty positive and negative images.
    if empty_cand_ids and target >= 2:
        _take_from(empty_cand_ids, min(2, max(1, target // 4)))

    remaining_after_empty = target - len(selected)
    non_empty_pos = pos_ids - empty_cand_ids
    non_empty_neg = neg_only_ids - empty_cand_ids
    if remaining_after_empty > 0:
        pos_quota = max(1, remaining_after_empty // 2) if non_empty_pos else 0
        _take_from(non_empty_pos, pos_quota)
    if len(selected) < target:
        _take_from(non_empty_neg, target - len(selected))
    if len(selected) < target:
        _take_from(set(cached_ids), target - len(selected))

    return sorted(selected)


def verify_online_vs_cached_parity(
    *,
    feature_cache_dir: str | Path,
    annotations_dir: str | Path,
    train_images_dir: Optional[str | Path] = None,
    split_path: str | Path | Mapping[str, Any],
    encoder: Any,
    output_path: Optional[str | Path] = None,
    candidate_cache_dir: Optional[str | Path] = None,
    test_images_dir: Optional[str | Path] = None,
    sample_images: int = 16,
    seed: int = 42,
    feature_atol: Optional[float] = None,
    score_atol: Optional[float] = None,
    device: Optional[str] = None,
    raise_on_failure: bool = True,
    strict_dependencies: bool = True,
    allow_official_test_eval: bool = False,
) -> dict[str, Any]:
    """Verify bounded online-vs-cached feature & head-score parity with dtype-aware tolerances."""
    t0 = time.perf_counter()
    req_sample_images = _checked_positive_int(sample_images, "sample_images")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    if encoder is None:
        raise ValueError("encoder must be provided for online-vs-cached parity verification")

    from PIL import Image
    import torch
    from .encoders import assert_module_frozen, compute_module_weights_sha256
    from .models import l2_normalize, score_candidates

    split_data = load_verified_split(split_path)
    reader = ShardedFeatureCacheReader(
        feature_cache_dir,
        expected_contract={
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
        },
        strict_dependencies=strict_dependencies,
        allow_official_test_eval=allow_official_test_eval,
    )
    is_official_test = reader.split_role == OFFICIAL_TEST_SPLIT_ROLE
    if is_official_test and allow_official_test_eval is not True:
        raise ValueError(
            "Official test parity verification is locked unless allow_official_test_eval=True"
        )

    assert_module_frozen(encoder.module)
    encoder_sha_before = compute_module_weights_sha256(encoder.module)
    if encoder_sha_before != reader.binding_contract["encoder_weights_sha256"]:
        raise ValueError(
            f"Encoder weights_sha256 mismatch vs feature cache binding: "
            f"encoder={encoder_sha_before} != cache={reader.binding_contract['encoder_weights_sha256']}"
        )
    if getattr(encoder, "feature_dim", None) != reader.feature_dim:
        raise ValueError(
            f"Encoder feature_dim={getattr(encoder, 'feature_dim', None)} != "
            f"cache feature_dim={reader.feature_dim}"
        )

    is_detector_cache = reader.cache_kind in (
        "dev_detector_crop_features",
        "test_detector_crop_features",
    )
    cand_reader: Optional[ShardedCandidateCacheReader] = None
    if is_detector_cache:
        if candidate_cache_dir is None:
            raise ValueError(
                f"candidate_cache_dir is required when verifying a {reader.cache_kind} cache"
            )
        expected_cand_contract: dict[str, Any] = {
            "cache_kind": (
                "test_yolo_candidates" if is_official_test else "dev_yolo_candidates"
            ),
            "split_role": OFFICIAL_TEST_SPLIT_ROLE if is_official_test else "dev",
            "official_test_excluded": not is_official_test,
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
        }
        if is_official_test:
            expected_cand_contract["evaluation_only_locked"] = True
        cand_reader = ShardedCandidateCacheReader(
            candidate_cache_dir,
            expected_contract=expected_cand_contract,
            strict_dependencies=strict_dependencies,
            allow_official_test_eval=allow_official_test_eval,
        )
        if cand_reader.cache_fingerprint != reader.binding_contract["candidate_cache_fingerprint"]:
            raise ValueError(
                f"candidate_cache_fingerprint mismatch: "
                f"candidate_cache={cand_reader.cache_fingerprint} != "
                f"feature_cache={reader.binding_contract['candidate_cache_fingerprint']}"
            )

    defaults = DEFAULT_PARITY_TOLERANCES[reader.storage_dtype]
    resolved_feature_atol = (
        defaults["feature_atol"] if feature_atol is None else float(feature_atol)
    )
    resolved_score_atol = (
        defaults["score_atol"] if score_atol is None else float(score_atol)
    )
    if resolved_feature_atol <= 0.0 or not math.isfinite(resolved_feature_atol):
        raise ValueError(f"feature_atol must be finite positive, got {resolved_feature_atol!r}")
    if resolved_score_atol <= 0.0 or not math.isfinite(resolved_score_atol):
        raise ValueError(f"score_atol must be finite positive, got {resolved_score_atol!r}")

    resolved_device = _resolve_device(device)
    torch_device = torch.device(resolved_device)

    cached_ids = list(reader.image_ids)
    if is_official_test:
        resolved_images_dir = (
            test_images_dir if test_images_dir is not None else train_images_dir
        )
        if resolved_images_dir is None:
            raise ValueError(
                "test_images_dir (or train_images_dir) must be provided for official_test parity verification"
            )
        test_ids, file_name_by_id, tasks_by_id, gt_boxes_by_image = (
            _scan_test_annotations_for_images(
                annotations_dir,
                resolved_images_dir,
                fit_image_ids=split_data["fit_image_ids"],
                dev_image_ids=split_data["dev_image_ids"],
                allow_official_test_eval=True,
            )
        )
        if sorted(cached_ids) != sorted(test_ids):
            raise ValueError(
                "Official test feature cache image_ids do not match task_{1..14}_test.json"
            )
        images_root = Path(resolved_images_dir).resolve()
    else:
        if train_images_dir is None:
            raise ValueError("train_images_dir must be provided for fit/dev parity verification")
        file_name_by_id, tasks_by_id, gt_boxes_by_image = _scan_train_annotations_for_images(
            annotations_dir, train_images_dir, cached_ids
        )
        images_root = Path(train_images_dir).resolve()

    pos_ids: set[int] = set()
    neg_only_ids: set[int] = set()
    for img_id in cached_ids:
        box_map = gt_boxes_by_image[img_id]
        if any(meta["category_id"] == 1 for meta in box_map.values()):
            pos_ids.add(img_id)
        else:
            neg_only_ids.add(img_id)

    empty_cand_ids: set[int] = set()
    if cand_reader is not None:
        empty_cand_ids = set(
            int(i)
            for i in cand_reader.manifest.get("summary", {}).get(
                "empty_candidate_images", []
            )
        )

    sampled_ids = _sample_parity_image_ids(
        cached_ids,
        pos_ids=pos_ids,
        neg_only_ids=neg_only_ids,
        empty_cand_ids=empty_cand_ids,
        sample_images=req_sample_images,
        seed=seed,
    )

    # 1. Task prompt feature parity
    cached_prompts = reader.get_task_prompts()
    with torch.no_grad():
        online_prompts_raw = encoder.encode_text_prompts(TASK_PROMPTS)
        online_prompts = {
            tid: online_prompts_raw[tid].detach().to(device="cpu", dtype=torch.float32)
            for tid in TASK_NUMBERS
        }
    task_prompt_max_abs_diff = 0.0
    for tid in TASK_NUMBERS:
        diff = float(torch.max(torch.abs(online_prompts[tid] - cached_prompts[tid])).item())
        if diff > task_prompt_max_abs_diff:
            task_prompt_max_abs_diff = diff

    # 2. Online vs cached crop feature parity + deterministic head score parity
    heads = _build_deterministic_parity_heads(reader.feature_dim, seed, torch_device)
    head_stats: dict[str, dict[str, Any]] = {
        head_key: {
            "max_abs_prob_diff": 0.0,
            "max_abs_score_diff": 0.0,
            "sum_abs_score_diff": 0.0,
            "num_scores_compared": 0,
        }
        for head_key in heads
    }

    max_abs_feature_diff = 0.0
    sum_abs_feature_diff = 0.0
    total_feature_elements = 0
    min_cosine_similarity: Optional[float] = None
    total_boxes_compared = 0
    total_pairs_scored = 0
    empty_images_verified = 0

    for img_id in sampled_ids:
        img_path = (images_root / file_name_by_id[img_id]).resolve()

        if is_detector_cache:
            assert cand_reader is not None
            cands = cand_reader.get_image_candidates(img_id)
            if not cands:
                cached_empty = reader.get_box_features(img_id, [])
                if tuple(cached_empty.shape) != (0, reader.feature_dim):
                    raise RuntimeError(
                        f"Expected empty feature tensor (0, {reader.feature_dim}) for "
                        f"empty-candidate image_id={img_id}, got {tuple(cached_empty.shape)}"
                    )
                empty_images_verified += 1
                continue

            bboxes = [list(c["bbox"]) for c in cands]
            det_scores_list = [float(c["score"]) for c in cands]
            with Image.open(img_path) as raw_img:
                rgb_img = raw_img.convert("RGB")
                crops = []
                valid_bboxes = []
                valid_scores = []
                for bbox, sc in zip(bboxes, det_scores_list):
                    crop, skip_rec = crop_box_xywh(
                        rgb_img, bbox, category_id=0, image_id=img_id
                    )
                    if skip_rec is not None:
                        continue
                    crops.append(crop)
                    valid_bboxes.append(bbox)
                    valid_scores.append(sc)
            bboxes = valid_bboxes
            det_scores_list = valid_scores
        else:
            box_meta_map = gt_boxes_by_image[img_id]
            ordered_keys = sorted(box_meta_map.keys())
            if not ordered_keys:
                cached_empty = reader.get_box_features(img_id, [])
                if tuple(cached_empty.shape) != (0, reader.feature_dim):
                    raise RuntimeError(
                        f"Expected empty feature tensor for annotation-free image_id={img_id}"
                    )
                empty_images_verified += 1
                continue

            with Image.open(img_path) as raw_img:
                rgb_img = raw_img.convert("RGB")
                crops = []
                bboxes = []
                for box_key in ordered_keys:
                    meta = box_meta_map[box_key]
                    crop, skip_rec = crop_box_xywh(
                        rgb_img,
                        box_key,
                        category_id=meta["category_id"],
                        task_id=meta["task_id"],
                        image_id=img_id,
                        annotation_id=meta["annotation_id"],
                    )
                    if skip_rec is not None:
                        continue
                    crops.append(crop)
                    bboxes.append(list(box_key))
            det_scores_list = [1.0] * len(bboxes)

        if not bboxes:
            empty_images_verified += 1
            continue

        with torch.no_grad():
            online_feats = (
                encoder.encode_crops(crops).detach().to(device="cpu", dtype=torch.float32)
            )
        cached_feats = reader.get_box_features(img_id, bboxes)

        if tuple(online_feats.shape) != tuple(cached_feats.shape):
            raise RuntimeError(
                f"Shape mismatch for image_id={img_id}: "
                f"online={tuple(online_feats.shape)} vs cached={tuple(cached_feats.shape)}"
            )

        abs_diff = torch.abs(online_feats - cached_feats)
        img_max_diff = float(torch.max(abs_diff).item())
        if img_max_diff > max_abs_feature_diff:
            max_abs_feature_diff = img_max_diff
        sum_abs_feature_diff += float(abs_diff.sum().item())
        total_feature_elements += int(abs_diff.numel())

        cos_sims = (
            l2_normalize(online_feats) * l2_normalize(cached_feats)
        ).sum(dim=-1)
        img_min_cos = float(torch.min(cos_sims).item())
        if min_cosine_similarity is None or img_min_cos < min_cosine_similarity:
            min_cosine_similarity = img_min_cos
        total_boxes_compared += len(bboxes)

        # Score with deterministic FiLM (legacy + ext_conf) and GGNN heads
        online_feats_dev = online_feats.to(device=torch_device, dtype=torch.float32)
        cached_feats_dev = cached_feats.to(device=torch_device, dtype=torch.float32)
        det_scores_dev = torch.tensor(
            det_scores_list, dtype=torch.float32, device=torch_device
        )

        img_tasks = tasks_by_id.get(img_id) or [1]
        for tid in img_tasks:
            online_text_dev = online_prompts[tid].to(device=torch_device, dtype=torch.float32)
            cached_text_dev = cached_prompts[tid].to(device=torch_device, dtype=torch.float32)
            total_pairs_scored += 1

            with torch.no_grad():
                for head_key, (head, cfg) in heads.items():
                    _, prob_on, score_on = score_candidates(
                        head, cfg, online_feats_dev, online_text_dev, det_scores_dev
                    )
                    _, prob_ca, score_ca = score_candidates(
                        head, cfg, cached_feats_dev, cached_text_dev, det_scores_dev
                    )
                    p_diff = float(torch.max(torch.abs(prob_on - prob_ca)).item())
                    s_diff_vec = torch.abs(score_on - score_ca)
                    s_max = float(torch.max(s_diff_vec).item())

                    hs = head_stats[head_key]
                    if p_diff > hs["max_abs_prob_diff"]:
                        hs["max_abs_prob_diff"] = p_diff
                    if s_max > hs["max_abs_score_diff"]:
                        hs["max_abs_score_diff"] = s_max
                    hs["sum_abs_score_diff"] += float(s_diff_vec.sum().item())
                    hs["num_scores_compared"] += int(s_diff_vec.numel())

    assert_module_frozen(encoder.module)
    encoder_sha_after = compute_module_weights_sha256(encoder.module)
    encoder_frozen_verified = encoder_sha_before == encoder_sha_after

    mean_abs_feature_diff = (
        sum_abs_feature_diff / total_feature_elements if total_feature_elements > 0 else 0.0
    )

    per_head_report: dict[str, Any] = {}
    overall_max_abs_score_diff = 0.0
    for head_key, hs in head_stats.items():
        n_sc = hs["num_scores_compared"]
        max_sc = hs["max_abs_score_diff"]
        if max_sc > overall_max_abs_score_diff:
            overall_max_abs_score_diff = max_sc
        per_head_report[head_key] = {
            "max_abs_prob_diff": hs["max_abs_prob_diff"],
            "max_abs_score_diff": max_sc,
            "mean_abs_score_diff": (hs["sum_abs_score_diff"] / n_sc) if n_sc > 0 else 0.0,
            "num_scores_compared": n_sc,
            "passed": max_sc <= resolved_score_atol,
        }

    cache_has_any_boxes = int(reader.manifest.get("total_boxes", 0)) > 0
    sampled_images_count = len(sampled_ids)
    sampled_images_ok = sampled_images_count > 0
    boxes_check_ok = (total_boxes_compared > 0) if cache_has_any_boxes else True
    feature_parity_passed = (
        sampled_images_ok
        and boxes_check_ok
        and max_abs_feature_diff <= resolved_feature_atol
        and task_prompt_max_abs_diff <= TASK_PROMPT_PARITY_ATOL
    )
    score_parity_passed = (
        sampled_images_ok
        and boxes_check_ok
        and (overall_max_abs_score_diff <= resolved_score_atol)
    )
    passed = bool(
        sampled_images_ok
        and feature_parity_passed
        and score_parity_passed
        and encoder_frozen_verified
    )

    feature_cache_manifest_path = Path(feature_cache_dir).resolve() / "cache_manifest.json"
    feature_cache_manifest_sha256 = sha256_file(feature_cache_manifest_path)
    feature_cache_created_utc = reader.manifest.get("created_utc")
    feature_cache_shard_hashes = {
        str(int(entry["shard_index"])): str(entry["sha256"])
        for entry in sorted(
            reader.manifest.get("shards", []),
            key=lambda item: int(item["shard_index"]),
        )
    }
    feature_cache_shards_fingerprint = _canonical_sha256(feature_cache_shard_hashes)

    candidate_cache_manifest_sha256: Optional[str] = None
    candidate_cache_created_utc: Optional[str] = None
    detector_weights_sha256: Optional[str] = None
    if cand_reader is not None:
        candidate_cache_manifest_path = (
            Path(candidate_cache_dir).resolve() / "cache_manifest.json"
        )
        candidate_cache_manifest_sha256 = sha256_file(candidate_cache_manifest_path)
        candidate_cache_created_utc = cand_reader.manifest.get("created_utc")
        detector_weights_sha256 = reader.binding_contract.get("detector_weights_sha256")

    report: dict[str, Any] = to_json_native(
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "passed": passed,
            "official_test_excluded": not is_official_test,
            "official_test_evaluated": False,
            **({"evaluation_only_locked": True} if is_official_test else {}),
            "cache_kind": reader.cache_kind,
            "split_role": reader.split_role,
            "feature_cache_dir": str(Path(feature_cache_dir).resolve()),
            "feature_cache_manifest_sha256": feature_cache_manifest_sha256,
            "feature_cache_created_utc": feature_cache_created_utc,
            "feature_cache_shard_hashes": feature_cache_shard_hashes,
            "feature_cache_shards_fingerprint": feature_cache_shards_fingerprint,
            "candidate_cache_dir": (
                str(Path(candidate_cache_dir).resolve())
                if candidate_cache_dir is not None
                else None
            ),
            "candidate_cache_manifest_sha256": candidate_cache_manifest_sha256,
            "candidate_cache_created_utc": candidate_cache_created_utc,
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            "task_prompts_fingerprint": reader.binding_contract[
                "task_prompts_fingerprint"
            ],
            "binding_fingerprint": reader.binding_fingerprint,
            "candidate_cache_fingerprint": (
                cand_reader.cache_fingerprint if cand_reader is not None else None
            ),
            "detector_weights_sha256": detector_weights_sha256,
            "storage_dtype": reader.storage_dtype,
            "compute_dtype": "float32",
            "sampled_images": sampled_images_count,
            "verified_crops": total_boxes_compared,
            "tolerances": {
                "feature_atol": resolved_feature_atol,
                "score_atol": resolved_score_atol,
                "task_prompt_atol": TASK_PROMPT_PARITY_ATOL,
            },
            "encoder": {
                "model_name": reader.binding_contract["encoder_model"],
                "pretrained": reader.binding_contract["encoder_pretrained"],
                "weights_sha256_before": encoder_sha_before,
                "weights_sha256_after": encoder_sha_after,
                "encoder_frozen_verified": encoder_frozen_verified,
            },
            "sampling": {
                "seed": seed,
                "requested_sample_images": req_sample_images,
                "sampled_images": sampled_images_count,
                "sampled_image_count": sampled_images_count,
                "sampled_image_ids": sampled_ids,
                "positive_images_sampled": sum(1 for i in sampled_ids if i in pos_ids),
                "negative_only_images_sampled": sum(
                    1 for i in sampled_ids if i in neg_only_ids
                ),
                "empty_candidate_images_sampled": sum(
                    1 for i in sampled_ids if i in empty_cand_ids
                ),
                "empty_images_verified": empty_images_verified,
                "verified_crops": total_boxes_compared,
                "total_boxes_compared": total_boxes_compared,
                "total_pairs_scored": total_pairs_scored,
            },
            "feature_parity": {
                "max_abs_feature_diff": max_abs_feature_diff,
                "mean_abs_feature_diff": mean_abs_feature_diff,
                "min_cosine_similarity": min_cosine_similarity,
                "task_prompt_max_abs_diff": task_prompt_max_abs_diff,
                "passed": feature_parity_passed,
            },
            "score_parity": {
                "max_abs_score_diff": overall_max_abs_score_diff,
                "per_head": per_head_report,
                "passed": score_parity_passed,
            },
            "wall_clock_seconds": round(time.perf_counter() - t0, 6),
        }
    )

    if output_path is not None:
        _atomic_write_json(output_path, report)

    if not passed and raise_on_failure:
        raise RuntimeError(
            f"Online-vs-cached parity verification FAILED for {reader.cache_kind}: "
            f"max_abs_feature_diff={max_abs_feature_diff} (atol={resolved_feature_atol}), "
            f"task_prompt_max_abs_diff={task_prompt_max_abs_diff} (atol={TASK_PROMPT_PARITY_ATOL}), "
            f"max_abs_score_diff={overall_max_abs_score_diff} (atol={resolved_score_atol}), "
            f"encoder_frozen_verified={encoder_frozen_verified}"
        )

    return report


# ---------------------------------------------------------------------------
# 9. End-to-End Staged Cache & Parity Builder (`build-all`)
# ---------------------------------------------------------------------------


def build_all_baseline_caches(
    *,
    annotations_dir: str | Path,
    train_images_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    output_dir: str | Path,
    encoder: Any = None,
    detector: Any = None,
    detector_config: Optional[DetectorConfig] = None,
    encoder_model: Optional[str] = None,
    encoder_pretrained: Optional[str] = None,
    feature_dim: Optional[int] = None,
    preprocessing_id: str = DEFAULT_PREPROCESSING_ID,
    storage_dtype: str = DEFAULT_STORAGE_DTYPE,
    shard_size: int = 512,
    batch_size: int = 64,
    resume: bool = True,
    device: Optional[str] = None,
    weights_path: Optional[str | Path] = None,
    detector_weights_dir: Optional[str | Path] = None,
    runtime_dir: Optional[str | Path] = None,
    sample_images: int = 16,
    seed: int = 42,
    feature_atol: Optional[float] = None,
    score_atol: Optional[float] = None,
    expected_fit_count: Optional[int] = None,
    expected_dev_count: Optional[int] = None,
    skip_fit_gt: bool = False,
    skip_dev_gt: bool = False,
    skip_dev_yolo: bool = False,
    skip_dev_detector_features: bool = False,
    skip_parity: bool = False,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Build fit GT, dev GT, dev YOLO candidate, and dev detector-crop caches + parity reports.

    Defaults to ``storage_dtype="float32"`` for the first full baseline.
    ``storage_dtype="float16"`` is an explicitly separated optional precision experiment
    with its own distinct ``cache_binding_fingerprint`` (never interchangeable with FP32).
    """
    t0 = time.perf_counter()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_runtime_dir = (
        Path(runtime_dir).resolve()
        if runtime_dir is not None
        else (out_dir / "runtime").resolve()
    )
    resolved_weights_dir = (
        Path(detector_weights_dir).resolve()
        if detector_weights_dir is not None
        else (resolved_runtime_dir / "weights").resolve()
    )
    resolved_runtime_dir.mkdir(parents=True, exist_ok=True)
    resolved_weights_dir.mkdir(parents=True, exist_ok=True)

    split_data = load_verified_split(
        split_path,
        expected_fit_count=expected_fit_count,
        expected_dev_count=expected_dev_count,
    )

    needs_encoder = (
        not skip_fit_gt
        or not skip_dev_gt
        or not skip_dev_detector_features
        or not skip_parity
    )
    shared_encoder = encoder
    if needs_encoder:
        shared_encoder, resolved_model, resolved_pretrained, resolved_dim, _ = (
            _resolve_encoder(
                encoder=encoder,
                encoder_model=encoder_model,
                encoder_pretrained=encoder_pretrained,
                feature_dim=feature_dim,
                device=device,
            )
        )
    else:
        resolved_model = encoder_model or "MobileCLIP-S1"
        resolved_pretrained = encoder_pretrained or "datacompdr"
        resolved_dim = feature_dim or 512

    fit_gt_dir = out_dir / "fit_gt_features"
    dev_gt_dir = out_dir / "dev_gt_features"
    dev_yolo_dir = out_dir / "dev_yolo_candidates"
    dev_det_dir = out_dir / "dev_detector_features"

    caches: dict[str, Any] = {}
    parity_reports: dict[str, Any] = {}

    if not skip_fit_gt:
        caches["fit_gt_features"] = build_sharded_gt_crop_feature_cache(
            annotations_dir=annotations_dir,
            train_images_dir=train_images_dir,
            split_path=split_data,
            split_role="fit",
            output_dir=fit_gt_dir,
            encoder=shared_encoder,
            encoder_model=resolved_model,
            encoder_pretrained=resolved_pretrained,
            feature_dim=resolved_dim,
            preprocessing_id=preprocessing_id,
            storage_dtype=storage_dtype,
            shard_size=shard_size,
            batch_size=batch_size,
            resume=resume,
            device=device,
            expected_fit_count=expected_fit_count,
            expected_dev_count=expected_dev_count,
            repo_root=repo_root,
        )

    if not skip_dev_gt:
        caches["dev_gt_features"] = build_sharded_gt_crop_feature_cache(
            annotations_dir=annotations_dir,
            train_images_dir=train_images_dir,
            split_path=split_data,
            split_role="dev",
            output_dir=dev_gt_dir,
            encoder=shared_encoder,
            encoder_model=resolved_model,
            encoder_pretrained=resolved_pretrained,
            feature_dim=resolved_dim,
            preprocessing_id=preprocessing_id,
            storage_dtype=storage_dtype,
            shard_size=shard_size,
            batch_size=batch_size,
            resume=resume,
            device=device,
            expected_fit_count=expected_fit_count,
            expected_dev_count=expected_dev_count,
            repo_root=repo_root,
        )

    if not skip_dev_yolo:
        caches["dev_yolo_candidates"] = build_sharded_dev_yolo_candidate_cache(
            annotations_dir=annotations_dir,
            train_images_dir=train_images_dir,
            split_path=split_data,
            output_dir=dev_yolo_dir,
            detector=detector,
            detector_config=detector_config,
            weights_path=weights_path,
            weights_dir=resolved_weights_dir,
            runtime_dir=resolved_runtime_dir,
            shard_size=shard_size,
            resume=resume,
            expected_fit_count=expected_fit_count,
            expected_dev_count=expected_dev_count,
            repo_root=repo_root,
        )

    if not skip_dev_detector_features:
        caches["dev_detector_features"] = build_sharded_dev_detector_crop_feature_cache(
            candidate_cache_dir=dev_yolo_dir,
            train_images_dir=train_images_dir,
            split_path=split_data,
            output_dir=dev_det_dir,
            encoder=shared_encoder,
            encoder_model=resolved_model,
            encoder_pretrained=resolved_pretrained,
            feature_dim=resolved_dim,
            preprocessing_id=preprocessing_id,
            storage_dtype=storage_dtype,
            shard_size=shard_size,
            batch_size=batch_size,
            resume=resume,
            device=device,
            expected_fit_count=expected_fit_count,
            expected_dev_count=expected_dev_count,
            repo_root=repo_root,
        )

    parity_report_files: dict[str, str] = {
        "fit_gt_features": "parity_fit_gt.json",
        "dev_gt_features": "parity_dev_gt.json",
        "dev_detector_features": "parity_dev_detector.json",
    }

    if not skip_parity:
        if "fit_gt_features" in caches or (fit_gt_dir / "cache_manifest.json").is_file():
            parity_reports["fit_gt_features"] = verify_online_vs_cached_parity(
                feature_cache_dir=fit_gt_dir,
                annotations_dir=annotations_dir,
                train_images_dir=train_images_dir,
                split_path=split_data,
                encoder=shared_encoder,
                output_path=out_dir / parity_report_files["fit_gt_features"],
                sample_images=sample_images,
                seed=seed,
                feature_atol=feature_atol,
                score_atol=score_atol,
                device=device,
                raise_on_failure=True,
            )
        if "dev_gt_features" in caches or (dev_gt_dir / "cache_manifest.json").is_file():
            parity_reports["dev_gt_features"] = verify_online_vs_cached_parity(
                feature_cache_dir=dev_gt_dir,
                annotations_dir=annotations_dir,
                train_images_dir=train_images_dir,
                split_path=split_data,
                encoder=shared_encoder,
                output_path=out_dir / parity_report_files["dev_gt_features"],
                sample_images=sample_images,
                seed=seed + 1,
                feature_atol=feature_atol,
                score_atol=score_atol,
                device=device,
                raise_on_failure=True,
            )
        if (
            "dev_detector_features" in caches
            or (dev_det_dir / "cache_manifest.json").is_file()
        ) and (dev_yolo_dir / "cache_manifest.json").is_file():
            parity_reports["dev_detector_features"] = verify_online_vs_cached_parity(
                feature_cache_dir=dev_det_dir,
                candidate_cache_dir=dev_yolo_dir,
                annotations_dir=annotations_dir,
                train_images_dir=train_images_dir,
                split_path=split_data,
                encoder=shared_encoder,
                output_path=out_dir / parity_report_files["dev_detector_features"],
                sample_images=sample_images,
                seed=seed + 2,
                feature_atol=feature_atol,
                score_atol=score_atol,
                device=device,
                raise_on_failure=True,
            )

    total_storage_bytes = sum(
        int(m.get("storage_usage", {}).get("total_bytes", 0)) for m in caches.values()
    )
    summary = to_json_native(
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "official_test_excluded": True,
            "official_test_evaluated": False,
            "storage_dtype": storage_dtype,
            "precision_mode": (
                "first_baseline_default_float32"
                if storage_dtype == "float32"
                else "optional_precision_experiment_float16"
            ),
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            "output_dir": str(out_dir),
            "runtime_dir": str(resolved_runtime_dir),
            "detector_weights_dir": str(resolved_weights_dir),
            "directories": {
                "fit_gt_features": str(fit_gt_dir),
                "dev_gt_features": str(dev_gt_dir),
                "dev_yolo_candidates": str(dev_yolo_dir),
                "dev_detector_features": str(dev_det_dir),
            },
            "binding_fingerprints": {
                k: m["binding_fingerprint"] for k, m in caches.items()
            },
            "dev_yolo_cache_fingerprint": (
                caches["dev_yolo_candidates"]["cache_fingerprint"]
                if "dev_yolo_candidates" in caches
                else None
            ),
            "all_parity_passed": (
                all(r["passed"] for r in parity_reports.values())
                if parity_reports
                else None
            ),
            "parity_reports": {
                k: {
                    "report_file": parity_report_files[k],
                    "passed": r["passed"],
                    "binding_fingerprint": r["binding_fingerprint"],
                    "feature_cache_manifest_sha256": r["feature_cache_manifest_sha256"],
                    "sampled_images": r["sampled_images"],
                    "verified_crops": r["verified_crops"],
                    "max_abs_feature_diff": r["feature_parity"]["max_abs_feature_diff"],
                    "max_abs_score_diff": r["score_parity"]["max_abs_score_diff"],
                    "sampled_image_count": r["sampling"]["sampled_image_count"],
                }
                for k, r in parity_reports.items()
            },
            "storage_usage": {
                "total_cache_bytes": total_storage_bytes,
                "per_cache": {
                    k: m.get("storage_usage", {}) for k, m in caches.items()
                },
            },
            "timing": {
                "total_wall_clock_seconds": round(time.perf_counter() - t0, 6),
                "per_cache": {k: m.get("timing", {}) for k, m in caches.items()},
            },
            "git": collect_git_state(repo_root=repo_root),
            "environment": collect_environment(),
        }
    )
    _atomic_write_json(out_dir / "cache_build_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 10. CLI (`python -m taskbench.feature_cache`)
# ---------------------------------------------------------------------------


def _add_split_count_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--expected-fit-count",
        type=int,
        default=VERIFIED_FIT_IMAGE_COUNT,
        help=f"Expected fit image count (default: {VERIFIED_FIT_IMAGE_COUNT})",
    )
    parser.add_argument(
        "--expected-dev-count",
        type=int,
        default=VERIFIED_DEV_IMAGE_COUNT,
        help=f"Expected dev image count (default: {VERIFIED_DEV_IMAGE_COUNT})",
    )
    parser.add_argument(
        "--no-enforce-official-split-counts",
        action="store_true",
        default=False,
        help="Disable default 24243/6061 split count assertions (for custom/synthetic splits).",
    )


def _add_resume_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume from verified completed shards (default: True).",
    )
    grp.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Rebuild all shards from scratch.",
    )


def _add_encoder_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--encoder-model", default="MobileCLIP-S1")
    parser.add_argument("--encoder-pretrained", default="datacompdr")
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--preprocessing-id", default=DEFAULT_PREPROCESSING_ID)
    parser.add_argument(
        "--storage-dtype",
        choices=sorted(VALID_STORAGE_DTYPES),
        default=DEFAULT_STORAGE_DTYPE,
        help=(
            "Cached crop feature storage dtype (default: 'float32' for the first full baseline; "
            "'float16' is an optional precision experiment with a separate cache_binding_fingerprint "
            "and is NOT numerically identical to float32)."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=64)


def _add_detector_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--detector-id", default="yolov8n")
    parser.add_argument("--weights-name", default="yolov8n.pt")
    parser.add_argument("--weights-path", default=None)
    parser.add_argument(
        "--detector-weights-dir",
        "--weights-dir",
        dest="detector_weights_dir",
        default=None,
    )
    parser.add_argument("--runtime-dir", default=None)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--expected-ultralytics-version", default=None)
    parser.add_argument(
        "--detector-weights-sha256",
        "--expected-weights-sha256",
        dest="detector_weights_sha256",
        default=None,
    )


def _resolve_cli_split_counts(args: argparse.Namespace) -> tuple[Optional[int], Optional[int]]:
    if getattr(args, "no_enforce_official_split_counts", False):
        return None, None
    return args.expected_fit_count, args.expected_dev_count


def _build_detector_config_from_args(args: argparse.Namespace) -> DetectorConfig:
    return DetectorConfig(
        detector_id=args.detector_id,
        weights_name=args.weights_name,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        max_det=args.max_det,
        device=args.device,
        expected_weights_sha256=args.detector_weights_sha256,
        expected_ultralytics_version=args.expected_ultralytics_version,
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m taskbench.feature_cache",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. build-gt-cache
    p_gt = sub.add_parser(
        "build-gt-cache",
        help="Build a resumable sharded GT-crop feature cache (fit or dev).",
    )
    p_gt.add_argument("--annotations", required=True)
    p_gt.add_argument("--train-images", required=True)
    p_gt.add_argument("--split", default=DEFAULT_SAVED_SPLIT_PATH)
    p_gt.add_argument("--split-role", choices=["fit", "dev"], required=True)
    p_gt.add_argument("--output", required=True)
    p_gt.add_argument("--shard-size", type=int, default=512)
    p_gt.add_argument("--device", default=None)
    p_gt.add_argument("--repo-root", default=".")
    _add_encoder_args(p_gt)
    _add_resume_args(p_gt)
    _add_split_count_args(p_gt)

    # 2. build-dev-yolo-cache
    p_yolo = sub.add_parser(
        "build-dev-yolo-cache",
        help="Build a resumable sharded common dev YOLOv8n candidate cache.",
    )
    p_yolo.add_argument("--annotations", required=True)
    p_yolo.add_argument("--train-images", required=True)
    p_yolo.add_argument("--split", default=DEFAULT_SAVED_SPLIT_PATH)
    p_yolo.add_argument("--output", required=True)
    p_yolo.add_argument("--shard-size", type=int, default=512)
    p_yolo.add_argument("--device", default=None)
    p_yolo.add_argument("--repo-root", default=".")
    _add_detector_args(p_yolo)
    _add_resume_args(p_yolo)
    _add_split_count_args(p_yolo)

    # 3. build-dev-detector-features
    p_det = sub.add_parser(
        "build-dev-detector-features",
        help="Build a resumable sharded dev detector-crop feature cache.",
    )
    p_det.add_argument("--candidate-cache", required=True)
    p_det.add_argument("--train-images", required=True)
    p_det.add_argument("--split", default=DEFAULT_SAVED_SPLIT_PATH)
    p_det.add_argument("--output", required=True)
    p_det.add_argument("--shard-size", type=int, default=512)
    p_det.add_argument("--device", default=None)
    p_det.add_argument("--repo-root", default=".")
    _add_encoder_args(p_det)
    _add_resume_args(p_det)
    _add_split_count_args(p_det)

    # 4. verify-parity
    p_par = sub.add_parser(
        "verify-parity",
        help="Run bounded online-vs-cached feature and score parity verification.",
    )
    p_par.add_argument("--feature-cache", required=True)
    p_par.add_argument("--candidate-cache", default=None)
    p_par.add_argument("--annotations", required=True)
    p_par.add_argument("--train-images", required=True)
    p_par.add_argument("--split", default=DEFAULT_SAVED_SPLIT_PATH)
    p_par.add_argument("--output", default=None)
    p_par.add_argument("--encoder-model", default="MobileCLIP-S1")
    p_par.add_argument("--encoder-pretrained", default="datacompdr")
    p_par.add_argument("--feature-dim", type=int, default=512)
    p_par.add_argument("--sample-images", type=int, default=16)
    p_par.add_argument("--seed", type=int, default=42)
    p_par.add_argument("--feature-atol", type=float, default=None)
    p_par.add_argument("--score-atol", type=float, default=None)
    p_par.add_argument("--device", default=None)

    # 5. build-all
    p_all = sub.add_parser(
        "build-all",
        help="Build fit GT, dev GT, dev YOLO candidates, dev detector features, and verify parity.",
    )
    p_all.add_argument("--annotations", required=True)
    p_all.add_argument("--train-images", required=True)
    p_all.add_argument("--split", default=DEFAULT_SAVED_SPLIT_PATH)
    p_all.add_argument("--output", required=True)
    p_all.add_argument("--shard-size", type=int, default=512)
    p_all.add_argument("--sample-images", type=int, default=16)
    p_all.add_argument("--seed", type=int, default=42)
    p_all.add_argument("--feature-atol", type=float, default=None)
    p_all.add_argument("--score-atol", type=float, default=None)
    p_all.add_argument("--device", default=None)
    p_all.add_argument("--repo-root", default=".")
    p_all.add_argument("--skip-fit-gt", action="store_true", default=False)
    p_all.add_argument("--skip-dev-gt", action="store_true", default=False)
    p_all.add_argument("--skip-dev-yolo", action="store_true", default=False)
    p_all.add_argument("--skip-dev-detector-features", action="store_true", default=False)
    p_all.add_argument("--skip-parity", action="store_true", default=False)
    _add_encoder_args(p_all)
    _add_detector_args(p_all)
    _add_resume_args(p_all)
    _add_split_count_args(p_all)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "build-gt-cache":
        exp_fit, exp_dev = _resolve_cli_split_counts(args)
        result = build_sharded_gt_crop_feature_cache(
            annotations_dir=args.annotations,
            train_images_dir=args.train_images,
            split_path=args.split,
            split_role=args.split_role,
            output_dir=args.output,
            encoder_model=args.encoder_model,
            encoder_pretrained=args.encoder_pretrained,
            feature_dim=args.feature_dim,
            preprocessing_id=args.preprocessing_id,
            storage_dtype=args.storage_dtype,
            shard_size=args.shard_size,
            batch_size=args.batch_size,
            resume=args.resume,
            device=args.device,
            expected_fit_count=exp_fit,
            expected_dev_count=exp_dev,
            repo_root=args.repo_root,
        )
    elif args.command == "build-dev-yolo-cache":
        exp_fit, exp_dev = _resolve_cli_split_counts(args)
        det_cfg = _build_detector_config_from_args(args)
        result = build_sharded_dev_yolo_candidate_cache(
            annotations_dir=args.annotations,
            train_images_dir=args.train_images,
            split_path=args.split,
            output_dir=args.output,
            detector_config=det_cfg,
            weights_path=args.weights_path,
            weights_dir=args.detector_weights_dir,
            runtime_dir=args.runtime_dir,
            shard_size=args.shard_size,
            resume=args.resume,
            expected_fit_count=exp_fit,
            expected_dev_count=exp_dev,
            repo_root=args.repo_root,
        )
    elif args.command == "build-dev-detector-features":
        exp_fit, exp_dev = _resolve_cli_split_counts(args)
        result = build_sharded_dev_detector_crop_feature_cache(
            candidate_cache_dir=args.candidate_cache,
            train_images_dir=args.train_images,
            split_path=args.split,
            output_dir=args.output,
            encoder_model=args.encoder_model,
            encoder_pretrained=args.encoder_pretrained,
            feature_dim=args.feature_dim,
            preprocessing_id=args.preprocessing_id,
            storage_dtype=args.storage_dtype,
            shard_size=args.shard_size,
            batch_size=args.batch_size,
            resume=args.resume,
            device=args.device,
            expected_fit_count=exp_fit,
            expected_dev_count=exp_dev,
            repo_root=args.repo_root,
        )
    elif args.command == "verify-parity":
        enc, _, _, _, _ = _resolve_encoder(
            encoder=None,
            encoder_model=args.encoder_model,
            encoder_pretrained=args.encoder_pretrained,
            feature_dim=args.feature_dim,
            device=args.device,
        )
        result = verify_online_vs_cached_parity(
            feature_cache_dir=args.feature_cache,
            candidate_cache_dir=args.candidate_cache,
            annotations_dir=args.annotations,
            train_images_dir=args.train_images,
            split_path=args.split,
            encoder=enc,
            output_path=args.output,
            sample_images=args.sample_images,
            seed=args.seed,
            feature_atol=args.feature_atol,
            score_atol=args.score_atol,
            device=args.device,
            raise_on_failure=True,
        )
    elif args.command == "build-all":
        exp_fit, exp_dev = _resolve_cli_split_counts(args)
        det_cfg = _build_detector_config_from_args(args)
        result = build_all_baseline_caches(
            annotations_dir=args.annotations,
            train_images_dir=args.train_images,
            split_path=args.split,
            output_dir=args.output,
            detector_config=det_cfg,
            encoder_model=args.encoder_model,
            encoder_pretrained=args.encoder_pretrained,
            feature_dim=args.feature_dim,
            preprocessing_id=args.preprocessing_id,
            storage_dtype=args.storage_dtype,
            shard_size=args.shard_size,
            batch_size=args.batch_size,
            resume=args.resume,
            device=args.device,
            weights_path=args.weights_path,
            detector_weights_dir=args.detector_weights_dir,
            runtime_dir=args.runtime_dir,
            sample_images=args.sample_images,
            seed=args.seed,
            feature_atol=args.feature_atol,
            score_atol=args.score_atol,
            expected_fit_count=exp_fit,
            expected_dev_count=exp_dev,
            skip_fit_gt=args.skip_fit_gt,
            skip_dev_gt=args.skip_dev_gt,
            skip_dev_yolo=args.skip_dev_yolo,
            skip_dev_detector_features=args.skip_dev_detector_features,
            skip_parity=args.skip_parity,
            repo_root=args.repo_root,
        )
    else:
        raise ValueError(f"Unknown command: {args.command!r}")

    print(
        json.dumps(
            to_json_native(
                {
                    "command": args.command,
                    "binding_fingerprint": result.get("binding_fingerprint"),
                    "binding_fingerprints": result.get("binding_fingerprints"),
                    "passed": result.get("passed", result.get("all_parity_passed")),
                    "timing": result.get("timing"),
                    "storage_usage": result.get("storage_usage"),
                }
            ),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

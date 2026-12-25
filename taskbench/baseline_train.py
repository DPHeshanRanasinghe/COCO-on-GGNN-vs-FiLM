"""Config-driven 3-epoch resumable baseline training, dev selection, and controlled comparison.

python -m taskbench.baseline_train train --config configs/legacy_s1_film.json ...
python -m taskbench.baseline_train compare --run-dirs RUN_A RUN_B ... --output baseline_comparison.json
python -m taskbench.baseline_train train-suite --configs ... --output ...

Hard scientific boundaries:
- Pure standard-library at import time (lazy torch/numpy/pycocotools imports).
- Strict JSON everywhere (to_json_native, allow_nan=False, NaN/Inf rejected on read).
- Official test set evaluation is DISABLED (official_test_evaluated=False,
  contains_official_test_results=False; NEVER opens task_*_test.json).
- ZERO threshold tuning (abstain_below=None fixed, threshold_tuning_performed=False).
- ZERO architecture or encoder changes: strictly driven by existing configs/*.json.
- Hard-verifies cache binding contracts across fit GT, dev YOLO, dev detector features,
  optional dev GT features, and optional online-vs-cached parity reports.
- Refuses pre-split historical checkpoints in controlled baseline comparisons and
  explicitly flags training-population changes to prevent confounded attribution.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Optional

from .config import (
    ExperimentConfig,
    TASK_NUMBERS,
    TASK_PROMPTS,
    config_to_contract,
    load_config,
    task_prompts_fingerprint as compute_task_prompts_fingerprint,
)
from .evaluation import (
    evaluate_all_tasks,
    evaluate_detector_box_all_tasks,
    evaluate_oracle_selection_all_tasks,
    to_json_native,
)
from .feature_cache import (
    ShardedCandidateCacheReader,
    ShardedFeatureCacheReader,
    load_verified_split,
)
from .manifest import (
    build_run_manifest,
    collect_environment,
    collect_git_state,
    sha256_file,
    write_run_manifest,
)
from .protocol import checked_box
from .smoke import _checked_finite_box_coords, _set_deterministic_seeds


BASELINE_SCHEMA_VERSION = "1.0"
DEFAULT_BASELINE_CONFIGS: tuple[str, ...] = (
    "configs/legacy_s1_film.json",
    "configs/legacy_s1_ggnn.json",
    "configs/variant_b_s1_film_retain_neg.json",
    "configs/variant_c_s1_film_ext_conf.json",
)
CANONICAL_CONFIG_ORDER: dict[str, int] = {
    "legacy_s1_film": 0,
    "legacy_s1_ggnn": 1,
    "variant_b_s1_film_retain_neg": 2,
    "variant_c_s1_film_ext_conf": 3,
}

POPULATION_POSITIVE_ONLY = "positive_only_fit_pairs"
POPULATION_POSITIVE_AND_NEGATIVE = "positive_and_negative_fit_pairs"
SELECTION_METRIC_NAME = "dev_detector_macro_ap50"
SELECTION_TIE_BREAK_RULE = "higher_macro_ap_coco_then_lower_epoch"
DEFAULT_MAX_CACHED_SHARDS = 256


def _log_progress(message: str) -> None:
    print(f"[baseline_train] {message}", flush=True)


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


def _atomic_save_checkpoint(
    path: str | Path,
    model: Any,
    contract: Mapping[str, Any],
    *,
    optimizer: Optional[Any] = None,
    epoch: Optional[int] = None,
    global_step: Optional[int] = None,
    rng_state: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    from .checkpoints import save_checkpoint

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
        save_checkpoint(
            tmp_path,
            model,
            contract,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            rng_state=rng_state,
            extra=extra,
        )
        os.replace(str(tmp_path), str(out_path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return out_path


def _directory_size_bytes(path: str | Path) -> int:
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        return int(root.stat().st_size)
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fp = Path(dirpath) / fname
            if fp.is_file():
                total += int(fp.stat().st_size)
    return total


def _exact_box_key(bbox: Sequence[Any]) -> tuple[float, float, float, float]:
    return _checked_finite_box_coords(bbox)


def _rounded_box_key(bbox: Sequence[Any]) -> tuple[float, float, float, float]:
    x, y, w, h = _checked_finite_box_coords(bbox)
    return (round(x, 6), round(y, 6), round(w, 6), round(h, 6))


def training_population_for_config(cfg: ExperimentConfig | Mapping[str, Any]) -> str:
    """Return canonical explicit training population tag for an ExperimentConfig."""
    if isinstance(cfg, ExperimentConfig):
        retain_neg = cfg.retain_negative_pairs
    elif isinstance(cfg, Mapping):
        if "retain_negative_pairs" not in cfg or not isinstance(
            cfg["retain_negative_pairs"], bool
        ):
            raise ValueError(
                "config mapping must contain boolean 'retain_negative_pairs'"
            )
        retain_neg = cfg["retain_negative_pairs"]
    else:
        raise TypeError("cfg must be an ExperimentConfig or mapping")
    return POPULATION_POSITIVE_AND_NEGATIVE if retain_neg else POPULATION_POSITIVE_ONLY


def _architecture_family(head_id: str) -> str:
    if head_id in ("film_legacy", "film_ext_conf"):
        return "film"
    if head_id == "ggnn_legacy":
        return "ggnn"
    raise ValueError(f"Unknown head_id: {head_id!r}")


# ---------------------------------------------------------------------------
# 1. Cache Binding & Parity Verification
# ---------------------------------------------------------------------------


def _verify_single_parity_report(
    report_path: Path,
    *,
    expected_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    report = _load_strict_json(report_path)
    report_sha = sha256_file(report_path)

    if report.get("official_test_excluded") is not True:
        raise ValueError(
            f"Parity report {report_path} must have official_test_excluded == True"
        )
    if report.get("official_test_evaluated") is not False:
        raise ValueError(
            f"Parity report {report_path} must have official_test_evaluated == False"
        )

    # Support either cache_build_summary.json OR individual verify_online_vs_cached_parity JSON.
    if "all_parity_passed" in report and "binding_fingerprints" in report:
        if report.get("all_parity_passed") is not True:
            raise ValueError(
                f"Cache build summary {report_path} reports all_parity_passed={report.get('all_parity_passed')!r}"
            )
        for field in ("dataset_fingerprint", "split_fingerprint", "dev_yolo_cache_fingerprint"):
            if report.get(field) != expected_bindings[field]:
                raise ValueError(
                    f"Cache build summary {report_path} {field} mismatch: "
                    f"{report.get(field)!r} != {expected_bindings[field]!r}"
                )
        bfps = report.get("binding_fingerprints")
        if not isinstance(bfps, Mapping):
            raise ValueError(f"Cache build summary {report_path} missing binding_fingerprints")
        key_map = {
            "fit_gt_features": "fit_gt_binding_fingerprint",
            "dev_yolo_candidates": "dev_yolo_binding_fingerprint",
            "dev_detector_features": "dev_det_feature_binding_fingerprint",
            "dev_gt_features": "dev_gt_binding_fingerprint",
        }
        for summary_key, bind_key in key_map.items():
            if summary_key in bfps and expected_bindings.get(bind_key) is not None:
                if bfps[summary_key] != expected_bindings[bind_key]:
                    raise ValueError(
                        f"Cache build summary {report_path} binding_fingerprints[{summary_key!r}] "
                        f"mismatch: {bfps[summary_key]!r} != {expected_bindings[bind_key]!r}"
                    )
        return {
            "path": str(report_path.resolve()),
            "sha256": report_sha,
            "kind": "cache_build_summary",
            "passed": True,
        }

    if report.get("passed") is not True:
        raise ValueError(
            f"Parity report {report_path} did not pass (passed={report.get('passed')!r})"
        )

    for field in ("dataset_fingerprint", "split_fingerprint", "task_prompts_fingerprint"):
        if report.get(field) != expected_bindings[field]:
            raise ValueError(
                f"Parity report {report_path} {field} mismatch: "
                f"{report.get(field)!r} != {expected_bindings[field]!r}"
            )

    enc = report.get("encoder")
    if not isinstance(enc, Mapping):
        raise ValueError(f"Parity report {report_path} missing 'encoder' metadata")
    if enc.get("encoder_frozen_verified") is not True:
        raise ValueError(
            f"Parity report {report_path} encoder_frozen_verified is not True"
        )
    for sha_key in ("weights_sha256_before", "weights_sha256_after"):
        if enc.get(sha_key) != expected_bindings["encoder_weights_sha256"]:
            raise ValueError(
                f"Parity report {report_path} encoder.{sha_key} mismatch: "
                f"{enc.get(sha_key)!r} != {expected_bindings['encoder_weights_sha256']!r}"
            )

    cache_kind = report.get("cache_kind")
    split_role = report.get("split_role")
    if cache_kind == "gt_crop_features" and split_role == "fit":
        expected_bfp = expected_bindings["fit_gt_binding_fingerprint"]
    elif cache_kind == "gt_crop_features" and split_role == "dev":
        expected_bfp = expected_bindings.get("dev_gt_binding_fingerprint")
    elif cache_kind == "dev_detector_crop_features" and split_role == "dev":
        expected_bfp = expected_bindings["dev_det_feature_binding_fingerprint"]
        if (
            report.get("candidate_cache_fingerprint")
            != expected_bindings["dev_yolo_cache_fingerprint"]
        ):
            raise ValueError(
                f"Parity report {report_path} candidate_cache_fingerprint mismatch: "
                f"{report.get('candidate_cache_fingerprint')!r} != "
                f"{expected_bindings['dev_yolo_cache_fingerprint']!r}"
            )
    else:
        raise ValueError(
            f"Parity report {report_path} has unsupported (cache_kind={cache_kind!r}, split_role={split_role!r})"
        )

    if expected_bfp is not None and report.get("binding_fingerprint") != expected_bfp:
        raise ValueError(
            f"Parity report {report_path} binding_fingerprint mismatch: "
            f"{report.get('binding_fingerprint')!r} != {expected_bfp!r}"
        )

    return {
        "path": str(report_path.resolve()),
        "sha256": report_sha,
        "kind": f"{cache_kind}:{split_role}",
        "binding_fingerprint": report.get("binding_fingerprint"),
        "passed": True,
    }


def verify_cache_bindings(
    *,
    config: ExperimentConfig,
    split_data: Mapping[str, Any],
    fit_gt_cache_dir: str | Path,
    dev_yolo_cache_dir: str | Path,
    dev_det_feature_cache_dir: str | Path,
    dev_gt_cache_dir: Optional[str | Path] = None,
    parity_report_path: Optional[str | Path | Sequence[str | Path]] = None,
    max_cached_shards: int = DEFAULT_MAX_CACHED_SHARDS,
    verify_all_shards: bool = False,
) -> dict[str, Any]:
    """Load and hard-verify binding contracts across all required baseline caches.

    Enforces exact cross-cache agreement on:
    - dataset_fingerprint, split_fingerprint, task_prompts_fingerprint
    - encoder_model, encoder_pretrained, preprocessing_id, feature_dim, encoder_weights_sha256
    - detector_model, detector_conf_thresh, detector_weights_sha256, dev_yolo_cache_fingerprint
    - exact fit/dev image ID coverage vs split_data
    - official_test_excluded=True & official_test_evaluated=False
    - optional parity report(s) passed==True with matching fingerprints
    """
    import torch

    cfg = config
    cfg.validate()

    dataset_fp = str(split_data["dataset_fingerprint"])
    split_fp = str(split_data["split_fingerprint"])
    prompts_fp = compute_task_prompts_fingerprint(TASK_PROMPTS)
    expected_fit_ids = tuple(sorted(int(i) for i in split_data["fit_image_ids"]))
    expected_dev_ids = tuple(sorted(int(i) for i in split_data["dev_image_ids"]))

    fit_gt_reader = ShardedFeatureCacheReader(
        fit_gt_cache_dir,
        max_cached_shards=max_cached_shards,
    )
    dev_yolo_reader = ShardedCandidateCacheReader(
        dev_yolo_cache_dir,
        max_cached_shards=max_cached_shards,
    )
    dev_det_reader = ShardedFeatureCacheReader(
        dev_det_feature_cache_dir,
        max_cached_shards=max_cached_shards,
    )
    dev_gt_reader: Optional[ShardedFeatureCacheReader] = (
        ShardedFeatureCacheReader(
            dev_gt_cache_dir,
            max_cached_shards=max_cached_shards,
        )
        if dev_gt_cache_dir is not None
        else None
    )

    # Validate cache kinds, split roles, and exact image ID membership
    if fit_gt_reader.cache_kind != "gt_crop_features" or fit_gt_reader.split_role != "fit":
        raise ValueError(
            "fit_gt_cache_dir must have cache_kind='gt_crop_features' and split_role='fit', "
            f"got ({fit_gt_reader.cache_kind!r}, {fit_gt_reader.split_role!r})"
        )
    if fit_gt_reader.image_ids != expected_fit_ids:
        raise ValueError(
            f"fit_gt_cache image_ids ({len(fit_gt_reader.image_ids)}) do not match "
            f"grouped split fit_image_ids ({len(expected_fit_ids)})"
        )

    if dev_yolo_reader.image_ids != expected_dev_ids:
        raise ValueError(
            f"dev_yolo_cache image_ids ({len(dev_yolo_reader.image_ids)}) do not match "
            f"grouped split dev_image_ids ({len(expected_dev_ids)})"
        )

    if (
        dev_det_reader.cache_kind != "dev_detector_crop_features"
        or dev_det_reader.split_role != "dev"
    ):
        raise ValueError(
            "dev_det_feature_cache_dir must have cache_kind='dev_detector_crop_features' "
            f"and split_role='dev', got ({dev_det_reader.cache_kind!r}, {dev_det_reader.split_role!r})"
        )
    if dev_det_reader.image_ids != expected_dev_ids:
        raise ValueError(
            f"dev_det_feature_cache image_ids ({len(dev_det_reader.image_ids)}) do not match "
            f"grouped split dev_image_ids ({len(expected_dev_ids)})"
        )

    if dev_gt_reader is not None:
        if dev_gt_reader.cache_kind != "gt_crop_features" or dev_gt_reader.split_role != "dev":
            raise ValueError(
                "dev_gt_cache_dir must have cache_kind='gt_crop_features' and split_role='dev', "
                f"got ({dev_gt_reader.cache_kind!r}, {dev_gt_reader.split_role!r})"
            )
        if dev_gt_reader.image_ids != expected_dev_ids:
            raise ValueError(
                f"dev_gt_cache image_ids ({len(dev_gt_reader.image_ids)}) do not match "
                f"grouped split dev_image_ids ({len(expected_dev_ids)})"
            )

    # Cross-verify shared dataset/split/prompt fingerprints across ALL caches
    named_caches: list[tuple[str, Mapping[str, Any]]] = [
        ("fit_gt_cache", fit_gt_reader.binding_contract),
        ("dev_yolo_cache", dev_yolo_reader.binding_contract),
        ("dev_det_feature_cache", dev_det_reader.binding_contract),
    ]
    if dev_gt_reader is not None:
        named_caches.append(("dev_gt_cache", dev_gt_reader.binding_contract))

    for label, contract in named_caches:
        if contract.get("official_test_excluded") is not True:
            raise ValueError(f"{label} official_test_excluded must be True")
        if contract.get("dataset_fingerprint") != dataset_fp:
            raise ValueError(
                f"{label} dataset_fingerprint mismatch: "
                f"{contract.get('dataset_fingerprint')!r} != {dataset_fp!r}"
            )
        if contract.get("split_fingerprint") != split_fp:
            raise ValueError(
                f"{label} split_fingerprint mismatch: "
                f"{contract.get('split_fingerprint')!r} != {split_fp!r}"
            )
        if contract.get("task_prompts_fingerprint") != prompts_fp:
            raise ValueError(
                f"{label} task_prompts_fingerprint mismatch: "
                f"{contract.get('task_prompts_fingerprint')!r} != {prompts_fp!r}"
            )

    # Cross-verify encoder contract against config AND across all feature caches
    fit_c = fit_gt_reader.binding_contract
    encoder_weights_sha256 = str(fit_c["encoder_weights_sha256"])
    feature_caches: list[tuple[str, ShardedFeatureCacheReader]] = [
        ("fit_gt_cache", fit_gt_reader),
        ("dev_det_feature_cache", dev_det_reader),
    ]
    if dev_gt_reader is not None:
        feature_caches.append(("dev_gt_cache", dev_gt_reader))

    for label, reader in feature_caches:
        c = reader.binding_contract
        if c["encoder_model"] != cfg.encoder_model:
            raise ValueError(
                f"{label} encoder_model mismatch: {c['encoder_model']!r} != config {cfg.encoder_model!r}"
            )
        if c["encoder_pretrained"] != cfg.encoder_pretrained:
            raise ValueError(
                f"{label} encoder_pretrained mismatch: {c['encoder_pretrained']!r} != config {cfg.encoder_pretrained!r}"
            )
        if c["preprocessing_id"] != cfg.preprocessing_id:
            raise ValueError(
                f"{label} preprocessing_id mismatch: {c['preprocessing_id']!r} != config {cfg.preprocessing_id!r}"
            )
        if int(c["feature_dim"]) != int(cfg.feature_dim):
            raise ValueError(
                f"{label} feature_dim mismatch: {c['feature_dim']!r} != config {cfg.feature_dim!r}"
            )
        if c["encoder_weights_sha256"] != encoder_weights_sha256:
            raise ValueError(
                f"{label} encoder_weights_sha256 mismatch vs fit_gt_cache: "
                f"{c['encoder_weights_sha256']!r} != {encoder_weights_sha256!r}"
            )

    # Cross-verify detector contract between config, dev_yolo_cache, and dev_det_feature_cache
    yolo_c = dev_yolo_reader.binding_contract
    det_c = dev_det_reader.binding_contract
    yolo_settings = yolo_c["detector_settings"]
    det_settings = det_c["detector_settings"]

    if yolo_settings["weights_name"] != cfg.detector_model:
        raise ValueError(
            f"dev_yolo_cache detector weights_name mismatch: "
            f"{yolo_settings['weights_name']!r} != config {cfg.detector_model!r}"
        )
    if abs(float(yolo_settings["conf"]) - float(cfg.detector_conf_thresh)) > 1e-9:
        raise ValueError(
            f"dev_yolo_cache detector conf mismatch: "
            f"{yolo_settings['conf']!r} != config {cfg.detector_conf_thresh!r}"
        )
    if yolo_settings != det_settings:
        raise ValueError(
            "dev_det_feature_cache detector_settings do not match dev_yolo_cache"
        )
    detector_weights_sha256 = str(yolo_c["detector_weights_sha256"])
    if det_c["detector_weights_sha256"] != detector_weights_sha256:
        raise ValueError(
            f"dev_det_feature_cache detector_weights_sha256 mismatch vs dev_yolo_cache: "
            f"{det_c['detector_weights_sha256']!r} != {detector_weights_sha256!r}"
        )
    dev_yolo_cache_fp = str(dev_yolo_reader.cache_fingerprint)
    if det_c["candidate_cache_fingerprint"] != dev_yolo_cache_fp:
        raise ValueError(
            f"dev_det_feature_cache candidate_cache_fingerprint mismatch vs dev_yolo_cache: "
            f"{det_c['candidate_cache_fingerprint']!r} != {dev_yolo_cache_fp!r}"
        )

    # Load and cross-verify task_prompt_features.pt across all feature caches
    task_prompts = fit_gt_reader.get_task_prompts()
    for label, reader in feature_caches[1:]:
        other_prompts = reader.get_task_prompts()
        for tid in TASK_NUMBERS:
            diff = float(torch.max(torch.abs(task_prompts[tid] - other_prompts[tid])).item())
            if diff > 1e-6:
                raise ValueError(
                    f"task_prompt_features mismatch for task {tid} between fit_gt_cache and "
                    f"{label} (max_abs_diff={diff})"
                )

    if verify_all_shards:
        fit_gt_reader.verify_all_shards()
        dev_yolo_reader.verify_all_shards()
        dev_det_reader.verify_all_shards()
        if dev_gt_reader is not None:
            dev_gt_reader.verify_all_shards()

    cache_binding_fingerprints: dict[str, Any] = to_json_native(
        {
            "dataset_fingerprint": dataset_fp,
            "split_fingerprint": split_fp,
            "task_prompts_fingerprint": prompts_fp,
            "encoder_model": cfg.encoder_model,
            "encoder_pretrained": cfg.encoder_pretrained,
            "encoder_weights_sha256": encoder_weights_sha256,
            "preprocessing_id": cfg.preprocessing_id,
            "feature_dim": int(cfg.feature_dim),
            "detector_model": cfg.detector_model,
            "detector_conf_thresh": float(cfg.detector_conf_thresh),
            "detector_weights_sha256": detector_weights_sha256,
            "dev_yolo_cache_fingerprint": dev_yolo_cache_fp,
            "fit_gt_binding_fingerprint": fit_gt_reader.binding_fingerprint,
            "dev_yolo_binding_fingerprint": dev_yolo_reader.binding_fingerprint,
            "dev_det_feature_binding_fingerprint": dev_det_reader.binding_fingerprint,
            "dev_gt_binding_fingerprint": (
                dev_gt_reader.binding_fingerprint if dev_gt_reader is not None else None
            ),
            "fit_gt_storage_dtype": fit_gt_reader.storage_dtype,
            "dev_det_storage_dtype": dev_det_reader.storage_dtype,
            "dev_gt_storage_dtype": (
                dev_gt_reader.storage_dtype if dev_gt_reader is not None else None
            ),
            "official_test_excluded": True,
        }
    )

    parity_verified_entries: list[dict[str, Any]] = []
    if parity_report_path is not None:
        if isinstance(parity_report_path, (str, Path)):
            report_paths = [Path(parity_report_path)]
        else:
            report_paths = [Path(p) for p in parity_report_path]
        for rp in report_paths:
            parity_verified_entries.append(
                _verify_single_parity_report(
                    rp, expected_bindings=cache_binding_fingerprints
                )
            )

    referenced_cache_breakdown: dict[str, int] = {
        "fit_gt_cache_bytes": _directory_size_bytes(fit_gt_cache_dir),
        "dev_yolo_cache_bytes": _directory_size_bytes(dev_yolo_cache_dir),
        "dev_det_feature_cache_bytes": _directory_size_bytes(dev_det_feature_cache_dir),
        "dev_gt_cache_bytes": (
            _directory_size_bytes(dev_gt_cache_dir) if dev_gt_cache_dir is not None else 0
        ),
    }
    referenced_cache_breakdown["total_referenced_cache_bytes"] = sum(
        referenced_cache_breakdown.values()
    )

    return {
        "fit_gt_reader": fit_gt_reader,
        "dev_yolo_reader": dev_yolo_reader,
        "dev_det_reader": dev_det_reader,
        "dev_gt_reader": dev_gt_reader,
        "task_prompts": task_prompts,
        "cache_binding_fingerprints": cache_binding_fingerprints,
        "parity_verification": {
            "verified": bool(parity_verified_entries),
            "reports_checked": len(parity_verified_entries),
            "reports": parity_verified_entries,
        },
        "referenced_cache_bytes": referenced_cache_breakdown,
    }


# ---------------------------------------------------------------------------
# 2. Deterministic Fit & Dev Annotation Builders (Train JSONs Only)
# ---------------------------------------------------------------------------


def _build_skipped_box_lookup(
    cache_manifest: Mapping[str, Any],
) -> tuple[set[tuple[int, tuple[float, float, float, float]]], set[tuple[int, tuple[float, float, float, float]]]]:
    exact_set: set[tuple[int, tuple[float, float, float, float]]] = set()
    rounded_set: set[tuple[int, tuple[float, float, float, float]]] = set()
    for rec in cache_manifest.get("skipped_degenerate_boxes", []):
        if not isinstance(rec, Mapping):
            continue
        img_id = rec.get("image_id")
        bbox = rec.get("bbox")
        if img_id is None or bbox is None:
            continue
        ek = _exact_box_key(bbox)
        rk = _rounded_box_key(ek)
        exact_set.add((int(img_id), ek))
        rounded_set.add((int(img_id), rk))
    return exact_set, rounded_set


def build_fit_samples(
    annotations_dir: str | Path,
    fit_image_ids: Sequence[int],
    *,
    retain_negative_pairs: bool,
    fit_gt_reader: ShardedFeatureCacheReader,
) -> dict[str, Any]:
    """Build deterministic fit training samples strictly from task_{1..14}_train.json.

    Never opens task_*_test.json and never reads raw JPEGs (relies on verified
    fit GT feature cache + its logged skipped degenerate non-preferred boxes).
    """
    if not isinstance(retain_negative_pairs, bool):
        raise ValueError("retain_negative_pairs must be a bool")

    ann_root = Path(annotations_dir)
    fit_set = {int(i) for i in fit_image_ids}
    if not fit_set:
        raise ValueError("fit_image_ids must be non-empty")

    skipped_exact, skipped_rounded = _build_skipped_box_lookup(fit_gt_reader.manifest)
    population_tag = (
        POPULATION_POSITIVE_AND_NEGATIVE
        if retain_negative_pairs
        else POPULATION_POSITIVE_ONLY
    )

    samples: list[dict[str, Any]] = []
    unique_declared: set[int] = set()
    unique_retained: set[int] = set()
    per_task_ledger: dict[str, dict[str, int]] = {}

    ledger: dict[str, Any] = {
        "split_role": "fit",
        "official_test_excluded": True,
        "retain_negative_pairs": retain_negative_pairs,
        "training_population": population_tag,
        "total_declared_pairs": 0,
        "retained_pairs": 0,
        "positive_pairs": 0,
        "negative_only_pairs": 0,
        "dropped_negative_only_pairs": 0,
        "annotation_free_pairs": 0,
        "skipped_annotation_free_pairs": 0,
        "dropped_all_degenerate_pairs": 0,
        "retained_positive_pairs": 0,
        "retained_negative_only_pairs": 0,
        "total_retained_boxes": 0,
        "total_retained_preferred_boxes": 0,
        "skipped_degenerate_boxes": [],
    }

    for task_id in TASK_NUMBERS:
        p = ann_root / f"task_{task_id}_train.json"
        if not p.is_file():
            raise FileNotFoundError(f"Training annotation file not found: {p}")
        raw = json.loads(p.read_bytes())

        selected_images = sorted(
            (im for im in raw["images"] if int(im["id"]) in fit_set),
            key=lambda im: int(im["id"]),
        )
        selected_ids = {int(im["id"]) for im in selected_images}

        anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in raw["annotations"]:
            iid = int(ann["image_id"])
            if iid in selected_ids:
                anns_by_image[iid].append(ann)

        t_declared = 0
        t_retained = 0
        t_pos = 0
        t_neg_only = 0
        t_ann_free = 0
        t_dropped_neg = 0

        for im in selected_images:
            img_id = int(im["id"])
            unique_declared.add(img_id)
            img_anns = sorted(anns_by_image[img_id], key=lambda a: int(a["id"]))

            has_pos = any(int(a["category_id"]) == 1 for a in img_anns)
            is_ann_free = len(img_anns) == 0
            is_neg_only = (not is_ann_free) and (not has_pos)

            t_declared += 1
            t_pos += int(has_pos)
            t_neg_only += int(is_neg_only)
            t_ann_free += int(is_ann_free)

            ledger["total_declared_pairs"] += 1
            ledger["positive_pairs"] += int(has_pos)
            ledger["negative_only_pairs"] += int(is_neg_only)
            ledger["annotation_free_pairs"] += int(is_ann_free)

            if is_ann_free:
                ledger["skipped_annotation_free_pairs"] += 1
                continue
            if is_neg_only and not retain_negative_pairs:
                ledger["dropped_negative_only_pairs"] += 1
                t_dropped_neg += 1
                continue

            valid_bboxes: list[list[float]] = []
            valid_labels: list[float] = []
            for ann in img_anns:
                cat_id = ann["category_id"]
                if isinstance(cat_id, bool) or cat_id not in (0, 1):
                    raise ValueError(
                        f"Invalid category_id {cat_id!r} in task={task_id}, ann={ann.get('id')}"
                    )
                x, y, w, h = _exact_box_key(ann["bbox"])
                is_deg = (
                    w <= 0.0
                    or h <= 0.0
                    or (img_id, (x, y, w, h)) in skipped_exact
                    or (img_id, _rounded_box_key((x, y, w, h))) in skipped_rounded
                )
                if is_deg:
                    if cat_id == 1:
                        raise ValueError(
                            f"Degenerate preferred bbox in fit task={task_id}, "
                            f"image_id={img_id}, ann_id={ann.get('id')}, bbox={[x, y, w, h]}"
                        )
                    ledger["skipped_degenerate_boxes"].append(
                        {
                            "task_id": task_id,
                            "image_id": img_id,
                            "annotation_id": int(ann["id"]),
                            "category_id": 0,
                            "bbox": [x, y, w, h],
                            "reason": (
                                "non_positive_bbox_dimensions"
                                if (w <= 0.0 or h <= 0.0)
                                else "logged_empty_after_image_clamp"
                            ),
                        }
                    )
                    continue
                valid_bboxes.append([x, y, w, h])
                valid_labels.append(float(cat_id))

            if not valid_bboxes:
                ledger["dropped_all_degenerate_pairs"] += 1
                continue

            pair_type = "positive" if has_pos else "negative_only"
            samples.append(
                {
                    "task_id": task_id,
                    "image_id": img_id,
                    "pair_type": pair_type,
                    "bboxes": valid_bboxes,
                    "labels": valid_labels,
                    "num_boxes": len(valid_bboxes),
                    "num_preferred": sum(1 for v in valid_labels if v == 1.0),
                }
            )
            unique_retained.add(img_id)
            t_retained += 1
            ledger["retained_pairs"] += 1
            ledger["retained_positive_pairs"] += int(has_pos)
            ledger["retained_negative_only_pairs"] += int(not has_pos)
            ledger["total_retained_boxes"] += len(valid_bboxes)
            ledger["total_retained_preferred_boxes"] += sum(
                1 for v in valid_labels if v == 1.0
            )

        per_task_ledger[str(task_id)] = {
            "declared_pairs": t_declared,
            "retained_pairs": t_retained,
            "positive_pairs": t_pos,
            "negative_only_pairs": t_neg_only,
            "annotation_free_pairs": t_ann_free,
            "dropped_negative_only_pairs": t_dropped_neg,
        }

    ledger["skipped_degenerate_boxes_count"] = len(ledger["skipped_degenerate_boxes"])
    ledger["unique_fit_images_declared"] = len(unique_declared)
    ledger["unique_fit_images_retained"] = len(unique_retained)
    ledger["per_task"] = per_task_ledger

    if not samples:
        raise ValueError("No fit samples retained for baseline training")

    return {
        "samples": samples,
        "ledger": to_json_native(ledger),
    }


def load_dev_tasks(
    annotations_dir: str | Path,
    dev_image_ids: Sequence[int],
) -> dict[str, Any]:
    """Load dev task annotations strictly from task_{1..14}_train.json (never test JSONs)."""
    ann_root = Path(annotations_dir)
    dev_set = {int(i) for i in dev_image_ids}
    if not dev_set:
        raise ValueError("dev_image_ids must be non-empty")

    raw_tasks_dev: dict[int, dict[str, Any]] = {}
    unique_seen: set[int] = set()
    total_pairs = 0

    for task_id in TASK_NUMBERS:
        p = ann_root / f"task_{task_id}_train.json"
        if not p.is_file():
            raise FileNotFoundError(f"Training annotation file not found: {p}")
        raw = json.loads(p.read_bytes())

        selected_images = sorted(
            (dict(im, id=int(im["id"])) for im in raw["images"] if int(im["id"]) in dev_set),
            key=lambda im: int(im["id"]),
        )
        selected_ids = {int(im["id"]) for im in selected_images}
        unique_seen.update(selected_ids)
        total_pairs += len(selected_images)

        selected_anns = sorted(
            (
                dict(a, id=int(a["id"]), image_id=int(a["image_id"]))
                for a in raw["annotations"]
                if int(a["image_id"]) in selected_ids
            ),
            key=lambda a: int(a["id"]),
        )
        raw_tasks_dev[task_id] = {
            "info": raw.get("info", {}),
            "images": selected_images,
            "annotations": selected_anns,
        }

    return {
        "raw_tasks_dev": raw_tasks_dev,
        "unique_dev_images": len(unique_seen),
        "total_task_image_pairs": total_pairs,
    }


# ---------------------------------------------------------------------------
# 3. Dev Scoring (Detector Boxes, Oracle Ceiling, Optional GT Boxes)
# ---------------------------------------------------------------------------


def _score_dev_detector_cache(
    *,
    head: Any,
    cfg: ExperimentConfig,
    raw_tasks_dev: Mapping[int, Mapping[str, Any]],
    candidates_by_image: Mapping[int, list[dict[str, Any]]],
    dev_det_reader: ShardedFeatureCacheReader,
    text_feats: Mapping[int, Any],
    torch_device: Any,
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Score the full dev detector candidate cache across all 14 tasks.

    Preserves every dev image (including empty-candidate & negative-only/annotation-free
    images) in `processed_image_ids` and emits full metadata in `predictions_per_task`.
    """
    import torch
    from .models import score_candidates

    task_payloads: dict[int, dict[str, Any]] = {}
    predictions_per_task: dict[str, dict[str, Any]] = {}

    head.eval()
    with torch.no_grad():
        for task_id in TASK_NUMBERS:
            raw_task = raw_tasks_dev[task_id]
            task_text = text_feats[task_id].to(device=torch_device, dtype=torch.float32)

            pref_by_image: dict[int, list[list[float]]] = defaultdict(list)
            for ann in raw_task["annotations"]:
                if int(ann["category_id"]) == 1 and int(ann.get("iscrowd", 0)) == 0:
                    pref_by_image[int(ann["image_id"])].append(
                        [float(v) for v in ann["bbox"]]
                    )

            processed_ids: list[int] = []
            eval_detections: list[dict[str, Any]] = []
            exported_detections: list[dict[str, Any]] = []
            selection_records: list[dict[str, Any]] = []

            for im in raw_task["images"]:
                img_id = int(im["id"])
                processed_ids.append(img_id)
                if img_id not in candidates_by_image:
                    raise KeyError(
                        f"Dev image_id={img_id} (task {task_id}) missing from dev YOLO candidate cache"
                    )
                cands = candidates_by_image[img_id]
                if not cands:
                    selection_records.append(
                        {
                            "task_id": task_id,
                            "image_id": img_id,
                            "preferred": pref_by_image[img_id],
                            "candidates": [],
                        }
                    )
                    continue

                bboxes = [c["bbox"] for c in cands]
                img_feats = dev_det_reader.get_box_features(img_id, bboxes).to(
                    device=torch_device, dtype=torch.float32
                )
                det_confs = torch.tensor(
                    [float(c["score"]) for c in cands],
                    dtype=torch.float32,
                    device=torch_device,
                )
                _, probs, final_scores = score_candidates(
                    head, cfg, img_feats, task_text, det_confs
                )
                prob_list = probs.detach().cpu().tolist()
                score_list = final_scores.detach().cpu().tolist()

                scored_cands: list[dict[str, Any]] = []
                for cand, prob_val, score_val in zip(cands, prob_list, score_list):
                    bx, by, bw, bh = checked_box(cand["bbox"])
                    bbox_list = [bx, by, bw, bh]
                    score_f = float(score_val)
                    prob_f = float(prob_val)
                    conf_f = float(cand["score"])
                    if not (math.isfinite(score_f) and math.isfinite(prob_f)):
                        raise RuntimeError(
                            f"Non-finite dev score produced for task={task_id}, image_id={img_id}"
                        )
                    eval_detections.append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": bbox_list,
                            "score": score_f,
                        }
                    )
                    exported_detections.append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": bbox_list,
                            "score": score_f,
                            "suitability_prob": prob_f,
                            "det_conf": conf_f,
                            "yolo_class_id": int(cand["yolo_class_id"]),
                            "coco_category_id": int(cand["coco_category_id"]),
                            "candidate_index": int(cand["candidate_index"]),
                        }
                    )
                    scored_cands.append({"bbox": bbox_list, "score": score_f})

                selection_records.append(
                    {
                        "task_id": task_id,
                        "image_id": img_id,
                        "preferred": pref_by_image[img_id],
                        "candidates": scored_cands,
                    }
                )

            task_payloads[task_id] = {
                "raw_task_data": raw_task,
                "detections": eval_detections,
                "processed_image_ids": processed_ids,
                "selection_records": selection_records,
            }
            predictions_per_task[str(task_id)] = {
                "task_id": task_id,
                "processed_image_ids": processed_ids,
                "num_processed_images": len(processed_ids),
                "num_detections": len(exported_detections),
                "detections": exported_detections,
            }

    return task_payloads, predictions_per_task


def _score_dev_gt_cache(
    *,
    head: Any,
    cfg: ExperimentConfig,
    raw_tasks_dev: Mapping[int, Mapping[str, Any]],
    dev_gt_reader: ShardedFeatureCacheReader,
    text_feats: Mapping[int, Any],
    torch_device: Any,
) -> dict[int, dict[str, Any]]:
    """Score optional dev GT-box feature cache (det_scores == 1.0) across all 14 tasks."""
    import torch
    from .models import score_candidates

    skipped_exact, skipped_rounded = _build_skipped_box_lookup(dev_gt_reader.manifest)
    task_payloads: dict[int, dict[str, Any]] = {}

    head.eval()
    with torch.no_grad():
        for task_id in TASK_NUMBERS:
            raw_task = raw_tasks_dev[task_id]
            task_text = text_feats[task_id].to(device=torch_device, dtype=torch.float32)

            anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for ann in raw_task["annotations"]:
                anns_by_image[int(ann["image_id"])].append(ann)

            processed_ids: list[int] = []
            detections: list[dict[str, Any]] = []

            for im in raw_task["images"]:
                img_id = int(im["id"])
                processed_ids.append(img_id)
                img_anns = sorted(anns_by_image[img_id], key=lambda a: int(a["id"]))
                valid_bboxes: list[list[float]] = []
                for ann in img_anns:
                    cat_id = int(ann["category_id"])
                    x, y, w, h = _exact_box_key(ann["bbox"])
                    is_deg = (
                        w <= 0.0
                        or h <= 0.0
                        or (img_id, (x, y, w, h)) in skipped_exact
                        or (img_id, _rounded_box_key((x, y, w, h))) in skipped_rounded
                    )
                    if is_deg:
                        if cat_id == 1:
                            raise ValueError(
                                f"Degenerate preferred bbox in dev GT task={task_id}, "
                                f"image_id={img_id}, ann_id={ann.get('id')}"
                            )
                        continue
                    valid_bboxes.append([x, y, w, h])

                if not valid_bboxes:
                    continue

                img_feats = dev_gt_reader.get_box_features(img_id, valid_bboxes).to(
                    device=torch_device, dtype=torch.float32
                )
                det_scores = torch.ones(
                    (len(valid_bboxes),), dtype=torch.float32, device=torch_device
                )
                _, _, final_scores = score_candidates(
                    head, cfg, img_feats, task_text, det_scores
                )
                score_list = final_scores.detach().cpu().tolist()
                for bbox, score_val in zip(valid_bboxes, score_list):
                    detections.append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": bbox,
                            "score": float(score_val),
                        }
                    )

            task_payloads[task_id] = {
                "raw_task_data": raw_task,
                "detections": detections,
                "processed_image_ids": processed_ids,
            }

    return task_payloads


def _compute_or_load_oracle_dev_eval(
    *,
    raw_tasks_dev: Mapping[int, Mapping[str, Any]],
    candidates_by_image: Mapping[int, list[dict[str, Any]]],
    cache_binding_fingerprints: Mapping[str, Any],
    unique_dev_images: int,
    total_task_image_pairs: int,
    output_oracle_path: Path,
    reuse_oracle_path: Optional[str | Path] = None,
    coco_cls=None,
    cocoeval_cls=None,
) -> tuple[dict[str, Any], float, bool]:
    """Compute or verify-and-reuse oracle_dev_eval.json on the common dev candidate cache."""
    t0 = time.perf_counter()

    def _matches_bindings(doc: Mapping[str, Any]) -> bool:
        if doc.get("official_test_evaluated") is not False:
            return False
        if doc.get("eval_mode") != "detector_boxes_oracle_selection":
            return False
        bfp = doc.get("cache_binding_fingerprints")
        if not isinstance(bfp, Mapping):
            return False
        for k in (
            "dataset_fingerprint",
            "split_fingerprint",
            "dev_yolo_cache_fingerprint",
            "detector_weights_sha256",
        ):
            if bfp.get(k) != cache_binding_fingerprints.get(k):
                return False
        return True

    candidate_paths: list[Path] = []
    if reuse_oracle_path is not None:
        candidate_paths.append(Path(reuse_oracle_path))
    if output_oracle_path.is_file():
        candidate_paths.append(output_oracle_path)

    for src_path in candidate_paths:
        if not src_path.is_file():
            if reuse_oracle_path is not None and src_path == Path(reuse_oracle_path):
                raise FileNotFoundError(f"Requested oracle_eval_path not found: {src_path}")
            continue
        doc = _load_strict_json(src_path)
        if not _matches_bindings(doc):
            if reuse_oracle_path is not None and src_path == Path(reuse_oracle_path):
                raise ValueError(
                    f"Provided oracle_eval_path {src_path} binding fingerprints do not match "
                    "current dev YOLO candidate cache"
                )
            continue
        if src_path.resolve() != output_oracle_path.resolve():
            _atomic_write_json(output_oracle_path, doc)
        return doc, time.perf_counter() - t0, True

    oracle_payloads: dict[int, dict[str, Any]] = {}
    for task_id in TASK_NUMBERS:
        raw_task = raw_tasks_dev[task_id]
        processed_ids = [int(im["id"]) for im in raw_task["images"]]
        task_cands = {img_id: candidates_by_image[img_id] for img_id in processed_ids}
        oracle_payloads[task_id] = {
            "raw_task_data": raw_task,
            "processed_image_ids": processed_ids,
            "candidates_by_image": task_cands,
        }

    oracle_eval = evaluate_oracle_selection_all_tasks(
        oracle_payloads,
        threshold=0.5,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
        diagnostic_smoke_only=False,
    )
    oracle_eval = to_json_native(
        {
            **oracle_eval,
            "schema_version": BASELINE_SCHEMA_VERSION,
            "unique_dev_images": int(unique_dev_images),
            "total_task_image_pairs": int(total_task_image_pairs),
            "official_test_evaluated": False,
            "contains_official_test_results": False,
            "cache_binding_fingerprints": dict(cache_binding_fingerprints),
        }
    )
    _atomic_write_json(output_oracle_path, oracle_eval)
    return oracle_eval, time.perf_counter() - t0, False


# ---------------------------------------------------------------------------
# 4. Epoch Training Loop & Resumable 3-Epoch Baseline Training (Req 6 & 8)
# ---------------------------------------------------------------------------


def _train_one_epoch(
    *,
    epoch: int,
    head: Any,
    optimizer: Any,
    criterion: Any,
    cfg: ExperimentConfig,
    fit_samples: Sequence[Mapping[str, Any]],
    fit_gt_reader: ShardedFeatureCacheReader,
    text_feats: Mapping[int, Any],
    torch_device: Any,
    global_step_start: int,
) -> tuple[dict[str, Any], int]:
    """Run one deterministic epoch over fit_samples with finite loss/gradient verification."""
    import torch
    from .models import FiLMScorer, fuse_ggnn_features

    perm = list(range(len(fit_samples)))
    random.Random(cfg.seed + epoch).shuffle(perm)

    head.train()
    global_step = int(global_step_start)
    loss_sum = 0.0
    first_loss: Optional[float] = None
    final_loss: Optional[float] = None
    grad_norm_sum = 0.0
    max_grad_norm = 0.0
    steps_pos = 0
    steps_neg_only = 0
    total_boxes_seen = 0

    for idx in perm:
        sample = fit_samples[idx]
        global_step += 1

        img_feats = fit_gt_reader.get_box_features(
            sample["image_id"], sample["bboxes"]
        ).to(device=torch_device, dtype=torch.float32)
        text_feat = text_feats[sample["task_id"]].to(
            device=torch_device, dtype=torch.float32
        )
        det_scores = torch.ones(
            (len(sample["bboxes"]),), dtype=torch.float32, device=torch_device
        )
        labels = torch.tensor(
            sample["labels"], dtype=torch.float32, device=torch_device
        )

        if isinstance(head, FiLMScorer):
            out = head(img_feats, text_feat, det_scores)
        else:
            fused = fuse_ggnn_features(img_feats, text_feat)
            out = head(fused, det_scores)

        loss = criterion(out, labels)
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(
                f"[{cfg.name}] Non-finite training loss at epoch={epoch}, step={global_step}: {loss.item()}"
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grad_sq_sum = 0.0
        for param_name, param in head.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None:
                raise RuntimeError(
                    f"[{cfg.name}] Missing gradient for '{param_name}' at epoch={epoch}, step={global_step}"
                )
            if not bool(torch.isfinite(param.grad).all()):
                raise RuntimeError(
                    f"[{cfg.name}] Non-finite gradient for '{param_name}' at epoch={epoch}, step={global_step}"
                )
            grad_sq_sum += float(param.grad.detach().pow(2).sum().item())

        optimizer.step()

        loss_f = float(loss.detach().item())
        grad_norm_f = math.sqrt(grad_sq_sum)
        if first_loss is None:
            first_loss = loss_f
        final_loss = loss_f
        loss_sum += loss_f
        grad_norm_sum += grad_norm_f
        if grad_norm_f > max_grad_norm:
            max_grad_norm = grad_norm_f

        if sample["pair_type"] == "positive":
            steps_pos += 1
        else:
            steps_neg_only += 1
        total_boxes_seen += int(sample["num_boxes"])

    num_steps = len(perm)
    summary = to_json_native(
        {
            "epoch": int(epoch),
            "steps": num_steps,
            "global_step_start": int(global_step_start) + 1,
            "global_step_end": int(global_step),
            "first_loss": first_loss,
            "final_loss": final_loss,
            "mean_loss": loss_sum / num_steps if num_steps > 0 else None,
            "mean_grad_norm": grad_norm_sum / num_steps if num_steps > 0 else None,
            "max_grad_norm": max_grad_norm,
            "steps_on_positive_pairs": steps_pos,
            "steps_on_negative_only_pairs": steps_neg_only,
            "total_boxes_seen": total_boxes_seen,
            "all_losses_and_grads_finite": True,
        }
    )
    return summary, global_step


def _summarize_dev_detector_eval(dev_eval: Mapping[str, Any]) -> dict[str, Any]:
    ps = dev_eval["proposal_and_selection_summary"]
    return to_json_native(
        {
            "macro_ap50": float(dev_eval["macro_ap50"]),
            "macro_ap_coco": float(dev_eval["macro_ap_coco"]),
            "preferred_proposal_image_recall": ps["preferred_proposal_image_recall"],
            "oracle_preferred_instance_recall": ps["oracle_preferred_instance_recall"],
            "conditional_selection_accuracy": ps["conditional_selection_accuracy"],
            "top1_success_positive": ps["top1_success_positive"],
            "negative_false_selection_rate": ps["negative_false_selection_rate"],
            "unique_dev_images": ps["unique_images"],
            "total_task_image_pairs": ps["total_task_image_pairs"],
            "abstain_below": ps["abstain_below"],
        }
    )


def _summarize_dev_gt_eval(gt_eval: Mapping[str, Any]) -> dict[str, Any]:
    ps = gt_eval["pooled_selection"]
    return to_json_native(
        {
            "macro_ap50": float(gt_eval["macro_ap50"]),
            "macro_ap_coco": float(gt_eval["macro_ap_coco"]),
            "top1_success_positive": ps["top1_success_positive"],
            "negative_false_selection_rate": ps["negative_false_selection_rate"],
            "unique_dev_images": gt_eval["coverage"]["unique_processed_images"],
            "total_task_image_pairs": gt_eval["coverage"]["total_task_image_pairs"],
        }
    )


def _select_best_epoch(epoch_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Select best checkpoint strictly by dev detector macro_ap50.

    Deterministic tie-break: higher macro_ap_coco, then lower epoch number.
    """
    if not epoch_records:
        raise ValueError("Cannot select best epoch from empty epoch_records")
    best = max(
        epoch_records,
        key=lambda rec: (
            float(rec["dev_detector"]["macro_ap50"]),
            float(rec["dev_detector"]["macro_ap_coco"]),
            -int(rec["epoch"]),
        ),
    )
    return dict(best)


def _verify_resume_checkpoint_metadata(
    loaded: Mapping[str, Any],
    *,
    expected_epoch: int,
    expected_config_name: str,
    expected_population: str,
    expected_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    if loaded.get("epoch") != expected_epoch:
        raise ValueError(
            f"Resume checkpoint epoch mismatch: expected {expected_epoch}, got {loaded.get('epoch')!r}"
        )
    if "global_step" not in loaded:
        raise ValueError(f"Resume checkpoint epoch {expected_epoch} missing global_step")
    if "optimizer_state_dict" not in loaded:
        raise ValueError(
            f"Resume checkpoint epoch {expected_epoch} missing optimizer_state_dict"
        )
    if "rng_state" not in loaded:
        raise ValueError(f"Resume checkpoint epoch {expected_epoch} missing rng_state")

    extra = loaded.get("extra")
    if not isinstance(extra, Mapping):
        raise ValueError(f"Resume checkpoint epoch {expected_epoch} missing extra metadata")
    if extra.get("config_name") != expected_config_name:
        raise ValueError(
            f"Resume checkpoint config_name mismatch: "
            f"{extra.get('config_name')!r} != {expected_config_name!r}"
        )
    if extra.get("training_population") != expected_population:
        raise ValueError(
            f"Resume checkpoint training_population mismatch: "
            f"{extra.get('training_population')!r} != {expected_population!r}"
        )
    if extra.get("official_test_evaluated") is not False:
        raise ValueError(
            f"Resume checkpoint epoch {expected_epoch} must have official_test_evaluated == False"
        )
    if extra.get("threshold_tuning_performed") is not False:
        raise ValueError(
            f"Resume checkpoint epoch {expected_epoch} must have threshold_tuning_performed == False"
        )

    ckpt_bindings = extra.get("cache_binding_fingerprints")
    if not isinstance(ckpt_bindings, Mapping):
        raise ValueError(
            f"Resume checkpoint epoch {expected_epoch} missing cache_binding_fingerprints"
        )
    # Require exact match on all core binding fields (dev_gt optional keys match if both present)
    core_keys = (
        "dataset_fingerprint",
        "split_fingerprint",
        "task_prompts_fingerprint",
        "encoder_model",
        "encoder_pretrained",
        "encoder_weights_sha256",
        "preprocessing_id",
        "feature_dim",
        "detector_model",
        "detector_conf_thresh",
        "detector_weights_sha256",
        "dev_yolo_cache_fingerprint",
        "fit_gt_binding_fingerprint",
        "dev_yolo_binding_fingerprint",
        "dev_det_feature_binding_fingerprint",
        "official_test_excluded",
    )
    for k in core_keys:
        if ckpt_bindings.get(k) != expected_bindings.get(k):
            raise ValueError(
                f"Resume checkpoint epoch {expected_epoch} cache binding mismatch on {k!r}: "
                f"{ckpt_bindings.get(k)!r} != {expected_bindings.get(k)!r}"
            )
    if (
        expected_bindings.get("dev_gt_binding_fingerprint") is not None
        and ckpt_bindings.get("dev_gt_binding_fingerprint") is not None
        and ckpt_bindings["dev_gt_binding_fingerprint"]
        != expected_bindings["dev_gt_binding_fingerprint"]
    ):
        raise ValueError(
            f"Resume checkpoint epoch {expected_epoch} dev_gt_binding_fingerprint mismatch"
        )

    epoch_summary = extra.get("epoch_summary")
    if not isinstance(epoch_summary, Mapping):
        raise ValueError(
            f"Resume checkpoint epoch {expected_epoch} missing extra.epoch_summary"
        )
    return dict(epoch_summary)


def run_baseline_training(
    *,
    config: ExperimentConfig | str | Path,
    annotations_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    fit_gt_cache_dir: str | Path,
    dev_yolo_cache_dir: str | Path,
    dev_det_feature_cache_dir: str | Path,
    output_dir: str | Path,
    dev_gt_cache_dir: Optional[str | Path] = None,
    parity_report_path: Optional[str | Path | Sequence[str | Path]] = None,
    oracle_eval_path: Optional[str | Path] = None,
    epochs: Optional[int] = None,
    resume: bool = True,
    device: Optional[str] = None,
    max_cached_shards: int = DEFAULT_MAX_CACHED_SHARDS,
    verify_all_shards: bool = False,
    coco_cls=None,
    cocoeval_cls=None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Run config-driven resumable baseline training, dev selection, and full exports."""
    t_wall_start = time.perf_counter()

    import torch
    import torch.nn as nn

    from .checkpoints import capture_rng_state, load_checkpoint, restore_rng_state
    from .models import build_head

    cfg = config if isinstance(config, ExperimentConfig) else load_config(config)
    cfg.validate()

    total_epochs = int(cfg.epochs if epochs is None else epochs)
    if total_epochs <= 0:
        raise ValueError(f"epochs must be positive, got {total_epochs}")

    if device is None:
        resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = str(device)
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device '{resolved_device}' is not available")
    torch_device = torch.device(resolved_device)

    out_dir = Path(output_dir).resolve()
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    training_population = training_population_for_config(cfg)
    _log_progress(
        f"Starting baseline training: config={cfg.name}, population={training_population}, "
        f"epochs={total_epochs}, resume={resume}, device={resolved_device}, "
        f"abstain_below=None, official_test_evaluated=False"
    )

    # 1. Load verified split & hard-verify cache binding contracts + optional parity report
    t_cache_start = time.perf_counter()
    split_data = load_verified_split(split_path)
    bindings_bundle = verify_cache_bindings(
        config=cfg,
        split_data=split_data,
        fit_gt_cache_dir=fit_gt_cache_dir,
        dev_yolo_cache_dir=dev_yolo_cache_dir,
        dev_det_feature_cache_dir=dev_det_feature_cache_dir,
        dev_gt_cache_dir=dev_gt_cache_dir,
        parity_report_path=parity_report_path,
        max_cached_shards=max_cached_shards,
        verify_all_shards=verify_all_shards,
    )
    fit_gt_reader: ShardedFeatureCacheReader = bindings_bundle["fit_gt_reader"]
    dev_yolo_reader: ShardedCandidateCacheReader = bindings_bundle["dev_yolo_reader"]
    dev_det_reader: ShardedFeatureCacheReader = bindings_bundle["dev_det_reader"]
    dev_gt_reader: Optional[ShardedFeatureCacheReader] = bindings_bundle["dev_gt_reader"]
    text_feats = bindings_bundle["task_prompts"]
    cache_binding_fingerprints = bindings_bundle["cache_binding_fingerprints"]

    # Build deterministic fit sample list & load dev annotations strictly from train JSONs
    fit_bundle = build_fit_samples(
        annotations_dir,
        split_data["fit_image_ids"],
        retain_negative_pairs=cfg.retain_negative_pairs,
        fit_gt_reader=fit_gt_reader,
    )
    fit_samples = fit_bundle["samples"]
    fit_sample_ledger = fit_bundle["ledger"]

    dev_bundle = load_dev_tasks(annotations_dir, split_data["dev_image_ids"])
    raw_tasks_dev = dev_bundle["raw_tasks_dev"]
    unique_dev_images = int(dev_bundle["unique_dev_images"])
    total_dev_pairs = int(dev_bundle["total_task_image_pairs"])

    # Preload common dev YOLO candidates once (6,061 images JSON -> fast in-RAM map)
    candidates_by_image = dev_yolo_reader.get_all_candidates_by_image()
    cache_load_seconds = time.perf_counter() - t_cache_start
    _log_progress(
        f"[{cfg.name}] Verified caches & loaded samples in {cache_load_seconds:.2f}s: "
        f"fit_retained={len(fit_samples)} ({training_population}), "
        f"dev_pairs={total_dev_pairs} across {unique_dev_images} unique dev images"
    )

    # 2. Build 10-field checkpoint contract & initialize head/optimizer deterministically
    contract = config_to_contract(
        cfg,
        encoder_weights_sha256=cache_binding_fingerprints["encoder_weights_sha256"],
        dataset_fingerprint=cache_binding_fingerprints["dataset_fingerprint"],
        task_prompts_fingerprint=cache_binding_fingerprints["task_prompts_fingerprint"],
    )

    _set_deterministic_seeds(cfg.seed)
    head = build_head(cfg).to(torch_device)
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg.lr)
    criterion = nn.BCELoss() if cfg.loss_type == "bce" else nn.BCEWithLogitsLoss()

    # 3. Handle resume vs clean start
    epoch_history_path = out_dir / "epoch_history.json"
    epoch_records: list[dict[str, Any]] = []
    resumed_from_epoch = 0
    global_step = 0

    if not resume:
        for stale in list(ckpt_dir.glob("epoch_*.pt")) + [ckpt_dir / "best_dev.pt"]:
            if stale.is_file():
                stale.unlink()
    else:
        existing_epoch_nums: list[int] = []
        found_gap = False
        for e in range(1, total_epochs + 1):
            exists_e = (ckpt_dir / f"epoch_{e:02d}.pt").is_file()
            if exists_e:
                if found_gap:
                    raise ValueError(
                        f"Non-contiguous epoch checkpoints in {ckpt_dir}: "
                        f"found epoch_{e:02d}.pt after missing earlier epoch "
                        "(pass resume=False to restart cleanly)"
                    )
                existing_epoch_nums.append(e)
            else:
                found_gap = True
        if existing_epoch_nums:
            # Verify every contiguous completed epoch checkpoint (1..last_epoch)
            probe_head = build_head(cfg).to(torch_device)
            for e in existing_epoch_nums:
                ep_path = ckpt_dir / f"epoch_{e:02d}.pt"
                loaded_e = load_checkpoint(
                    ep_path,
                    probe_head,
                    contract,
                    map_location=torch_device,
                )
                ep_summary = _verify_resume_checkpoint_metadata(
                    loaded_e,
                    expected_epoch=e,
                    expected_config_name=cfg.name,
                    expected_population=training_population,
                    expected_bindings=cache_binding_fingerprints,
                )
                ep_summary_copy = dict(ep_summary)
                ep_summary_copy["checkpoint_path"] = str(ep_path)
                ep_summary_copy["checkpoint_sha256"] = sha256_file(ep_path)
                ep_summary_copy["resumed_from_disk"] = True
                epoch_records.append(ep_summary_copy)

            last_epoch = existing_epoch_nums[-1]
            last_ckpt_path = ckpt_dir / f"epoch_{last_epoch:02d}.pt"
            loaded_last = load_checkpoint(
                last_ckpt_path,
                head,
                contract,
                map_location=torch_device,
            )
            optimizer.load_state_dict(loaded_last["optimizer_state_dict"])
            restore_rng_state(loaded_last["rng_state"])
            global_step = int(loaded_last["global_step"])
            resumed_from_epoch = last_epoch
            _log_progress(
                f"[{cfg.name}] Resumed cleanly from {last_ckpt_path.name} "
                f"(epoch={last_epoch}/{total_epochs}, global_step={global_step})"
            )

    # 4. Run remaining training epochs (resumed_from_epoch + 1 .. total_epochs)
    cached_best_dev_eval_by_epoch: dict[int, dict[str, Any]] = {}
    cached_best_preds_by_epoch: dict[int, dict[str, dict[str, Any]]] = {}
    cached_best_gt_eval_by_epoch: dict[int, dict[str, Any]] = {}

    for epoch in range(resumed_from_epoch + 1, total_epochs + 1):
        t_ep_train = time.perf_counter()
        train_summary, global_step = _train_one_epoch(
            epoch=epoch,
            head=head,
            optimizer=optimizer,
            criterion=criterion,
            cfg=cfg,
            fit_samples=fit_samples,
            fit_gt_reader=fit_gt_reader,
            text_feats=text_feats,
            torch_device=torch_device,
            global_step_start=global_step,
        )
        train_seconds = time.perf_counter() - t_ep_train

        # Capture exact post-train RNG state BEFORE dev evaluation so resume is bitwise identical
        post_train_rng_state = capture_rng_state()

        # Full dev evaluation on common dev YOLO candidate cache (abstain_below=None fixed)
        t_ep_eval = time.perf_counter()
        det_payloads, det_preds_per_task = _score_dev_detector_cache(
            head=head,
            cfg=cfg,
            raw_tasks_dev=raw_tasks_dev,
            candidates_by_image=candidates_by_image,
            dev_det_reader=dev_det_reader,
            text_feats=text_feats,
            torch_device=torch_device,
        )
        dev_det_eval = evaluate_detector_box_all_tasks(
            det_payloads,
            threshold=0.5,
            abstain_below=None,
            coco_cls=coco_cls,
            cocoeval_cls=cocoeval_cls,
            diagnostic_smoke_only=False,
        )
        dev_eval_seconds = time.perf_counter() - t_ep_eval

        dev_gt_eval = None
        dev_gt_eval_seconds = 0.0
        if dev_gt_reader is not None:
            t_gt = time.perf_counter()
            gt_payloads = _score_dev_gt_cache(
                head=head,
                cfg=cfg,
                raw_tasks_dev=raw_tasks_dev,
                dev_gt_reader=dev_gt_reader,
                text_feats=text_feats,
                torch_device=torch_device,
            )
            dev_gt_eval = evaluate_all_tasks(
                gt_payloads,
                threshold=0.5,
                abstain_below=None,
                coco_cls=coco_cls,
                cocoeval_cls=cocoeval_cls,
            )
            dev_gt_eval_seconds = time.perf_counter() - t_gt

        epoch_summary: dict[str, Any] = to_json_native(
            {
                "epoch": epoch,
                "train": train_summary,
                "dev_detector": _summarize_dev_detector_eval(dev_det_eval),
                "dev_gt": (
                    _summarize_dev_gt_eval(dev_gt_eval)
                    if dev_gt_eval is not None
                    else None
                ),
                "timing": {
                    "train_seconds": round(train_seconds, 6),
                    "dev_eval_seconds": round(dev_eval_seconds, 6),
                    "dev_gt_eval_seconds": round(dev_gt_eval_seconds, 6),
                },
                "resumed_from_disk": False,
            }
        )

        ep_ckpt_path = ckpt_dir / f"epoch_{epoch:02d}.pt"
        _atomic_save_checkpoint(
            ep_ckpt_path,
            head,
            contract,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            rng_state=post_train_rng_state,
            extra={
                "config_name": cfg.name,
                "training_population": training_population,
                "cache_binding_fingerprints": cache_binding_fingerprints,
                "epoch_summary": epoch_summary,
                "official_test_evaluated": False,
                "threshold_tuning_performed": False,
            },
        )
        epoch_summary_with_ckpt = dict(epoch_summary)
        epoch_summary_with_ckpt["checkpoint_path"] = str(ep_ckpt_path)
        epoch_summary_with_ckpt["checkpoint_sha256"] = sha256_file(ep_ckpt_path)
        epoch_records.append(epoch_summary_with_ckpt)

        cached_best_dev_eval_by_epoch[epoch] = dev_det_eval
        cached_best_preds_by_epoch[epoch] = det_preds_per_task
        if dev_gt_eval is not None:
            cached_best_gt_eval_by_epoch[epoch] = dev_gt_eval

        # Persist incremental epoch_history.json immediately after each completed epoch
        _atomic_write_json(
            epoch_history_path,
            {
                "schema_version": BASELINE_SCHEMA_VERSION,
                "config_name": cfg.name,
                "training_population": training_population,
                "total_epochs": total_epochs,
                "completed_epochs": len(epoch_records),
                "selection_metric": SELECTION_METRIC_NAME,
                "selection_tie_break": SELECTION_TIE_BREAK_RULE,
                "selected_epoch": None,
                "official_test_evaluated": False,
                "threshold_tuning_performed": False,
                "abstain_below": None,
                "epochs": epoch_records,
            },
        )
        _log_progress(
            f"[{cfg.name}] Epoch {epoch}/{total_epochs}: "
            f"train_loss={train_summary['mean_loss']:.6f} ({train_seconds:.2f}s), "
            f"dev_det_macro_ap50={dev_det_eval['macro_ap50']:.6f}, "
            f"dev_det_macro_ap_coco={dev_det_eval['macro_ap_coco']:.6f} ({dev_eval_seconds:.2f}s)"
        )

        # Restore exact post-train RNG state before next epoch
        restore_rng_state(post_train_rng_state)

    # 5. Compute or reuse oracle_dev_eval.json on the common dev candidate cache
    oracle_path = out_dir / "oracle_dev_eval.json"
    oracle_eval, oracle_eval_seconds, oracle_reused = _compute_or_load_oracle_dev_eval(
        raw_tasks_dev=raw_tasks_dev,
        candidates_by_image=candidates_by_image,
        cache_binding_fingerprints=cache_binding_fingerprints,
        unique_dev_images=unique_dev_images,
        total_task_image_pairs=total_dev_pairs,
        output_oracle_path=oracle_path,
        reuse_oracle_path=oracle_eval_path,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
    )

    # 6. Dev-based checkpoint selection & best_dev.pt export
    t_export_start = time.perf_counter()
    best_epoch_record = _select_best_epoch(epoch_records)
    selected_epoch = int(best_epoch_record["epoch"])
    selected_ckpt_path = ckpt_dir / f"epoch_{selected_epoch:02d}.pt"

    best_head = build_head(cfg).to(torch_device)
    loaded_best = load_checkpoint(
        selected_ckpt_path,
        best_head,
        contract,
        map_location=torch_device,
    )
    best_optimizer = torch.optim.Adam(best_head.parameters(), lr=cfg.lr)
    if "optimizer_state_dict" in loaded_best:
        best_optimizer.load_state_dict(loaded_best["optimizer_state_dict"])

    best_ckpt_path = ckpt_dir / "best_dev.pt"
    _atomic_save_checkpoint(
        best_ckpt_path,
        best_head,
        contract,
        optimizer=best_optimizer,
        epoch=selected_epoch,
        global_step=int(loaded_best["global_step"]),
        rng_state=loaded_best.get("rng_state"),
        extra={
            "config_name": cfg.name,
            "training_population": training_population,
            "selection_metric": SELECTION_METRIC_NAME,
            "selection_tie_break": SELECTION_TIE_BREAK_RULE,
            "selected_epoch": selected_epoch,
            "selected_dev_macro_ap50": float(
                best_epoch_record["dev_detector"]["macro_ap50"]
            ),
            "selected_dev_macro_ap_coco": float(
                best_epoch_record["dev_detector"]["macro_ap_coco"]
            ),
            "source_epoch_checkpoint": selected_ckpt_path.name,
            "source_epoch_checkpoint_sha256": sha256_file(selected_ckpt_path),
            "cache_binding_fingerprints": cache_binding_fingerprints,
            "official_test_evaluated": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
        },
    )

    # Obtain full predictions & evals for the selected best checkpoint (re-scoring if resumed)
    if selected_epoch in cached_best_dev_eval_by_epoch:
        best_dev_eval = cached_best_dev_eval_by_epoch[selected_epoch]
        best_preds_per_task = cached_best_preds_by_epoch[selected_epoch]
    else:
        det_payloads, best_preds_per_task = _score_dev_detector_cache(
            head=best_head,
            cfg=cfg,
            raw_tasks_dev=raw_tasks_dev,
            candidates_by_image=candidates_by_image,
            dev_det_reader=dev_det_reader,
            text_feats=text_feats,
            torch_device=torch_device,
        )
        best_dev_eval = evaluate_detector_box_all_tasks(
            det_payloads,
            threshold=0.5,
            abstain_below=None,
            coco_cls=coco_cls,
            cocoeval_cls=cocoeval_cls,
            diagnostic_smoke_only=False,
        )

    best_dev_gt_eval = None
    if dev_gt_reader is not None:
        if selected_epoch in cached_best_gt_eval_by_epoch:
            best_dev_gt_eval = cached_best_gt_eval_by_epoch[selected_epoch]
        else:
            gt_payloads = _score_dev_gt_cache(
                head=best_head,
                cfg=cfg,
                raw_tasks_dev=raw_tasks_dev,
                dev_gt_reader=dev_gt_reader,
                text_feats=text_feats,
                torch_device=torch_device,
            )
            best_dev_gt_eval = evaluate_all_tasks(
                gt_payloads,
                threshold=0.5,
                abstain_below=None,
                coco_cls=coco_cls,
                cocoeval_cls=cocoeval_cls,
            )

    # 7. Export required JSON artifacts (strict allow_nan=False)
    oracle_ap50 = float(oracle_eval["macro_ap50"])
    oracle_ap_coco = float(oracle_eval["macro_ap_coco"])
    best_ap50 = float(best_dev_eval["macro_ap50"])
    best_ap_coco = float(best_dev_eval["macro_ap_coco"])

    predictions_path = out_dir / "dev_predictions_best.json"
    predictions_doc = to_json_native(
        {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config_name": cfg.name,
            "training_population": training_population,
            "selected_epoch": selected_epoch,
            "selection_metric": SELECTION_METRIC_NAME,
            "best_checkpoint_sha256": sha256_file(best_ckpt_path),
            "official_test_evaluated": False,
            "contains_official_test_results": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "unique_dev_images": unique_dev_images,
            "total_task_image_pairs": total_dev_pairs,
            "cache_binding_fingerprints": cache_binding_fingerprints,
            "per_task": best_preds_per_task,
        }
    )
    _atomic_write_json(predictions_path, predictions_doc)

    dev_eval_path = out_dir / "dev_eval_best.json"
    dev_eval_doc = to_json_native(
        {
            **best_dev_eval,
            "schema_version": BASELINE_SCHEMA_VERSION,
            "config_name": cfg.name,
            "training_population": training_population,
            "selected_epoch": selected_epoch,
            "selection_metric": SELECTION_METRIC_NAME,
            "unique_dev_images": unique_dev_images,
            "total_task_image_pairs": total_dev_pairs,
            "official_test_evaluated": False,
            "contains_official_test_results": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "cache_binding_fingerprints": cache_binding_fingerprints,
            "oracle_comparison": {
                "oracle_macro_ap50": oracle_ap50,
                "oracle_macro_ap_coco": oracle_ap_coco,
                "oracle_minus_model_ap50": oracle_ap50 - best_ap50,
                "oracle_minus_model_ap_coco": oracle_ap_coco - best_ap_coco,
            },
        }
    )
    _atomic_write_json(dev_eval_path, dev_eval_doc)

    dev_gt_eval_path: Optional[Path] = None
    if best_dev_gt_eval is not None:
        dev_gt_eval_path = out_dir / "dev_gt_eval_best.json"
        dev_gt_eval_doc = to_json_native(
            {
                **best_dev_gt_eval,
                "schema_version": BASELINE_SCHEMA_VERSION,
                "eval_mode": "gt_boxes",
                "config_name": cfg.name,
                "training_population": training_population,
                "selected_epoch": selected_epoch,
                "selection_metric": SELECTION_METRIC_NAME,
                "unique_dev_images": unique_dev_images,
                "total_task_image_pairs": total_dev_pairs,
                "official_test_evaluated": False,
                "contains_official_test_results": False,
                "threshold_tuning_performed": False,
                "abstain_below": None,
                "cache_binding_fingerprints": cache_binding_fingerprints,
            }
        )
        _atomic_write_json(dev_gt_eval_path, dev_gt_eval_doc)

    # Finalize epoch_history.json with selected_epoch
    epoch_history_doc = to_json_native(
        {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "config_name": cfg.name,
            "training_population": training_population,
            "total_epochs": total_epochs,
            "completed_epochs": len(epoch_records),
            "selection_metric": SELECTION_METRIC_NAME,
            "selection_tie_break": SELECTION_TIE_BREAK_RULE,
            "selected_epoch": selected_epoch,
            "selected_dev_macro_ap50": best_ap50,
            "selected_dev_macro_ap_coco": best_ap_coco,
            "official_test_evaluated": False,
            "contains_official_test_results": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "epochs": epoch_records,
        }
    )
    _atomic_write_json(epoch_history_path, epoch_history_doc)
    export_seconds = time.perf_counter() - t_export_start

    # 8. Build timing & storage usage breakdowns and write baseline_run_manifest.json
    per_epoch_train_seconds = {
        str(r["epoch"]): float(r["timing"]["train_seconds"]) for r in epoch_records
    }
    per_epoch_dev_eval_seconds = {
        str(r["epoch"]): float(r["timing"]["dev_eval_seconds"]) for r in epoch_records
    }
    per_epoch_dev_gt_eval_seconds = {
        str(r["epoch"]): float(r["timing"]["dev_gt_eval_seconds"]) for r in epoch_records
    }
    total_wall_clock_seconds = time.perf_counter() - t_wall_start

    checkpoints_bytes = _directory_size_bytes(ckpt_dir)
    predictions_bytes = int(predictions_path.stat().st_size)
    eval_artifact_paths = [dev_eval_path, oracle_path, epoch_history_path]
    if dev_gt_eval_path is not None:
        eval_artifact_paths.append(dev_gt_eval_path)
    eval_artifacts_bytes = sum(int(p.stat().st_size) for p in eval_artifact_paths)
    referenced_cache_bytes = int(
        bindings_bundle["referenced_cache_bytes"]["total_referenced_cache_bytes"]
    )

    artifacts_map: dict[str, Path] = {
        "best_dev_checkpoint": best_ckpt_path,
        "dev_predictions_best": predictions_path,
        "dev_eval_best": dev_eval_path,
        "oracle_dev_eval": oracle_path,
        "epoch_history": epoch_history_path,
    }
    for e in range(1, total_epochs + 1):
        artifacts_map[f"epoch_{e:02d}_checkpoint"] = ckpt_dir / f"epoch_{e:02d}.pt"
    if dev_gt_eval_path is not None:
        artifacts_map["dev_gt_eval_best"] = dev_gt_eval_path

    selection_summary = to_json_native(
        {
            "selection_metric": SELECTION_METRIC_NAME,
            "selection_tie_break": SELECTION_TIE_BREAK_RULE,
            "selected_epoch": selected_epoch,
            "best_checkpoint_path": str(best_ckpt_path),
            "best_checkpoint_sha256": sha256_file(best_ckpt_path),
            "best_dev_macro_ap50": best_ap50,
            "best_dev_macro_ap_coco": best_ap_coco,
            "oracle_dev_macro_ap50": oracle_ap50,
            "oracle_dev_macro_ap_coco": oracle_ap_coco,
            "oracle_minus_best_ap50": oracle_ap50 - best_ap50,
            "per_epoch_dev_macro_ap50": {
                str(r["epoch"]): float(r["dev_detector"]["macro_ap50"])
                for r in epoch_records
            },
            "per_epoch_dev_macro_ap_coco": {
                str(r["epoch"]): float(r["dev_detector"]["macro_ap_coco"])
                for r in epoch_records
            },
        }
    )

    timing_breakdown = to_json_native(
        {
            "cache_load_seconds": round(cache_load_seconds, 6),
            "per_epoch_train_seconds": per_epoch_train_seconds,
            "per_epoch_dev_eval_seconds": per_epoch_dev_eval_seconds,
            "per_epoch_dev_gt_eval_seconds": per_epoch_dev_gt_eval_seconds,
            "total_train_seconds": round(sum(per_epoch_train_seconds.values()), 6),
            "total_dev_eval_seconds": round(sum(per_epoch_dev_eval_seconds.values()), 6),
            "oracle_eval_seconds": round(oracle_eval_seconds, 6),
            "oracle_eval_reused": bool(oracle_reused),
            "export_seconds": round(export_seconds, 6),
            "total_wall_clock_seconds": round(total_wall_clock_seconds, 6),
        }
    )

    manifest_path = out_dir / "baseline_run_manifest.json"
    base_manifest = build_run_manifest(
        stage="baseline_train",
        config=cfg,
        seed=cfg.seed,
        dataset_fingerprint=cache_binding_fingerprints["dataset_fingerprint"],
        split_fingerprint=cache_binding_fingerprints["split_fingerprint"],
        artifacts=artifacts_map,
        repo_root=repo_root,
        extra={
            "config_name": cfg.name,
            "training_population": training_population,
            "official_test_evaluated": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "contains_official_test_results": False,
            "clean_dev_baseline": True,
            "is_historical_checkpoint": False,
            "device": resolved_device,
            "epochs": total_epochs,
        },
    )

    # Converge exact manifest_bytes & total_output_bytes
    manifest_bytes_est = 0
    for _ in range(3):
        storage_usage = to_json_native(
            {
                "checkpoints_bytes": checkpoints_bytes,
                "predictions_bytes": predictions_bytes,
                "eval_artifacts_bytes": eval_artifacts_bytes,
                "manifest_bytes": manifest_bytes_est,
                "total_output_bytes": (
                    checkpoints_bytes
                    + predictions_bytes
                    + eval_artifacts_bytes
                    + manifest_bytes_est
                ),
                "referenced_cache_bytes": referenced_cache_bytes,
                "referenced_cache_breakdown": bindings_bundle["referenced_cache_bytes"],
            }
        )
        run_manifest = to_json_native(
            {
                **base_manifest,
                "baseline_schema_version": BASELINE_SCHEMA_VERSION,
                "config_name": cfg.name,
                "training_population": training_population,
                "official_test_evaluated": False,
                "threshold_tuning_performed": False,
                "abstain_below": None,
                "contains_official_test_results": False,
                "clean_dev_baseline": True,
                "is_historical_checkpoint": False,
                "output_dir": str(out_dir),
                "unique_dev_images": unique_dev_images,
                "total_task_image_pairs": total_dev_pairs,
                "fit_sample_ledger": fit_sample_ledger,
                "cache_binding_fingerprints": cache_binding_fingerprints,
                "parity_verification": bindings_bundle["parity_verification"],
                "resume_info": {
                    "resume_requested": bool(resume),
                    "resumed_from_epoch": int(resumed_from_epoch),
                    "total_epochs": int(total_epochs),
                },
                "selection_summary": selection_summary,
                "timing": timing_breakdown,
                "storage_usage": storage_usage,
            }
        )
        serialized = json.dumps(run_manifest, indent=2, allow_nan=False) + "\n"
        actual_bytes = len(serialized.encode("utf-8"))
        if actual_bytes == manifest_bytes_est:
            _atomic_write_text(manifest_path, serialized)
            break
        manifest_bytes_est = actual_bytes
    else:
        run_manifest["storage_usage"]["manifest_bytes"] = manifest_bytes_est
        run_manifest["storage_usage"]["total_output_bytes"] = (
            checkpoints_bytes
            + predictions_bytes
            + eval_artifacts_bytes
            + manifest_bytes_est
        )
        _atomic_write_json(manifest_path, run_manifest)

    _log_progress(
        f"[{cfg.name}] Completed {total_epochs}-epoch baseline run: "
        f"selected_epoch={selected_epoch}, best_dev_macro_ap50={best_ap50:.6f}, "
        f"oracle_ap50={oracle_ap50:.6f}, wall={total_wall_clock_seconds:.2f}s"
    )
    return run_manifest


# ---------------------------------------------------------------------------
# 5. Controlled Comparison Report with Training-Population Provenance (Req 7)
# ---------------------------------------------------------------------------


def _load_and_validate_run_for_comparison(run_dir_or_manifest: str | Path) -> dict[str, Any]:
    p = Path(run_dir_or_manifest).resolve()
    if p.is_file():
        manifest_path = p
        run_dir = p.parent
    elif p.is_dir():
        manifest_path = p / "baseline_run_manifest.json"
        run_dir = p
    else:
        raise FileNotFoundError(f"Baseline run path not found: {p}")

    manifest = _load_strict_json(manifest_path)

    # Hard refusal of historical / pre-split / non-clean checkpoints
    if manifest.get("stage") != "baseline_train":
        raise ValueError(
            f"Refusing non-baseline manifest {manifest_path} (stage={manifest.get('stage')!r})"
        )
    if manifest.get("is_historical_checkpoint") is True:
        raise ValueError(
            f"Refusing historical checkpoint in controlled comparison: {manifest_path}"
        )
    if manifest.get("migrated_from_legacy_raw") is True:
        raise ValueError(
            f"Refusing migrated legacy checkpoint in controlled comparison: {manifest_path}"
        )
    if manifest.get("potential_dev_leakage_pre_grouped_split") is True:
        raise ValueError(
            f"Refusing pre-grouped-split checkpoint with potential dev leakage: {manifest_path}"
        )
    if manifest.get("clean_dev_baseline") is not True:
        raise ValueError(
            f"Refusing run with clean_dev_baseline != True: {manifest_path}"
        )
    if manifest.get("official_test_evaluated") is not False:
        raise ValueError(
            f"Refusing run with official_test_evaluated != False: {manifest_path}"
        )
    if manifest.get("contains_official_test_results") is not False:
        raise ValueError(
            f"Refusing run with contains_official_test_results != False: {manifest_path}"
        )
    if manifest.get("threshold_tuning_performed") is not False:
        raise ValueError(
            f"Refusing run with threshold_tuning_performed != False: {manifest_path}"
        )
    if manifest.get("abstain_below") is not None:
        raise ValueError(
            f"Refusing run with non-null abstain_below ({manifest.get('abstain_below')!r}): {manifest_path}"
        )

    cfg_raw = manifest.get("config")
    if not isinstance(cfg_raw, Mapping):
        raise ValueError(f"Manifest missing valid 'config': {manifest_path}")
    cfg = ExperimentConfig.from_dict(cfg_raw)
    expected_pop = training_population_for_config(cfg)
    if manifest.get("training_population") != expected_pop:
        raise ValueError(
            f"Manifest training_population mismatch in {manifest_path}: "
            f"{manifest.get('training_population')!r} != expected {expected_pop!r}"
        )

    bindings = manifest.get("cache_binding_fingerprints")
    if not isinstance(bindings, Mapping):
        raise ValueError(
            f"Manifest missing 'cache_binding_fingerprints': {manifest_path}"
        )
    for req_b in (
        "dataset_fingerprint",
        "split_fingerprint",
        "task_prompts_fingerprint",
        "encoder_weights_sha256",
        "dev_yolo_cache_fingerprint",
        "detector_weights_sha256",
    ):
        if not isinstance(bindings.get(req_b), str) or not bindings[req_b].strip():
            raise ValueError(
                f"Manifest {manifest_path} missing cache_binding_fingerprints.{req_b}"
            )

    dev_eval_path = run_dir / "dev_eval_best.json"
    oracle_path = run_dir / "oracle_dev_eval.json"
    dev_eval = _load_strict_json(dev_eval_path)
    oracle_eval = _load_strict_json(oracle_path)

    if dev_eval.get("official_test_evaluated") is not False:
        raise ValueError(f"{dev_eval_path} must have official_test_evaluated == False")
    if dev_eval.get("threshold_tuning_performed") is not False:
        raise ValueError(f"{dev_eval_path} must have threshold_tuning_performed == False")
    if dev_eval.get("abstain_below") is not None:
        raise ValueError(f"{dev_eval_path} must have abstain_below == None")

    return {
        "run_dir": str(run_dir),
        "manifest_path": str(manifest_path),
        "config": cfg,
        "config_name": cfg.name,
        "training_population": expected_pop,
        "manifest": manifest,
        "dev_eval": dev_eval,
        "oracle_eval": oracle_eval,
        "bindings": dict(bindings),
    }


def _classify_pairwise_comparison(
    run_a: Mapping[str, Any],
    run_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Explicitly classify a pair of controlled baseline runs with population provenance."""
    cfg_a: ExperimentConfig = run_a["config"]
    cfg_b: ExperimentConfig = run_b["config"]
    pop_a: str = run_a["training_population"]
    pop_b: str = run_b["training_population"]

    arch_a = _architecture_family(cfg_a.head_id)
    arch_b = _architecture_family(cfg_b.head_id)
    arch_differs = arch_a != arch_b
    pop_differs = cfg_a.retain_negative_pairs != cfg_b.retain_negative_pairs
    int_conf_differs = cfg_a.internal_confidence != cfg_b.internal_confidence
    ext_conf_differs = cfg_a.external_confidence != cfg_b.external_confidence
    graph_norm_differs = cfg_a.graph_normalization != cfg_b.graph_normalization
    pos_weight_differs = cfg_a.pos_weight_mode != cfg_b.pos_weight_mode

    factors_changed: list[str] = []
    if arch_differs:
        factors_changed.append("head_architecture")
    if pop_differs:
        factors_changed.append("retain_negative_pairs")
    if int_conf_differs:
        factors_changed.append("internal_confidence")
    if ext_conf_differs:
        factors_changed.append("external_confidence")
    if graph_norm_differs:
        factors_changed.append("graph_normalization")
    if pos_weight_differs:
        factors_changed.append("pos_weight_mode")

    # 1. Matched-population architecture comparison (e.g., legacy_s1_film vs legacy_s1_ggnn)
    if (
        not pop_differs
        and arch_differs
        and not int_conf_differs
        and not ext_conf_differs
        and not graph_norm_differs
        and not pos_weight_differs
    ):
        return {
            "comparison_type": "matched_population_architecture",
            "changes_training_population": False,
            "shared_training_population": pop_a,
            "factor_changed": "head_architecture",
            "factors_changed": factors_changed,
            "architecture_attribution_valid": True,
            "architecture_only_attribution_valid": True,
            "confounded_if_attributed_to_architecture_alone": False,
            "explanation": (
                f"Both runs share identical training population ({pop_a}), confidence "
                f"handling, and loss; isolates scoring head architecture ({cfg_a.head_id} vs {cfg_b.head_id})."
            ),
            "warning": None,
        }

    # 2. Single-factor negative retention ablation (e.g., legacy_s1_film vs variant_b_s1_film_retain_neg)
    if (
        pop_differs
        and not arch_differs
        and not int_conf_differs
        and not ext_conf_differs
        and not graph_norm_differs
        and not pos_weight_differs
    ):
        return {
            "comparison_type": "single_factor_negative_retention",
            "changes_training_population": True,
            "shared_training_population": None,
            "factor_changed": "retain_negative_pairs",
            "factors_changed": factors_changed,
            "architecture_attribution_valid": False,
            "architecture_only_attribution_valid": False,
            "confounded_if_attributed_to_architecture_alone": True,
            "explanation": (
                f"Single-factor negative-pair retention comparison on identical {arch_a.upper()} "
                f"architecture ({cfg_a.head_id}): training population changed from "
                f"{pop_a} to {pop_b}. Metric deltas reflect training-population change "
                f"(retain_negative_pairs), not architecture."
            ),
            "warning": (
                f"Training population changed ({pop_a} -> {pop_b}) via retain_negative_pairs; "
                "do NOT attribute performance differences to architecture."
            ),
        }

    # 3. Single-factor external confidence modulation (e.g., variant_b vs variant_c)
    if (
        not pop_differs
        and not arch_differs
        and int_conf_differs
        and not ext_conf_differs
        and not graph_norm_differs
        and not pos_weight_differs
    ):
        return {
            "comparison_type": "single_factor_external_confidence",
            "changes_training_population": False,
            "shared_training_population": pop_a,
            "factor_changed": "internal_confidence",
            "factors_changed": factors_changed,
            "architecture_attribution_valid": False,
            "architecture_only_attribution_valid": False,
            "confounded_if_attributed_to_architecture_alone": False,
            "explanation": (
                f"Same {arch_a.upper()} architecture and shared training population ({pop_a}); "
                "isolates removal of internal detector confidence modulation "
                "(external-only detector confidence scaling at inference; Sigmoid+BCE vs "
                "logits+BCEWithLogits is mathematically equivalent per D4)."
            ),
            "warning": None,
        }

    # 4. Any cross-population comparison with additional differing factors
    if pop_differs:
        return {
            "comparison_type": "cross_population_confounded",
            "changes_training_population": True,
            "shared_training_population": None,
            "factor_changed": None,
            "factors_changed": factors_changed,
            "architecture_attribution_valid": False,
            "architecture_only_attribution_valid": False,
            "confounded_if_attributed_to_architecture_alone": True,
            "explanation": (
                f"Cross-population comparison ({pop_a} vs {pop_b}) that simultaneously "
                f"changes multiple experimental factors ({', '.join(factors_changed)})."
            ),
            "warning": (
                f"CONFOUNDED CROSS-POPULATION COMPARISON: training population differs "
                f"({pop_a} vs {pop_b}) alongside {', '.join(factors_changed)}; "
                "attributing metric deltas to architecture alone is INVALID."
            ),
        }

    # 5. Same-population multi-factor comparison
    return {
        "comparison_type": "same_population_multi_factor",
        "changes_training_population": False,
        "shared_training_population": pop_a,
        "factor_changed": None,
        "factors_changed": factors_changed,
        "architecture_attribution_valid": False,
        "architecture_only_attribution_valid": False,
        "confounded_if_attributed_to_architecture_alone": arch_differs,
        "explanation": (
            f"Shared training population ({pop_a}) but multiple factors changed "
            f"({', '.join(factors_changed)}); cannot attribute to architecture alone."
        ),
        "warning": (
            f"Multiple factors changed ({', '.join(factors_changed)}); "
            "do NOT attribute metric deltas to architecture alone."
            if arch_differs
            else None
        ),
    }


def _safe_delta(b_val: Optional[float], a_val: Optional[float]) -> Optional[float]:
    if b_val is None or a_val is None:
        return None
    return float(b_val) - float(a_val)


def compare_baseline_runs(
    run_dirs: Sequence[str | Path],
    *,
    output_path: Optional[str | Path] = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Produce a provenance-verified controlled comparison across baseline training runs.

    Refuses any pre-split historical checkpoint or mismatched dataset/split/encoder/
    detector-cache fingerprints, and classifies EVERY pairwise comparison explicitly
    for training-population changes and architecture-attribution validity.
    """
    if len(run_dirs) < 2:
        raise ValueError(
            f"compare_baseline_runs requires at least 2 run directories, got {len(run_dirs)}"
        )

    loaded_runs = [_load_and_validate_run_for_comparison(p) for p in run_dirs]

    # Ensure unique config names & deterministic canonical progression ordering
    seen_names: set[str] = set()
    for r in loaded_runs:
        name = r["config_name"]
        if name in seen_names:
            raise ValueError(f"Duplicate config_name in comparison: {name!r}")
        seen_names.add(name)

    loaded_runs.sort(
        key=lambda r: (
            CANONICAL_CONFIG_ORDER.get(r["config_name"], 100),
            r["config_name"],
        )
    )

    # Hard-verify shared provenance across ALL compared runs
    ref = loaded_runs[0]
    ref_b = ref["bindings"]
    shared_keys = (
        "dataset_fingerprint",
        "split_fingerprint",
        "task_prompts_fingerprint",
        "encoder_weights_sha256",
        "dev_yolo_cache_fingerprint",
        "detector_weights_sha256",
    )
    for r in loaded_runs[1:]:
        rb = r["bindings"]
        for key in shared_keys:
            if rb.get(key) != ref_b.get(key):
                raise ValueError(
                    f"Controlled comparison provenance mismatch on {key!r}: "
                    f"{ref['config_name']}={ref_b.get(key)!r} vs "
                    f"{r['config_name']}={rb.get(key)!r}"
                )

    oracle_eval = ref["oracle_eval"]
    oracle_ap50 = float(oracle_eval["macro_ap50"])
    oracle_ap_coco = float(oracle_eval["macro_ap_coco"])
    oracle_ps = oracle_eval["proposal_and_selection_summary"]

    run_summaries: dict[str, dict[str, Any]] = {}
    total_wall_seconds = 0.0
    total_output_bytes = 0

    for r in loaded_runs:
        m = r["manifest"]
        de = r["dev_eval"]
        ps = de["proposal_and_selection_summary"]
        ap50 = float(de["macro_ap50"])
        ap_coco = float(de["macro_ap_coco"])
        per_task_ap50 = {
            str(t): float(de["per_task"][str(t)]["coco"]["ap50"])
            for t in TASK_NUMBERS
        }
        wall_s = float(m["timing"]["total_wall_clock_seconds"])
        out_b = int(m["storage_usage"]["total_output_bytes"])
        total_wall_seconds += wall_s
        total_output_bytes += out_b

        run_summaries[r["config_name"]] = {
            "config_name": r["config_name"],
            "run_dir": r["run_dir"],
            "manifest_path": r["manifest_path"],
            "head_id": r["config"].head_id,
            "variant_kind": r["config"].variant_kind,
            "retain_negative_pairs": r["config"].retain_negative_pairs,
            "internal_confidence": r["config"].internal_confidence,
            "external_confidence": r["config"].external_confidence,
            "loss_type": r["config"].loss_type,
            "score_semantics": r["config"].score_semantics,
            "training_population": r["training_population"],
            "selected_epoch": int(m["selection_summary"]["selected_epoch"]),
            "best_checkpoint_sha256": m["selection_summary"]["best_checkpoint_sha256"],
            "metrics": {
                "macro_ap50": ap50,
                "macro_ap_coco": ap_coco,
                "conditional_selection_accuracy": ps["conditional_selection_accuracy"],
                "top1_success_positive": ps["top1_success_positive"],
                "negative_false_selection_rate": ps["negative_false_selection_rate"],
                "preferred_proposal_image_recall": ps["preferred_proposal_image_recall"],
                "oracle_preferred_instance_recall": ps["oracle_preferred_instance_recall"],
                "oracle_ceiling_gap_ap50": oracle_ap50 - ap50,
                "oracle_ceiling_gap_ap_coco": oracle_ap_coco - ap_coco,
                "per_task_ap50": per_task_ap50,
            },
            "fit_sample_ledger": {
                "retained_pairs": m["fit_sample_ledger"]["retained_pairs"],
                "retained_positive_pairs": m["fit_sample_ledger"]["retained_positive_pairs"],
                "retained_negative_only_pairs": m["fit_sample_ledger"]["retained_negative_only_pairs"],
                "dropped_negative_only_pairs": m["fit_sample_ledger"]["dropped_negative_only_pairs"],
            },
            "timing": m["timing"],
            "storage_usage": m["storage_usage"],
        }

    pairwise_comparisons: list[dict[str, Any]] = []
    for i in range(len(loaded_runs)):
        for j in range(i + 1, len(loaded_runs)):
            ra = loaded_runs[i]
            rb = loaded_runs[j]
            sa = run_summaries[ra["config_name"]]["metrics"]
            sb = run_summaries[rb["config_name"]]["metrics"]
            classification = _classify_pairwise_comparison(ra, rb)

            per_task_ap50_deltas = {
                str(t): sb["per_task_ap50"][str(t)] - sa["per_task_ap50"][str(t)]
                for t in TASK_NUMBERS
            }
            pairwise_comparisons.append(
                {
                    "pair_id": f"{ra['config_name']}__vs__{rb['config_name']}",
                    "run_a": ra["config_name"],
                    "run_b": rb["config_name"],
                    "run_a_training_population": ra["training_population"],
                    "run_b_training_population": rb["training_population"],
                    **classification,
                    "deltas_b_minus_a": {
                        "macro_ap50": _safe_delta(sb["macro_ap50"], sa["macro_ap50"]),
                        "macro_ap_coco": _safe_delta(
                            sb["macro_ap_coco"], sa["macro_ap_coco"]
                        ),
                        "conditional_selection_accuracy": _safe_delta(
                            sb["conditional_selection_accuracy"],
                            sa["conditional_selection_accuracy"],
                        ),
                        "top1_success_positive": _safe_delta(
                            sb["top1_success_positive"], sa["top1_success_positive"]
                        ),
                        "negative_false_selection_rate": _safe_delta(
                            sb["negative_false_selection_rate"],
                            sa["negative_false_selection_rate"],
                        ),
                        "oracle_ceiling_gap_ap50": _safe_delta(
                            sb["oracle_ceiling_gap_ap50"],
                            sa["oracle_ceiling_gap_ap50"],
                        ),
                        "per_task_ap50": per_task_ap50_deltas,
                    },
                    "oracle_ceiling": {
                        "oracle_macro_ap50": oracle_ap50,
                        "run_a_gap_ap50": sa["oracle_ceiling_gap_ap50"],
                        "run_b_gap_ap50": sb["oracle_ceiling_gap_ap50"],
                    },
                }
            )

    comparison = to_json_native(
        {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "official_test_evaluated": False,
            "contains_official_test_results": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "historical_checkpoints_excluded": True,
            "shared_provenance": {k: ref_b[k] for k in shared_keys},
            "unique_dev_images": int(ref["manifest"]["unique_dev_images"]),
            "total_task_image_pairs": int(ref["manifest"]["total_task_image_pairs"]),
            "oracle_ceiling": {
                "macro_ap50": oracle_ap50,
                "macro_ap_coco": oracle_ap_coco,
                "preferred_proposal_image_recall": oracle_ps[
                    "preferred_proposal_image_recall"
                ],
                "oracle_preferred_instance_recall": oracle_ps[
                    "oracle_preferred_instance_recall"
                ],
                "conditional_selection_accuracy": oracle_ps[
                    "conditional_selection_accuracy"
                ],
                "negative_false_selection_rate": oracle_ps[
                    "negative_false_selection_rate"
                ],
            },
            "run_order": [r["config_name"] for r in loaded_runs],
            "runs": run_summaries,
            "pairwise_comparisons": pairwise_comparisons,
            "timing_summary": {
                "per_run_wall_clock_seconds": {
                    r["config_name"]: float(
                        r["manifest"]["timing"]["total_wall_clock_seconds"]
                    )
                    for r in loaded_runs
                },
                "total_wall_clock_seconds": round(total_wall_seconds, 6),
            },
            "storage_summary": {
                "per_run_output_bytes": {
                    r["config_name"]: int(
                        r["manifest"]["storage_usage"]["total_output_bytes"]
                    )
                    for r in loaded_runs
                },
                "total_runs_output_bytes": total_output_bytes,
                "referenced_cache_bytes": int(
                    ref["manifest"]["storage_usage"]["referenced_cache_bytes"]
                ),
            },
            "git": collect_git_state(repo_root=repo_root),
            "environment": collect_environment(),
        }
    )

    if output_path is not None:
        _atomic_write_json(output_path, comparison)

    return comparison


# ---------------------------------------------------------------------------
# 6. Sequential Suite Runner (`train-suite`)
# ---------------------------------------------------------------------------


def _resolve_config_paths(
    configs: Sequence[ExperimentConfig | str | Path],
    repo_root: str | Path,
) -> list[ExperimentConfig]:
    root = Path(repo_root).resolve()
    resolved: list[ExperimentConfig] = []
    seen: set[str] = set()
    for item in configs:
        if isinstance(item, ExperimentConfig):
            cfg = item
            cfg.validate()
        else:
            p = Path(item)
            if not p.is_absolute() and not p.is_file():
                p = root / p
            cfg = load_config(p)
        if cfg.name in seen:
            raise ValueError(f"Duplicate config name in train-suite: {cfg.name!r}")
        seen.add(cfg.name)
        resolved.append(cfg)
    if not resolved:
        raise ValueError("At least one config is required for train-suite")
    return resolved


def run_baseline_suite(
    *,
    configs: Sequence[ExperimentConfig | str | Path] = DEFAULT_BASELINE_CONFIGS,
    annotations_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    fit_gt_cache_dir: str | Path,
    dev_yolo_cache_dir: str | Path,
    dev_det_feature_cache_dir: str | Path,
    output_dir: str | Path,
    dev_gt_cache_dir: Optional[str | Path] = None,
    parity_report_path: Optional[str | Path | Sequence[str | Path]] = None,
    epochs: Optional[int] = None,
    resume: bool = True,
    device: Optional[str] = None,
    max_cached_shards: int = DEFAULT_MAX_CACHED_SHARDS,
    verify_all_shards: bool = False,
    coco_cls=None,
    cocoeval_cls=None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Train a sequence of baseline configs and emit baseline_comparison.json automatically."""
    t0 = time.perf_counter()
    resolved_configs = _resolve_config_paths(configs, repo_root=repo_root)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_manifests: dict[str, dict[str, Any]] = {}
    run_dirs: list[Path] = []
    shared_oracle_path: Optional[Path] = None

    for cfg in resolved_configs:
        run_out = out_dir / cfg.name
        manifest = run_baseline_training(
            config=cfg,
            annotations_dir=annotations_dir,
            split_path=split_path,
            fit_gt_cache_dir=fit_gt_cache_dir,
            dev_yolo_cache_dir=dev_yolo_cache_dir,
            dev_det_feature_cache_dir=dev_det_feature_cache_dir,
            output_dir=run_out,
            dev_gt_cache_dir=dev_gt_cache_dir,
            parity_report_path=parity_report_path,
            oracle_eval_path=shared_oracle_path,
            epochs=epochs,
            resume=resume,
            device=device,
            max_cached_shards=max_cached_shards,
            verify_all_shards=verify_all_shards,
            coco_cls=coco_cls,
            cocoeval_cls=cocoeval_cls,
            repo_root=repo_root,
        )
        run_manifests[cfg.name] = manifest
        run_dirs.append(run_out)
        if shared_oracle_path is None:
            shared_oracle_path = run_out / "oracle_dev_eval.json"

    comparison_path: Optional[Path] = None
    comparison: Optional[dict[str, Any]] = None
    if len(run_dirs) >= 2:
        comparison_path = out_dir / "baseline_comparison.json"
        comparison = compare_baseline_runs(
            run_dirs,
            output_path=comparison_path,
            repo_root=repo_root,
        )

    suite_summary = to_json_native(
        {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "official_test_evaluated": False,
            "contains_official_test_results": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "output_dir": str(out_dir),
            "configs_run": [c.name for c in resolved_configs],
            "run_dirs": {c.name: str(out_dir / c.name) for c in resolved_configs},
            "comparison_path": str(comparison_path) if comparison_path is not None else None,
            "selection_summary": {
                name: m["selection_summary"] for name, m in run_manifests.items()
            },
            "timing": {
                "per_run_wall_clock_seconds": {
                    name: float(m["timing"]["total_wall_clock_seconds"])
                    for name, m in run_manifests.items()
                },
                "suite_wall_clock_seconds": round(time.perf_counter() - t0, 6),
            },
            "storage_usage": {
                "total_suite_output_bytes": _directory_size_bytes(out_dir),
                "per_run_output_bytes": {
                    name: int(m["storage_usage"]["total_output_bytes"])
                    for name, m in run_manifests.items()
                },
                "referenced_cache_bytes": (
                    int(next(iter(run_manifests.values()))["storage_usage"]["referenced_cache_bytes"])
                    if run_manifests
                    else 0
                ),
            },
            "git": collect_git_state(repo_root=repo_root),
            "environment": collect_environment(),
        }
    )
    suite_manifest_path = out_dir / "baseline_suite_manifest.json"
    _atomic_write_json(suite_manifest_path, suite_summary)

    return {
        "suite_manifest": suite_summary,
        "suite_manifest_path": str(suite_manifest_path),
        "run_manifests": run_manifests,
        "comparison": comparison,
        "comparison_path": str(comparison_path) if comparison_path is not None else None,
    }


# ---------------------------------------------------------------------------
# 7. Command-Line Interface (`python -m taskbench.baseline_train`)
# ---------------------------------------------------------------------------


def _resolve_cli_cache_paths(args: argparse.Namespace) -> dict[str, Any]:
    cache_root = Path(args.cache_root).resolve() if getattr(args, "cache_root", None) else None

    fit_gt = args.fit_gt_cache or (
        str(cache_root / "fit_gt_features") if cache_root is not None else None
    )
    dev_yolo = args.dev_yolo_cache or (
        str(cache_root / "dev_yolo_candidates") if cache_root is not None else None
    )
    dev_det = args.dev_det_feature_cache or (
        str(cache_root / "dev_detector_features") if cache_root is not None else None
    )
    dev_gt = args.dev_gt_cache
    if dev_gt is None and cache_root is not None:
        cand_dev_gt = cache_root / "dev_gt_features"
        if (cand_dev_gt / "cache_manifest.json").is_file():
            dev_gt = str(cand_dev_gt)

    parity_reports: list[str] = list(args.parity_report or [])
    if not parity_reports and cache_root is not None:
        for fname in (
            "parity_fit_gt.json",
            "parity_dev_gt.json",
            "parity_dev_detector.json",
        ):
            p = cache_root / fname
            if p.is_file():
                parity_reports.append(str(p))

    missing = [
        flag
        for flag, val in (
            ("--fit-gt-cache", fit_gt),
            ("--dev-yolo-cache", dev_yolo),
            ("--dev-det-feature-cache", dev_det),
        )
        if not val
    ]
    if missing:
        raise SystemExit(
            f"Missing required cache path(s): {', '.join(missing)} (or supply --cache-root)"
        )

    return {
        "fit_gt_cache_dir": fit_gt,
        "dev_yolo_cache_dir": dev_yolo,
        "dev_det_feature_cache_dir": dev_det,
        "dev_gt_cache_dir": dev_gt,
        "parity_report_path": parity_reports if parity_reports else None,
    }


def _add_shared_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--annotations", required=True, help="Directory with task_{1..14}_train.json")
    parser.add_argument("--split", required=True, help="Path to verified grouped_split_seed42.json")
    parser.add_argument(
        "--cache-root",
        default=None,
        help="Optional root dir produced by `feature_cache build-all` to auto-resolve cache dirs & parity JSONs",
    )
    parser.add_argument("--fit-gt-cache", default=None, help="Path to fit_gt_features cache dir")
    parser.add_argument("--dev-yolo-cache", default=None, help="Path to dev_yolo_candidates cache dir")
    parser.add_argument(
        "--dev-det-feature-cache",
        default=None,
        help="Path to dev_detector_features cache dir",
    )
    parser.add_argument(
        "--dev-gt-cache",
        default=None,
        help="Optional path to dev_gt_features cache dir for complementary GT-box dev eval",
    )
    parser.add_argument(
        "--parity-report",
        action="append",
        default=[],
        help="Optional parity report JSON (or cache_build_summary.json) to verify (repeatable)",
    )
    parser.add_argument("--output", required=True, help="Output directory for checkpoints & artifacts")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch count override (defaults to config.epochs, i.e. 3)",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume from highest completed valid epoch checkpoint (default: True)",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Ignore/clear prior epoch checkpoints and train cleanly from epoch 1",
    )
    parser.add_argument("--device", default=None, help="Torch device (default: cuda:0 if available else cpu)")
    parser.add_argument(
        "--max-cached-shards",
        type=int,
        default=DEFAULT_MAX_CACHED_SHARDS,
        help="Max shards kept in reader LRU cache (default: 256)",
    )
    parser.add_argument(
        "--verify-all-shards",
        action="store_true",
        default=False,
        help="Eagerly SHA256-verify every cache shard before training starts",
    )
    parser.add_argument("--repo-root", default=".", help="Repository root for git/bundle provenance")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m taskbench.baseline_train",
        description=(
            "Config-driven 3-epoch resumable baseline training, dev checkpoint selection, "
            "and provenance-verified controlled comparison (official test disabled)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser(
        "train",
        help="Train one baseline config for N epochs with dev checkpoint selection & full exports",
    )
    p_train.add_argument("--config", required=True, help="Path to ExperimentConfig JSON")
    p_train.add_argument(
        "--oracle-eval",
        default=None,
        help="Optional existing oracle_dev_eval.json to verify and reuse",
    )
    _add_shared_train_args(p_train)

    p_compare = sub.add_parser(
        "compare",
        help="Generate controlled baseline_comparison.json across 2+ baseline runs",
    )
    p_compare.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Two or more baseline run directories (or baseline_run_manifest.json paths)",
    )
    p_compare.add_argument(
        "--output",
        required=True,
        help="Output path for baseline_comparison.json",
    )
    p_compare.add_argument("--repo-root", default=".", help="Repository root for git/bundle provenance")

    p_suite = sub.add_parser(
        "train-suite",
        help="Train multiple baseline configs sequentially and emit baseline_comparison.json",
    )
    p_suite.add_argument(
        "--configs",
        nargs="+",
        default=list(DEFAULT_BASELINE_CONFIGS),
        help="List of ExperimentConfig JSON paths (default: all 4 shipped baseline configs)",
    )
    _add_shared_train_args(p_suite)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        caches = _resolve_cli_cache_paths(args)
        manifest = run_baseline_training(
            config=args.config,
            annotations_dir=args.annotations,
            split_path=args.split,
            fit_gt_cache_dir=caches["fit_gt_cache_dir"],
            dev_yolo_cache_dir=caches["dev_yolo_cache_dir"],
            dev_det_feature_cache_dir=caches["dev_det_feature_cache_dir"],
            dev_gt_cache_dir=caches["dev_gt_cache_dir"],
            parity_report_path=caches["parity_report_path"],
            oracle_eval_path=args.oracle_eval,
            output_dir=args.output,
            epochs=args.epochs,
            resume=args.resume,
            device=args.device,
            max_cached_shards=args.max_cached_shards,
            verify_all_shards=args.verify_all_shards,
            repo_root=args.repo_root,
        )
        print(
            json.dumps(
                to_json_native(
                    {
                        "command": "train",
                        "config_name": manifest["config_name"],
                        "training_population": manifest["training_population"],
                        "selected_epoch": manifest["selection_summary"]["selected_epoch"],
                        "best_dev_macro_ap50": manifest["selection_summary"][
                            "best_dev_macro_ap50"
                        ],
                        "official_test_evaluated": manifest["official_test_evaluated"],
                        "threshold_tuning_performed": manifest[
                            "threshold_tuning_performed"
                        ],
                        "output_dir": manifest["output_dir"],
                    }
                ),
                allow_nan=False,
            )
        )
        return 0

    if args.command == "compare":
        comparison = compare_baseline_runs(
            args.run_dirs,
            output_path=args.output,
            repo_root=args.repo_root,
        )
        print(
            json.dumps(
                to_json_native(
                    {
                        "command": "compare",
                        "output": str(Path(args.output).resolve()),
                        "run_order": comparison["run_order"],
                        "num_pairwise_comparisons": len(
                            comparison["pairwise_comparisons"]
                        ),
                        "official_test_evaluated": comparison[
                            "official_test_evaluated"
                        ],
                    }
                ),
                allow_nan=False,
            )
        )
        return 0

    if args.command == "train-suite":
        caches = _resolve_cli_cache_paths(args)
        result = run_baseline_suite(
            configs=args.configs,
            annotations_dir=args.annotations,
            split_path=args.split,
            fit_gt_cache_dir=caches["fit_gt_cache_dir"],
            dev_yolo_cache_dir=caches["dev_yolo_cache_dir"],
            dev_det_feature_cache_dir=caches["dev_det_feature_cache_dir"],
            dev_gt_cache_dir=caches["dev_gt_cache_dir"],
            parity_report_path=caches["parity_report_path"],
            output_dir=args.output,
            epochs=args.epochs,
            resume=args.resume,
            device=args.device,
            max_cached_shards=args.max_cached_shards,
            verify_all_shards=args.verify_all_shards,
            repo_root=args.repo_root,
        )
        print(
            json.dumps(
                to_json_native(
                    {
                        "command": "train-suite",
                        "configs_run": result["suite_manifest"]["configs_run"],
                        "comparison_path": result["comparison_path"],
                        "suite_manifest_path": result["suite_manifest_path"],
                        "official_test_evaluated": result["suite_manifest"][
                            "official_test_evaluated"
                        ],
                    }
                ),
                allow_nan=False,
            )
        )
        return 0

    raise SystemExit(f"Unsupported command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())

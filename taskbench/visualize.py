"""Reproducible 14-task qualitative comparison gallery for COCO-Tasks models.

Pure Python standard-library at import time. Pillow (``PIL.Image``,
``PIL.ImageDraw``, ``PIL.ImageFont``) is imported lazily only when rendering
overlay panels. Zero ``matplotlib`` dependency is required.

Key guarantees:
- Works exclusively from saved prediction JSONs and real external COCO JPEGs
  (never runs model inference and never fabricates synthetic images).
- Supports the verified ``dev_predictions_best.json`` schema both WITH and
  WITHOUT top-level metadata headers, binding provenance from verified run or
  evidence manifests and raising ``ValueError`` on any contradiction.
- Deterministic, zero-RNG two-phase selection covering all 14 COCO-Tasks
  benchmark prompts and all 5 outcome categories (``both_hit``,
  ``film_only_hit``, ``ggnn_only_hit``, ``both_miss``, ``negative_pair``),
  with honest reporting of any unavailable categories or shortfalls.
- Strict JSON output via ``to_json_native`` and ``allow_nan=False``.

CLI usage:
    python -m taskbench.visualize \\
        --annotations PATH/annotations \\
        --images PATH/train2014 \\
        --split-name dev \\
        --film-predictions PATH/film_dev_predictions_best.json \\
        --ggnn-predictions PATH/ggnn_dev_predictions_best.json \\
        --output-dir PATH/gallery \\
        --film-manifest PATH/film_run_manifest.json \\
        --ggnn-manifest PATH/ggnn_run_manifest.json \\
        --evidence-manifest PATH/legacy_baseline_evidence.json \\
        --gallery-md PATH/GALLERY.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

from .config import TASK_NUMBERS, TASK_PROMPTS
from .evaluation import to_json_native
from .protocol import checked_box, iou_xywh

GALLERY_SCHEMA_VERSION = "1.0"
SUPPORTED_TASK_INTERFACE = "14_coco_tasks_benchmark_prompts_only"

CASE_CATEGORIES: tuple[str, ...] = (
    "both_hit",
    "film_only_hit",
    "ggnn_only_hit",
    "both_miss",
    "negative_pair",
)

DATASET_ATTRIBUTION: dict[str, str] = {
    "coco": (
        "COCO 2014 — Tsung-Yi Lin et al., "
        "'Microsoft COCO: Common Objects in Context', ECCV 2014 "
        "(https://cocodataset.org/)"
    ),
    "coco_tasks": (
        "COCO-Tasks — Johann Sawatzky, Yaser Souri, Christian Grund, "
        "Juergen Gall, 'What Object Should I Use? - Task Driven Object "
        "Detection', CVPR 2019"
    ),
    "usage_note": (
        "All qualitative overlays are rendered directly from external COCO 2014 "
        "JPEGs and COCO-Tasks annotations using saved model predictions only. "
        "Do not tune thresholds or hyperparameters on gallery examples."
    ),
}

_SELECTION_PRIORITY_FORMULAS: dict[str, str] = {
    "both_hit": "min(film_top1_score, ggnn_top1_score) + 0.5 * min(film_margin, ggnn_margin)",
    "film_only_hit": "abs(film_top1_score - ggnn_top1_score) + 0.5 * (film_top1_score + film_margin)",
    "ggnn_only_hit": "abs(ggnn_top1_score - film_top1_score) + 0.5 * (ggnn_top1_score + ggnn_margin)",
    "both_miss": "max(film_top1_score, ggnn_top1_score) + (0.25 if any_candidate_hits_gt else 0.0)",
    "negative_pair": "max(film_top1_score, ggnn_top1_score)",
}


def _sha256_and_size(path: str | Path) -> tuple[str, int]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {file_path}")
    hasher = hashlib.sha256()
    size = 0
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _load_json_mapping(path: str | Path, label: str) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"{label} file does not exist: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be a JSON object: {file_path}")
    return dict(payload)


def _write_strict_json(path: str | Path, payload: Any) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    native = to_json_native(payload)
    encoded = json.dumps(native, indent=2, allow_nan=False) + "\n"
    out_path.write_text(encoded, encoding="utf-8")
    return out_path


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


def _checked_optional_finite_float(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    return _checked_finite_float(value, name)


def _checked_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    return int(value)


def _checked_optional_int(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    return _checked_int(value, name)


def _parse_task_id(raw_key: Any) -> int:
    if isinstance(raw_key, bool):
        raise ValueError(f"Invalid task id key: {raw_key!r}")
    if isinstance(raw_key, int):
        task_id = raw_key
    elif isinstance(raw_key, str) and raw_key.strip().isdigit():
        task_id = int(raw_key.strip())
    else:
        raise ValueError(f"Invalid task id key: {raw_key!r}")
    if task_id not in TASK_NUMBERS:
        raise ValueError(f"Task id must be in 1..14, got {task_id}")
    return task_id


def _clean_optional_str(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None, got {type(value).__name__}")
    stripped = value.strip()
    return stripped if stripped else None


def _resolve_field_agreement(
    field_name: str,
    observations: list[tuple[str, Any]],
) -> tuple[Any, list[str]]:
    """Cross-check non-None field observations across sources; raise on contradiction."""
    resolved_value: Any = None
    agreed_sources: list[str] = []
    first_source: Optional[str] = None

    for source_name, raw_val in observations:
        if raw_val is None:
            continue
        if isinstance(raw_val, str):
            val: Any = raw_val.strip()
            if not val:
                continue
        else:
            val = raw_val

        if resolved_value is None:
            resolved_value = val
            first_source = source_name
            agreed_sources.append(source_name)
        else:
            if (isinstance(resolved_value, bool) != isinstance(val, bool)) or (
                resolved_value != val
            ):
                raise ValueError(
                    f"Provenance contradiction for '{field_name}': "
                    f"{first_source}={resolved_value!r} != {source_name}={val!r}"
                )
            agreed_sources.append(source_name)

    return resolved_value, agreed_sources


def load_predictions_json(predictions_path: str | Path) -> dict[str, Any]:
    """Load a saved predictions JSON without assuming top-level header keys exist.

    Only ``per_task`` containing tasks ``1..14`` is required. Top-level header
    metadata keys (``config_name``, ``best_checkpoint_sha256``,
    ``cache_binding_fingerprints``, etc.) are preserved when present and
    permitted to be absent.
    """
    payload = _load_json_mapping(predictions_path, "predictions")
    if "per_task" not in payload or not isinstance(payload["per_task"], Mapping):
        raise ValueError(
            f"Predictions JSON must contain a 'per_task' mapping: {predictions_path}"
        )
    # Validate all 14 tasks exist.
    normalized_keys = set()
    for raw_k in payload["per_task"].keys():
        tid = _parse_task_id(raw_k)
        if tid in normalized_keys:
            raise ValueError(f"Duplicate task key in predictions per_task: {tid}")
        normalized_keys.add(tid)
    if normalized_keys != set(TASK_NUMBERS):
        missing = sorted(set(TASK_NUMBERS) - normalized_keys)
        raise ValueError(
            f"Predictions per_task must cover all 14 tasks (missing={missing})"
        )
    return payload


def bind_prediction_provenance(
    predictions_path: str | Path,
    predictions_data: Mapping[str, Any],
    *,
    run_manifest_path: Optional[str | Path] = None,
    evidence_manifest_path: Optional[str | Path] = None,
    expected_config_name: Optional[str] = None,
) -> dict[str, Any]:
    """Bind and cross-check provenance for a saved predictions JSON file.

    Computes the prediction file's actual SHA-256 and byte size without ever
    modifying any file on disk. Binds ``checkpoint_sha256``,
    ``dataset_fingerprint``, ``split_fingerprint``, ``config_name``, and
    ``trained_on_split`` from ``predictions_data`` headers (when present) and
    optional verified ``run_manifest_path`` / ``evidence_manifest_path``,
    raising ``ValueError`` on any contradiction across sources.
    """
    if not isinstance(predictions_data, Mapping):
        raise ValueError("predictions_data must be a mapping")
    if "per_task" not in predictions_data or not isinstance(
        predictions_data["per_task"], Mapping
    ):
        raise ValueError("predictions_data must contain a 'per_task' mapping")

    pred_path = Path(predictions_path)
    pred_sha256, pred_size = _sha256_and_size(pred_path)

    present_header_keys = sorted(
        str(k) for k in predictions_data.keys() if str(k) != "per_task"
    )
    has_prediction_headers = len(present_header_keys) > 0

    cache_fp = predictions_data.get("cache_binding_fingerprints")
    if cache_fp is not None and not isinstance(cache_fp, Mapping):
        raise ValueError(
            "predictions_data['cache_binding_fingerprints'] must be a mapping when present"
        )
    cache_fp = cache_fp if isinstance(cache_fp, Mapping) else {}

    # Load optional run manifest
    run_manifest: Optional[dict[str, Any]] = None
    run_manifest_sha256: Optional[str] = None
    if run_manifest_path is not None:
        run_manifest_sha256, _ = _sha256_and_size(run_manifest_path)
        run_manifest = _load_json_mapping(run_manifest_path, "run_manifest")

    # Load optional evidence manifest
    evidence_manifest: Optional[dict[str, Any]] = None
    evidence_manifest_sha256: Optional[str] = None
    if evidence_manifest_path is not None:
        evidence_manifest_sha256, _ = _sha256_and_size(evidence_manifest_path)
        evidence_manifest = _load_json_mapping(
            evidence_manifest_path, "evidence_manifest"
        )

    # First resolve config_name so we can index evidence_manifest["models"] cleanly.
    config_obs: list[tuple[str, Any]] = []
    if expected_config_name is not None:
        config_obs.append(
            ("expected_config_name", _clean_optional_str(expected_config_name, "expected_config_name"))
        )
    if "config_name" in predictions_data:
        config_obs.append(
            ("predictions.config_name", _clean_optional_str(predictions_data.get("config_name"), "predictions.config_name"))
        )
    if run_manifest is not None:
        rm_cfg_top = _clean_optional_str(run_manifest.get("config_name"), "run_manifest.config_name")
        rm_cfg_nested = (
            _clean_optional_str(run_manifest["config"].get("name"), "run_manifest.config.name")
            if isinstance(run_manifest.get("config"), Mapping)
            else None
        )
        rm_cfg_extra = (
            _clean_optional_str(run_manifest["extra"].get("config_name"), "run_manifest.extra.config_name")
            if isinstance(run_manifest.get("extra"), Mapping)
            else None
        )
        config_obs.append(("run_manifest.config_name", rm_cfg_top))
        config_obs.append(("run_manifest.config.name", rm_cfg_nested))
        config_obs.append(("run_manifest.extra.config_name", rm_cfg_extra))

    config_name, config_sources = _resolve_field_agreement("config_name", config_obs)

    # Locate optional model entry inside evidence_manifest
    evidence_model_entry: Optional[Mapping[str, Any]] = None
    if evidence_manifest is not None:
        models_block = evidence_manifest.get("models")
        if isinstance(models_block, Mapping):
            if config_name is None:
                if len(models_block) == 1:
                    only_key = next(iter(models_block.keys()))
                    config_name = str(only_key)
                    config_sources.append("evidence_manifest.models(single)")
                    evidence_model_entry = models_block[only_key]
                else:
                    raise ValueError(
                        "evidence_manifest contains multiple models; provide "
                        "expected_config_name, run_manifest_path, or predictions "
                        "header 'config_name' to bind provenance unambiguously."
                    )
            else:
                if config_name not in models_block:
                    raise ValueError(
                        f"config_name={config_name!r} not found in evidence_manifest['models'] "
                        f"(available={sorted(models_block.keys())})"
                    )
                entry = models_block[config_name]
                if not isinstance(entry, Mapping):
                    raise ValueError(
                        f"evidence_manifest['models'][{config_name!r}] must be a mapping"
                    )
                evidence_model_entry = entry
                ev_cfg_name = _clean_optional_str(
                    entry.get("config_name"),
                    f"evidence_manifest.models.{config_name}.config_name",
                )
                config_name, config_sources = _resolve_field_agreement(
                    "config_name",
                    [
                        *[(s, config_name) for s in config_sources],
                        (f"evidence_manifest.models.{config_name}.config_name", ev_cfg_name),
                    ],
                )

    # Gather checkpoint_sha256 observations
    ckpt_obs: list[tuple[str, Any]] = [
        (
            "predictions.best_checkpoint_sha256",
            _clean_optional_str(
                predictions_data.get("best_checkpoint_sha256"),
                "predictions.best_checkpoint_sha256",
            ),
        ),
        (
            "predictions.checkpoint_sha256",
            _clean_optional_str(
                predictions_data.get("checkpoint_sha256"),
                "predictions.checkpoint_sha256",
            ),
        ),
    ]
    if run_manifest is not None:
        sel_sum = (
            run_manifest["selection_summary"]
            if isinstance(run_manifest.get("selection_summary"), Mapping)
            else {}
        )
        artifacts = (
            run_manifest["artifacts"]
            if isinstance(run_manifest.get("artifacts"), Mapping)
            else {}
        )
        best_ckpt_art = (
            artifacts["best_dev_checkpoint"]
            if isinstance(artifacts.get("best_dev_checkpoint"), Mapping)
            else {}
        )
        ckpt_obs.extend(
            [
                (
                    "run_manifest.best_checkpoint_sha256",
                    _clean_optional_str(
                        run_manifest.get("best_checkpoint_sha256"),
                        "run_manifest.best_checkpoint_sha256",
                    ),
                ),
                (
                    "run_manifest.checkpoint_sha256",
                    _clean_optional_str(
                        run_manifest.get("checkpoint_sha256"),
                        "run_manifest.checkpoint_sha256",
                    ),
                ),
                (
                    "run_manifest.selection_summary.best_checkpoint_sha256",
                    _clean_optional_str(
                        sel_sum.get("best_checkpoint_sha256"),
                        "run_manifest.selection_summary.best_checkpoint_sha256",
                    ),
                ),
                (
                    "run_manifest.artifacts.best_dev_checkpoint.sha256",
                    _clean_optional_str(
                        best_ckpt_art.get("sha256"),
                        "run_manifest.artifacts.best_dev_checkpoint.sha256",
                    ),
                ),
            ]
        )

        # Cross-check prediction file SHA-256 if explicitly recorded in run_manifest
        top_pred_sha = _clean_optional_str(
            run_manifest.get("predictions_sha256"),
            "run_manifest.predictions_sha256",
        )
        if top_pred_sha is not None and top_pred_sha != pred_sha256:
            raise ValueError(
                "Provenance contradiction for 'predictions_sha256': "
                f"actual_file={pred_sha256!r} != run_manifest.predictions_sha256={top_pred_sha!r}"
            )
        dev_pred_art = (
            artifacts["dev_predictions_best"]
            if isinstance(artifacts.get("dev_predictions_best"), Mapping)
            else None
        )
        if dev_pred_art is not None:
            art_sha = _clean_optional_str(
                dev_pred_art.get("sha256"),
                "run_manifest.artifacts.dev_predictions_best.sha256",
            )
            art_path = _clean_optional_str(
                dev_pred_art.get("path"),
                "run_manifest.artifacts.dev_predictions_best.path",
            )
            art_name = Path(art_path).name if art_path else None
            if art_sha is not None and (
                art_name is None or pred_path.name == art_name
            ):
                if art_sha != pred_sha256:
                    raise ValueError(
                        "Provenance contradiction for 'predictions_sha256': "
                        f"actual_file={pred_sha256!r} != "
                        f"run_manifest.artifacts.dev_predictions_best.sha256={art_sha!r}"
                    )

    if evidence_model_entry is not None:
        ev_sel = (
            evidence_model_entry["selection_summary"]
            if isinstance(evidence_model_entry.get("selection_summary"), Mapping)
            else {}
        )
        ckpt_obs.extend(
            [
                (
                    f"evidence_manifest.models.{config_name}.best_checkpoint_sha256",
                    _clean_optional_str(
                        evidence_model_entry.get("best_checkpoint_sha256"),
                        "evidence_manifest.model.best_checkpoint_sha256",
                    ),
                ),
                (
                    f"evidence_manifest.models.{config_name}.checkpoint_sha256",
                    _clean_optional_str(
                        evidence_model_entry.get("checkpoint_sha256"),
                        "evidence_manifest.model.checkpoint_sha256",
                    ),
                ),
                (
                    f"evidence_manifest.models.{config_name}.best_dev_checkpoint.sha256",
                    _clean_optional_str(
                        evidence_model_entry["best_dev_checkpoint"].get("sha256")
                        if isinstance(evidence_model_entry.get("best_dev_checkpoint"), Mapping)
                        else None,
                        "evidence_manifest.model.best_dev_checkpoint.sha256",
                    ),
                ),
                (
                    f"evidence_manifest.models.{config_name}.selection_summary.best_checkpoint_sha256",
                    _clean_optional_str(
                        ev_sel.get("best_checkpoint_sha256"),
                        "evidence_manifest.model.selection_summary.best_checkpoint_sha256",
                    ),
                ),
            ]
        )

    checkpoint_sha256, ckpt_sources = _resolve_field_agreement(
        "checkpoint_sha256", ckpt_obs
    )

    # Gather dataset_fingerprint observations
    ds_obs: list[tuple[str, Any]] = [
        (
            "predictions.dataset_fingerprint",
            _clean_optional_str(
                predictions_data.get("dataset_fingerprint"),
                "predictions.dataset_fingerprint",
            ),
        ),
        (
            "predictions.cache_binding_fingerprints.dataset_fingerprint",
            _clean_optional_str(
                cache_fp.get("dataset_fingerprint"),
                "predictions.cache_binding_fingerprints.dataset_fingerprint",
            ),
        ),
    ]
    if run_manifest is not None:
        rm_cache = (
            run_manifest["cache_binding_fingerprints"]
            if isinstance(run_manifest.get("cache_binding_fingerprints"), Mapping)
            else {}
        )
        ds_obs.extend(
            [
                (
                    "run_manifest.dataset_fingerprint",
                    _clean_optional_str(
                        run_manifest.get("dataset_fingerprint"),
                        "run_manifest.dataset_fingerprint",
                    ),
                ),
                (
                    "run_manifest.cache_binding_fingerprints.dataset_fingerprint",
                    _clean_optional_str(
                        rm_cache.get("dataset_fingerprint"),
                        "run_manifest.cache_binding_fingerprints.dataset_fingerprint",
                    ),
                ),
            ]
        )
    if evidence_manifest is not None:
        ds_obs.append(
            (
                "evidence_manifest.dataset_fingerprint",
                _clean_optional_str(
                    evidence_manifest.get("dataset_fingerprint"),
                    "evidence_manifest.dataset_fingerprint",
                ),
            )
        )
    dataset_fingerprint, ds_sources = _resolve_field_agreement(
        "dataset_fingerprint", ds_obs
    )

    # Gather split_fingerprint observations
    split_obs: list[tuple[str, Any]] = [
        (
            "predictions.split_fingerprint",
            _clean_optional_str(
                predictions_data.get("split_fingerprint"),
                "predictions.split_fingerprint",
            ),
        ),
        (
            "predictions.cache_binding_fingerprints.split_fingerprint",
            _clean_optional_str(
                cache_fp.get("split_fingerprint"),
                "predictions.cache_binding_fingerprints.split_fingerprint",
            ),
        ),
    ]
    if run_manifest is not None:
        rm_cache = (
            run_manifest["cache_binding_fingerprints"]
            if isinstance(run_manifest.get("cache_binding_fingerprints"), Mapping)
            else {}
        )
        split_obs.extend(
            [
                (
                    "run_manifest.split_fingerprint",
                    _clean_optional_str(
                        run_manifest.get("split_fingerprint"),
                        "run_manifest.split_fingerprint",
                    ),
                ),
                (
                    "run_manifest.cache_binding_fingerprints.split_fingerprint",
                    _clean_optional_str(
                        rm_cache.get("split_fingerprint"),
                        "run_manifest.cache_binding_fingerprints.split_fingerprint",
                    ),
                ),
            ]
        )
    if evidence_manifest is not None:
        split_obs.append(
            (
                "evidence_manifest.split_fingerprint",
                _clean_optional_str(
                    evidence_manifest.get("split_fingerprint"),
                    "evidence_manifest.split_fingerprint",
                ),
            )
        )
    split_fingerprint, split_sources = _resolve_field_agreement(
        "split_fingerprint", split_obs
    )

    # Gather training_population and trained_on_split
    pop_obs: list[tuple[str, Any]] = [
        (
            "predictions.training_population",
            _clean_optional_str(
                predictions_data.get("training_population"),
                "predictions.training_population",
            ),
        )
    ]
    trained_split_obs: list[tuple[str, Any]] = [
        (
            "predictions.trained_on_split",
            _clean_optional_str(
                predictions_data.get("trained_on_split"),
                "predictions.trained_on_split",
            ),
        )
    ]
    if run_manifest is not None:
        rm_ledger = (
            run_manifest["fit_sample_ledger"]
            if isinstance(run_manifest.get("fit_sample_ledger"), Mapping)
            else {}
        )
        pop_obs.extend(
            [
                (
                    "run_manifest.training_population",
                    _clean_optional_str(
                        run_manifest.get("training_population"),
                        "run_manifest.training_population",
                    ),
                ),
                (
                    "run_manifest.fit_sample_ledger.training_population",
                    _clean_optional_str(
                        rm_ledger.get("training_population"),
                        "run_manifest.fit_sample_ledger.training_population",
                    ),
                ),
            ]
        )
        trained_split_obs.extend(
            [
                (
                    "run_manifest.trained_on_split",
                    _clean_optional_str(
                        run_manifest.get("trained_on_split"),
                        "run_manifest.trained_on_split",
                    ),
                ),
                (
                    "run_manifest.fit_sample_ledger.split_role",
                    _clean_optional_str(
                        rm_ledger.get("split_role"),
                        "run_manifest.fit_sample_ledger.split_role",
                    ),
                ),
            ]
        )
    if evidence_manifest is not None:
        trained_split_obs.append(
            (
                "evidence_manifest.trained_on_split",
                _clean_optional_str(
                    evidence_manifest.get("trained_on_split"),
                    "evidence_manifest.trained_on_split",
                ),
            )
        )
    if evidence_model_entry is not None:
        ev_ledger = (
            evidence_model_entry["fit_sample_ledger"]
            if isinstance(evidence_model_entry.get("fit_sample_ledger"), Mapping)
            else {}
        )
        pop_obs.extend(
            [
                (
                    f"evidence_manifest.models.{config_name}.training_population",
                    _clean_optional_str(
                        evidence_model_entry.get("training_population"),
                        "evidence_manifest.model.training_population",
                    ),
                ),
                (
                    f"evidence_manifest.models.{config_name}.fit_sample_ledger.training_population",
                    _clean_optional_str(
                        ev_ledger.get("training_population"),
                        "evidence_manifest.model.fit_sample_ledger.training_population",
                    ),
                ),
            ]
        )
        trained_split_obs.extend(
            [
                (
                    f"evidence_manifest.models.{config_name}.trained_on_split",
                    _clean_optional_str(
                        evidence_model_entry.get("trained_on_split"),
                        "evidence_manifest.model.trained_on_split",
                    ),
                ),
                (
                    f"evidence_manifest.models.{config_name}.fit_sample_ledger.split_role",
                    _clean_optional_str(
                        ev_ledger.get("split_role"),
                        "evidence_manifest.model.fit_sample_ledger.split_role",
                    ),
                ),
            ]
        )

    training_population, pop_sources = _resolve_field_agreement(
        "training_population", pop_obs
    )
    trained_on_split, trained_split_sources = _resolve_field_agreement(
        "trained_on_split", trained_split_obs
    )
    if trained_on_split is None and training_population is not None:
        if "fit" in training_population.lower():
            trained_on_split = "fit"
            trained_split_sources.append("inferred_from_training_population")

    # Gather selected_epoch, encoder_model, detector_model, detector_conf_thresh
    epoch_obs: list[tuple[str, Any]] = [
        (
            "predictions.selected_epoch",
            _checked_optional_int(
                predictions_data.get("selected_epoch"), "predictions.selected_epoch"
            ),
        )
    ]
    if run_manifest is not None and isinstance(
        run_manifest.get("selection_summary"), Mapping
    ):
        epoch_obs.append(
            (
                "run_manifest.selection_summary.selected_epoch",
                _checked_optional_int(
                    run_manifest["selection_summary"].get("selected_epoch"),
                    "run_manifest.selection_summary.selected_epoch",
                ),
            )
        )
    if evidence_model_entry is not None and isinstance(
        evidence_model_entry.get("selection_summary"), Mapping
    ):
        epoch_obs.append(
            (
                f"evidence_manifest.models.{config_name}.selection_summary.selected_epoch",
                _checked_optional_int(
                    evidence_model_entry["selection_summary"].get("selected_epoch"),
                    "evidence_manifest.model.selection_summary.selected_epoch",
                ),
            )
        )
    selected_epoch, epoch_sources = _resolve_field_agreement("selected_epoch", epoch_obs)

    encoder_obs: list[tuple[str, Any]] = [
        (
            "predictions.cache_binding_fingerprints.encoder_model",
            _clean_optional_str(cache_fp.get("encoder_model"), "encoder_model"),
        )
    ]
    detector_obs: list[tuple[str, Any]] = [
        (
            "predictions.cache_binding_fingerprints.detector_model",
            _clean_optional_str(cache_fp.get("detector_model"), "detector_model"),
        )
    ]
    det_thresh_obs: list[tuple[str, Any]] = [
        (
            "predictions.cache_binding_fingerprints.detector_conf_thresh",
            _checked_optional_finite_float(
                cache_fp.get("detector_conf_thresh"), "detector_conf_thresh"
            ),
        )
    ]
    if run_manifest is not None:
        rm_cache = (
            run_manifest["cache_binding_fingerprints"]
            if isinstance(run_manifest.get("cache_binding_fingerprints"), Mapping)
            else {}
        )
        rm_cfg = (
            run_manifest["config"]
            if isinstance(run_manifest.get("config"), Mapping)
            else {}
        )
        encoder_obs.extend(
            [
                (
                    "run_manifest.cache_binding_fingerprints.encoder_model",
                    _clean_optional_str(rm_cache.get("encoder_model"), "encoder_model"),
                ),
                (
                    "run_manifest.config.encoder_model",
                    _clean_optional_str(rm_cfg.get("encoder_model"), "encoder_model"),
                ),
            ]
        )
        detector_obs.extend(
            [
                (
                    "run_manifest.cache_binding_fingerprints.detector_model",
                    _clean_optional_str(rm_cache.get("detector_model"), "detector_model"),
                ),
                (
                    "run_manifest.config.detector_model",
                    _clean_optional_str(rm_cfg.get("detector_model"), "detector_model"),
                ),
            ]
        )
        det_thresh_obs.extend(
            [
                (
                    "run_manifest.cache_binding_fingerprints.detector_conf_thresh",
                    _checked_optional_finite_float(
                        rm_cache.get("detector_conf_thresh"), "detector_conf_thresh"
                    ),
                ),
                (
                    "run_manifest.config.detector_conf_thresh",
                    _checked_optional_finite_float(
                        rm_cfg.get("detector_conf_thresh"), "detector_conf_thresh"
                    ),
                ),
            ]
        )
    if evidence_manifest is not None:
        ev_enc = (
            evidence_manifest["encoder"]
            if isinstance(evidence_manifest.get("encoder"), Mapping)
            else {}
        )
        ev_det = (
            evidence_manifest["detector"]
            if isinstance(evidence_manifest.get("detector"), Mapping)
            else {}
        )
        encoder_obs.append(
            (
                "evidence_manifest.encoder.model_name",
                _clean_optional_str(ev_enc.get("model_name"), "encoder.model_name"),
            )
        )
        detector_obs.append(
            (
                "evidence_manifest.detector.weights_name",
                _clean_optional_str(ev_det.get("weights_name"), "detector.weights_name"),
            )
        )
        det_thresh_obs.append(
            (
                "evidence_manifest.detector.conf_thresh",
                _checked_optional_finite_float(
                    ev_det.get("conf_thresh"), "detector.conf_thresh"
                ),
            )
        )

    encoder_model, _ = _resolve_field_agreement("encoder_model", encoder_obs)
    detector_model, _ = _resolve_field_agreement("detector_model", detector_obs)
    detector_conf_thresh, _ = _resolve_field_agreement(
        "detector_conf_thresh", det_thresh_obs
    )

    return to_json_native(
        {
            "predictions_path": str(pred_path),
            "predictions_filename": pred_path.name,
            "predictions_sha256": pred_sha256,
            "predictions_size_bytes": pred_size,
            "has_prediction_headers": has_prediction_headers,
            "present_prediction_header_keys": present_header_keys,
            "config_name": config_name,
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_fingerprint": dataset_fingerprint,
            "split_fingerprint": split_fingerprint,
            "trained_on_split": trained_on_split,
            "training_population": training_population,
            "selected_epoch": selected_epoch,
            "prediction_split": _clean_optional_str(
                predictions_data.get("split")
                if "split" in predictions_data
                else predictions_data.get("split_name"),
                "predictions.split",
            ),
            "abstain_below": _checked_optional_finite_float(
                predictions_data.get("abstain_below"), "predictions.abstain_below"
            ),
            "official_test_evaluated": predictions_data.get("official_test_evaluated"),
            "threshold_tuning_performed": predictions_data.get(
                "threshold_tuning_performed"
            ),
            "encoder_model": encoder_model,
            "detector_model": detector_model,
            "detector_conf_thresh": detector_conf_thresh,
            "run_manifest_path": (
                str(Path(run_manifest_path)) if run_manifest_path is not None else None
            ),
            "run_manifest_sha256": run_manifest_sha256,
            "evidence_manifest_path": (
                str(Path(evidence_manifest_path))
                if evidence_manifest_path is not None
                else None
            ),
            "evidence_manifest_sha256": evidence_manifest_sha256,
            "field_sources": {
                "config_name": config_sources,
                "checkpoint_sha256": ckpt_sources,
                "dataset_fingerprint": ds_sources,
                "split_fingerprint": split_sources,
                "trained_on_split": trained_split_sources,
                "training_population": pop_sources,
                "selected_epoch": epoch_sources,
            },
        }
    )


def _resolve_annotation_split(split_name: str, annotation_split: str = "auto") -> str:
    mode = annotation_split.strip().lower()
    if mode in ("train", "test"):
        return mode
    if mode != "auto":
        raise ValueError(
            f"annotation_split must be 'auto', 'train', or 'test', got {annotation_split!r}"
        )
    lowered = split_name.strip().lower()
    if lowered == "test" or lowered.startswith("test_") or lowered.endswith("_test") or "official_test" in lowered:
        return "test"
    return "train"


def load_task_annotations(
    annotations_dir: str | Path,
    *,
    split_name: str = "dev",
    annotation_split: str = "auto",
) -> dict[int, dict[str, Any]]:
    """Load raw COCO-Tasks annotation JSONs for all 14 tasks."""
    ann_root = Path(annotations_dir)
    if not ann_root.is_dir():
        raise FileNotFoundError(
            f"Annotations directory does not exist: {ann_root}"
        )
    resolved_split = _resolve_annotation_split(split_name, annotation_split)
    result: dict[int, dict[str, Any]] = {}
    for task_id in TASK_NUMBERS:
        path = ann_root / f"task_{task_id}_{resolved_split}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing annotation file for task {task_id} ({resolved_split}): {path}"
            )
        raw_bytes = path.read_bytes()
        if raw_bytes.startswith(b"version https://git-lfs"):
            raise ValueError(
                f"Annotation file is an unhydrated Git-LFS pointer: {path}"
            )
        payload = json.loads(raw_bytes.decode("utf-8"))
        if (
            not isinstance(payload, Mapping)
            or "images" not in payload
            or "annotations" not in payload
        ):
            raise ValueError(
                f"Annotation file missing 'images' or 'annotations': {path}"
            )
        result[task_id] = dict(payload)
    return result


def _normalize_per_task_mapping(
    predictions_data: Mapping[str, Any], label: str
) -> dict[int, dict[str, Any]]:
    if not isinstance(predictions_data, Mapping):
        raise ValueError(f"{label} predictions must be a mapping")
    raw_per_task = predictions_data.get("per_task")
    if not isinstance(raw_per_task, Mapping):
        raise ValueError(f"{label} predictions missing 'per_task' mapping")

    normalized: dict[int, dict[str, Any]] = {}
    for raw_k, entry in raw_per_task.items():
        task_id = _parse_task_id(raw_k)
        if task_id in normalized:
            raise ValueError(f"{label} predictions contain duplicate task {task_id}")
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label} per_task[{task_id}] must be a mapping")
        if "processed_image_ids" not in entry or "detections" not in entry:
            raise ValueError(
                f"{label} per_task[{task_id}] must contain 'processed_image_ids' and 'detections'"
            )
        if "task_id" in entry and entry["task_id"] is not None:
            declared_tid = _parse_task_id(entry["task_id"])
            if declared_tid != task_id:
                raise ValueError(
                    f"{label} per_task[{task_id}] has mismatched task_id={declared_tid}"
                )
        normalized[task_id] = dict(entry)

    if set(normalized.keys()) != set(TASK_NUMBERS):
        missing = sorted(set(TASK_NUMBERS) - set(normalized.keys()))
        raise ValueError(
            f"{label} predictions must cover all 14 tasks (missing={missing})"
        )
    return normalized


def _normalize_annotations_by_task(
    annotations_by_task: Mapping[int | str, Mapping[str, Any]],
) -> dict[int, Mapping[str, Any]]:
    if not isinstance(annotations_by_task, Mapping):
        raise ValueError("annotations_by_task must be a mapping of tasks 1..14")
    normalized: dict[int, Mapping[str, Any]] = {}
    for raw_k, raw_data in annotations_by_task.items():
        task_id = _parse_task_id(raw_k)
        if task_id in normalized:
            raise ValueError(f"Duplicate task id in annotations_by_task: {task_id}")
        if (
            not isinstance(raw_data, Mapping)
            or "images" not in raw_data
            or "annotations" not in raw_data
        ):
            raise ValueError(
                f"annotations_by_task[{task_id}] must contain 'images' and 'annotations'"
            )
        normalized[task_id] = raw_data
    if set(normalized.keys()) != set(TASK_NUMBERS):
        missing = sorted(set(TASK_NUMBERS) - set(normalized.keys()))
        raise ValueError(
            f"annotations_by_task must cover all 14 tasks (missing={missing})"
        )
    return normalized


def _parse_model_detections_for_task(
    task_entry: Mapping[str, Any],
    *,
    task_id: int,
    label: str,
) -> tuple[list[int], dict[int, list[dict[str, Any]]]]:
    raw_proc_ids = task_entry["processed_image_ids"]
    if not isinstance(raw_proc_ids, (list, tuple)):
        raise ValueError(f"{label} task {task_id}: processed_image_ids must be a list")
    proc_ids = [_checked_int(img_id, f"{label}.task{task_id}.image_id") for img_id in raw_proc_ids]
    if len(set(proc_ids)) != len(proc_ids):
        raise ValueError(
            f"{label} task {task_id}: processed_image_ids contains duplicates"
        )
    proc_set = set(proc_ids)

    raw_dets = task_entry["detections"]
    if not isinstance(raw_dets, (list, tuple)):
        raise ValueError(f"{label} task {task_id}: detections must be a list")

    by_image: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in proc_ids}
    for idx, det in enumerate(raw_dets):
        if not isinstance(det, Mapping):
            raise ValueError(f"{label} task {task_id}: detection[{idx}] must be a mapping")
        for req in ("image_id", "category_id", "bbox", "score"):
            if req not in det:
                raise ValueError(
                    f"{label} task {task_id}: detection[{idx}] missing '{req}'"
                )
        img_id = _checked_int(det["image_id"], f"{label}.task{task_id}.det[{idx}].image_id")
        if img_id not in proc_set:
            raise ValueError(
                f"{label} task {task_id}: detection[{idx}] references image_id={img_id} "
                f"not in processed_image_ids"
            )
        cat_id = _checked_int(det["category_id"], f"{label}.task{task_id}.det[{idx}].category_id")
        if cat_id != 1:
            raise ValueError(
                f"{label} task {task_id}: detection[{idx}] must have category_id==1, got {cat_id}"
            )
        x, y, w, h = checked_box(det["bbox"])
        score = _checked_finite_float(det["score"], f"{label}.task{task_id}.det[{idx}].score")
        det_conf = _checked_optional_finite_float(
            det.get("det_conf"), f"{label}.task{task_id}.det[{idx}].det_conf"
        )
        suitability_prob = _checked_optional_finite_float(
            det.get("suitability_prob"),
            f"{label}.task{task_id}.det[{idx}].suitability_prob",
        )
        yolo_class_id = _checked_optional_int(
            det.get("yolo_class_id"),
            f"{label}.task{task_id}.det[{idx}].yolo_class_id",
        )
        coco_category_id = _checked_optional_int(
            det.get("coco_category_id"),
            f"{label}.task{task_id}.det[{idx}].coco_category_id",
        )
        candidate_index = _checked_optional_int(
            det.get("candidate_index"),
            f"{label}.task{task_id}.det[{idx}].candidate_index",
        )
        by_image[img_id].append(
            {
                "original_index": len(by_image[img_id]),
                "bbox": [x, y, w, h],
                "score": score,
                "det_conf": det_conf,
                "suitability_prob": suitability_prob,
                "yolo_class_id": yolo_class_id,
                "coco_category_id": coco_category_id,
                "candidate_index": candidate_index,
            }
        )
    return proc_ids, by_image


def _evaluate_model_on_pair(
    candidates: list[dict[str, Any]],
    preferred_boxes: list[list[float]],
    *,
    iou_threshold: float,
    abstain_below: Optional[float],
    max_extra_candidates: int,
) -> dict[str, Any]:
    """Evaluate one model's candidates on one task-image pair deterministically."""
    # Enrich each candidate with best IoU vs non-crowd preferred GT boxes
    enriched: list[dict[str, Any]] = []
    any_candidate_hits_gt = False
    for cand in candidates:
        if preferred_boxes:
            best_iou = max(iou_xywh(cand["bbox"], gt) for gt in preferred_boxes)
            hit = best_iou >= iou_threshold
            if hit:
                any_candidate_hits_gt = True
        else:
            best_iou = 0.0
            hit = False
        enriched.append(
            {
                **cand,
                "iou": best_iou,
                "hit": hit,
            }
        )

    if not enriched:
        return {
            "num_candidates": 0,
            "top1": None,
            "abstained": False,
            "top1_score": -1.0,
            "margin": 0.0,
            "hit": False,
            "any_candidate_hits_gt": False,
            "displayed_candidates": [],
        }

    # Exact deterministic top-1 selection matching protocol.selection_metrics:
    # max by (score, -original_index)
    ranked = sorted(
        enriched,
        key=lambda c: (-c["score"], c["original_index"]),
    )
    top_cand = ranked[0]
    top_score = top_cand["score"]
    margin = (
        top_score - ranked[1]["score"] if len(ranked) >= 2 else top_score
    )

    abstained = abstain_below is not None and top_score < abstain_below
    top1_record: Optional[dict[str, Any]] = None
    if not abstained:
        top1_record = {
            "bbox": list(top_cand["bbox"]),
            "score": top_cand["score"],
            "det_conf": top_cand["det_conf"],
            "suitability_prob": top_cand["suitability_prob"],
            "iou": top_cand["iou"],
            "hit": bool(top_cand["hit"]),
            "candidate_index": top_cand["candidate_index"],
            "yolo_class_id": top_cand["yolo_class_id"],
            "coco_category_id": top_cand["coco_category_id"],
        }

    display_limit = 1 + max_extra_candidates if not abstained else max_extra_candidates
    displayed: list[dict[str, Any]] = []
    for rank_idx, cand in enumerate(ranked[:display_limit], start=1):
        displayed.append(
            {
                "rank": rank_idx,
                "is_top1": (rank_idx == 1 and not abstained),
                "bbox": list(cand["bbox"]),
                "score": cand["score"],
                "det_conf": cand["det_conf"],
                "suitability_prob": cand["suitability_prob"],
                "iou": cand["iou"],
                "hit": bool(cand["hit"]),
                "candidate_index": cand["candidate_index"],
                "yolo_class_id": cand["yolo_class_id"],
                "coco_category_id": cand["coco_category_id"],
            }
        )

    return {
        "num_candidates": len(enriched),
        "top1": top1_record,
        "abstained": abstained,
        "top1_score": top_score if not abstained else -1.0,
        "margin": margin if not abstained else 0.0,
        "hit": bool(top1_record["hit"]) if top1_record is not None else False,
        "any_candidate_hits_gt": any_candidate_hits_gt,
        "displayed_candidates": displayed,
    }


def _compute_pair_priority(
    case_type: str,
    film_eval: Mapping[str, Any],
    ggnn_eval: Mapping[str, Any],
) -> float:
    film_s = float(film_eval["top1_score"])
    ggnn_s = float(ggnn_eval["top1_score"])
    film_m = float(film_eval["margin"])
    ggnn_m = float(ggnn_eval["margin"])

    if case_type == "both_hit":
        return min(film_s, ggnn_s) + 0.5 * min(film_m, ggnn_m)
    if case_type == "film_only_hit":
        return abs(film_s - ggnn_s) + 0.5 * (film_s + film_m)
    if case_type == "ggnn_only_hit":
        return abs(ggnn_s - film_s) + 0.5 * (ggnn_s + ggnn_m)
    if case_type == "both_miss":
        any_avail = bool(
            film_eval["any_candidate_hits_gt"] or ggnn_eval["any_candidate_hits_gt"]
        )
        return max(film_s, ggnn_s) + (0.25 if any_avail else 0.0)
    if case_type == "negative_pair":
        return max(film_s, ggnn_s)
    raise ValueError(f"Unknown case_type: {case_type!r}")


def _make_example_id(task_id: int, image_id: int, case_type: str) -> str:
    return f"t{task_id:02d}_img{image_id:012d}_{case_type}"


def select_gallery_examples(
    annotations_by_task: Mapping[int | str, Mapping[str, Any]],
    film_predictions: Mapping[str, Any],
    ggnn_predictions: Mapping[str, Any],
    *,
    iou_threshold: float = 0.5,
    abstain_below: Optional[float] = None,
    min_per_category: int = 2,
    max_extra_candidates: int = 2,
    max_compact_examples: int = 5,
) -> dict[str, Any]:
    """Deterministically select qualitative gallery examples across all 14 tasks.

    Zero randomness. Uses exact ``protocol.selection_metrics`` top-1 tie-breaking
    ``(score, -original_index)`` and ``iou_xywh`` against non-crowd preferred GT
    annotations (``category_id == 1``, ``iscrowd == 0``).

    Two-phase deterministic selection:
    - Phase 1 (14-task coverage): selects 1 example per task ``1..14``, rotating
      across the 5 categories ``(both_hit, film_only_hit, ggnn_only_hit,
      both_miss, negative_pair)`` with deterministic least-represented fallback
      when a task lacks its target category.
    - Phase 2 (category completeness): ensures every one of the 5 categories has
      at least ``min_per_category`` examples overall when available, without
      duplicating ``(task_id, image_id)`` pairs.
    - Honestly records any categories with 0 eligible pairs in
      ``unavailable_categories`` and any category below ``min_per_category`` in
      ``category_shortfalls``.
    """
    iou_thr = _checked_finite_float(iou_threshold, "iou_threshold")
    if not 0.0 < iou_thr <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_thr}")
    abstain_thr = _checked_optional_finite_float(abstain_below, "abstain_below")
    if isinstance(min_per_category, bool) or not isinstance(min_per_category, int) or min_per_category < 0:
        raise ValueError(f"min_per_category must be a non-negative int, got {min_per_category!r}")
    if (
        isinstance(max_extra_candidates, bool)
        or not isinstance(max_extra_candidates, int)
        or max_extra_candidates < 0
    ):
        raise ValueError(
            f"max_extra_candidates must be a non-negative int, got {max_extra_candidates!r}"
        )
    if (
        isinstance(max_compact_examples, bool)
        or not isinstance(max_compact_examples, int)
        or max_compact_examples < 1
    ):
        raise ValueError(
            f"max_compact_examples must be a positive int, got {max_compact_examples!r}"
        )

    ann_norm = _normalize_annotations_by_task(annotations_by_task)
    film_per_task = _normalize_per_task_mapping(film_predictions, "film")
    ggnn_per_task = _normalize_per_task_mapping(ggnn_predictions, "ggnn")

    all_pairs: list[dict[str, Any]] = []
    by_task_and_cat: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CASE_CATEGORIES}

    for task_id in TASK_NUMBERS:
        raw_task = ann_norm[task_id]
        images_by_id: dict[int, Mapping[str, Any]] = {}
        for im in raw_task["images"]:
            img_id = _checked_int(im["id"], f"task{task_id}.image.id")
            if img_id in images_by_id:
                raise ValueError(f"Duplicate image id {img_id} in task {task_id} annotations")
            images_by_id[img_id] = im

        preferred_by_image: dict[int, list[list[float]]] = defaultdict(list)
        for ann in raw_task["annotations"]:
            cat_id = ann.get("category_id")
            iscrowd = ann.get("iscrowd", 0)
            if cat_id == 1 and iscrowd == 0:
                img_id = _checked_int(ann["image_id"], f"task{task_id}.ann.image_id")
                x, y, w, h = checked_box(ann["bbox"])
                preferred_by_image[img_id].append([x, y, w, h])

        film_ids, film_by_img = _parse_model_detections_for_task(
            film_per_task[task_id], task_id=task_id, label="film"
        )
        ggnn_ids, ggnn_by_img = _parse_model_detections_for_task(
            ggnn_per_task[task_id], task_id=task_id, label="ggnn"
        )

        if set(film_ids) != set(ggnn_ids):
            only_film = sorted(set(film_ids) - set(ggnn_ids))[:5]
            only_ggnn = sorted(set(ggnn_ids) - set(film_ids))[:5]
            raise ValueError(
                f"Task {task_id}: FiLM and GGNN processed_image_ids do not match "
                f"(only_film={only_film}, only_ggnn={only_ggnn})"
            )
        if not film_ids:
            raise ValueError(f"Task {task_id}: processed_image_ids is empty")

        unknown_ids = sorted(set(film_ids) - set(images_by_id.keys()))
        if unknown_ids:
            raise ValueError(
                f"Task {task_id}: predictions reference image_ids missing from "
                f"annotations (e.g. {unknown_ids[:5]})"
            )

        for img_id in sorted(film_ids):
            im_meta = images_by_id[img_id]
            file_name = im_meta.get("file_name")
            if not isinstance(file_name, str) or not file_name.strip():
                raise ValueError(
                    f"Task {task_id}, image {img_id}: missing valid 'file_name' in annotations"
                )
            pref_boxes = preferred_by_image.get(img_id, [])

            film_eval = _evaluate_model_on_pair(
                film_by_img[img_id],
                pref_boxes,
                iou_threshold=iou_thr,
                abstain_below=abstain_thr,
                max_extra_candidates=max_extra_candidates,
            )
            ggnn_eval = _evaluate_model_on_pair(
                ggnn_by_img[img_id],
                pref_boxes,
                iou_threshold=iou_thr,
                abstain_below=abstain_thr,
                max_extra_candidates=max_extra_candidates,
            )

            if not pref_boxes:
                case_type = "negative_pair"
            elif film_eval["hit"] and ggnn_eval["hit"]:
                case_type = "both_hit"
            elif film_eval["hit"] and not ggnn_eval["hit"]:
                case_type = "film_only_hit"
            elif not film_eval["hit"] and ggnn_eval["hit"]:
                case_type = "ggnn_only_hit"
            else:
                case_type = "both_miss"

            priority = _compute_pair_priority(case_type, film_eval, ggnn_eval)
            record = {
                "example_id": _make_example_id(task_id, img_id, case_type),
                "task_id": task_id,
                "task_prompt": TASK_PROMPTS[task_id],
                "image_id": img_id,
                "file_name": file_name.strip(),
                "case_type": case_type,
                "selection_priority": priority,
                "num_gt_preferred": len(pref_boxes),
                "gt_preferred_bboxes": [list(b) for b in pref_boxes],
                "film_num_candidates": film_eval["num_candidates"],
                "ggnn_num_candidates": ggnn_eval["num_candidates"],
                "film_abstained": film_eval["abstained"],
                "ggnn_abstained": ggnn_eval["abstained"],
                "film_top1": film_eval["top1"],
                "ggnn_top1": ggnn_eval["top1"],
                "film_displayed_candidates": film_eval["displayed_candidates"],
                "ggnn_displayed_candidates": ggnn_eval["displayed_candidates"],
            }
            all_pairs.append(record)
            by_task_and_cat[(task_id, case_type)].append(record)
            by_cat[case_type].append(record)

    def _canonical_sort_key(rec: Mapping[str, Any]) -> tuple[float, int, int]:
        return (
            -round(float(rec["selection_priority"]), 9),
            int(rec["image_id"]),
            int(rec["task_id"]),
        )

    for bucket in by_task_and_cat.values():
        bucket.sort(key=_canonical_sort_key)
    for bucket in by_cat.values():
        bucket.sort(key=_canonical_sort_key)

    selected_pairs: list[dict[str, Any]] = []
    selected_pair_keys: set[tuple[int, int]] = set()
    used_image_ids: set[int] = set()
    selected_cat_counts: dict[str, int] = {c: 0 for c in CASE_CATEGORIES}

    def _pick_from_bucket(bucket: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
        # First prefer an unused (task_id, image_id) whose image_id has not been shown yet
        fallback: Optional[dict[str, Any]] = None
        for rec in bucket:
            key = (rec["task_id"], rec["image_id"])
            if key in selected_pair_keys:
                continue
            if rec["image_id"] not in used_image_ids:
                return rec
            if fallback is None:
                fallback = rec
        return fallback

    # Phase 1: 14-task coverage rotating cleanly across the 5 categories.
    for task_id in TASK_NUMBERS:
        primary_idx = (task_id - 1) % len(CASE_CATEGORIES)
        primary_cat = CASE_CATEGORIES[primary_idx]

        chosen = _pick_from_bucket(by_task_and_cat.get((task_id, primary_cat), []))
        if chosen is None:
            # Deterministic fallback: least-represented category so far,
            # tie-broken by cyclic rotation offset from primary_idx.
            other_cats = [
                CASE_CATEGORIES[(primary_idx + offset) % len(CASE_CATEGORIES)]
                for offset in range(1, len(CASE_CATEGORIES))
            ]
            other_cats.sort(
                key=lambda c: (
                    selected_cat_counts[c],
                    (CASE_CATEGORIES.index(c) - primary_idx) % len(CASE_CATEGORIES),
                )
            )
            for alt_cat in other_cats:
                chosen = _pick_from_bucket(by_task_and_cat.get((task_id, alt_cat), []))
                if chosen is not None:
                    break

        if chosen is None:
            raise ValueError(f"Task {task_id} has no eligible pairs to select")

        chosen_copy = dict(chosen)
        chosen_copy["selection_phase"] = "phase1_task_coverage"
        selected_pairs.append(chosen_copy)
        selected_pair_keys.add((chosen_copy["task_id"], chosen_copy["image_id"]))
        used_image_ids.add(chosen_copy["image_id"])
        selected_cat_counts[chosen_copy["case_type"]] += 1

    # Phase 2: Category completeness — ensure >= min_per_category per category when available.
    for cat in CASE_CATEGORIES:
        while selected_cat_counts[cat] < min_per_category:
            chosen = _pick_from_bucket(by_cat[cat])
            if chosen is None:
                break
            chosen_copy = dict(chosen)
            chosen_copy["selection_phase"] = "phase2_category_completeness"
            selected_pairs.append(chosen_copy)
            selected_pair_keys.add((chosen_copy["task_id"], chosen_copy["image_id"]))
            used_image_ids.add(chosen_copy["image_id"])
            selected_cat_counts[cat] += 1

    # Canonical presentation order: task 1..14, then category order, then image_id.
    selected_pairs.sort(
        key=lambda r: (
            int(r["task_id"]),
            CASE_CATEGORIES.index(r["case_type"]),
            int(r["image_id"]),
        )
    )

    # Compact README subset: span all available categories (up to max_compact_examples).
    compact_examples: list[dict[str, Any]] = []
    compact_ids: set[str] = set()
    compact_tasks: set[int] = set()
    compact_images: set[int] = set()

    # Pass 1: 1 best representative per category in CASE_CATEGORIES order
    for cat in CASE_CATEGORIES:
        if len(compact_examples) >= max_compact_examples:
            break
        in_cat = [r for r in selected_pairs if r["case_type"] == cat]
        if not in_cat:
            continue
        in_cat.sort(
            key=lambda r: (
                int(r["task_id"] in compact_tasks),
                int(r["image_id"] in compact_images),
                -round(float(r["selection_priority"]), 9),
                int(r["image_id"]),
                int(r["task_id"]),
            )
        )
        pick = in_cat[0]
        compact_examples.append(pick)
        compact_ids.add(pick["example_id"])
        compact_tasks.add(pick["task_id"])
        compact_images.add(pick["image_id"])

    # Pass 2: if slots remain, fill deterministically by priority preferring new tasks
    if len(compact_examples) < min(max_compact_examples, len(selected_pairs)):
        remaining = [r for r in selected_pairs if r["example_id"] not in compact_ids]
        remaining.sort(
            key=lambda r: (
                int(r["task_id"] in compact_tasks),
                int(r["image_id"] in compact_images),
                -round(float(r["selection_priority"]), 9),
                int(r["image_id"]),
                int(r["task_id"]),
            )
        )
        for pick in remaining:
            if len(compact_examples) >= max_compact_examples:
                break
            compact_examples.append(pick)
            compact_ids.add(pick["example_id"])
            compact_tasks.add(pick["task_id"])
            compact_images.add(pick["image_id"])

    available_category_counts = {c: len(by_cat[c]) for c in CASE_CATEGORIES}
    unavailable_categories = [
        c for c in CASE_CATEGORIES if available_category_counts[c] == 0
    ]
    category_shortfalls: dict[str, dict[str, int]] = {}
    for c in CASE_CATEGORIES:
        if selected_cat_counts[c] < min_per_category:
            category_shortfalls[c] = {
                "requested_min": min_per_category,
                "available": available_category_counts[c],
                "selected": selected_cat_counts[c],
                "shortfall": min_per_category - selected_cat_counts[c],
            }

    selection_rule = {
        "method": "deterministic_two_phase_14_task_and_5_category_coverage",
        "uses_randomness": False,
        "categories": list(CASE_CATEGORIES),
        "top1_tie_break": "max by (score, -original_index) matching protocol.selection_metrics",
        "canonical_bucket_sort": "(-round(selection_priority, 9), image_id, task_id) preferring unseen image_id",
        "phase_1": (
            "Select 1 representative example per task 1..14, rotating target category "
            "as CASE_CATEGORIES[(task_id - 1) % 5] with deterministic least-represented "
            "category fallback when a task lacks its target category."
        ),
        "phase_2": (
            "For each category in CASE_CATEGORIES, add highest-priority unselected "
            "(task_id, image_id) pairs until at least min_per_category examples are "
            "selected or the dataset category is exhausted."
        ),
        "priority_formulas": dict(_SELECTION_PRIORITY_FORMULAS),
        "iou_threshold": iou_thr,
        "abstain_below": abstain_thr,
        "min_per_category": min_per_category,
        "max_extra_candidates": max_extra_candidates,
        "max_compact_examples": max_compact_examples,
    }

    return to_json_native(
        {
            "selection_rule": selection_rule,
            "total_evaluated_pairs": len(all_pairs),
            "tasks_covered": sorted({int(r["task_id"]) for r in selected_pairs}),
            "available_category_counts": available_category_counts,
            "category_counts": selected_cat_counts,
            "unavailable_categories": unavailable_categories,
            "category_shortfalls": category_shortfalls,
            "examples": selected_pairs,
            "compact_example_ids": [r["example_id"] for r in compact_examples],
            "compact_examples": compact_examples,
        }
    )


def _load_font(size: int, *, bold: bool = False) -> Any:
    """Lazy-load a readable TrueType font with safe fallback to Pillow default."""
    from PIL import ImageFont

    candidates = (
        [
            "DejaVuSans-Bold.ttf",
            "arialbd.ttf",
            "Arial Bold.ttf",
            "LiberationSans-Bold.ttf",
            "DejaVuSans.ttf",
            "arial.ttf",
        ]
        if bold
        else [
            "DejaVuSans.ttf",
            "arial.ttf",
            "Arial.ttf",
            "LiberationSans-Regular.ttf",
        ]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_size(draw: Any, text: str, font: Any) -> tuple[int, int]:
    if hasattr(draw, "textbbox"):
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        return max(1, int(right - left)), max(1, int(bottom - top))
    w, h = draw.textsize(text, font=font)
    return max(1, int(w)), max(1, int(h))


def _draw_dashed_rectangle(
    draw: Any,
    xy: tuple[float, float, float, float],
    *,
    color: tuple[int, int, int],
    width: int = 2,
    dash_len: int = 10,
    gap_len: int = 6,
) -> None:
    x0, y0, x1, y1 = xy
    step = dash_len + gap_len

    # Top and bottom horizontal edges
    x = x0
    while x < x1:
        seg_end = min(x + dash_len, x1)
        draw.line([(x, y0), (seg_end, y0)], fill=color, width=width)
        draw.line([(x, y1), (seg_end, y1)], fill=color, width=width)
        x += step

    # Left and right vertical edges
    y = y0
    while y < y1:
        seg_end = min(y + dash_len, y1)
        draw.line([(x0, y), (x0, seg_end)], fill=color, width=width)
        draw.line([(x1, y), (x1, seg_end)], fill=color, width=width)
        y += step


def _draw_label_badge(
    draw: Any,
    text: str,
    anchor_x: float,
    anchor_y: float,
    *,
    font: Any,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int],
    bounds: tuple[int, int, int, int],
    pad_x: int = 5,
    pad_y: int = 3,
) -> None:
    bx0, by0, bx1, by1 = bounds
    tw, th = _text_size(draw, text, font)
    box_w = tw + 2 * pad_x
    box_h = th + 2 * pad_y

    # Prefer placing badge just above top-left of box; if out of bounds, place inside top.
    x0 = int(round(anchor_x))
    y0 = int(round(anchor_y)) - box_h - 1
    if y0 < by0:
        y0 = int(round(anchor_y)) + 2
    if x0 + box_w > bx1:
        x0 = max(bx0, bx1 - box_w)
    if x0 < bx0:
        x0 = bx0
    if y0 + box_h > by1:
        y0 = max(by0, by1 - box_h)

    draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=bg_color)
    draw.text((x0 + pad_x, y0 + pad_y - 1), text, fill=fg_color, font=font)


def _draw_center_banner(
    draw: Any,
    text: str,
    panel_rect: tuple[int, int, int, int],
    *,
    font: Any,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int],
    border_color: tuple[int, int, int],
) -> None:
    px0, py0, px1, py1 = panel_rect
    tw, th = _text_size(draw, text, font)
    pad_x = 12
    pad_y = 8
    box_w = min(px1 - px0 - 16, tw + 2 * pad_x)
    box_h = th + 2 * pad_y
    cx = (px0 + px1) // 2
    cy = py1 - box_h // 2 - 14
    x0 = max(px0 + 8, cx - box_w // 2)
    y0 = max(py0 + 8, cy - box_h // 2)
    x1 = min(px1 - 8, x0 + box_w)
    y1 = min(py1 - 8, y0 + box_h)
    draw.rectangle([x0, y0, x1, y1], fill=bg_color, outline=border_color, width=2)
    text_x = x0 + max(4, (x1 - x0 - tw) // 2)
    text_y = y0 + max(2, (y1 - y0 - th) // 2)
    draw.text((text_x, text_y), text, fill=fg_color, font=font)


def _format_candidate_badge(cand: Mapping[str, Any]) -> str:
    score_str = f"{float(cand['score']):.3f}"
    det_conf = cand.get("det_conf")
    det_str = f"{float(det_conf):.3f}" if det_conf is not None else "n/a"
    if cand.get("is_top1"):
        return f"TOP-1: score={score_str} | det={det_str}"
    rank = int(cand.get("rank", 2))
    return f"#{rank}: score={score_str} | det={det_str}"


def _model_status_subtitle(
    *,
    case_type: str,
    top1: Optional[Mapping[str, Any]],
    num_candidates: int,
    abstained: bool,
) -> str:
    if num_candidates == 0:
        return "0 candidates"
    if abstained or top1 is None:
        return f"abstained ({num_candidates} cands)"
    if case_type == "negative_pair":
        return f"NEG FP (score={float(top1['score']):.3f})"
    iou_val = float(top1["iou"])
    tag = "HIT" if top1.get("hit") else "MISS"
    return f"TOP-1 {tag} (IoU={iou_val:.2f})"


def render_comparison_panel(
    example: Mapping[str, Any],
    images_dir: str | Path,
    output_path: str | Path,
    *,
    split_name: str = "dev",
    iou_threshold: float = 0.5,
    max_extra_candidates: int = 2,
    panel_height: int = 360,
    max_panel_width: int = 560,
    top1_line_width: int = 5,
    extra_line_width: int = 2,
    abstain_below: Optional[float] = None,
    detector_conf_thresh: float = 0.2,
    film_label: str = "Legacy FiLM",
    ggnn_label: str = "Legacy GGNN",
) -> dict[str, Any]:
    """Render a crisp 3-panel side-by-side PNG from a real external COCO JPEG.

    Hard-fails with ``FileNotFoundError`` if the source COCO image does not exist
    in ``images_dir`` (never fabricates synthetic images).

    Panels:
      1. ``Ground Truth (Suitable Objects)`` — preferred GT boxes in solid green,
         or explicit negative-pair banner when 0 preferred GT objects exist.
      2. ``Legacy FiLM`` — Top-1 in thick solid box (cyan if hit, orange-red if
         miss/FP) and up to ``max_extra_candidates`` runner-ups in thin dashed
         muted boxes, labeling ``score=`` and ``det=`` separately on every box.
      3. ``Legacy GGNN`` — same encoding as Panel 2.
    """
    from PIL import Image, ImageDraw

    if panel_height < 120:
        raise ValueError(f"panel_height must be >= 120, got {panel_height}")
    if top1_line_width < 2 or extra_line_width < 1:
        raise ValueError("Invalid line widths for overlay rendering")

    img_root = Path(images_dir)
    file_name = str(example["file_name"]).strip()
    src_image_path = img_root / file_name
    if not src_image_path.is_file():
        raise FileNotFoundError(
            f"Source COCO image not found for image_id={example.get('image_id')}: "
            f"{src_image_path}"
        )

    with Image.open(src_image_path) as raw_img:
        src_rgb = raw_img.convert("RGB")
        orig_w, orig_h = src_rgb.size

    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid source image dimensions: {orig_w}x{orig_h}")
    if max_panel_width < 240:
        raise ValueError(f"max_panel_width must be >= 240, got {max_panel_width}")

    scale = min(float(panel_height) / float(orig_h), float(max_panel_width) / float(orig_w))
    scaled_w = max(1, int(round(orig_w * scale)))
    scaled_h = max(1, int(round(orig_h * scale)))
    min_slot_w = 360
    slot_w = max(scaled_w, min_slot_w)
    slot_h = int(panel_height)
    offset_x = (slot_w - scaled_w) // 2
    offset_y = (slot_h - scaled_h) // 2

    resampling = getattr(Image, "Resampling", Image)
    resized_panel = src_rgb.resize((scaled_w, scaled_h), resampling.BILINEAR)

    # Layout geometry
    outer_pad = 14
    panel_gap = 12
    header_h = 88
    sub_header_h = 34
    canvas_w = outer_pad * 2 + slot_w * 3 + panel_gap * 2
    canvas_h = outer_pad * 2 + header_h + sub_header_h + slot_h

    # Palette (high contrast, color-blind friendly)
    bg_canvas = (18, 22, 29)
    bg_header = (26, 32, 44)
    bg_sub = (35, 43, 58)
    bg_panel = (12, 15, 20)
    border_col = (70, 82, 102)
    fg_white = (248, 250, 252)
    fg_muted = (203, 213, 225)
    gt_green = (34, 197, 94)
    hit_cyan = (0, 212, 255)
    miss_red = (255, 77, 51)
    extra_amber = (250, 204, 21)
    extra_badge_bg = (51, 58, 70)
    dark_text = (12, 16, 23)

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_canvas)
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(18, bold=True)
    font_meta = _load_font(13, bold=False)
    font_sub = _load_font(14, bold=True)
    font_badge_top1 = _load_font(12, bold=True)
    font_badge_extra = _load_font(11, bold=False)
    font_banner = _load_font(13, bold=True)

    task_id = int(example["task_id"])
    task_prompt = str(example.get("task_prompt", TASK_PROMPTS[task_id]))
    image_id = int(example["image_id"])
    case_type = str(example["case_type"])
    num_gt = int(example["num_gt_preferred"])

    # Top header banner
    header_rect = (outer_pad, outer_pad, canvas_w - outer_pad, outer_pad + header_h)
    draw.rectangle(header_rect, fill=bg_header, outline=border_col, width=1)
    draw.text(
        (outer_pad + 12, outer_pad + 8),
        f'Task {task_id}: "{task_prompt}"',
        fill=fg_white,
        font=font_title,
    )
    draw.text(
        (outer_pad + 12, outer_pad + 36),
        (
            f"image_id={image_id} | split={split_name} | case={case_type} | "
            f"GT preferred={num_gt} | IoU>={iou_threshold:.2f} | "
            f"abstain_below={abstain_below}"
        ),
        fill=fg_muted,
        font=font_meta,
    )
    draw.text(
        (outer_pad + 12, outer_pad + 60),
        (
            f"Legend: [Green solid] GT preferred  |  [Thick {top1_line_width}px Cyan] Top-1 HIT  |  "
            f"[Thick {top1_line_width}px Orange-Red] Top-1 MISS/FP  |  "
            f"[Thin {extra_line_width}px Dashed Amber] Extra candidates (#2..#{1 + max_extra_candidates})"
        ),
        fill=fg_muted,
        font=font_meta,
    )

    def _to_canvas_box(
        bbox_xywh: list[float], panel_x0: int, panel_y0: int
    ) -> tuple[float, float, float, float]:
        bx, by, bw, bh = checked_box(bbox_xywh)
        img_x0 = panel_x0 + offset_x
        img_y0_inner = panel_y0 + offset_y
        x0 = img_x0 + bx * scale
        y0 = img_y0_inner + by * scale
        x1 = img_x0 + (bx + bw) * scale
        y1 = img_y0_inner + (by + bh) * scale
        # Clamp strictly to image region inside panel
        img_x1 = img_x0 + scaled_w - 1
        img_y1 = img_y0_inner + scaled_h - 1
        x0 = max(img_x0, min(img_x1, x0))
        x1 = max(img_x0, min(img_x1, x1))
        y0 = max(img_y0_inner, min(img_y1, y0))
        y1 = max(img_y0_inner, min(img_y1, y1))
        return (x0, y0, max(x0 + 1.0, x1), max(y0 + 1.0, y1))

    panel_specs = [
        (
            "Ground Truth (Suitable Objects)",
            f"{num_gt} preferred" if num_gt > 0 else "0 preferred (negative)",
            "gt",
        ),
        (
            film_label,
            _model_status_subtitle(
                case_type=case_type,
                top1=example.get("film_top1"),
                num_candidates=int(example.get("film_num_candidates", 0)),
                abstained=bool(example.get("film_abstained", False)),
            ),
            "film",
        ),
        (
            ggnn_label,
            _model_status_subtitle(
                case_type=case_type,
                top1=example.get("ggnn_top1"),
                num_candidates=int(example.get("ggnn_num_candidates", 0)),
                abstained=bool(example.get("ggnn_abstained", False)),
            ),
            "ggnn",
        ),
    ]

    sub_y0 = outer_pad + header_h + 6
    img_y0 = sub_y0 + sub_header_h

    for idx, (panel_title, panel_status, kind) in enumerate(panel_specs):
        px0 = outer_pad + idx * (slot_w + panel_gap)
        px1 = px0 + slot_w

        # Sub-header bar
        draw.rectangle(
            [px0, sub_y0, px1, sub_y0 + sub_header_h],
            fill=bg_sub,
            outline=border_col,
            width=1,
        )
        draw.text((px0 + 10, sub_y0 + 8), panel_title, fill=fg_white, font=font_sub)
        st_w, _ = _text_size(draw, panel_status, font_meta)
        draw.text(
            (max(px0 + 160, px1 - st_w - 10), sub_y0 + 9),
            panel_status,
            fill=fg_muted,
            font=font_meta,
        )

        # Panel background + resized real image
        panel_rect = (px0, img_y0, px1, img_y0 + slot_h)
        draw.rectangle(panel_rect, fill=bg_panel, outline=border_col, width=1)
        canvas.paste(resized_panel, (px0 + offset_x, img_y0 + offset_y))

        if kind == "gt":
            gt_boxes = example.get("gt_preferred_bboxes", [])
            if not gt_boxes:
                _draw_center_banner(
                    draw,
                    "Negative task-image pair (0 preferred GT objects)",
                    panel_rect,
                    font=font_banner,
                    bg_color=(45, 25, 28),
                    fg_color=(254, 202, 202),
                    border_color=miss_red,
                )
            else:
                for gt_idx, gt_box in enumerate(gt_boxes, start=1):
                    rect = _to_canvas_box(gt_box, px0, img_y0)
                    draw.rectangle(rect, outline=gt_green, width=4)
                    label = (
                        "GT preferred"
                        if len(gt_boxes) == 1
                        else f"GT preferred #{gt_idx}"
                    )
                    _draw_label_badge(
                        draw,
                        label,
                        rect[0],
                        rect[1],
                        font=font_badge_top1,
                        bg_color=gt_green,
                        fg_color=dark_text,
                        bounds=panel_rect,
                    )
        else:
            prefix = "film" if kind == "film" else "ggnn"
            num_cands = int(example.get(f"{prefix}_num_candidates", 0))
            abstained = bool(example.get(f"{prefix}_abstained", False))
            displayed = list(example.get(f"{prefix}_displayed_candidates", []))

            if num_cands == 0:
                _draw_center_banner(
                    draw,
                    f"No YOLO candidates (conf >= {detector_conf_thresh:g})",
                    panel_rect,
                    font=font_banner,
                    bg_color=(36, 40, 52),
                    fg_color=fg_white,
                    border_color=extra_amber,
                )
            else:
                # Draw extra runner-up candidates FIRST (thin dashed muted boxes)
                extras = [
                    c for c in displayed if not c.get("is_top1")
                ][:max_extra_candidates]
                for cand in reversed(extras):
                    rect = _to_canvas_box(cand["bbox"], px0, img_y0)
                    _draw_dashed_rectangle(
                        draw,
                        rect,
                        color=extra_amber,
                        width=extra_line_width,
                    )
                    _draw_label_badge(
                        draw,
                        _format_candidate_badge(cand),
                        rect[0],
                        rect[1],
                        font=font_badge_extra,
                        bg_color=extra_badge_bg,
                        fg_color=extra_amber,
                        bounds=panel_rect,
                    )

                # Draw Top-1 selected object ON TOP (thick solid high-contrast box)
                top1_cands = [c for c in displayed if c.get("is_top1")]
                if top1_cands:
                    top1 = top1_cands[0]
                    rect = _to_canvas_box(top1["bbox"], px0, img_y0)
                    is_hit = bool(top1.get("hit")) and case_type != "negative_pair"
                    box_color = hit_cyan if is_hit else miss_red
                    text_color = dark_text if is_hit else fg_white
                    draw.rectangle(rect, outline=box_color, width=top1_line_width)
                    _draw_label_badge(
                        draw,
                        _format_candidate_badge(top1),
                        rect[0],
                        rect[1],
                        font=font_badge_top1,
                        bg_color=box_color,
                        fg_color=text_color,
                        bounds=panel_rect,
                    )
                elif abstained:
                    abstain_msg = (
                        f"Abstained (top-1 score < {abstain_below:.3f})"
                        if abstain_below is not None
                        else "Abstained (below threshold)"
                    )
                    _draw_center_banner(
                        draw,
                        abstain_msg,
                        panel_rect,
                        font=font_banner,
                        bg_color=(30, 41, 59),
                        fg_color=fg_white,
                        border_color=hit_cyan,
                    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    png_sha256, png_size = _sha256_and_size(out_path)

    return to_json_native(
        {
            "output_path": str(out_path),
            "image_sha256": png_sha256,
            "image_size_bytes": png_size,
            "image_width": canvas_w,
            "image_height": canvas_h,
        }
    )


def _fmt_top1_md(top1: Optional[Mapping[str, Any]], *, case_type: str, num_cands: int) -> str:
    if num_cands == 0:
        return "None (0 YOLO candidates)"
    if top1 is None:
        return f"Abstained ({num_cands} candidates)"
    score_s = f"{float(top1['score']):.3f}"
    det_s = (
        f"{float(top1['det_conf']):.3f}" if top1.get("det_conf") is not None else "n/a"
    )
    suit_s = (
        f"{float(top1['suitability_prob']):.3f}"
        if top1.get("suitability_prob") is not None
        else "n/a"
    )
    if case_type == "negative_pair":
        return f"FP (`score={score_s}`, `det={det_s}`, `suit={suit_s}`)"
    status = "HIT" if top1.get("hit") else "MISS"
    iou_s = f"{float(top1['iou']):.3f}"
    return f"**{status}** (`score={score_s}`, `det={det_s}`, `suit={suit_s}`, `IoU={iou_s}`)"


def _relative_posix_verified(target_path: Path, markdown_path: Path) -> str:
    if not target_path.is_file():
        raise FileNotFoundError(
            f"Referenced gallery PNG does not exist on disk: {target_path}"
        )
    rel = os.path.relpath(target_path.resolve(), start=markdown_path.resolve().parent)
    return rel.replace("\\", "/")


def _render_gallery_markdown(
    manifest: Mapping[str, Any],
    *,
    output_dir: Path,
    markdown_path: Path,
) -> str:
    lines: list[str] = [
        "# COCO-Tasks 14-Task Qualitative Comparison Gallery (Legacy FiLM vs Legacy GGNN)",
        "",
        f"- **Split**: `{manifest['split_name']}`",
        f"- **Supported task interface**: `{manifest['supported_task_interface']}`",
        f"- **Generated from saved predictions only**: `{manifest['generated_from_saved_predictions_only']}`",
        f"- **Do not tune on gallery**: `{manifest['do_not_tune_on_gallery']}`",
        f"- **Tasks covered**: {len(manifest['tasks_covered'])}/14 (`{manifest['tasks_covered']}`)",
        f"- **Total examples**: {manifest['total_examples']}",
        "",
        "## Bound Prediction Provenance",
        "",
        "| Model | Config | Predictions SHA-256 | Checkpoint SHA-256 | Dataset Fingerprint | Split Fingerprint | Trained On |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, prov_key in (
        ("Legacy FiLM", "film_provenance"),
        ("Legacy GGNN", "ggnn_provenance"),
    ):
        p = manifest[prov_key]
        pred_sha = str(p.get("predictions_sha256") or "n/a")[:16]
        ckpt_sha = str(p.get("checkpoint_sha256") or "n/a")[:16]
        ds_fp = str(p.get("dataset_fingerprint") or "n/a")[:16]
        sp_fp = str(p.get("split_fingerprint") or "n/a")[:16]
        trained = str(p.get("trained_on_split") or "n/a")
        cfg = str(p.get("config_name") or "n/a")
        lines.append(
            f"| {label} | `{cfg}` | `{pred_sha}` | `{ckpt_sha}` | `{ds_fp}` | `{sp_fp}` | `{trained}` |"
        )

    lines.extend(
        [
            "",
            "## Deterministic Selection & Category Coverage",
            "",
            f"- **Method**: `{manifest['selection_rule']['method']}` (`uses_randomness={manifest['selection_rule']['uses_randomness']}`)",
            f"- **IoU threshold**: `{manifest['visualization_settings']['iou_threshold']}` | **Extra candidates shown**: up to `{manifest['visualization_settings']['max_extra_candidates']}` | **Abstain below**: `{manifest['visualization_settings']['abstain_below']}`",
            "",
            "| Category | Available in Split | Selected in Gallery | Status |",
            "|---|---:|---:|---|",
        ]
    )
    unavailable = set(manifest["unavailable_categories"])
    shortfalls = manifest["category_shortfalls"]
    for cat in CASE_CATEGORIES:
        avail = manifest["available_category_counts"][cat]
        sel = manifest["category_counts"][cat]
        if cat in unavailable:
            status = "UNAVAILABLE (0 eligible pairs in split)"
        elif cat in shortfalls:
            req = shortfalls[cat]["requested_min"]
            status = f"SHORTFALL ({sel}/{req} available)"
        else:
            status = "OK"
        lines.append(f"| `{cat}` | {avail} | {sel} | {status} |")

    if unavailable:
        lines.extend(
            [
                "",
                f"> **Honest Coverage Notice**: The following categories had 0 eligible pairs in `{manifest['split_name']}` and were NOT fabricated: `{sorted(unavailable)}`.",
            ]
        )

    lines.extend(["", "## Qualitative Examples (Tasks 1–14)", ""])
    for ex in manifest["examples"]:
        png_path = output_dir / ex["image_rel_path"]
        rel_link = _relative_posix_verified(png_path, markdown_path)
        film_desc = _fmt_top1_md(
            ex["film_top1"],
            case_type=ex["case_type"],
            num_cands=ex["film_num_candidates"],
        )
        ggnn_desc = _fmt_top1_md(
            ex["ggnn_top1"],
            case_type=ex["case_type"],
            num_cands=ex["ggnn_num_candidates"],
        )
        lines.extend(
            [
                f'### Task {ex["task_id"]}: "{ex["task_prompt"]}" — `{ex["case_type"]}` (`image_id={ex["image_id"]}`)',
                "",
                f'![Task {ex["task_id"]} {ex["case_type"]} image {ex["image_id"]}]({rel_link})',
                "",
                f"- **GT preferred objects**: `{ex['num_gt_preferred']}` | **Selection phase**: `{ex['selection_phase']}`",
                f"- **Legacy FiLM Top-1**: {film_desc}",
                f"- **Legacy GGNN Top-1**: {ggnn_desc}",
                "",
            ]
        )

    attr = manifest["dataset_attribution"]
    lines.extend(
        [
            "## Dataset Attribution",
            "",
            f"- {attr['coco']}",
            f"- {attr['coco_tasks']}",
            f"- {attr['usage_note']}",
            "",
        ]
    )
    return "\n".join(lines)


def _render_compact_readme_snippet(
    manifest: Mapping[str, Any],
    *,
    output_dir: Path,
    snippet_path: Path,
) -> str:
    compact_id_set = set(manifest["compact_example_ids"])
    by_id = {ex["example_id"]: ex for ex in manifest["examples"]}
    compact_list = [by_id[eid] for eid in manifest["compact_example_ids"] if eid in compact_id_set]

    lines: list[str] = [
        "## Qualitative Comparison Highlights (Legacy FiLM vs Legacy GGNN)",
        "",
        (
            f"Deterministic subset ({len(compact_list)} examples from `{manifest['split_name']}`, "
            "generated strictly from saved predictions over the 14 COCO-Tasks benchmark prompts; "
            "do not tune on gallery examples). "
            "Thick cyan/red boxes mark each model's **Top-1** selection (`score=` vs detector `det=`); "
            "thin dashed amber boxes show runner-up proposals."
        ),
        "",
    ]
    if manifest["unavailable_categories"]:
        lines.append(
            f"_Note: Categories `{manifest['unavailable_categories']}` had 0 eligible pairs in `{manifest['split_name']}`._"
        )
        lines.append("")

    for ex in compact_list:
        png_path = output_dir / ex["image_rel_path"]
        rel_link = _relative_posix_verified(png_path, snippet_path)
        film_desc = _fmt_top1_md(
            ex["film_top1"],
            case_type=ex["case_type"],
            num_cands=ex["film_num_candidates"],
        )
        ggnn_desc = _fmt_top1_md(
            ex["ggnn_top1"],
            case_type=ex["case_type"],
            num_cands=ex["ggnn_num_candidates"],
        )
        lines.extend(
            [
                f'**Task {ex["task_id"]} ("{ex["task_prompt"]}") — `{ex["case_type"]}`** (`image_id={ex["image_id"]}`, GT preferred=`{ex["num_gt_preferred"]}`)',
                "",
                f'![Task {ex["task_id"]} {ex["case_type"]} image {ex["image_id"]}]({rel_link})',
                "",
                f"- FiLM: {film_desc} | GGNN: {ggnn_desc}",
                "",
            ]
        )

    attr = manifest["dataset_attribution"]
    lines.extend(
        [
            f"_Dataset attribution: {attr['coco']}; {attr['coco_tasks']}._",
            "",
        ]
    )
    return "\n".join(lines)


def build_qualitative_gallery(
    *,
    annotations_dir: str | Path,
    images_dir: str | Path,
    split_name: str,
    film_predictions_path: str | Path,
    ggnn_predictions_path: str | Path,
    output_dir: str | Path,
    film_manifest_path: Optional[str | Path] = None,
    ggnn_manifest_path: Optional[str | Path] = None,
    evidence_manifest_path: Optional[str | Path] = None,
    film_config_name: Optional[str] = None,
    ggnn_config_name: Optional[str] = None,
    gallery_md_path: Optional[str | Path] = None,
    readme_snippet_path: Optional[str | Path] = None,
    annotation_split: str = "auto",
    iou_threshold: float = 0.5,
    abstain_below: Optional[float] = None,
    min_per_category: int = 2,
    max_extra_candidates: int = 2,
    max_compact_examples: int = 5,
    panel_height: int = 360,
    max_panel_width: int = 560,
    top1_line_width: int = 5,
    extra_line_width: int = 2,
) -> dict[str, Any]:
    """Build complete reproducible 14-task qualitative gallery from saved predictions.

    Loads annotations and saved FiLM/GGNN predictions, binds & cross-checks
    provenance against optional run/evidence manifests, selects deterministic
    examples covering all 14 tasks and 5 outcome categories, renders 3-panel
    PNGs from real COCO JPEGs, writes strict ``gallery_manifest.json``, and
    optionally emits ``GALLERY.md`` and ``readme_gallery_snippet.md``.
    """
    if not isinstance(split_name, str) or not split_name.strip():
        raise ValueError("split_name must be a non-empty string")
    clean_split = split_name.strip()

    film_preds = load_predictions_json(film_predictions_path)
    ggnn_preds = load_predictions_json(ggnn_predictions_path)

    film_prov = bind_prediction_provenance(
        film_predictions_path,
        film_preds,
        run_manifest_path=film_manifest_path,
        evidence_manifest_path=evidence_manifest_path,
        expected_config_name=film_config_name,
    )
    ggnn_prov = bind_prediction_provenance(
        ggnn_predictions_path,
        ggnn_preds,
        run_manifest_path=ggnn_manifest_path,
        evidence_manifest_path=evidence_manifest_path,
        expected_config_name=ggnn_config_name,
    )

    # Cross-check shared dataset/split bindings between FiLM and GGNN
    for shared_field in ("dataset_fingerprint", "split_fingerprint"):
        f_val = film_prov.get(shared_field)
        g_val = ggnn_prov.get(shared_field)
        if f_val is not None and g_val is not None and f_val != g_val:
            raise ValueError(
                f"FiLM and GGNN provenance mismatch on '{shared_field}': "
                f"film={f_val!r} != ggnn={g_val!r}"
            )
    for model_tag, prov in (("film", film_prov), ("ggnn", ggnn_prov)):
        declared_split = prov.get("prediction_split")
        if declared_split is not None and declared_split != clean_split:
            raise ValueError(
                f"{model_tag} predictions header declares split={declared_split!r} "
                f"which contradicts requested split_name={clean_split!r}"
            )

    annotations_by_task = load_task_annotations(
        annotations_dir,
        split_name=clean_split,
        annotation_split=annotation_split,
    )

    selection = select_gallery_examples(
        annotations_by_task,
        film_preds,
        ggnn_preds,
        iou_threshold=iou_threshold,
        abstain_below=abstain_below,
        min_per_category=min_per_category,
        max_extra_candidates=max_extra_candidates,
        max_compact_examples=max_compact_examples,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    det_conf_thresh = (
        film_prov.get("detector_conf_thresh")
        if film_prov.get("detector_conf_thresh") is not None
        else (
            ggnn_prov.get("detector_conf_thresh")
            if ggnn_prov.get("detector_conf_thresh") is not None
            else 0.2
        )
    )

    rendered_examples: list[dict[str, Any]] = []
    for ex in selection["examples"]:
        rel_png = f"{ex['example_id']}.png"
        png_path = out_root / rel_png
        render_info = render_comparison_panel(
            ex,
            images_dir,
            png_path,
            split_name=clean_split,
            iou_threshold=iou_threshold,
            max_extra_candidates=max_extra_candidates,
            panel_height=panel_height,
            top1_line_width=top1_line_width,
            extra_line_width=extra_line_width,
            abstain_below=abstain_below,
            detector_conf_thresh=float(det_conf_thresh),
        )
        rendered_examples.append(
            {
                "example_id": ex["example_id"],
                "task_id": ex["task_id"],
                "task_prompt": ex["task_prompt"],
                "image_id": ex["image_id"],
                "file_name": ex["file_name"],
                "case_type": ex["case_type"],
                "selection_phase": ex["selection_phase"],
                "selection_priority": ex["selection_priority"],
                "image_rel_path": rel_png,
                "image_sha256": render_info["image_sha256"],
                "image_size_bytes": render_info["image_size_bytes"],
                "image_width": render_info["image_width"],
                "image_height": render_info["image_height"],
                "num_gt_preferred": ex["num_gt_preferred"],
                "gt_preferred_bboxes": ex["gt_preferred_bboxes"],
                "film_num_candidates": ex["film_num_candidates"],
                "ggnn_num_candidates": ex["ggnn_num_candidates"],
                "film_abstained": ex["film_abstained"],
                "ggnn_abstained": ex["ggnn_abstained"],
                "film_top1": ex["film_top1"],
                "ggnn_top1": ex["ggnn_top1"],
                "film_displayed_candidates": ex["film_displayed_candidates"],
                "ggnn_displayed_candidates": ex["ggnn_displayed_candidates"],
            }
        )

    manifest: dict[str, Any] = to_json_native(
        {
            "schema_version": GALLERY_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "split_name": clean_split,
            "supported_task_interface": SUPPORTED_TASK_INTERFACE,
            "do_not_tune_on_gallery": True,
            "generated_from_saved_predictions_only": True,
            "selection_rule": selection["selection_rule"],
            "visualization_settings": {
                "iou_threshold": float(iou_threshold),
                "max_extra_candidates": int(max_extra_candidates),
                "panel_height": int(panel_height),
                "top1_line_width": int(top1_line_width),
                "extra_line_width": int(extra_line_width),
                "abstain_below": abstain_below,
                "detector_conf_thresh": float(det_conf_thresh),
            },
            "film_provenance": film_prov,
            "ggnn_provenance": ggnn_prov,
            "dataset_attribution": dict(DATASET_ATTRIBUTION),
            "total_evaluated_pairs": selection["total_evaluated_pairs"],
            "available_category_counts": selection["available_category_counts"],
            "category_counts": selection["category_counts"],
            "unavailable_categories": selection["unavailable_categories"],
            "category_shortfalls": selection["category_shortfalls"],
            "tasks_covered": selection["tasks_covered"],
            "total_examples": len(rendered_examples),
            "compact_example_ids": selection["compact_example_ids"],
            "examples": rendered_examples,
        }
    )

    manifest_path = out_root / "gallery_manifest.json"
    _write_strict_json(manifest_path, manifest)

    if gallery_md_path is not None:
        md_path = Path(gallery_md_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_content = _render_gallery_markdown(
            manifest, output_dir=out_root, markdown_path=md_path
        )
        md_path.write_text(md_content, encoding="utf-8")

    resolved_snippet_path = (
        Path(readme_snippet_path)
        if readme_snippet_path is not None
        else out_root / "readme_gallery_snippet.md"
    )
    resolved_snippet_path.parent.mkdir(parents=True, exist_ok=True)
    snippet_content = _render_compact_readme_snippet(
        manifest, output_dir=out_root, snippet_path=resolved_snippet_path
    )
    resolved_snippet_path.write_text(snippet_content, encoding="utf-8")

    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m taskbench.visualize",
        description=(
            "Generate a reproducible 14-task COCO-Tasks qualitative comparison "
            "gallery (Legacy FiLM vs Legacy GGNN) strictly from saved predictions."
        ),
    )
    parser.add_argument(
        "--annotations",
        required=True,
        help="Directory containing COCO-Tasks annotation JSONs (task_1..14_*.json).",
    )
    parser.add_argument(
        "--images",
        required=True,
        help="Directory containing real COCO JPEG images for the evaluated split.",
    )
    parser.add_argument(
        "--split-name",
        required=True,
        help="Name of the evaluated split (e.g. 'dev' or 'official_test').",
    )
    parser.add_argument(
        "--film-predictions",
        required=True,
        help="Path to saved Legacy FiLM predictions JSON.",
    )
    parser.add_argument(
        "--ggnn-predictions",
        required=True,
        help="Path to saved Legacy GGNN predictions JSON.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for rendered PNGs, gallery_manifest.json, and snippet.",
    )
    parser.add_argument(
        "--film-manifest",
        default=None,
        help="Optional verified FiLM run manifest JSON for provenance binding.",
    )
    parser.add_argument(
        "--ggnn-manifest",
        default=None,
        help="Optional verified GGNN run manifest JSON for provenance binding.",
    )
    parser.add_argument(
        "--evidence-manifest",
        default=None,
        help="Optional verified Stage-3B evidence manifest JSON for provenance binding.",
    )
    parser.add_argument(
        "--film-config-name",
        default=None,
        help="Optional expected FiLM config_name (e.g. 'legacy_s1_film').",
    )
    parser.add_argument(
        "--ggnn-config-name",
        default=None,
        help="Optional expected GGNN config_name (e.g. 'legacy_s1_ggnn').",
    )
    parser.add_argument(
        "--gallery-md",
        default=None,
        help="Optional path to write full 14-task Markdown gallery (e.g. GALLERY.md).",
    )
    parser.add_argument(
        "--readme-snippet",
        default=None,
        help="Optional path for compact README gallery snippet (default: <output-dir>/readme_gallery_snippet.md).",
    )
    parser.add_argument(
        "--annotation-split",
        choices=("auto", "train", "test"),
        default="auto",
        help="Which COCO-Tasks annotation split files to read (default: auto).",
    )
    parser.add_argument(
        "--max-extra-candidates",
        type=int,
        default=2,
        help="Max number of runner-up candidates drawn alongside Top-1 (default: 2).",
    )
    parser.add_argument(
        "--min-per-category",
        type=int,
        default=2,
        help="Minimum selected examples per outcome category when available (default: 2).",
    )
    parser.add_argument(
        "--max-compact-examples",
        type=int,
        default=5,
        help="Maximum examples in the compact README snippet (default: 5).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for hit/miss classification (default: 0.5).",
    )
    parser.add_argument(
        "--abstain-below",
        type=float,
        default=None,
        help="Optional score threshold below which a model abstains (default: None).",
    )
    parser.add_argument(
        "--panel-height",
        type=int,
        default=360,
        help="Rendered height of each image panel in pixels (default: 360).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    manifest = build_qualitative_gallery(
        annotations_dir=args.annotations,
        images_dir=args.images,
        split_name=args.split_name,
        film_predictions_path=args.film_predictions,
        ggnn_predictions_path=args.ggnn_predictions,
        output_dir=args.output_dir,
        film_manifest_path=args.film_manifest,
        ggnn_manifest_path=args.ggnn_manifest,
        evidence_manifest_path=args.evidence_manifest,
        film_config_name=args.film_config_name,
        ggnn_config_name=args.ggnn_config_name,
        gallery_md_path=args.gallery_md,
        readme_snippet_path=args.readme_snippet,
        annotation_split=args.annotation_split,
        iou_threshold=args.iou_threshold,
        abstain_below=args.abstain_below,
        min_per_category=args.min_per_category,
        max_extra_candidates=args.max_extra_candidates,
        max_compact_examples=args.max_compact_examples,
        panel_height=args.panel_height,
    )
    summary = {
        "status": "ok",
        "split_name": manifest["split_name"],
        "tasks_covered": len(manifest["tasks_covered"]),
        "total_examples": manifest["total_examples"],
        "category_counts": manifest["category_counts"],
        "unavailable_categories": manifest["unavailable_categories"],
        "output_dir": str(Path(args.output_dir)),
    }
    print(json.dumps(to_json_native(summary), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

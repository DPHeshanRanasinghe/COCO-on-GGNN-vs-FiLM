"""Lock-gated fixed-protocol official-test evaluation for locked legacy FiLM vs GGNN checkpoints.

python -m taskbench.official_test_eval \
    --annotations PATH --test-images PATH --split manifests/grouped_split_seed42.json \
    --film-checkpoint PATH --ggnn-checkpoint PATH --output PATH \
    --allow-official-test-eval --confirm-fixed-protocol-no-tuning

Hard scientific boundaries:
- Pure standard-library at import time (lazy torch/PIL/numpy/open_clip/ultralytics/pycocotools).
- Strict JSON everywhere (to_json_native, allow_nan=False, NaN/Inf rejected on read).
- Dual explicit lock required: BOTH ``allow_official_test_eval=True`` AND
  ``confirm_fixed_protocol_no_tuning=True`` must be passed; default is hard-FAIL.
- Evaluates the pre-registered Stage-3B fit-trained checkpoints ONCE on ``task_{1..14}_test.json``:
  ZERO retraining, ZERO test-based checkpoint selection, ZERO threshold tuning (``abstain_below=None``).
- Hard-verifies exact checkpoint SHA256s (when ``verify_checkpoint_hashes=True``), exact
  ``config_to_contract`` match (``weights_only=True``), 0 overlap between official test and
  ``fit_image_ids U dev_image_ids``, frozen encoder invariance, and mandatory
  ``parity_test_detector.json`` (``passed=True`` + manifest SHA256 & shard anchors).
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
import shutil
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
from .detectors import DetectorConfig
from .evaluation import (
    evaluate_detector_box_all_tasks,
    evaluate_oracle_selection_all_tasks,
    to_json_native,
)
from .feature_cache import (
    DEFAULT_SAVED_SPLIT_PATH,
    OFFICIAL_TEST_SPLIT_ROLE,
    ShardedCandidateCacheReader,
    ShardedFeatureCacheReader,
    VERIFIED_YOLOV8N_WEIGHTS_SHA256,
    _canonical_sha256,
    _resolve_device,
    _resolve_encoder,
    build_sharded_test_detector_crop_feature_cache,
    build_sharded_test_yolo_candidate_cache,
    load_verified_split,
    verify_online_vs_cached_parity,
)
from .manifest import (
    build_run_manifest,
    collect_environment,
    collect_git_state,
    sha256_file,
)
from .protocol import checked_box


OFFICIAL_TEST_EVAL_SCHEMA_VERSION = "1.0"
DEFAULT_OFFICIAL_TEST_PROTOCOL_PATH = "manifests/official_test_protocol.json"
DEFAULT_TRAINED_ON_SPLIT = "fit_subset_24243_images_not_full_official_train"
SHARED_TRAINING_POPULATION = "positive_only_fit_pairs"

ORACLE_AP_INTERPRETATION = (
    "Max-IoU oracle COCO AP is a diagnostic reference (NOT a proven mathematical "
    "AP upper bound, because COCO AP depends on global cross-image score ranking "
    "and precision-recall curve shaping)."
)
ORACLE_SELECTION_CEILING_NOTE = (
    "For the fixed detector proposal set, preferred_proposal_image_recall / oracle "
    "top1_success_positive (conditional_selection_accuracy == 1.0) provides the "
    "relevant top-1 selection ceiling."
)


def _log_progress(message: str) -> None:
    print(f"[official_test_eval] {message}", flush=True)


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


def _resolve_repo_relative_path(path: str | Path, repo_root: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute() or p.is_file():
        return p.resolve()
    candidate = (Path(repo_root).resolve() / p).resolve()
    if candidate.is_file():
        return candidate
    return p.resolve()


def _parse_iso_utc(timestamp: Any, *, field_name: str, source: Path) -> datetime:
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError(
            f"Parity report {source} missing valid ISO-8601 UTC timestamp for {field_name!r}"
        )
    text = timestamp.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            f"Parity report {source} has invalid ISO-8601 timestamp for {field_name!r}: {timestamp!r}"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_manifest_shard_hashes(manifest: Mapping[str, Any]) -> dict[str, str]:
    shards = manifest.get("shards")
    if not isinstance(shards, list):
        return {}
    return {
        str(int(entry["shard_index"])): str(entry["sha256"])
        for entry in sorted(shards, key=lambda item: int(item["shard_index"]))
    }


def _safe_delta(b_val: Optional[float], a_val: Optional[float]) -> Optional[float]:
    if b_val is None or a_val is None:
        return None
    return float(b_val) - float(a_val)


# ---------------------------------------------------------------------------
# 1. Pre-Registered Protocol & Mandatory Test Parity Verification
# ---------------------------------------------------------------------------


def load_official_test_protocol(
    protocol_path: str | Path = DEFAULT_OFFICIAL_TEST_PROTOCOL_PATH,
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Load and validate the pre-registered official-test evaluation protocol JSON."""
    resolved = _resolve_repo_relative_path(protocol_path, repo_root)
    doc = _load_strict_json(resolved)

    if doc.get("retraining_performed") is not False:
        raise ValueError(
            f"Protocol {resolved} must have retraining_performed == False, "
            f"got {doc.get('retraining_performed')!r}"
        )
    if doc.get("test_based_checkpoint_selection") is not False:
        raise ValueError(
            f"Protocol {resolved} must have test_based_checkpoint_selection == False, "
            f"got {doc.get('test_based_checkpoint_selection')!r}"
        )
    if doc.get("threshold_tuning_performed") is not False:
        raise ValueError(
            f"Protocol {resolved} must have threshold_tuning_performed == False, "
            f"got {doc.get('threshold_tuning_performed')!r}"
        )
    if doc.get("abstain_below") is not None:
        raise ValueError(
            f"Protocol {resolved} must have abstain_below == None, "
            f"got {doc.get('abstain_below')!r}"
        )
    if doc.get("architecture_changes") is not False:
        raise ValueError(
            f"Protocol {resolved} must have architecture_changes == False, "
            f"got {doc.get('architecture_changes')!r}"
        )

    prov = doc.get("training_provenance")
    if not isinstance(prov, Mapping):
        raise ValueError(f"Protocol {resolved} missing 'training_provenance' mapping")
    for req in (
        "trained_on_split",
        "split_file",
        "split_fingerprint",
        "dataset_fingerprint",
        "fit_unique_images",
        "dev_unique_images",
        "official_test_unique_images",
    ):
        if req not in prov:
            raise ValueError(f"Protocol {resolved} training_provenance missing {req!r}")

    locked = doc.get("locked_checkpoints")
    if not isinstance(locked, Mapping):
        raise ValueError(f"Protocol {resolved} missing 'locked_checkpoints' mapping")
    for model_key in ("legacy_s1_film", "legacy_s1_ggnn"):
        entry = locked.get(model_key)
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"Protocol {resolved} locked_checkpoints missing {model_key!r}"
            )
        for req in ("config_path", "selected_epoch", "sha256"):
            if req not in entry:
                raise ValueError(
                    f"Protocol {resolved} locked_checkpoints.{model_key} missing {req!r}"
                )

    deps = doc.get("frozen_dependencies_and_weights")
    if not isinstance(deps, Mapping):
        raise ValueError(
            f"Protocol {resolved} missing 'frozen_dependencies_and_weights' mapping"
        )
    for req in (
        "encoder_model",
        "encoder_pretrained",
        "encoder_weights_sha256",
        "detector_model",
        "detector_weights_sha256",
        "ultralytics_version",
        "detector_settings",
        "storage_dtype",
    ):
        if req not in deps:
            raise ValueError(
                f"Protocol {resolved} frozen_dependencies_and_weights missing {req!r}"
            )
    if deps.get("storage_dtype") != "float32":
        raise ValueError(
            f"Protocol {resolved} frozen_dependencies_and_weights.storage_dtype must be 'float32', "
            f"got {deps.get('storage_dtype')!r}"
        )

    return doc


def verify_official_test_parity_report(
    parity_report_path: str | Path,
    *,
    test_yolo_reader: ShardedCandidateCacheReader,
    test_det_reader: ShardedFeatureCacheReader,
    expected_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    """Strictly verify parity_test_detector.json for pass, coverage, binding, and freshness."""
    report_path = Path(parity_report_path).resolve()
    if not report_path.is_file():
        raise ValueError(f"Mandatory test parity report not found: {report_path}")

    try:
        report = _load_strict_json(report_path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Failed to load test parity report {report_path}: {exc}") from exc

    report_sha = sha256_file(report_path)

    if report.get("cache_kind") != "test_detector_crop_features":
        raise ValueError(
            f"Test parity report {report_path} cache_kind must be 'test_detector_crop_features', "
            f"got {report.get('cache_kind')!r}"
        )
    if report.get("split_role") != OFFICIAL_TEST_SPLIT_ROLE:
        raise ValueError(
            f"Test parity report {report_path} split_role must be {OFFICIAL_TEST_SPLIT_ROLE!r}, "
            f"got {report.get('split_role')!r}"
        )
    if report.get("official_test_excluded") is not False:
        raise ValueError(
            f"Test parity report {report_path} must have official_test_excluded == False"
        )
    if report.get("evaluation_only_locked") is not True:
        raise ValueError(
            f"Test parity report {report_path} must have evaluation_only_locked == True"
        )
    if report.get("passed") is not True:
        raise ValueError(
            f"Mandatory test parity report {report_path} did not pass (passed={report.get('passed')!r})"
        )

    feat_parity = report.get("feature_parity")
    score_parity = report.get("score_parity")
    if not isinstance(feat_parity, Mapping) or feat_parity.get("passed") is not True:
        raise ValueError(
            f"Test parity report {report_path} feature_parity.passed must be True"
        )
    if not isinstance(score_parity, Mapping) or score_parity.get("passed") is not True:
        raise ValueError(
            f"Test parity report {report_path} score_parity.passed must be True"
        )

    sampling = report.get("sampling")
    top_sampled = report.get("sampled_images")
    nested_sampled = (
        sampling.get("sampled_image_count") if isinstance(sampling, Mapping) else None
    )
    if top_sampled is not None and nested_sampled is not None and top_sampled != nested_sampled:
        raise ValueError(
            f"Test parity report {report_path} inconsistent sampled_images ({top_sampled!r}) "
            f"vs sampling.sampled_image_count ({nested_sampled!r})"
        )
    sampled_images = top_sampled if top_sampled is not None else nested_sampled
    if isinstance(sampled_images, bool) or not isinstance(sampled_images, int) or sampled_images <= 0:
        raise ValueError(
            f"Test parity report {report_path} must have sampled_images > 0, got {sampled_images!r}"
        )

    top_crops = report.get("verified_crops")
    nested_crops = (
        sampling.get("total_boxes_compared") if isinstance(sampling, Mapping) else None
    )
    if top_crops is not None and nested_crops is not None and top_crops != nested_crops:
        raise ValueError(
            f"Test parity report {report_path} inconsistent verified_crops ({top_crops!r}) "
            f"vs sampling.total_boxes_compared ({nested_crops!r})"
        )
    verified_crops = top_crops if top_crops is not None else nested_crops
    if isinstance(verified_crops, bool) or not isinstance(verified_crops, int) or verified_crops < 0:
        raise ValueError(
            f"Test parity report {report_path} has invalid verified_crops: {verified_crops!r}"
        )
    if int(test_det_reader.manifest.get("total_boxes", 0)) > 0 and verified_crops <= 0:
        raise ValueError(
            f"Test parity report {report_path} verified_crops must be > 0 for non-empty test feature cache"
        )

    for field in ("dataset_fingerprint", "split_fingerprint", "task_prompts_fingerprint"):
        if report.get(field) != expected_bindings[field]:
            raise ValueError(
                f"Test parity report {report_path} {field} mismatch: "
                f"{report.get(field)!r} != {expected_bindings[field]!r}"
            )

    enc = report.get("encoder")
    if not isinstance(enc, Mapping) or enc.get("encoder_frozen_verified") is not True:
        raise ValueError(
            f"Test parity report {report_path} encoder_frozen_verified must be True"
        )
    for sha_key in ("weights_sha256_before", "weights_sha256_after"):
        if enc.get(sha_key) != expected_bindings["encoder_weights_sha256"]:
            raise ValueError(
                f"Test parity report {report_path} encoder.{sha_key} mismatch: "
                f"{enc.get(sha_key)!r} != {expected_bindings['encoder_weights_sha256']!r}"
            )

    if report.get("binding_fingerprint") != test_det_reader.binding_fingerprint:
        raise ValueError(
            f"Test parity report {report_path} binding_fingerprint mismatch: "
            f"{report.get('binding_fingerprint')!r} != {test_det_reader.binding_fingerprint!r}"
        )
    if report.get("storage_dtype") != test_det_reader.storage_dtype:
        raise ValueError(
            f"Test parity report {report_path} storage_dtype mismatch: "
            f"{report.get('storage_dtype')!r} != {test_det_reader.storage_dtype!r}"
        )
    if report.get("candidate_cache_fingerprint") != test_yolo_reader.cache_fingerprint:
        raise ValueError(
            f"Test parity report {report_path} candidate_cache_fingerprint mismatch: "
            f"{report.get('candidate_cache_fingerprint')!r} != {test_yolo_reader.cache_fingerprint!r}"
        )
    if report.get("detector_weights_sha256") != expected_bindings["detector_weights_sha256"]:
        raise ValueError(
            f"Test parity report {report_path} detector_weights_sha256 mismatch: "
            f"{report.get('detector_weights_sha256')!r} != {expected_bindings['detector_weights_sha256']!r}"
        )

    # Cryptographic freshness anchors
    report_dt = _parse_iso_utc(
        report.get("created_utc"), field_name="created_utc", source=report_path
    )
    actual_feat_manifest_sha = sha256_file(test_det_reader.cache_dir / "cache_manifest.json")
    if report.get("feature_cache_manifest_sha256") != actual_feat_manifest_sha:
        raise ValueError(
            f"Stale or unbound test parity report {report_path}: "
            f"feature_cache_manifest_sha256 mismatch "
            f"({report.get('feature_cache_manifest_sha256')!r} != {actual_feat_manifest_sha!r})"
        )
    actual_cand_manifest_sha = sha256_file(test_yolo_reader.cache_dir / "cache_manifest.json")
    if report.get("candidate_cache_manifest_sha256") != actual_cand_manifest_sha:
        raise ValueError(
            f"Stale or unbound test parity report {report_path}: "
            f"candidate_cache_manifest_sha256 mismatch "
            f"({report.get('candidate_cache_manifest_sha256')!r} != {actual_cand_manifest_sha!r})"
        )

    actual_feat_created = test_det_reader.manifest.get("created_utc")
    if report.get("feature_cache_created_utc") != actual_feat_created:
        raise ValueError(
            f"Stale test parity report {report_path}: feature_cache_created_utc mismatch"
        )
    feat_dt = _parse_iso_utc(
        actual_feat_created, field_name="feature_cache_created_utc", source=report_path
    )
    if report_dt < feat_dt:
        raise ValueError(
            f"Stale test parity report {report_path}: created_utc predates test feature cache"
        )

    actual_cand_created = test_yolo_reader.manifest.get("created_utc")
    if report.get("candidate_cache_created_utc") is not None:
        if report.get("candidate_cache_created_utc") != actual_cand_created:
            raise ValueError(
                f"Stale test parity report {report_path}: candidate_cache_created_utc mismatch"
            )
        cand_dt = _parse_iso_utc(
            actual_cand_created,
            field_name="candidate_cache_created_utc",
            source=report_path,
        )
        if report_dt < cand_dt:
            raise ValueError(
                f"Stale test parity report {report_path}: created_utc predates test candidate cache"
            )

    actual_shard_hashes = _compute_manifest_shard_hashes(test_det_reader.manifest)
    actual_shards_fp = _canonical_sha256(actual_shard_hashes)
    if report.get("feature_cache_shards_fingerprint") != actual_shards_fp:
        raise ValueError(
            f"Stale test parity report {report_path}: feature_cache_shards_fingerprint mismatch "
            f"({report.get('feature_cache_shards_fingerprint')!r} != {actual_shards_fp!r})"
        )
    reported_shard_hashes = report.get("feature_cache_shard_hashes")
    if reported_shard_hashes is not None:
        if not isinstance(reported_shard_hashes, Mapping) or dict(reported_shard_hashes) != actual_shard_hashes:
            raise ValueError(
                f"Stale test parity report {report_path}: feature_cache_shard_hashes mismatch"
            )

    return to_json_native(
        {
            "verified": True,
            "path": str(report_path),
            "sha256": report_sha,
            "cache_kind": report["cache_kind"],
            "split_role": report["split_role"],
            "binding_fingerprint": report["binding_fingerprint"],
            "candidate_cache_fingerprint": report["candidate_cache_fingerprint"],
            "feature_cache_manifest_sha256": actual_feat_manifest_sha,
            "candidate_cache_manifest_sha256": actual_cand_manifest_sha,
            "feature_cache_shards_fingerprint": actual_shards_fp,
            "storage_dtype": report["storage_dtype"],
            "sampled_images": sampled_images,
            "verified_crops": verified_crops,
            "max_abs_feature_diff": feat_parity.get("max_abs_feature_diff"),
            "max_abs_score_diff": score_parity.get("max_abs_score_diff"),
            "passed": True,
        }
    )


# ---------------------------------------------------------------------------
# 2. Official Test Task Loading & Detector-Box Scoring
# ---------------------------------------------------------------------------


def load_official_test_tasks(
    annotations_dir: str | Path,
    *,
    fit_image_ids: Sequence[int],
    dev_image_ids: Sequence[int],
    allow_official_test_eval: bool = False,
) -> dict[str, Any]:
    """Load task_{1..14}_test.json ONLY when allow_official_test_eval=True, verifying 0 overlap."""
    if allow_official_test_eval is not True:
        raise ValueError(
            "load_official_test_tasks is locked unless allow_official_test_eval=True"
        )

    ann_root = Path(annotations_dir)
    if not ann_root.is_dir():
        raise FileNotFoundError(f"annotations_dir not found: {ann_root}")

    train_union = {int(i) for i in fit_image_ids} | {int(i) for i in dev_image_ids}
    raw_tasks_test: dict[int, dict[str, Any]] = {}
    unique_test_ids: set[int] = set()
    total_pairs = 0

    for task_id in TASK_NUMBERS:
        p = ann_root / f"task_{task_id}_test.json"
        if not p.is_file():
            raise FileNotFoundError(f"Official test annotation file not found: {p}")
        raw = json.loads(p.read_bytes())

        images = sorted(
            (dict(im, id=int(im["id"])) for im in raw["images"]),
            key=lambda im: int(im["id"]),
        )
        task_img_ids = {int(im["id"]) for im in images}
        overlap = sorted(task_img_ids & train_union)
        if overlap:
            raise ValueError(
                f"task_{task_id}_test.json overlaps fit/dev split ({len(overlap)} images, "
                f"e.g. {overlap[:5]}); refusing official test evaluation."
            )

        unique_test_ids.update(task_img_ids)
        total_pairs += len(images)

        anns = sorted(
            (
                dict(a, id=int(a["id"]), image_id=int(a["image_id"]))
                for a in raw["annotations"]
                if int(a["image_id"]) in task_img_ids
            ),
            key=lambda a: int(a["id"]),
        )
        raw_tasks_test[task_id] = {
            "info": raw.get("info", {}),
            "images": images,
            "annotations": anns,
        }

    return {
        "raw_tasks_test": raw_tasks_test,
        "test_image_ids": sorted(unique_test_ids),
        "unique_test_images": len(unique_test_ids),
        "total_task_image_pairs": total_pairs,
        "fit_dev_overlap_count": 0,
    }


def _score_test_detector_cache(
    *,
    head: Any,
    cfg: ExperimentConfig,
    raw_tasks_test: Mapping[int, Mapping[str, Any]],
    candidates_by_image: Mapping[int, list[dict[str, Any]]],
    test_det_reader: ShardedFeatureCacheReader,
    text_feats: Mapping[int, Any],
    torch_device: Any,
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Score official test detector candidates across all 14 tasks (abstain_below=None)."""
    import torch
    from .models import score_candidates

    task_payloads: dict[int, dict[str, Any]] = {}
    predictions_per_task: dict[str, dict[str, Any]] = {}

    head.eval()
    with torch.no_grad():
        for task_id in TASK_NUMBERS:
            raw_task = raw_tasks_test[task_id]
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
                        f"Official test image_id={img_id} (task {task_id}) missing from test YOLO candidate cache"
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
                img_feats = test_det_reader.get_box_features(img_id, bboxes).to(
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
                            f"Non-finite test score produced for task={task_id}, image_id={img_id}"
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


# ---------------------------------------------------------------------------
# 3. Main Lock-Gated Official-Test Evaluation Pipeline
# ---------------------------------------------------------------------------


def run_official_test_evaluation(
    *,
    annotations_dir: str | Path,
    test_images_dir: str | Path,
    split_path: str | Path | Mapping[str, Any],
    film_checkpoint_path: str | Path,
    ggnn_checkpoint_path: str | Path,
    output_dir: str | Path,
    protocol_path: str | Path = DEFAULT_OFFICIAL_TEST_PROTOCOL_PATH,
    test_cache_dir: Optional[str | Path] = None,
    encoder: Any = None,
    detector: Any = None,
    runtime_dir: Optional[str | Path] = None,
    weights_dir: Optional[str | Path] = None,
    expected_ultralytics_version: Optional[str] = "8.3.100",
    detector_weights_sha256: Optional[str] = VERIFIED_YOLOV8N_WEIGHTS_SHA256,
    verify_checkpoint_hashes: bool = True,
    shard_size: int = 512,
    batch_size: int = 64,
    parity_sample_images: int = 16,
    resume: bool = True,
    device: Optional[str] = None,
    coco_cls=None,
    cocoeval_cls=None,
    allow_official_test_eval: bool = False,
    confirm_fixed_protocol_no_tuning: bool = False,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """Run lock-gated, single-shot fixed-protocol official-test evaluation for legacy FiLM & GGNN."""
    # 1. Dual lock check FIRST before touching any files or heavy imports
    if allow_official_test_eval is not True:
        raise ValueError(
            "Official test evaluation is locked by default. "
            "Pass allow_official_test_eval=True explicitly after pre-registering the protocol."
        )
    if confirm_fixed_protocol_no_tuning is not True:
        raise ValueError(
            "Official test evaluation requires confirm_fixed_protocol_no_tuning=True "
            "(confirming zero retraining, zero test-based selection, and zero threshold tuning)."
        )

    t_wall_start = time.perf_counter()

    # 2. Load & validate pre-registered protocol + verify checkpoint files & SHA256s
    resolved_protocol_path = _resolve_repo_relative_path(protocol_path, repo_root)
    protocol = load_official_test_protocol(resolved_protocol_path, repo_root=repo_root)
    protocol_sha256 = sha256_file(resolved_protocol_path)

    film_ckpt = Path(film_checkpoint_path).resolve()
    ggnn_ckpt = Path(ggnn_checkpoint_path).resolve()
    if not film_ckpt.is_file():
        raise FileNotFoundError(f"legacy_s1_film checkpoint not found: {film_ckpt}")
    if not ggnn_ckpt.is_file():
        raise FileNotFoundError(f"legacy_s1_ggnn checkpoint not found: {ggnn_ckpt}")

    film_ckpt_sha256 = sha256_file(film_ckpt)
    ggnn_ckpt_sha256 = sha256_file(ggnn_ckpt)

    locked_ckpts = protocol["locked_checkpoints"]
    if verify_checkpoint_hashes:
        expected_film_sha = str(locked_ckpts["legacy_s1_film"]["sha256"]).lower()
        expected_ggnn_sha = str(locked_ckpts["legacy_s1_ggnn"]["sha256"]).lower()
        if film_ckpt_sha256.lower() != expected_film_sha:
            raise ValueError(
                f"legacy_s1_film checkpoint SHA256 mismatch vs protocol {resolved_protocol_path}: "
                f"actual={film_ckpt_sha256} != expected={expected_film_sha}"
            )
        if ggnn_ckpt_sha256.lower() != expected_ggnn_sha:
            raise ValueError(
                f"legacy_s1_ggnn checkpoint SHA256 mismatch vs protocol {resolved_protocol_path}: "
                f"actual={ggnn_ckpt_sha256} != expected={expected_ggnn_sha}"
            )

    # Load configs from protocol
    film_cfg_path = _resolve_repo_relative_path(
        locked_ckpts["legacy_s1_film"]["config_path"], repo_root
    )
    ggnn_cfg_path = _resolve_repo_relative_path(
        locked_ckpts["legacy_s1_ggnn"]["config_path"], repo_root
    )
    film_cfg = load_config(film_cfg_path)
    ggnn_cfg = load_config(ggnn_cfg_path)
    if film_cfg.name != "legacy_s1_film" or ggnn_cfg.name != "legacy_s1_ggnn":
        raise ValueError(
            f"Expected legacy_s1_film and legacy_s1_ggnn configs, got {film_cfg.name!r} and {ggnn_cfg.name!r}"
        )

    # 3. Verify grouped split
    split_data = load_verified_split(split_path)
    train_prov = protocol["training_provenance"]
    trained_on_split = str(train_prov.get("trained_on_split", DEFAULT_TRAINED_ON_SPLIT))
    if verify_checkpoint_hashes:
        if split_data["dataset_fingerprint"] != train_prov["dataset_fingerprint"]:
            raise ValueError(
                f"dataset_fingerprint mismatch vs protocol: "
                f"{split_data['dataset_fingerprint']!r} != {train_prov['dataset_fingerprint']!r}"
            )
        if split_data["split_fingerprint"] != train_prov["split_fingerprint"]:
            raise ValueError(
                f"split_fingerprint mismatch vs protocol: "
                f"{split_data['split_fingerprint']!r} != {train_prov['split_fingerprint']!r}"
            )

    # 4. Lazy heavy imports & resolve device / frozen encoder
    import torch
    from .checkpoints import load_checkpoint
    from .encoders import assert_module_frozen, compute_module_weights_sha256
    from .models import build_head

    resolved_device = _resolve_device(device)
    torch_device = torch.device(resolved_device)

    frozen_deps = protocol["frozen_dependencies_and_weights"]
    enc, enc_model, enc_pretrained, enc_dim, enc_weights_sha_before = _resolve_encoder(
        encoder=encoder,
        encoder_model=film_cfg.encoder_model,
        encoder_pretrained=film_cfg.encoder_pretrained,
        feature_dim=film_cfg.feature_dim,
        device=resolved_device,
    )
    if verify_checkpoint_hashes:
        expected_enc_sha = str(frozen_deps["encoder_weights_sha256"]).lower()
        if enc_weights_sha_before.lower() != expected_enc_sha:
            raise ValueError(
                f"Frozen encoder weights SHA256 mismatch vs protocol: "
                f"actual={enc_weights_sha_before} != expected={expected_enc_sha}"
            )

    prompts_fp = compute_task_prompts_fingerprint(TASK_PROMPTS)

    # 5. Load BOTH checkpoints on CPU (weights_only=True) verifying exact config_to_contract match
    film_contract = config_to_contract(
        film_cfg,
        encoder_weights_sha256=enc_weights_sha_before,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
    )
    ggnn_contract = config_to_contract(
        ggnn_cfg,
        encoder_weights_sha256=enc_weights_sha_before,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        task_prompts_fingerprint=prompts_fp,
    )

    film_head = build_head(film_cfg)
    ggnn_head = build_head(ggnn_cfg)
    loaded_film = load_checkpoint(
        film_ckpt,
        film_head,
        film_contract,
        map_location="cpu",
    )
    loaded_ggnn = load_checkpoint(
        ggnn_ckpt,
        ggnn_head,
        ggnn_contract,
        map_location="cpu",
    )
    film_head = film_head.to(torch_device).eval()
    ggnn_head = ggnn_head.to(torch_device).eval()

    film_selected_epoch = int(
        loaded_film.get("epoch", locked_ckpts["legacy_s1_film"]["selected_epoch"])
    )
    ggnn_selected_epoch = int(
        loaded_ggnn.get("epoch", locked_ckpts["legacy_s1_ggnn"]["selected_epoch"])
    )

    # 6. Prepare output & test cache directories
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_cache_dir = (
        Path(test_cache_dir).resolve()
        if test_cache_dir is not None
        else (out_dir / "test_cache").resolve()
    )
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)

    resolved_runtime_dir = (
        Path(runtime_dir).resolve()
        if runtime_dir is not None
        else (resolved_cache_dir / "runtime").resolve()
    )
    resolved_weights_dir = (
        Path(weights_dir).resolve()
        if weights_dir is not None
        else (resolved_runtime_dir / "weights").resolve()
    )
    resolved_runtime_dir.mkdir(parents=True, exist_ok=True)
    resolved_weights_dir.mkdir(parents=True, exist_ok=True)

    test_yolo_dir = resolved_cache_dir / "test_yolo_candidates"
    test_det_dir = resolved_cache_dir / "test_detector_features"
    cache_parity_path = resolved_cache_dir / "parity_test_detector.json"

    det_settings_proto = dict(frozen_deps["detector_settings"])
    det_cfg = DetectorConfig(
        detector_id="yolov8n",
        weights_name=str(frozen_deps["detector_model"]),
        conf=float(det_settings_proto["conf"]),
        iou=float(det_settings_proto["iou"]),
        imgsz=int(det_settings_proto["imgsz"]),
        max_det=int(det_settings_proto["max_det"]),
        agnostic_nms=bool(det_settings_proto.get("agnostic_nms", False)),
        half=bool(det_settings_proto.get("half", False)),
        classes=det_settings_proto.get("classes"),
        device=resolved_device,
        expected_weights_sha256=detector_weights_sha256,
        expected_ultralytics_version=expected_ultralytics_version,
    )

    expected_test_count = (
        int(train_prov["official_test_unique_images"])
        if verify_checkpoint_hashes
        else None
    )

    # 7. Build or reuse/resume test_yolo_candidates & test_detector_features (float32)
    t_yolo_start = time.perf_counter()
    if resume and (test_yolo_dir / "cache_manifest.json").is_file():
        _log_progress("Verifying and reusing existing official test YOLO candidate cache...")
        expected_yolo_contract: dict[str, Any] = {
            "cache_kind": "test_yolo_candidates",
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_excluded": False,
            "evaluation_only_locked": True,
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            "task_prompts_fingerprint": prompts_fp,
        }
        if detector_weights_sha256 is not None:
            expected_yolo_contract["detector_weights_sha256"] = detector_weights_sha256
        test_yolo_reader = ShardedCandidateCacheReader(
            test_yolo_dir,
            expected_contract=expected_yolo_contract,
            strict_dependencies=False,
            allow_official_test_eval=True,
            max_cached_shards=256,
        )
        test_yolo_reader.verify_all_shards()
        if expected_test_count is not None and len(test_yolo_reader.image_ids) != expected_test_count:
            raise ValueError(
                f"Existing test YOLO candidate cache image count {len(test_yolo_reader.image_ids)} "
                f"!= expected {expected_test_count}"
            )
        yolo_manifest = test_yolo_reader.manifest
    else:
        _log_progress("Building/resuming official test YOLO candidate cache...")
        yolo_manifest = build_sharded_test_yolo_candidate_cache(
            annotations_dir=annotations_dir,
            test_images_dir=test_images_dir,
            split_path=split_data,
            output_dir=test_yolo_dir,
            allow_official_test_eval=True,
            detector=detector,
            detector_config=det_cfg,
            weights_dir=resolved_weights_dir,
            runtime_dir=resolved_runtime_dir,
            shard_size=shard_size,
            resume=resume,
            expected_test_count=expected_test_count,
            repo_root=repo_root,
        )
        test_yolo_reader = ShardedCandidateCacheReader(
            test_yolo_dir,
            allow_official_test_eval=True,
            max_cached_shards=256,
        )
    test_yolo_seconds = time.perf_counter() - t_yolo_start

    t_feat_start = time.perf_counter()
    if resume and (test_det_dir / "cache_manifest.json").is_file():
        _log_progress("Verifying and reusing existing official test detector-crop feature cache...")
        expected_feat_contract: dict[str, Any] = {
            "cache_kind": "test_detector_crop_features",
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_excluded": False,
            "evaluation_only_locked": True,
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            "task_prompts_fingerprint": prompts_fp,
            "encoder_model": enc_model,
            "encoder_pretrained": enc_pretrained,
            "encoder_weights_sha256": enc_weights_sha_before,
            "feature_dim": int(enc_dim),
            "preprocessing_id": film_cfg.preprocessing_id,
            "storage_dtype": "float32",
            "candidate_cache_fingerprint": test_yolo_reader.cache_fingerprint,
            "detector_weights_sha256": test_yolo_reader.binding_contract[
                "detector_weights_sha256"
            ],
            "detector_settings": test_yolo_reader.binding_contract["detector_settings"],
        }
        test_det_reader = ShardedFeatureCacheReader(
            test_det_dir,
            expected_contract=expected_feat_contract,
            strict_dependencies=False,
            allow_official_test_eval=True,
            max_cached_shards=256,
        )
        test_det_reader.verify_all_shards()
        feat_manifest = test_det_reader.manifest
    else:
        _log_progress("Building/resuming official test detector-crop feature cache (float32)...")
        feat_manifest = build_sharded_test_detector_crop_feature_cache(
            candidate_cache_dir=test_yolo_dir,
            test_images_dir=test_images_dir,
            split_path=split_data,
            output_dir=test_det_dir,
            allow_official_test_eval=True,
            encoder=enc,
            encoder_model=enc_model,
            encoder_pretrained=enc_pretrained,
            feature_dim=enc_dim,
            preprocessing_id=film_cfg.preprocessing_id,
            storage_dtype="float32",
            shard_size=shard_size,
            batch_size=batch_size,
            resume=resume,
            device=resolved_device,
            repo_root=repo_root,
        )
        test_det_reader = ShardedFeatureCacheReader(
            test_det_dir,
            allow_official_test_eval=True,
            max_cached_shards=256,
        )
    test_feat_seconds = time.perf_counter() - t_feat_start

    cache_binding_fingerprints: dict[str, Any] = to_json_native(
        {
            "dataset_fingerprint": split_data["dataset_fingerprint"],
            "split_fingerprint": split_data["split_fingerprint"],
            "task_prompts_fingerprint": prompts_fp,
            "encoder_model": enc_model,
            "encoder_pretrained": enc_pretrained,
            "encoder_weights_sha256": enc_weights_sha_before,
            "preprocessing_id": film_cfg.preprocessing_id,
            "feature_dim": int(enc_dim),
            "detector_model": str(frozen_deps["detector_model"]),
            "detector_conf_thresh": float(det_settings_proto["conf"]),
            "detector_weights_sha256": str(
                test_yolo_reader.binding_contract["detector_weights_sha256"]
            ),
            "test_yolo_cache_fingerprint": test_yolo_reader.cache_fingerprint,
            "test_yolo_binding_fingerprint": test_yolo_reader.binding_fingerprint,
            "test_det_feature_binding_fingerprint": test_det_reader.binding_fingerprint,
            "test_det_storage_dtype": test_det_reader.storage_dtype,
            "split_role": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_excluded": False,
            "evaluation_only_locked": True,
        }
    )

    # 8. Mandatory online-vs-cached parity verification on official test feature cache
    t_parity_start = time.perf_counter()
    if not (resume and cache_parity_path.is_file()):
        _log_progress("Running mandatory online-vs-cached parity check on official test cache...")
        verify_online_vs_cached_parity(
            feature_cache_dir=test_det_dir,
            candidate_cache_dir=test_yolo_dir,
            annotations_dir=annotations_dir,
            test_images_dir=test_images_dir,
            split_path=split_data,
            encoder=enc,
            output_path=cache_parity_path,
            sample_images=parity_sample_images,
            seed=film_cfg.seed,
            device=resolved_device,
            raise_on_failure=True,
            allow_official_test_eval=True,
        )
    parity_verification = verify_official_test_parity_report(
        cache_parity_path,
        test_yolo_reader=test_yolo_reader,
        test_det_reader=test_det_reader,
        expected_bindings=cache_binding_fingerprints,
    )
    parity_seconds = time.perf_counter() - t_parity_start

    # Mirror parity_test_detector.json into output_dir if test_cache_dir is external
    out_parity_path = out_dir / "parity_test_detector.json"
    if cache_parity_path.resolve() != out_parity_path.resolve():
        shutil.copy2(cache_parity_path, out_parity_path)

    # Verify frozen encoder stayed untouched
    assert_module_frozen(enc.module)
    enc_weights_sha_after = compute_module_weights_sha256(enc.module)
    if enc_weights_sha_before != enc_weights_sha_after:
        raise RuntimeError(
            f"Frozen encoder weights mutated during official test evaluation: "
            f"{enc_weights_sha_before} != {enc_weights_sha_after}"
        )

    # 9. Load official test task annotations & shared candidates
    test_tasks_bundle = load_official_test_tasks(
        annotations_dir,
        fit_image_ids=split_data["fit_image_ids"],
        dev_image_ids=split_data["dev_image_ids"],
        allow_official_test_eval=True,
    )
    raw_tasks_test = test_tasks_bundle["raw_tasks_test"]
    unique_test_images = int(test_tasks_bundle["unique_test_images"])
    total_test_pairs = int(test_tasks_bundle["total_task_image_pairs"])

    expected_test_ids = tuple(test_tasks_bundle["test_image_ids"])
    if test_yolo_reader.image_ids != expected_test_ids:
        raise ValueError(
            "test_yolo_candidates image_ids do not match task_{1..14}_test.json"
        )
    if test_det_reader.image_ids != expected_test_ids:
        raise ValueError(
            "test_detector_features image_ids do not match task_{1..14}_test.json"
        )

    candidates_by_image = test_yolo_reader.get_all_candidates_by_image()
    text_feats = test_det_reader.get_task_prompts()

    # 10. Evaluate shared max-IoU oracle diagnostic reference on official test candidates
    _log_progress("Evaluating shared max-IoU oracle diagnostic reference on official test...")
    t_oracle_start = time.perf_counter()
    oracle_payloads: dict[int, dict[str, Any]] = {}
    for task_id in TASK_NUMBERS:
        raw_task = raw_tasks_test[task_id]
        processed_ids = [int(im["id"]) for im in raw_task["images"]]
        oracle_payloads[task_id] = {
            "raw_task_data": raw_task,
            "processed_image_ids": processed_ids,
            "candidates_by_image": {
                img_id: candidates_by_image[img_id] for img_id in processed_ids
            },
        }
    oracle_raw = evaluate_oracle_selection_all_tasks(
        oracle_payloads,
        threshold=0.5,
        coco_cls=coco_cls,
        cocoeval_cls=cocoeval_cls,
        diagnostic_smoke_only=False,
    )
    oracle_ps = oracle_raw["proposal_and_selection_summary"]
    oracle_ap50 = float(oracle_raw["macro_ap50"])
    oracle_ap_coco = float(oracle_raw["macro_ap_coco"])
    oracle_top1 = oracle_ps.get("top1_success_positive")
    oracle_eval_doc = to_json_native(
        {
            **oracle_raw,
            "schema_version": OFFICIAL_TEST_EVAL_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "split": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_evaluated": True,
            "contains_official_test_results": True,
            "retraining_performed": False,
            "test_based_checkpoint_selection": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "unique_test_images": unique_test_images,
            "total_task_image_pairs": total_test_pairs,
            "cache_binding_fingerprints": cache_binding_fingerprints,
            "oracle_ap_interpretation": ORACLE_AP_INTERPRETATION,
            "is_proven_mathematical_ap_upper_bound": False,
            "selection_ceiling": {
                "preferred_proposal_image_recall": oracle_ps[
                    "preferred_proposal_image_recall"
                ],
                "oracle_top1_success_positive": oracle_top1,
                "oracle_preferred_instance_recall": oracle_ps[
                    "oracle_preferred_instance_recall"
                ],
                "conditional_selection_accuracy": oracle_ps[
                    "conditional_selection_accuracy"
                ],
                "note": ORACLE_SELECTION_CEILING_NOTE,
            },
        }
    )
    oracle_eval_path = out_dir / "official_test_oracle_eval.json"
    _atomic_write_json(oracle_eval_path, oracle_eval_doc)
    oracle_eval_seconds = time.perf_counter() - t_oracle_start

    # 11. Single-shot official-test evaluation for legacy_s1_film and legacy_s1_ggnn
    model_specs = [
        (
            "legacy_s1_film",
            film_cfg,
            film_head,
            film_ckpt,
            film_ckpt_sha256,
            film_selected_epoch,
        ),
        (
            "legacy_s1_ggnn",
            ggnn_cfg,
            ggnn_head,
            ggnn_ckpt,
            ggnn_ckpt_sha256,
            ggnn_selected_epoch,
        ),
    ]

    model_eval_docs: dict[str, dict[str, Any]] = {}
    model_eval_paths: dict[str, Path] = {}
    model_pred_paths: dict[str, Path] = {}
    model_eval_seconds: dict[str, float] = {}

    for model_name, cfg, head, ckpt_path, ckpt_sha, sel_epoch in model_specs:
        _log_progress(f"Evaluating locked {model_name} checkpoint on official test...")
        t_m_start = time.perf_counter()
        task_payloads, preds_per_task = _score_test_detector_cache(
            head=head,
            cfg=cfg,
            raw_tasks_test=raw_tasks_test,
            candidates_by_image=candidates_by_image,
            test_det_reader=test_det_reader,
            text_feats=text_feats,
            torch_device=torch_device,
        )
        raw_eval = evaluate_detector_box_all_tasks(
            task_payloads,
            threshold=0.5,
            abstain_below=None,
            coco_cls=coco_cls,
            cocoeval_cls=cocoeval_cls,
            diagnostic_smoke_only=False,
        )
        m_ap50 = float(raw_eval["macro_ap50"])
        m_ap_coco = float(raw_eval["macro_ap_coco"])
        m_ps = raw_eval["proposal_and_selection_summary"]

        pred_path = out_dir / f"official_test_predictions_{model_name}.json"
        pred_doc = to_json_native(
            {
                "schema_version": OFFICIAL_TEST_EVAL_SCHEMA_VERSION,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "config_name": model_name,
                "split": OFFICIAL_TEST_SPLIT_ROLE,
                "official_test_evaluated": True,
                "contains_official_test_results": True,
                "trained_on_split": trained_on_split,
                "training_population": SHARED_TRAINING_POPULATION,
                "selected_epoch": sel_epoch,
                "best_checkpoint_path": str(ckpt_path),
                "best_checkpoint_sha256": ckpt_sha,
                "retraining_performed": False,
                "test_based_checkpoint_selection": False,
                "threshold_tuning_performed": False,
                "abstain_below": None,
                "unique_test_images": unique_test_images,
                "total_task_image_pairs": total_test_pairs,
                "cache_binding_fingerprints": cache_binding_fingerprints,
                "per_task": preds_per_task,
            }
        )
        _atomic_write_json(pred_path, pred_doc)

        eval_path = out_dir / f"official_test_eval_{model_name}.json"
        eval_doc = to_json_native(
            {
                **raw_eval,
                "schema_version": OFFICIAL_TEST_EVAL_SCHEMA_VERSION,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "config_name": model_name,
                "split": OFFICIAL_TEST_SPLIT_ROLE,
                "official_test_evaluated": True,
                "contains_official_test_results": True,
                "trained_on_split": trained_on_split,
                "training_population": SHARED_TRAINING_POPULATION,
                "selected_epoch": sel_epoch,
                "best_checkpoint_path": str(ckpt_path),
                "best_checkpoint_sha256": ckpt_sha,
                "retraining_performed": False,
                "test_based_checkpoint_selection": False,
                "threshold_tuning_performed": False,
                "abstain_below": None,
                "unique_test_images": unique_test_images,
                "total_task_image_pairs": total_test_pairs,
                "cache_binding_fingerprints": cache_binding_fingerprints,
                "oracle_comparison": {
                    "oracle_macro_ap50": oracle_ap50,
                    "oracle_macro_ap_coco": oracle_ap_coco,
                    "oracle_minus_model_ap50": oracle_ap50 - m_ap50,
                    "oracle_minus_model_ap_coco": oracle_ap_coco - m_ap_coco,
                    "is_proven_mathematical_ap_upper_bound": False,
                    "oracle_ap_interpretation": ORACLE_AP_INTERPRETATION,
                    "selection_ceiling": {
                        "preferred_proposal_image_recall": oracle_ps[
                            "preferred_proposal_image_recall"
                        ],
                        "oracle_top1_success_positive": oracle_top1,
                        "model_top1_success_positive": m_ps["top1_success_positive"],
                        "gap_top1_positive": _safe_delta(
                            oracle_top1, m_ps["top1_success_positive"]
                        ),
                        "note": ORACLE_SELECTION_CEILING_NOTE,
                    },
                },
            }
        )
        _atomic_write_json(eval_path, eval_doc)

        model_eval_docs[model_name] = eval_doc
        model_eval_paths[model_name] = eval_path
        model_pred_paths[model_name] = pred_path
        model_eval_seconds[model_name] = round(time.perf_counter() - t_m_start, 6)
        _log_progress(
            f"[{model_name}] Official test macro_ap50={m_ap50:.6f}, "
            f"macro_ap_coco={m_ap_coco:.6f} ({model_eval_seconds[model_name]:.2f}s)"
        )

    # 12. Build strictly matched-population official_test_comparison.json
    def _model_summary(name: str, cfg: ExperimentConfig, ckpt_sha: str, sel_epoch: int) -> dict[str, Any]:
        ev = model_eval_docs[name]
        ps = ev["proposal_and_selection_summary"]
        ap50 = float(ev["macro_ap50"])
        ap_coco = float(ev["macro_ap_coco"])
        per_task_ap50 = {
            str(t): float(
                (
                    ev["per_task"][t]
                    if t in ev["per_task"]
                    else ev["per_task"][str(t)]
                )["coco"]["ap50"]
            )
            for t in TASK_NUMBERS
        }
        return {
            "config_name": name,
            "head_id": cfg.head_id,
            "variant_kind": cfg.variant_kind,
            "retain_negative_pairs": cfg.retain_negative_pairs,
            "internal_confidence": cfg.internal_confidence,
            "external_confidence": cfg.external_confidence,
            "loss_type": cfg.loss_type,
            "score_semantics": cfg.score_semantics,
            "trained_on_split": trained_on_split,
            "training_population": SHARED_TRAINING_POPULATION,
            "selected_epoch": sel_epoch,
            "best_checkpoint_sha256": ckpt_sha,
            "metrics": {
                "macro_ap50": ap50,
                "macro_ap_coco": ap_coco,
                "conditional_selection_accuracy": ps["conditional_selection_accuracy"],
                "top1_success_positive": ps["top1_success_positive"],
                "negative_false_selection_rate": ps["negative_false_selection_rate"],
                "preferred_proposal_image_recall": ps["preferred_proposal_image_recall"],
                "oracle_preferred_instance_recall": ps["oracle_preferred_instance_recall"],
                "oracle_reference_diff_ap50": oracle_ap50 - ap50,
                "oracle_reference_diff_ap_coco": oracle_ap_coco - ap_coco,
                "selection_ceiling_gap_top1_positive": _safe_delta(
                    oracle_top1, ps["top1_success_positive"]
                ),
                "per_task_ap50": per_task_ap50,
            },
        }

    film_summary = _model_summary(
        "legacy_s1_film", film_cfg, film_ckpt_sha256, film_selected_epoch
    )
    ggnn_summary = _model_summary(
        "legacy_s1_ggnn", ggnn_cfg, ggnn_ckpt_sha256, ggnn_selected_epoch
    )
    m_film = film_summary["metrics"]
    m_ggnn = ggnn_summary["metrics"]
    per_task_ap50_deltas = {
        str(t): m_ggnn["per_task_ap50"][str(t)] - m_film["per_task_ap50"][str(t)]
        for t in TASK_NUMBERS
    }
    deltas_b_minus_a = {
        "macro_ap50": _safe_delta(m_ggnn["macro_ap50"], m_film["macro_ap50"]),
        "macro_ap_coco": _safe_delta(m_ggnn["macro_ap_coco"], m_film["macro_ap_coco"]),
        "conditional_selection_accuracy": _safe_delta(
            m_ggnn["conditional_selection_accuracy"],
            m_film["conditional_selection_accuracy"],
        ),
        "top1_success_positive": _safe_delta(
            m_ggnn["top1_success_positive"], m_film["top1_success_positive"]
        ),
        "negative_false_selection_rate": _safe_delta(
            m_ggnn["negative_false_selection_rate"],
            m_film["negative_false_selection_rate"],
        ),
        "oracle_reference_diff_ap50": _safe_delta(
            m_ggnn["oracle_reference_diff_ap50"], m_film["oracle_reference_diff_ap50"]
        ),
        "per_task_ap50": per_task_ap50_deltas,
    }

    comparison_doc = to_json_native(
        {
            "schema_version": OFFICIAL_TEST_EVAL_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "split": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_evaluated": True,
            "contains_official_test_results": True,
            "trained_on_split": trained_on_split,
            "retraining_performed": False,
            "test_based_checkpoint_selection": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "architecture_changes": False,
            "matched_population": True,
            "comparison_type": "matched_population_architecture",
            "shared_training_population": SHARED_TRAINING_POPULATION,
            "changes_training_population": False,
            "architecture_attribution_valid": True,
            "unique_test_images": unique_test_images,
            "total_task_image_pairs": total_test_pairs,
            "fit_dev_test_overlap_count": 0,
            "shared_provenance": {
                "protocol_path": str(resolved_protocol_path),
                "protocol_sha256": protocol_sha256,
                "dataset_fingerprint": split_data["dataset_fingerprint"],
                "split_fingerprint": split_data["split_fingerprint"],
                "task_prompts_fingerprint": prompts_fp,
                "encoder_weights_sha256": enc_weights_sha_before,
                "detector_weights_sha256": cache_binding_fingerprints[
                    "detector_weights_sha256"
                ],
                "test_yolo_cache_fingerprint": test_yolo_reader.cache_fingerprint,
                "test_det_feature_binding_fingerprint": test_det_reader.binding_fingerprint,
            },
            "oracle_diagnostic_reference": {
                "macro_ap50": oracle_ap50,
                "macro_ap_coco": oracle_ap_coco,
                "is_proven_mathematical_ap_upper_bound": False,
                "oracle_ap_interpretation": ORACLE_AP_INTERPRETATION,
                "selection_ceiling": {
                    "preferred_proposal_image_recall": oracle_ps[
                        "preferred_proposal_image_recall"
                    ],
                    "oracle_top1_success_positive": oracle_top1,
                    "oracle_preferred_instance_recall": oracle_ps[
                        "oracle_preferred_instance_recall"
                    ],
                    "conditional_selection_accuracy": oracle_ps[
                        "conditional_selection_accuracy"
                    ],
                    "negative_false_selection_rate": oracle_ps[
                        "negative_false_selection_rate"
                    ],
                    "note": ORACLE_SELECTION_CEILING_NOTE,
                },
            },
            "run_order": ["legacy_s1_film", "legacy_s1_ggnn"],
            "runs": {
                "legacy_s1_film": film_summary,
                "legacy_s1_ggnn": ggnn_summary,
            },
            "pairwise_comparison": {
                "pair_id": "legacy_s1_film__vs__legacy_s1_ggnn",
                "run_a": "legacy_s1_film",
                "run_b": "legacy_s1_ggnn",
                "comparison_type": "matched_population_architecture",
                "shared_training_population": SHARED_TRAINING_POPULATION,
                "changes_training_population": False,
                "architecture_attribution_valid": True,
                "deltas_b_minus_a": deltas_b_minus_a,
                "deltas_ggnn_minus_film": deltas_b_minus_a,
                "oracle_diagnostic_reference": {
                    "oracle_macro_ap50": oracle_ap50,
                    "film_oracle_minus_model_ap50": m_film["oracle_reference_diff_ap50"],
                    "ggnn_oracle_minus_model_ap50": m_ggnn["oracle_reference_diff_ap50"],
                    "is_proven_mathematical_ap_upper_bound": False,
                    "oracle_ap_interpretation": ORACLE_AP_INTERPRETATION,
                },
            },
            "git": collect_git_state(repo_root=repo_root),
            "environment": collect_environment(),
        }
    )
    comparison_path = out_dir / "official_test_comparison.json"
    _atomic_write_json(comparison_path, comparison_doc)

    # 13. Build & write official_test_run_manifest.json with exact artifact SHA256s, timing & storage
    artifacts_map: dict[str, Path] = {
        "official_test_predictions_legacy_s1_film": model_pred_paths["legacy_s1_film"],
        "official_test_predictions_legacy_s1_ggnn": model_pred_paths["legacy_s1_ggnn"],
        "official_test_eval_legacy_s1_film": model_eval_paths["legacy_s1_film"],
        "official_test_eval_legacy_s1_ggnn": model_eval_paths["legacy_s1_ggnn"],
        "official_test_oracle_eval": oracle_eval_path,
        "official_test_comparison": comparison_path,
        "parity_test_detector": out_parity_path,
    }
    artifact_records = {
        key: {
            "path": str(path),
            "filename": path.name,
            "sha256": sha256_file(path),
            "size_bytes": int(path.stat().st_size),
        }
        for key, path in artifacts_map.items()
    }

    predictions_bytes = sum(
        int(model_pred_paths[k].stat().st_size)
        for k in ("legacy_s1_film", "legacy_s1_ggnn")
    )
    eval_artifacts_bytes = (
        sum(
            int(model_eval_paths[k].stat().st_size)
            for k in ("legacy_s1_film", "legacy_s1_ggnn")
        )
        + int(oracle_eval_path.stat().st_size)
        + int(comparison_path.stat().st_size)
        + int(out_parity_path.stat().st_size)
    )
    test_yolo_cache_bytes = _directory_size_bytes(test_yolo_dir)
    test_det_cache_bytes = _directory_size_bytes(test_det_dir)
    total_wall_seconds = round(time.perf_counter() - t_wall_start, 6)

    base_manifest = build_run_manifest(
        stage="official_test_eval",
        config=film_cfg,
        seed=film_cfg.seed,
        dataset_fingerprint=split_data["dataset_fingerprint"],
        split_fingerprint=split_data["split_fingerprint"],
        artifacts=artifacts_map,
        repo_root=repo_root,
        extra={
            "split": OFFICIAL_TEST_SPLIT_ROLE,
            "official_test_evaluated": True,
            "contains_official_test_results": True,
            "trained_on_split": trained_on_split,
            "retraining_performed": False,
            "test_based_checkpoint_selection": False,
            "threshold_tuning_performed": False,
            "abstain_below": None,
            "device": resolved_device,
        },
    )

    manifest_path = out_dir / "official_test_run_manifest.json"
    manifest_bytes_est = 0
    for _ in range(3):
        storage_usage = to_json_native(
            {
                "predictions_bytes": predictions_bytes,
                "eval_artifacts_bytes": eval_artifacts_bytes,
                "manifest_bytes": manifest_bytes_est,
                "total_output_bytes": (
                    predictions_bytes + eval_artifacts_bytes + manifest_bytes_est
                ),
                "test_yolo_cache_bytes": test_yolo_cache_bytes,
                "test_det_feature_cache_bytes": test_det_cache_bytes,
                "total_test_cache_bytes": test_yolo_cache_bytes + test_det_cache_bytes,
            }
        )
        run_manifest = to_json_native(
            {
                **base_manifest,
                "official_test_eval_schema_version": OFFICIAL_TEST_EVAL_SCHEMA_VERSION,
                "split": OFFICIAL_TEST_SPLIT_ROLE,
                "official_test_evaluated": True,
                "contains_official_test_results": True,
                "trained_on_split": trained_on_split,
                "retraining_performed": False,
                "test_based_checkpoint_selection": False,
                "threshold_tuning_performed": False,
                "abstain_below": None,
                "architecture_changes": False,
                "output_dir": str(out_dir),
                "test_cache_dir": str(resolved_cache_dir),
                "protocol": {
                    "path": str(resolved_protocol_path),
                    "sha256": protocol_sha256,
                    "verify_checkpoint_hashes": bool(verify_checkpoint_hashes),
                },
                "checkpoints": {
                    "legacy_s1_film": {
                        "path": str(film_ckpt),
                        "sha256": film_ckpt_sha256,
                        "selected_epoch": film_selected_epoch,
                    },
                    "legacy_s1_ggnn": {
                        "path": str(ggnn_ckpt),
                        "sha256": ggnn_ckpt_sha256,
                        "selected_epoch": ggnn_selected_epoch,
                    },
                },
                "unique_test_images": unique_test_images,
                "total_task_image_pairs": total_test_pairs,
                "fit_dev_test_overlap_count": 0,
                "cache_binding_fingerprints": cache_binding_fingerprints,
                "test_cache_manifests": {
                    "test_yolo_candidates": {
                        "dir": str(test_yolo_dir),
                        "manifest_sha256": sha256_file(
                            test_yolo_dir / "cache_manifest.json"
                        ),
                        "binding_fingerprint": yolo_manifest["binding_fingerprint"],
                        "cache_fingerprint": yolo_manifest["cache_fingerprint"],
                    },
                    "test_detector_features": {
                        "dir": str(test_det_dir),
                        "manifest_sha256": sha256_file(
                            test_det_dir / "cache_manifest.json"
                        ),
                        "binding_fingerprint": feat_manifest["binding_fingerprint"],
                        "storage_dtype": feat_manifest["binding_contract"][
                            "storage_dtype"
                        ],
                    },
                },
                "parity_verification": parity_verification,
                "encoder_frozen_verified": True,
                "encoder_weights_sha256_before": enc_weights_sha_before,
                "encoder_weights_sha256_after": enc_weights_sha_after,
                "results_summary": {
                    "legacy_s1_film": {
                        "macro_ap50": m_film["macro_ap50"],
                        "macro_ap_coco": m_film["macro_ap_coco"],
                        "top1_success_positive": m_film["top1_success_positive"],
                    },
                    "legacy_s1_ggnn": {
                        "macro_ap50": m_ggnn["macro_ap50"],
                        "macro_ap_coco": m_ggnn["macro_ap_coco"],
                        "top1_success_positive": m_ggnn["top1_success_positive"],
                    },
                    "oracle_diagnostic_reference": {
                        "macro_ap50": oracle_ap50,
                        "macro_ap_coco": oracle_ap_coco,
                        "preferred_proposal_image_recall": oracle_ps[
                            "preferred_proposal_image_recall"
                        ],
                        "is_proven_mathematical_ap_upper_bound": False,
                    },
                    "delta_ggnn_minus_film_ap50": deltas_b_minus_a["macro_ap50"],
                    "delta_ggnn_minus_film_ap_coco": deltas_b_minus_a["macro_ap_coco"],
                },
                "exported_artifacts": artifact_records,
                "timing": {
                    "test_yolo_cache_seconds": round(test_yolo_seconds, 6),
                    "test_detector_feature_cache_seconds": round(test_feat_seconds, 6),
                    "parity_verification_seconds": round(parity_seconds, 6),
                    "oracle_eval_seconds": round(oracle_eval_seconds, 6),
                    "model_eval_seconds": model_eval_seconds,
                    "total_wall_clock_seconds": total_wall_seconds,
                },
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
            predictions_bytes + eval_artifacts_bytes + manifest_bytes_est
        )
        _atomic_write_json(manifest_path, run_manifest)

    _log_progress(
        f"Completed official test evaluation: FiLM AP50={m_film['macro_ap50']:.6f}, "
        f"GGNN AP50={m_ggnn['macro_ap50']:.6f}, Oracle AP50={oracle_ap50:.6f}, "
        f"wall={total_wall_seconds:.2f}s"
    )
    return run_manifest


# ---------------------------------------------------------------------------
# 4. CLI (`python -m taskbench.official_test_eval`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m taskbench.official_test_eval",
        description=__doc__,
    )
    parser.add_argument("--annotations", required=True, help="Directory with task_{1..14}_test.json")
    parser.add_argument("--test-images", required=True, help="Directory with official test images (val2014)")
    parser.add_argument(
        "--split",
        default=DEFAULT_SAVED_SPLIT_PATH,
        help=f"Verified grouped split JSON (default: {DEFAULT_SAVED_SPLIT_PATH})",
    )
    parser.add_argument("--film-checkpoint", required=True, help="Path to locked legacy_s1_film best_dev.pt")
    parser.add_argument("--ggnn-checkpoint", required=True, help="Path to locked legacy_s1_ggnn best_dev.pt")
    parser.add_argument("--output", required=True, help="Output directory for official test evaluation artifacts")
    parser.add_argument(
        "--protocol",
        default=DEFAULT_OFFICIAL_TEST_PROTOCOL_PATH,
        help=f"Pre-registered protocol JSON (default: {DEFAULT_OFFICIAL_TEST_PROTOCOL_PATH})",
    )
    parser.add_argument("--test-cache-dir", default=None, help="Optional persistent directory for official test caches")
    parser.add_argument("--runtime-dir", default=None, help="Writable runtime directory for ultralytics config")
    parser.add_argument("--weights-dir", default=None, help="Writable directory for detector weights")
    parser.add_argument("--expected-ultralytics-version", default="8.3.100")
    parser.add_argument(
        "--detector-weights-sha256",
        default=VERIFIED_YOLOV8N_WEIGHTS_SHA256,
    )
    parser.add_argument(
        "--no-verify-checkpoint-hashes",
        dest="verify_checkpoint_hashes",
        action="store_false",
        default=True,
        help="Disable protocol SHA256/count pins (synthetic/offline testing only).",
    )
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--parity-sample-images", type=int, default=16)

    resume_grp = parser.add_mutually_exclusive_group()
    resume_grp.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume/reuse verified official test cache shards (default: True).",
    )
    resume_grp.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Rebuild official test caches and parity report from scratch.",
    )

    parser.add_argument("--device", default=None)
    parser.add_argument("--repo-root", default=".")

    # Dual explicit lock flags (both default False)
    parser.add_argument(
        "--allow-official-test-eval",
        action="store_true",
        default=False,
        help="REQUIRED explicit lock release to open task_{1..14}_test.json and evaluate on official test.",
    )
    parser.add_argument(
        "--confirm-fixed-protocol-no-tuning",
        action="store_true",
        default=False,
        help="REQUIRED confirmation of fixed protocol (no retraining, no test selection, no threshold tuning).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    manifest = run_official_test_evaluation(
        annotations_dir=args.annotations,
        test_images_dir=args.test_images,
        split_path=args.split,
        film_checkpoint_path=args.film_checkpoint,
        ggnn_checkpoint_path=args.ggnn_checkpoint,
        output_dir=args.output,
        protocol_path=args.protocol,
        test_cache_dir=args.test_cache_dir,
        runtime_dir=args.runtime_dir,
        weights_dir=args.weights_dir,
        expected_ultralytics_version=args.expected_ultralytics_version,
        detector_weights_sha256=args.detector_weights_sha256,
        verify_checkpoint_hashes=args.verify_checkpoint_hashes,
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        parity_sample_images=args.parity_sample_images,
        resume=args.resume,
        device=args.device,
        allow_official_test_eval=args.allow_official_test_eval,
        confirm_fixed_protocol_no_tuning=args.confirm_fixed_protocol_no_tuning,
        repo_root=args.repo_root,
    )
    print(
        json.dumps(
            to_json_native(
                {
                    "stage": manifest["stage"],
                    "split": manifest["split"],
                    "official_test_evaluated": manifest["official_test_evaluated"],
                    "results_summary": manifest["results_summary"],
                    "timing": manifest["timing"],
                    "storage_usage": manifest["storage_usage"],
                }
            ),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
